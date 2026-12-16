"""Flint v5 Animation Plugin & ECS Component Schemas (`flint.anim.plugin`).

Provides:
- `AnimAssetCache`: `Resource` storing `NativeModel` and `AnimGraphDef` + `ClipInfo`
  assets keyed by `UInt64` IDs for runtime ECS animation evaluation.
- `AnimEventsResource`: `Resource` wrapping `Events[AnimEventRecord]` swapped via
  `EngineApp.add_event_swap_hook`.
- 4 `SerializableComponent` ECS schemas with explicit `world.set_component_binary_hooks`
  (zero Clone Vault dependency):
  `SkeletonComponent`, `AnimatorComponent`, `RagdollComponent`, `BoneSocketComponent`.
- `register_anim_components(mut world: World)` & `register_anim_codecs(mut reg: ComponentRegistry)`.
- `AnimPlugin`: samples controller root motion before each fixed physics step. It
  schedules pose evaluation, ragdoll writeback, foot planting, and
  `BoneSocketAttachment.sync_to_physics` in `STAGE_UPDATE` before `TransformPlugin`
  propagates `GlobalTransform` in `STAGE_POST_UPDATE`.
"""
from std.collections import List
from std.math import abs, isfinite, max, min
from flint.anim.animator import Animator
from flint.anim.apparel_transfer import TransferConfig, transfer_skin_weights
from flint.anim.correctives import PostIkDeformationStack, RbfPoseCenter, RbfPoseDriver
from flint.anim.facial import (
    Audio2FaceResource,
    FacialPlugin,
    FacialRigComponent,
    VoiceMorphStream,
    _sys_facial_rig_update,
)
from flint.anim.flanim_ecs import (
    BoneSocketAttachment,
    RAGDOLL_SM_ACTIVE_PD,
    RAGDOLL_SM_ANIMATED,
    RAGDOLL_SM_LIMP,
    RagdollStateMachine,
    solve_foot_plant_world,
)
from flint.anim.flrig import (
    FrigConstraintDef,
    FrigRigDef,
    FrigSocketDef,
    apply_flrig_v2_to_model_and_ik,
    resolve_flrig_socket_node,
)
from flint.anim.geodesic_rig import RigConstraint, solve_rig_constraints
from flint.anim.graph import AnimGraphDef, Condition
from flint.anim.helper_joints import HelperJoint
from flint.anim.jacobian_ik import (
    FullBodyIkChain,
    FullBodyIkResult,
    FullBodyIkSolver,
    IkEffectorTarget,
    JointConeLimit,
    solve_two_hand_grip_skeleton,
)
from flint.anim.mecha_ik import DigitigradeLegDriver, FourBarLinkageDriver
from flint.anim.motion_matching import MotionMatchingComponent
from flint.anim.neural_motion import NeuralInbetweenComponent
from flint.anim.physical_anim import PA_BLEND, PA_FALLEN, PA_IDLE, PhysicalAnimator
from flint.anim.pose import Pose, SkeletonInstance, blend_into, sample_pose
from flint.anim.procedural import DEG, FootPlantSolver, Placement
from flint.anim.spring_bones import DirectSpringChain, SpringBones
from flint.anim.sync import ClipEventInfo, ClipInfo, FiredEvent
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FixedTime,
    FrameTime,
    Resource,
    Resources,
    STAGE_FIXED_UPDATE,
    STAGE_PRE_UPDATE,
    STAGE_UPDATE,
)
from flint.assets.asset_ref import AssetRef
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.assets.manifest import AssetManifest
from flint.assets.model import NativeModel
from flint.audio.server import AudioServer
from flint.core.ecs import run_parallel_ctx
from flint.core.detmath import det_atan2
from flint.core.ik import angle_axis
from flint.core.jobs import JobPool
from flint.core.math import Vec3, Quat
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import (
    Component,
    Entity,
    Events,
    NULL_ENTITY,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.physics.plugin import CharacterControllerComponent, CharacterRootMotionSystem, PhysicsSyncStateResource
from flint.physics.world import PhysicsWorld
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    Parent,
    SerializableComponent,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@always_inline
def _f32_s(v: Float32) -> String:
    return String(Float64(v))


def _vec3_json(v: Vec3) -> String:
    return "[" + _f32_s(v.x) + ", " + _f32_s(v.y) + ", " + _f32_s(v.z) + "]"


def _quat_json(q: Quat) -> String:
    return "[" + _f32_s(q.x) + ", " + _f32_s(q.y) + ", " + _f32_s(q.z) + ", " + _f32_s(q.w) + "]"


def _read_vec3_json(doc: JsonDocument, node: Int, fallback: Vec3 = Vec3()) -> Vec3:
    if doc.array_size(node) < 3:
        return fallback
    return Vec3(
        Float32(doc.number(doc.at(node, 0), Float64(fallback.x))),
        Float32(doc.number(doc.at(node, 1), Float64(fallback.y))),
        Float32(doc.number(doc.at(node, 2), Float64(fallback.z))),
    )


def _read_quat_json(doc: JsonDocument, node: Int) -> Quat:
    if doc.array_size(node) < 4:
        return Quat.identity()
    return Quat(
        Float32(doc.number(doc.at(node, 0), 0.0)),
        Float32(doc.number(doc.at(node, 1), 0.0)),
        Float32(doc.number(doc.at(node, 2), 0.0)),
        Float32(doc.number(doc.at(node, 3), 1.0)),
    )


@always_inline
def _quat_yaw_deg(q: Quat) -> Float32:
    var qn = q.normalized()
    var fwd = qn.rotate(Vec3(0.0, 0.0, 1.0))
    return det_atan2(fwd.x, fwd.z) / DEG


def _anim_bin_write[C: SerializableComponent](comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[C, ImmutAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    out.begin(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
    comp.write_bin(out)
    out.end()


def _anim_bin_read[C: SerializableComponent](comp_addr: Int, reader_addr: Int) -> Bool:
    ref reader = Pointer[BlobReader, MutAnyOrigin](unsafe_from_address=reader_addr)[unsafe_offset=0]
    try:
        var ver = reader.enter(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
        var val = C.read_bin(reader, ver)
        reader.leave()
        var dst = Pointer[C, MutAnyOrigin](unsafe_from_address=comp_addr)
        __get_address_as_uninit_lvalue(dst._mlir_value) = val^
        return True
    except:
        return False


def _register_non_trivial_anim[C: SerializableComponent](mut world: World):
    var tid = world.register_component[C]()
    comptime is_triv = C.__copy_ctor_is_trivial and C.__move_ctor_is_trivial and C.__del__is_trivial
    if not is_triv and tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(
            tid, _anim_bin_write[C], _anim_bin_read[C]
        )


# ---------------------------------------------------------------------------
# Resources & Event Buffers
# ---------------------------------------------------------------------------

struct AnimAssetCache(Resource, Movable):
    """Runtime cache mapping `model_id` / `graph_id` to `NativeModel` & `AnimGraphDef` assets."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.anim.AnimAssetCache")
    var model_ids: List[UInt64]
    var models: List[NativeModel]
    var graph_ids: List[UInt64]
    var graphs: List[AnimGraphDef]
    var graph_clips: List[List[ClipInfo]]
    var model_versions: List[Int]
    var graph_versions: List[Int]
    var rig_ids: List[UInt64]
    var rigs: List[FrigRigDef]
    var rig_versions: List[Int]
    var manifest_model_ids: List[UInt64]
    var manifests: List[AssetManifest]
    var manifest_versions: List[Int]

    def __init__(out self):
        self.model_ids = List[UInt64]()
        self.models = List[NativeModel]()
        self.graph_ids = List[UInt64]()
        self.graphs = List[AnimGraphDef]()
        self.graph_clips = List[List[ClipInfo]]()
        self.model_versions = List[Int]()
        self.graph_versions = List[Int]()
        self.rig_ids = List[UInt64]()
        self.rigs = List[FrigRigDef]()
        self.rig_versions = List[Int]()
        self.manifest_model_ids = List[UInt64]()
        self.manifests = List[AssetManifest]()
        self.manifest_versions = List[Int]()

    def register_model(mut self, model_id: UInt64, var model: NativeModel):
        var idx = self.find_model(model_id)
        if idx >= 0:
            self.models[idx] = model^
            self.model_versions[idx] += 1
            return
        self.model_ids.append(model_id)
        self.models.append(model^)
        self.model_versions.append(1)

    def register_manifest(mut self, model_id: UInt64, var manifest: AssetManifest):
        """Registers an `AssetManifest` for `model_id` so `AnimPlugin` auto-binds its
        `rbf_drivers`, `correctives`, and helper joints into `PostIkDeformationComponent`."""
        var idx = self.find_manifest(model_id)
        if idx >= 0:
            self.manifests[idx] = manifest^
            self.manifest_versions[idx] += 1
            return
        self.manifest_model_ids.append(model_id)
        self.manifests.append(manifest^)
        self.manifest_versions.append(1)

    def register_model_with_manifest(
        mut self, model_id: UInt64, var model: NativeModel, var manifest: AssetManifest
    ):
        self.register_model(model_id, model^)
        self.register_manifest(model_id, manifest^)

    def find_manifest(self, model_id: UInt64) -> Int:
        for i in range(len(self.manifest_model_ids)):
            if self.manifest_model_ids[i] == model_id:
                return i
        return -1

    def find_model(self, model_id: UInt64) -> Int:
        for i in range(len(self.model_ids)):
            if self.model_ids[i] == model_id:
                return i
        return -1

    def register_graph(mut self, graph_id: UInt64, var graph: AnimGraphDef, var clips: List[ClipInfo]):
        var idx = self.find_graph(graph_id)
        if idx >= 0:
            self.graphs[idx] = graph^
            self.graph_clips[idx] = clips^
            self.graph_versions[idx] += 1
            return
        self.graph_ids.append(graph_id)
        self.graphs.append(graph^)
        self.graph_clips.append(clips^)
        self.graph_versions.append(1)

    def find_graph(self, graph_id: UInt64) -> Int:
        for i in range(len(self.graph_ids)):
            if self.graph_ids[i] == graph_id:
                return i
        return -1

    def register_rig(mut self, rig_id: UInt64, var rig: FrigRigDef):
        var idx = self.find_rig(rig_id)
        if idx >= 0:
            self.rigs[idx] = rig^
            self.rig_versions[idx] += 1
            return
        self.rig_ids.append(rig_id)
        self.rigs.append(rig^)
        self.rig_versions.append(1)

    def find_rig(self, rig_id: UInt64) -> Int:
        for i in range(len(self.rig_ids)):
            if self.rig_ids[i] == rig_id:
                return i
        return -1


@fieldwise_init
struct AnimEventRecord(Copyable, Movable):
    """Animation clip event tagged with the emitting ECS `Entity`."""
    var entity: Entity
    var event: FiredEvent


struct AnimEventsResource(Resource, Movable):
    """Per-frame `Events[AnimEventRecord]` emitted by `AnimatorComponent`s."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.anim.AnimEventsResource")
    var events: Events[AnimEventRecord]

    def __init__(out self):
        self.events = Events[AnimEventRecord]()


struct _TrackedRagdollSync(Copyable, ImplicitlyCopyable, Movable):
    var entity_bits: UInt64
    var slot: Int

    def __init__(out self, entity_bits: UInt64 = 0, slot: Int = -1):
        self.entity_bits = entity_bits
        self.slot = slot


struct AnimSyncStateResource(Resource, Movable):
    """Tracks active ECS entity <-> `PhysicsWorld` ragdoll slot bindings for cleanup and caches
    reusable zero-allocation IK & `.flrig` constraint scratch buffers."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.anim.AnimSyncStateResource")
    var tracked_ragdolls: List[_TrackedRagdollSync]
    var grip_solver: FullBodyIkSolver
    var flrig_pos: List[Vec3]
    var flrig_orig: List[Vec3]
    var flrig_ang: List[Float32]
    var flrig_orig_ang: List[Float32]
    var flrig_pin: List[Bool]
    var flrig_rcs: List[RigConstraint]

    def __init__(out self):
        self.tracked_ragdolls = List[_TrackedRagdollSync]()
        self.grip_solver = FullBodyIkSolver(0)
        self.flrig_pos = List[Vec3]()
        self.flrig_orig = List[Vec3]()
        self.flrig_ang = List[Float32]()
        self.flrig_orig_ang = List[Float32]()
        self.flrig_pin = List[Bool]()
        self.flrig_rcs = List[RigConstraint]()

    def record_ragdoll(mut self, entity: Entity, slot: Int):
        var bits = entity.to_bits()
        for i in range(len(self.tracked_ragdolls)):
            if self.tracked_ragdolls[i].entity_bits == bits:
                self.tracked_ragdolls[i].slot = slot
                return
        self.tracked_ragdolls.append(_TrackedRagdollSync(bits, slot))


# ---------------------------------------------------------------------------
# 4 Serializable ECS Animation Components
# ---------------------------------------------------------------------------

struct SkeletonComponent(SerializableComponent):
    """Per-entity decoupled `SkeletonInstance` referencing a `NativeModel` in `AnimAssetCache`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.SkeletonComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "SkeletonComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ASKL")
    comptime SCHEMA_VERSION: Int = 3

    var model_id: UInt64
    var skeleton: SkeletonInstance
    var dirty_topology: Bool
    var rig_ref: AssetRef

    def __init__(
        out self,
        model_id: UInt64 = 0,
        var skeleton: SkeletonInstance = SkeletonInstance(),
        dirty_topology: Bool = True,
        var rig_ref: AssetRef = AssetRef(),
    ):
        self.model_id = model_id
        self.skeleton = skeleton^
        self.dirty_topology = dirty_topology
        self.rig_ref = rig_ref^

    def write_bin(self, mut out: BlobWriter):
        out.u64(self.model_id)
        out.boolean(self.dirty_topology)
        var n = self.skeleton.pose.count()
        out.integer(n)
        for i in range(n):
            out.vec3(self.skeleton.pose.t[i])
            out.quat(self.skeleton.pose.r[i])
            out.vec3(self.skeleton.pose.s[i])
        self.rig_ref.write_bin(out)
        var par_n = min(n, len(self.skeleton.parents))
        for i in range(n):
            out.integer(self.skeleton.parents[i] if i < par_n else -1)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var mid = reader.u64()
        var dirty = reader.boolean()
        var n = reader.integer()
        if reader.failed or n < 0 or n > 1 << 16 or n > max(0, reader.limit() - reader.offset) // 40:
            raise Error("SkeletonComponent: invalid pose node count")
        var skel = SkeletonInstance(n)
        for i in range(n):
            skel.pose.t[i] = reader.vec3()
            skel.pose.r[i] = reader.quat()
            skel.pose.s[i] = reader.vec3()
        var rref = AssetRef.read_bin(reader, 1) if version >= 2 else AssetRef()
        if version >= 3:
            for i in range(n):
                skel.parents[i] = reader.integer()
        if reader.failed:
            raise Error("SkeletonComponent: truncated blob")
        return Self(mid, skel^, dirty, rref^)

    def write_json(self) -> String:
        var nc = self.skeleton.node_count
        var par_n = min(nc, len(self.skeleton.parents))
        var par_str = String("[")
        for i in range(nc):
            if i > 0:
                par_str += ", "
            var p = self.skeleton.parents[i] if i < par_n else -1
            par_str += String(p)
        par_str += "]"
        var pose_n = self.skeleton.pose.count()
        var pose_str = String("[")
        for i in range(pose_n):
            if i > 0:
                pose_str += ", "
            pose_str += (
                "{\"t\": " + _vec3_json(self.skeleton.pose.t[i])
                + ", \"r\": " + _quat_json(self.skeleton.pose.r[i])
                + ", \"s\": " + _vec3_json(self.skeleton.pose.s[i])
                + "}"
            )
        pose_str += "]"
        return (
            "{\"model_id\": " + String(self.model_id)
            + ", \"node_count\": " + String(nc)
            + ", \"dirty_topology\": " + ("true" if self.dirty_topology else "false")
            + ", \"rig_ref\": " + self.rig_ref.write_json()
            + ", \"parents\": " + par_str
            + ", \"pose\": " + pose_str
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var mid = doc.u64(doc.object_get(node, "model_id"), 0)
        var nc_node = doc.object_get(node, "node_count")
        var pnode = doc.object_get(node, "pose")
        var parnode = doc.object_get(node, "parents")
        var pose_len = doc.array_size(pnode) if pnode >= 0 else 0
        var nc = max(0, doc.integer(nc_node, pose_len if nc_node < 0 else 0))
        if nc > 1 << 16:
            raise Error("SkeletonComponent: invalid node_count")
        var dirty = doc.boolean(doc.object_get(node, "dirty_topology"), True)
        var rnode = doc.object_get(node, "rig_ref")
        var rref = AssetRef.read_json(doc, rnode) if rnode >= 0 else AssetRef()
        var skel = SkeletonInstance(nc)
        if parnode >= 0 and doc.array_size(parnode) == nc:
            for i in range(nc):
                skel.parents[i] = doc.integer(doc.at(parnode, i), -1)
        if pnode >= 0 and doc.array_size(pnode) == nc:
            for i in range(nc):
                var jnode = doc.at(pnode, i)
                var tn = doc.object_get(jnode, "t")
                var rn = doc.object_get(jnode, "r")
                var sn = doc.object_get(jnode, "s")
                if tn >= 0:
                    skel.pose.t[i] = _read_vec3_json(doc, tn, Vec3())
                if rn >= 0:
                    skel.pose.r[i] = _read_quat_json(doc, rn)
                if sn >= 0:
                    skel.pose.s[i] = _read_vec3_json(doc, sn, Vec3(1.0, 1.0, 1.0))
        return Self(mid, skel^, dirty, rref^)


struct AnimatorComponent(SerializableComponent):
    """Per-entity `Animator` state machine + optional `FootPlantSolver` + direct-clip playback."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.AnimatorComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "AnimatorComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("AANM")
    comptime SCHEMA_VERSION: Int = 4

    var graph_id: UInt64
    # Derived cache keys are rebuilt on scene load. Shared graphs can bind to
    # different GLB clip orders without changing the source asset.
    var graph_binding_error: String
    var restore_graph_clocks: Bool
    var bound_graph_slot: Int
    var bound_model_slot: Int
    var bound_graph_version: Int
    var bound_model_version: Int
    var animator: Animator
    var apply_root_motion: Bool
    # Collision-resolved world displacement from the last controller tick.
    var actual_displacement: Vec3
    var bound: Bool
    var foot_plant: FootPlantSolver
    var foot_in_stance: List[Bool]
    var enable_foot_plant: Bool
    var ignore_body_id: Int
    var graph_ref: AssetRef
    var clip_index: Int
    var clip_name: String
    var playing: Bool
    var loop: Bool
    var time: Float32
    var speed: Float32
    # Runtime-only previous fixed-step pose for render-rate KCC interpolation
    var prev_fixed_pose: Pose
    var has_prev_fixed_pose: Bool

    def __init__(
        out self,
        graph_id: UInt64 = 0,
        apply_root_motion: Bool = False,
        enable_foot_plant: Bool = False,
        ignore_body_id: Int = -1,
        var graph_ref: AssetRef = AssetRef(),
        clip_index: Int = -1,
        clip_name: String = "",
        playing: Bool = True,
        loop: Bool = True,
        time: Float32 = 0.0,
        speed: Float32 = 1.0,
    ):
        self.graph_id = graph_id
        self.graph_binding_error = String()
        self.restore_graph_clocks = False
        self.bound_graph_slot = -1
        self.bound_model_slot = -1
        self.bound_graph_version = 0
        self.bound_model_version = 0
        self.animator = Animator()
        self.apply_root_motion = apply_root_motion
        self.actual_displacement = Vec3()
        self.bound = False
        self.foot_plant = FootPlantSolver()
        self.foot_in_stance = List[Bool]()
        self.enable_foot_plant = enable_foot_plant
        self.ignore_body_id = ignore_body_id
        self.graph_ref = graph_ref^
        self.clip_index = clip_index
        self.clip_name = clip_name
        self.playing = playing
        self.loop = loop
        self.time = time
        self.speed = speed
        self.prev_fixed_pose = Pose()
        self.has_prev_fixed_pose = False

    def write_bin(self, mut out: BlobWriter):
        out.u64(self.graph_id)
        out.boolean(self.apply_root_motion)
        out.boolean(self.bound)
        out.boolean(self.enable_foot_plant)
        out.integer(self.ignore_body_id)
        out.integer(self.animator.state)
        out.integer(self.animator.previous)
        out.f32(self.animator.state_time)
        out.f32(self.animator.clip_time)
        out.f32(self.animator.prev_clip_time)
        out.f32(self.animator.phase)
        out.f32(self.animator.prev_phase)
        out.integer(len(self.animator.params))
        for i in range(len(self.animator.params)):
            out.f32(self.animator.params[i])
        out.integer(self.foot_plant.pelvis)
        out.integer(len(self.foot_plant.legs))
        for i in range(len(self.foot_plant.legs)):
            ref lg = self.foot_plant.legs[i]
            out.integer(lg.hip)
            out.integer(lg.knee)
            out.integer(lg.ankle)
            out.f32(lg.ankle_height)
            out.vec3(lg.pole_local)
        out.integer(len(self.foot_in_stance))
        for i in range(len(self.foot_in_stance)):
            out.boolean(self.foot_in_stance[i])
        self.graph_ref.write_bin(out)
        out.integer(self.clip_index)
        out.text(self.clip_name)
        out.boolean(self.playing)
        out.boolean(self.loop)
        out.f32(self.time)
        out.f32(self.speed)
        out.integer(self.animator.manual_state)
        out.vec3(self.actual_displacement)
        out.f32(self.foot_plant.pelvis_offset_y.value)
        out.f32(self.foot_plant.pelvis_offset_y.velocity)
        for leg in self.foot_plant.legs:
            out.boolean(leg.locked)
            out.vec3(leg.locked_world_pos)
            out.integer(leg.support_body_id)
            out.vec3(leg.support_local_point)
            out.vec3(leg.release_offset)
            out.vec3(leg.release_vel)
            out.quat(leg.smoothed_tilt)
            out.f32(leg.stance_blend.value)
            out.f32(leg.stance_blend.velocity)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var gid = reader.u64()
        var rm = reader.boolean()
        var bnd = reader.boolean()
        var efp = reader.boolean()
        var ign = reader.integer()
        var out = Self(gid, rm, efp, ign)
        out.bound = bnd
        out.restore_graph_clocks = bnd
        out.animator.state = reader.integer()
        out.animator.previous = reader.integer()
        out.animator.state_time = reader.f32()
        out.animator.clip_time = reader.f32()
        out.animator.prev_clip_time = reader.f32()
        out.animator.phase = reader.f32()
        out.animator.prev_phase = reader.f32()
        var n_p = reader.integer()
        if reader.failed or n_p < 0 or n_p > 4096 or n_p > max(0, reader.limit() - reader.offset) // 4:
            raise Error("AnimatorComponent: invalid param count")
        for _ in range(n_p):
            out.animator.params.append(reader.f32())
        out.foot_plant.pelvis = reader.integer()
        var n_legs = reader.integer()
        if reader.failed or n_legs < 0 or n_legs > 64 or n_legs > max(0, reader.limit() - reader.offset) // 40:
            raise Error("AnimatorComponent: invalid foot_plant leg count")
        for _ in range(n_legs):
            var hip = reader.integer()
            var knee = reader.integer()
            var ankle = reader.integer()
            var ah = reader.f32()
            var pole = reader.vec3()
            out.foot_plant.add_leg(hip, knee, ankle, ah, pole)
        var n_st = reader.integer()
        if reader.failed or n_st < 0 or n_st > 64 or n_st > max(0, reader.limit() - reader.offset):
            raise Error("AnimatorComponent: invalid stance count")
        for _ in range(n_st):
            out.foot_in_stance.append(reader.boolean())
        if version >= 2:
            out.graph_ref = AssetRef.read_bin(reader, 1)
            out.clip_index = reader.integer()
            out.clip_name = reader.text()
            out.playing = reader.boolean()
            out.loop = reader.boolean()
            out.time = reader.f32()
            out.speed = reader.f32()
        if version >= 3:
            out.animator.manual_state = reader.integer()
        if version >= 4:
            out.actual_displacement = reader.vec3()
            out.foot_plant.pelvis_offset_y.value = reader.f32()
            out.foot_plant.pelvis_offset_y.velocity = reader.f32()
            for i in range(n_legs):
                ref leg = out.foot_plant.legs[i]
                leg.locked = reader.boolean()
                leg.locked_world_pos = reader.vec3()
                leg.support_body_id = reader.integer()
                leg.support_local_point = reader.vec3()
                leg.release_offset = reader.vec3()
                leg.release_vel = reader.vec3()
                leg.smoothed_tilt = reader.quat()
                leg.stance_blend.value = reader.f32()
                leg.stance_blend.velocity = reader.f32()
        if reader.failed:
            raise Error("AnimatorComponent: truncated blob")
        return out^

    def write_json(self) -> String:
        var params_str = String("[")
        for i in range(len(self.animator.params)):
            if i > 0:
                params_str += ", "
            params_str += _f32_s(self.animator.params[i])
        params_str += "]"

        var legs_str = String("[")
        for i in range(len(self.foot_plant.legs)):
            if i > 0:
                legs_str += ", "
            ref lg = self.foot_plant.legs[i]
            legs_str += (
                "{\"hip\": " + String(lg.hip)
                + ", \"knee\": " + String(lg.knee)
                + ", \"ankle\": " + String(lg.ankle)
                + ", \"ankle_height\": " + _f32_s(lg.ankle_height)
                + ", \"pole_local\": " + _vec3_json(lg.pole_local)
                + "}"
            )
        legs_str += "]"

        var stance_str = String("[")
        for i in range(len(self.foot_in_stance)):
            if i > 0:
                stance_str += ", "
            stance_str += ("true" if self.foot_in_stance[i] else "false")
        stance_str += "]"

        return (
            "{\"graph_id\": " + String(self.graph_id)
            + ", \"apply_root_motion\": " + ("true" if self.apply_root_motion else "false")
            + ", \"bound\": " + ("true" if self.bound else "false")
            + ", \"enable_foot_plant\": " + ("true" if self.enable_foot_plant else "false")
            + ", \"ignore_body_id\": " + String(self.ignore_body_id)
            + ", \"state\": " + String(self.animator.state)
            + ", \"previous\": " + String(self.animator.previous)
            + ", \"state_time\": " + _f32_s(self.animator.state_time)
            + ", \"clip_time\": " + _f32_s(self.animator.clip_time)
            + ", \"prev_clip_time\": " + _f32_s(self.animator.prev_clip_time)
            + ", \"phase\": " + _f32_s(self.animator.phase)
            + ", \"prev_phase\": " + _f32_s(self.animator.prev_phase)
            + ", \"params\": " + params_str
            + ", \"foot_plant_pelvis\": " + String(self.foot_plant.pelvis)
            + ", \"foot_plant_legs\": " + legs_str
            + ", \"foot_in_stance\": " + stance_str
            + ", \"graph_ref\": " + self.graph_ref.write_json()
            + ", \"clip_index\": " + String(self.clip_index)
            + ", \"clip_name\": " + json_quote(self.clip_name)
            + ", \"playing\": " + ("true" if self.playing else "false")
            + ", \"loop\": " + ("true" if self.loop else "false")
            + ", \"time\": " + _f32_s(self.time)
            + ", \"speed\": " + _f32_s(self.speed)
            + ", \"manual_state\": " + String(self.animator.manual_state)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var gid = doc.u64(doc.object_get(node, "graph_id"), 0)
        var rm = doc.boolean(doc.object_get(node, "apply_root_motion"), False)
        var efp = doc.boolean(doc.object_get(node, "enable_foot_plant"), False)
        var ign = doc.integer(doc.object_get(node, "ignore_body_id"), -1)
        var gnode = doc.object_get(node, "graph_ref")
        var gref = AssetRef.read_json(doc, gnode) if gnode >= 0 else AssetRef()
        var ci = doc.integer(doc.object_get(node, "clip_index"), -1)
        var cn = doc.text(doc.object_get(node, "clip_name"), "")
        var pl = doc.boolean(doc.object_get(node, "playing"), True)
        var lp = doc.boolean(doc.object_get(node, "loop"), True)
        var tm = Float32(doc.number(doc.object_get(node, "time"), 0.0))
        var sp = Float32(doc.number(doc.object_get(node, "speed"), 1.0))
        var out = Self(gid, rm, efp, ign, gref^, ci, cn, pl, lp, tm, sp)
        out.bound = doc.boolean(doc.object_get(node, "bound"), False)
        out.animator.state = doc.integer(doc.object_get(node, "state"), -1)
        out.animator.manual_state = doc.integer(doc.object_get(node, "manual_state"), -1)
        out.animator.previous = doc.integer(doc.object_get(node, "previous"), -1)
        out.animator.state_time = Float32(doc.number(doc.object_get(node, "state_time"), 0.0))
        out.animator.clip_time = Float32(doc.number(doc.object_get(node, "clip_time"), 0.0))
        out.animator.prev_clip_time = Float32(doc.number(doc.object_get(node, "prev_clip_time"), 0.0))
        out.animator.phase = Float32(doc.number(doc.object_get(node, "phase"), 0.0))
        out.animator.prev_phase = Float32(doc.number(doc.object_get(node, "prev_phase"), 0.0))
        var params_node = doc.object_get(node, "params")
        if params_node >= 0:
            var n_p = min(4096, doc.array_size(params_node))
            for i in range(n_p):
                out.animator.params.append(Float32(doc.number(doc.at(params_node, i), 0.0)))
        out.foot_plant.pelvis = doc.integer(doc.object_get(node, "foot_plant_pelvis"), 0)
        var legs_node = doc.object_get(node, "foot_plant_legs")
        if legs_node >= 0:
            var n_legs = min(64, doc.array_size(legs_node))
            for i in range(n_legs):
                var ln = doc.at(legs_node, i)
                var hip = doc.integer(doc.object_get(ln, "hip"), -1)
                var knee = doc.integer(doc.object_get(ln, "knee"), -1)
                var ankle = doc.integer(doc.object_get(ln, "ankle"), -1)
                var ah = Float32(doc.number(doc.object_get(ln, "ankle_height"), 0.1))
                var pole = _read_vec3_json(doc, doc.object_get(ln, "pole_local"), Vec3(0.0, 0.5, 1.0))
                out.foot_plant.add_leg(hip, knee, ankle, ah, pole)
        var stance_node = doc.object_get(node, "foot_in_stance")
        if stance_node >= 0:
            var n_st = min(64, doc.array_size(stance_node))
            for i in range(n_st):
                out.foot_in_stance.append(doc.boolean(doc.at(stance_node, i), False))
        return out^


struct PhysicalAnimComponent(SerializableComponent):
    """ECS component driving two-way `PhysicsWorld`-hosted `PhysicalAnimator` (`PA_BLEND` + `PA_FALLEN`)
    with lossless binary save/rollback serialization."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.PhysicalAnimComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "PhysicalAnimComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("APHA")
    comptime SCHEMA_VERSION: Int = 1

    var animator: PhysicalAnimator
    var pelvis_syncs_transform: Bool
    var enabled: Bool

    def __init__(
        out self,
        var animator: PhysicalAnimator = PhysicalAnimator(),
        pelvis_syncs_transform: Bool = True,
        enabled: Bool = True,
    ):
        self.animator = animator^
        self.pelvis_syncs_transform = pelvis_syncs_transform
        self.enabled = enabled

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.pelvis_syncs_transform)
        out.boolean(self.enabled)
        self.animator.write_bin(out)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var sync_t = reader.boolean()
        var en = reader.boolean()
        var pa = PhysicalAnimator.read_bin(reader)
        if reader.failed:
            raise Error("PhysicalAnimComponent: truncated binary blob")
        return Self(pa^, sync_t, en)

    def write_json(self) -> String:
        return (
            "{\"state\": " + String(self.animator.state)
            + ", \"pelvis_syncs_transform\": " + ("true" if self.pelvis_syncs_transform else "false")
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"hit_halflife\": " + _f32_s(self.animator.hit_halflife)
            + ", \"weight_gain\": " + _f32_s(self.animator.weight_gain)
            + ", \"knockdown_impulse\": " + _f32_s(self.animator.knockdown_impulse)
            + ", \"fall_distance\": " + _f32_s(self.animator.fall_distance)
            + ", \"hits\": " + String(self.animator.hits)
            + ", \"falls\": " + String(self.animator.falls)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var pa = PhysicalAnimator()
        pa.state = doc.integer(doc.object_get(node, "state"), PA_IDLE)
        pa.hit_halflife = Float32(doc.number(doc.object_get(node, "hit_halflife"), 0.3))
        pa.weight_gain = Float32(doc.number(doc.object_get(node, "weight_gain"), 1.5))
        pa.knockdown_impulse = Float32(doc.number(doc.object_get(node, "knockdown_impulse"), 160.0))
        pa.fall_distance = Float32(doc.number(doc.object_get(node, "fall_distance"), 0.45))
        pa.hits = doc.integer(doc.object_get(node, "hits"), 0)
        pa.falls = doc.integer(doc.object_get(node, "falls"), 0)
        var sync_t = doc.boolean(doc.object_get(node, "pelvis_syncs_transform"), True)
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        return Self(pa^, sync_t, en)


struct RagdollComponent(SerializableComponent):
    """Per-entity `RagdollStateMachine` coupled two-way with `PhysicsWorld`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.RagdollComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "RagdollComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ARAG")
    comptime SCHEMA_VERSION: Int = 3

    var state_machine: RagdollStateMachine
    var auto_recover: Bool
    var pelvis_syncs_transform: Bool

    def __init__(
        out self,
        var state_machine: RagdollStateMachine = RagdollStateMachine(),
        auto_recover: Bool = True,
        pelvis_syncs_transform: Bool = True,
    ):
        self.state_machine = state_machine^
        self.auto_recover = auto_recover
        self.pelvis_syncs_transform = pelvis_syncs_transform

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.auto_recover)
        out.boolean(self.pelvis_syncs_transform)
        out.integer(self.state_machine.state)
        self.state_machine.ragdoll.serialize(out)
        out.integer(self.state_machine.supine_getup_clip)
        out.integer(self.state_machine.prone_getup_clip)
        out.f32(self.state_machine.getup_duration)
        out.f32(self.state_machine.getup_time)
        out.f32(self.state_machine.getup_halflife)
        out.f32(self.state_machine.active_pd_duration)
        out.f32(self.state_machine.active_pd_timer)
        out.f32(self.state_machine.min_limp_time)
        out.f32(self.state_machine.limp_timer)
        out.integer(self.state_machine.ignore_body_id)
        out.integer(self.state_machine.chest_limb_index)
        out.f32(self.state_machine.last_pelvis_snap_m)
        out.integer(self.state_machine.recovery_count)
        out.integer(self.state_machine.world_ragdoll_slot)
        out.f32(self.state_machine.query_padding)
        out.u32(self.state_machine.filter.category)
        out.u32(self.state_machine.filter.mask)
        out.integer(Int(self.state_machine.filter.group))
        self.state_machine.inertial.write_history(out)
        out.f32(self.state_machine.authored_floor_y)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var auto_rec = reader.boolean()
        var sync_t = reader.boolean()
        var sm = RagdollStateMachine()
        sm.state = reader.integer()
        sm.ragdoll.deserialize(reader)
        sm.supine_getup_clip = reader.integer()
        sm.prone_getup_clip = reader.integer()
        sm.getup_duration = reader.f32()
        sm.getup_time = reader.f32()
        sm.getup_halflife = reader.f32()
        sm.active_pd_duration = reader.f32()
        sm.active_pd_timer = reader.f32()
        sm.min_limp_time = reader.f32()
        sm.limp_timer = reader.f32()
        sm.ignore_body_id = reader.integer()
        sm.chest_limb_index = reader.integer()
        sm.last_pelvis_snap_m = reader.f32()
        sm.recovery_count = reader.integer()
        _ = reader.integer()
        sm.world_ragdoll_slot = -1
        sm._world_dirty = True
        if version >= 2:
            sm.query_padding = reader.f32()
            sm.filter.category = reader.u32()
            sm.filter.mask = reader.u32()
            sm.filter.group = reader.integer()
            # Version 3 stores a floor-height float after the variable-length
            # history. Earlier v3 files omit the optional quintic history fields.
            var history_end = reader.limit() - (4 if version >= 3 else 0)
            if history_end < reader.offset:
                raise Error("RagdollComponent: truncated inertial history")
            reader.ends.append(history_end)
            try:
                sm.inertial.read_history(reader)
                if reader.failed or reader.offset != history_end:
                    raise Error("RagdollComponent: invalid inertial history")
            finally:
                _ = reader.ends.pop()
        if version >= 3:
            sm.authored_floor_y = reader.f32()
        if reader.failed:
            raise Error("RagdollComponent: truncated blob")
        return Self(sm^, auto_rec, sync_t)

    def write_json(self) -> String:
        return (
            "{\"state\": " + String(self.state_machine.state)
            + ", \"auto_recover\": " + ("true" if self.auto_recover else "false")
            + ", \"pelvis_syncs_transform\": " + ("true" if self.pelvis_syncs_transform else "false")
            + ", \"authored_floor_y\": " + _f32_s(self.state_machine.authored_floor_y)
            + ", \"limbs\": " + String(len(self.state_machine.ragdoll.limbs))
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var sm = RagdollStateMachine()
        sm.state = doc.integer(doc.object_get(node, "state"), RAGDOLL_SM_ANIMATED)
        sm.authored_floor_y = Float32(doc.number(doc.object_get(node, "authored_floor_y"), 0.0))
        var ar = doc.boolean(doc.object_get(node, "auto_recover"), True)
        var ps = doc.boolean(doc.object_get(node, "pelvis_syncs_transform"), True)
        return Self(sm^, ar, ps)


def _ascii_lower(s: String) -> String:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        var c = b[i]
        if c >= 65 and c <= 90:
            out.append(c + 32)
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


struct RigComponent(SerializableComponent):
    """Links an entity to a `.flrig` rig asset (`rig_ref`) and tracks bound joint count."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.RigComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "RigComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ARIG")
    comptime SCHEMA_VERSION: Int = 1

    var rig_ref: AssetRef
    var bound: Bool
    var joint_count: Int
    var rig_id: UInt64
    var v2_applied: Bool
    var constraints: List[FrigConstraintDef]
    var sockets: List[FrigSocketDef]
    var twist_axes: List[Vec3]
    var joint_limits: List[JointConeLimit]
    var grip_solver: FullBodyIkSolver
    var grip_limits_synced: Int

    def __init__(
        out self,
        var rig_ref: AssetRef = AssetRef(),
        bound: Bool = False,
        joint_count: Int = 0,
        rig_id: UInt64 = 0,
    ):
        self.rig_ref = rig_ref^
        self.bound = bound
        self.joint_count = joint_count
        self.rig_id = rig_id
        self.v2_applied = False
        self.constraints = List[FrigConstraintDef]()
        self.sockets = List[FrigSocketDef]()
        self.twist_axes = List[Vec3]()
        self.joint_limits = List[JointConeLimit]()
        self.grip_solver = FullBodyIkSolver(0)
        self.grip_limits_synced = 0

    def __init__(out self, *, copy: Self):
        self.rig_ref = copy.rig_ref.copy()
        self.bound = copy.bound
        self.joint_count = copy.joint_count
        self.rig_id = copy.rig_id
        self.v2_applied = copy.v2_applied
        self.constraints = copy.constraints.copy()
        self.sockets = copy.sockets.copy()
        self.twist_axes = copy.twist_axes.copy()
        self.joint_limits = copy.joint_limits.copy()
        self.grip_solver = copy.grip_solver.copy()
        self.grip_limits_synced = copy.grip_limits_synced

    def sync_grip_solver(mut self):
        """Populates `self.grip_solver` with all stored `.flrig` `JointConeLimit`s."""
        if self.grip_limits_synced == len(self.joint_limits) and len(self.grip_solver.joint_limits) == len(self.joint_limits):
            return
        self.grip_solver.joint_limits.clear()
        self.grip_solver._prepared_nodes = 0
        for i in range(len(self.joint_limits)):
            self.grip_solver.add_joint_limit(self.joint_limits[i])
        self.grip_limits_synced = len(self.joint_limits)

    def write_bin(self, mut out: BlobWriter):
        self.rig_ref.write_bin(out)
        out.boolean(self.bound)
        out.integer(self.joint_count)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var rref = AssetRef.read_bin(reader, 1)
        var bnd = reader.boolean()
        var jc = reader.integer()
        if reader.failed:
            raise Error("RigComponent: truncated blob")
        return Self(rref^, bnd, jc)

    def write_json(self) -> String:
        return (
            "{\"rig_ref\": " + self.rig_ref.write_json()
            + ", \"bound\": " + ("true" if self.bound else "false")
            + ", \"joint_count\": " + String(self.joint_count)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var rnode = doc.object_get(node, "rig_ref")
        var rref = AssetRef.read_json(doc, rnode) if rnode >= 0 else AssetRef()
        var bnd = doc.boolean(doc.object_get(node, "bound"), False)
        var jc = doc.integer(doc.object_get(node, "joint_count"), 0)
        return Self(rref^, bnd, jc)


struct BoneSocketComponent(SerializableComponent):
    """Attaches this entity (and optional kinematic body) to a skeleton bone."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.BoneSocketComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "BoneSocketComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ABSK")
    comptime SCHEMA_VERSION: Int = 2

    var skeleton_entity: Entity
    var attachment: BoneSocketAttachment
    var skeleton_slot: Int

    def __init__(
        out self,
        skeleton_entity: Entity = NULL_ENTITY,
        var attachment: BoneSocketAttachment = BoneSocketAttachment(),
        skeleton_slot: Int = -1,
    ):
        self.skeleton_entity = skeleton_entity
        self.attachment = attachment^
        self.skeleton_slot = skeleton_slot

    def write_bin(self, mut out: BlobWriter):
        out.u64(self.skeleton_entity.to_bits())
        out.text(self.attachment.name)
        out.integer(self.attachment.bone_node)
        out.integer(self.attachment.entity_id)
        out.integer(self.attachment.kinematic_body_id)
        out.vec3(self.attachment.local_pos)
        out.quat(self.attachment.local_rot)
        out.vec3(self.attachment.local_scale)
        out.vec3(self.attachment.world_pos)
        out.quat(self.attachment.world_rot)
        out.vec3(self.attachment.world_scale)
        out.integer(self.skeleton_slot)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var sk_e = Entity.from_bits(reader.u64())
        var name = reader.text()
        var bone_node = reader.integer()
        var eid = reader.integer()
        var kbid = reader.integer()
        var lp = reader.vec3()
        var lr = reader.quat()
        var ls = reader.vec3()
        var wp = reader.vec3()
        var wr = reader.quat()
        var ws = reader.vec3()
        var sk_slot = reader.integer() if version >= 2 else -1
        var att = BoneSocketAttachment(name, bone_node, eid, lp, lr, ls, kbid)
        att.world_pos = wp
        att.world_rot = wr
        att.world_scale = ws
        if reader.failed:
            raise Error("BoneSocketComponent: truncated blob")
        return Self(sk_e, att^, sk_slot)

    def write_json_with_slot(self, skeleton_slot: Int) -> String:
        return (
            "{\"name\": " + json_quote(self.attachment.name)
            + ", \"bone_node\": " + String(self.attachment.bone_node)
            + ", \"entity_id\": " + String(self.attachment.entity_id)
            + ", \"kinematic_body_id\": " + String(self.attachment.kinematic_body_id)
            + ", \"skeleton_slot\": " + String(skeleton_slot)
            + ", \"local_pos\": " + _vec3_json(self.attachment.local_pos)
            + ", \"local_rot\": " + _quat_json(self.attachment.local_rot)
            + ", \"local_scale\": " + _vec3_json(self.attachment.local_scale)
            + ", \"world_pos\": " + _vec3_json(self.attachment.world_pos)
            + ", \"world_rot\": " + _quat_json(self.attachment.world_rot)
            + ", \"world_scale\": " + _vec3_json(self.attachment.world_scale)
            + "}"
        )

    def write_json(self) -> String:
        return self.write_json_with_slot(self.skeleton_slot)

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var name = doc.text(doc.object_get(node, "name"), "")
        var bnode = doc.integer(doc.object_get(node, "bone_node"), -1)
        var eid = doc.integer(doc.object_get(node, "entity_id"), -1)
        var kbid = doc.integer(doc.object_get(node, "kinematic_body_id"), -1)
        var sk_slot = doc.integer(doc.object_get(node, "skeleton_slot"), -1)
        var lp = _read_vec3_json(doc, doc.object_get(node, "local_pos"), Vec3())
        var lr = _read_quat_json(doc, doc.object_get(node, "local_rot"))
        var ls = _read_vec3_json(doc, doc.object_get(node, "local_scale"), Vec3(1.0, 1.0, 1.0))
        var wp = _read_vec3_json(doc, doc.object_get(node, "world_pos"), Vec3())
        var wr = _read_quat_json(doc, doc.object_get(node, "world_rot"))
        var ws = _read_vec3_json(doc, doc.object_get(node, "world_scale"), Vec3(1.0, 1.0, 1.0))
        var att = BoneSocketAttachment(name, bnode, eid, lp, lr, ls, kbid)
        att.world_pos = wp
        att.world_rot = wr
        att.world_scale = ws
        return Self(NULL_ENTITY, att^, sk_slot)


def _bone_socket_write_bin_slots(
    world_addr: Int, entity: Entity, ent_to_slot_addr: Int, writer_addr: Int
) -> Bool:
    ref world = Pointer[World, ImmutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref ent_to_slot = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=ent_to_slot_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    var ptr_opt = world.get_ptr[BoneSocketComponent](entity)
    if not ptr_opt:
        return False
    ref bs = ptr_opt.value()[unsafe_offset=0]
    var sk_slot = -1
    if world.is_alive(bs.skeleton_entity) and Int(bs.skeleton_entity.index) < len(ent_to_slot):
        sk_slot = ent_to_slot[Int(bs.skeleton_entity.index)]
    var tmp = BoneSocketComponent(NULL_ENTITY, bs.attachment.copy(), sk_slot)
    out.begin(BoneSocketComponent.SCHEMA_FOURCC, BoneSocketComponent.SCHEMA_VERSION)
    tmp.write_bin(out)
    out.end()
    return True


def _bone_socket_write_json_slots(
    world_addr: Int, entity: Entity, ent_to_slot_addr: Int, str_out_addr: Int
) -> Bool:
    ref world = Pointer[World, ImmutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref ent_to_slot = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=ent_to_slot_addr)[unsafe_offset=0]
    ref s_out = Pointer[String, MutAnyOrigin](unsafe_from_address=str_out_addr)[unsafe_offset=0]
    var ptr_opt = world.get_ptr[BoneSocketComponent](entity)
    if not ptr_opt:
        return False
    ref bs = ptr_opt.value()[unsafe_offset=0]
    var sk_slot = -1
    if world.is_alive(bs.skeleton_entity) and Int(bs.skeleton_entity.index) < len(ent_to_slot):
        sk_slot = ent_to_slot[Int(bs.skeleton_entity.index)]
    s_out = bs.write_json_with_slot(sk_slot)
    return True


def _bone_socket_resolve_slots(world_addr: Int, entity: Entity, spawned_addr: Int):
    ref world = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    ref spawned = Pointer[List[Entity], ImmutAnyOrigin](unsafe_from_address=spawned_addr)[unsafe_offset=0]
    var bs_opt = world.get_ptr_mut[BoneSocketComponent](entity)
    if not bs_opt:
        return
    ref bs = bs_opt.value()[unsafe_offset=0]
    if bs.skeleton_slot >= 0 and bs.skeleton_slot < len(spawned):
        bs.skeleton_entity = spawned[bs.skeleton_slot]
        bs.skeleton_slot = -1
    elif not world.is_alive(bs.skeleton_entity):
        var par_opt = world.get_ptr[Parent](entity)
        if par_opt and world.is_alive(par_opt.value()[unsafe_offset=0].entity):
            var pe = par_opt.value()[unsafe_offset=0].entity
            if world.has[SkeletonComponent](pe):
                bs.skeleton_entity = pe


struct SecondaryMotionComponent(SerializableComponent):
    """Per-entity spring-bone secondary motion solver (linear `DirectSpringChain` and/or
    branching `SpringBones` tree auto-bound from `AnimAssetCache.manifests`) with lossless
    v2 binary save/rollback serialization (#050).

    Steps automatically in `STAGE_UPDATE` after post-IK deformation. When
    `target_bone_nodes` is populated, simulated link orientations are written
    back onto matching local pose nodes in parent-before-child order with fresh
    `SkeletonInstance.world_matrices`. When `spring_tree` has bound bones (or
    `auto_bind_manifest=True` with `ManifestBone.spring` entries), `SpringBones.update_skeleton`
    solves branching trees and capsule/sphere `ManifestVolume` colliders directly on `SkeletonInstance`.
    """
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.SecondaryMotionComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "SecondaryMotionComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ASMC")
    comptime SCHEMA_VERSION: Int = 2

    var chain: DirectSpringChain
    var target_bone_nodes: List[Int]
    var root_local_offset: Vec3
    var wind: Vec3
    var enabled: Bool
    var steps_executed: Int
    var spring_tree: SpringBones
    var auto_bind_manifest: Bool
    var bound_manifest_model_id: UInt64
    var bound_manifest_version: Int

    def __init__(
        out self,
        var chain: DirectSpringChain = DirectSpringChain(List[Vec3]()),
        var target_bone_nodes: List[Int] = List[Int](),
        root_local_offset: Vec3 = Vec3(),
        wind: Vec3 = Vec3(),
        enabled: Bool = True,
        var spring_tree: SpringBones = SpringBones(),
        auto_bind_manifest: Bool = True,
    ):
        self.chain = chain^
        self.target_bone_nodes = target_bone_nodes^
        self.root_local_offset = root_local_offset
        self.wind = wind
        self.enabled = enabled
        self.steps_executed = 0
        self.spring_tree = spring_tree^
        self.auto_bind_manifest = auto_bind_manifest
        self.bound_manifest_model_id = UInt64(0)
        self.bound_manifest_version = -1

    def __init__(out self, *, copy: Self):
        self.chain = copy.chain.copy()
        self.target_bone_nodes = copy.target_bone_nodes.copy()
        self.root_local_offset = copy.root_local_offset
        self.wind = copy.wind
        self.enabled = copy.enabled
        self.steps_executed = copy.steps_executed
        self.spring_tree = copy.spring_tree.copy()
        self.auto_bind_manifest = copy.auto_bind_manifest
        self.bound_manifest_model_id = copy.bound_manifest_model_id
        self.bound_manifest_version = copy.bound_manifest_version

    def has_spring_tree(self) -> Bool:
        return self.spring_tree.count() > 0

    def write_bin(self, mut out: BlobWriter):
        self.chain.write_bin(out)
        out.u32(UInt32(len(self.target_bone_nodes)))
        for i in range(len(self.target_bone_nodes)):
            out.integer(self.target_bone_nodes[i])
        out.vec3(self.root_local_offset)
        out.vec3(self.wind)
        out.boolean(self.enabled)
        out.integer(self.steps_executed)
        # v2: branching SpringBones tree & manifest auto-bind state (#050)
        self.spring_tree.write_bin(out)
        out.boolean(self.auto_bind_manifest)
        out.u64(self.bound_manifest_model_id)
        out.integer(self.bound_manifest_version)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var ch = DirectSpringChain.read_bin(reader)
        var nt = Int(reader.u32())
        if reader.failed or nt < 0 or nt > 4096:
            raise Error("SecondaryMotionComponent: invalid target_bone_nodes count")
        var nodes = List[Int](capacity=nt)
        for _ in range(nt):
            nodes.append(reader.integer())
        var r_off = reader.vec3()
        var wnd = reader.vec3()
        var en = reader.boolean()
        var steps = reader.integer()
        if reader.failed:
            raise Error("SecondaryMotionComponent: truncated binary blob")
        var st = SpringBones()
        var auto_bm = True
        var bm_id = UInt64(0)
        var bm_ver = -1
        if version >= 2:
            st = SpringBones.read_bin(reader)
            auto_bm = reader.boolean()
            bm_id = reader.u64()
            bm_ver = reader.integer()
            if reader.failed:
                raise Error("SecondaryMotionComponent: truncated v2 binary blob")
        var comp = Self(ch^, nodes^, r_off, wnd, en, st^, auto_bm)
        comp.steps_executed = steps
        comp.bound_manifest_model_id = bm_id
        comp.bound_manifest_version = bm_ver
        return comp^

    def write_json(self) -> String:
        var offs_s = String("[")
        for i in range(len(self.chain.rest_local_offsets)):
            if i > 0:
                offs_s += ", "
            offs_s += _vec3_json(self.chain.rest_local_offsets[i])
        offs_s += "]"
        var nodes_s = String("[")
        for i in range(len(self.target_bone_nodes)):
            if i > 0:
                nodes_s += ", "
            nodes_s += String(self.target_bone_nodes[i])
        nodes_s += "]"
        return (
            "{\"rest_local_offsets\": " + offs_s
            + ", \"target_bone_nodes\": " + nodes_s
            + ", \"root_local_offset\": " + _vec3_json(self.root_local_offset)
            + ", \"wind\": " + _vec3_json(self.wind)
            + ", \"stiffness\": " + _f32_s(self.chain.stiffness)
            + ", \"drag\": " + _f32_s(self.chain.drag)
            + ", \"gravity\": " + _f32_s(self.chain.gravity)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"auto_bind_manifest\": " + ("true" if self.auto_bind_manifest else "false")
            + ", \"spring_bone_count\": " + String(self.spring_tree.count())
            + ", \"steps_executed\": " + String(self.steps_executed)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var offs = List[Vec3]()
        var onode = doc.object_get(node, "rest_local_offsets")
        if onode >= 0:
            for i in range(min(4096, doc.array_size(onode))):
                offs.append(_read_vec3_json(doc, doc.at(onode, i), Vec3(0.0, -0.1, 0.0)))
        var nodes = List[Int]()
        var nnode = doc.object_get(node, "target_bone_nodes")
        if nnode >= 0:
            for i in range(min(4096, doc.array_size(nnode))):
                nodes.append(doc.integer(doc.at(nnode, i), -1))
        var stiff = Float32(doc.number(doc.object_get(node, "stiffness"), 18.0))
        var drag = Float32(doc.number(doc.object_get(node, "drag"), 0.14))
        var grav = Float32(doc.number(doc.object_get(node, "gravity"), -6.5))
        var ch = DirectSpringChain(offs, stiffness=stiff, drag=drag, gravity=grav)
        var r_off = _read_vec3_json(doc, doc.object_get(node, "root_local_offset"), Vec3())
        var wnd = _read_vec3_json(doc, doc.object_get(node, "wind"), Vec3())
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        var auto_bm = doc.boolean(doc.object_get(node, "auto_bind_manifest"), True)
        var comp = Self(ch^, nodes^, r_off, wnd, en, SpringBones(), auto_bm)
        comp.steps_executed = doc.integer(doc.object_get(node, "steps_executed"), 0)
        return comp^


struct PostIkDeformationComponent(SerializableComponent):
    """Per-entity multi-channel post-IK deformation stage (`HelperJoints -> RbfPoseDriver -> Correctives`)
    evaluated automatically in `STAGE_UPDATE` after foot-planting and synced to `SkeletonInstance`
    across `morph_node` and all multi-primitive `extra_morph_nodes` (v3 binary/JSON codec with v1/v2 compat)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.PostIkDeformationComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "PostIkDeformationComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("APIK")
    comptime SCHEMA_VERSION: Int = 3

    var stack: PostIkDeformationStack
    var enabled: Bool
    var bound_manifest_model_id: UInt64
    var bound_manifest_version: Int
    var morph_channel_indices: List[Int]
    var morph_channel_weights: List[Float32]
    var morph_weight: Float32

    def __init__(
        out self,
        var stack: PostIkDeformationStack = PostIkDeformationStack(),
        enabled: Bool = True,
    ):
        self.stack = stack^
        self.enabled = enabled
        self.bound_manifest_model_id = 0
        self.bound_manifest_version = 0
        self.morph_channel_indices = List[Int]()
        self.morph_channel_weights = List[Float32]()
        self.morph_weight = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.stack = copy.stack.copy()
        self.enabled = copy.enabled
        self.bound_manifest_model_id = copy.bound_manifest_model_id
        self.bound_manifest_version = copy.bound_manifest_version
        self.morph_channel_indices = copy.morph_channel_indices.copy()
        self.morph_channel_weights = copy.morph_channel_weights.copy()
        self.morph_weight = copy.morph_weight

    def sync_channel_outputs(mut self):
        """Mirrors evaluated per-channel corrective morph arrays and scalar summary from `self.stack`."""
        self.morph_channel_indices.clear()
        self.morph_channel_weights.clear()
        for i in range(len(self.stack.morph_channel_indices)):
            self.morph_channel_indices.append(self.stack.morph_channel_indices[i])
            self.morph_channel_weights.append(self.stack.morph_channel_weights[i])
        self.morph_weight = self.stack.morph_weight

    def morph_weight_by_channel(self, channel: Int) -> Float32:
        """Returns the last evaluated corrective weight for morph `channel` (0.0 if inactive)."""
        for i in range(len(self.morph_channel_indices)):
            if self.morph_channel_indices[i] == channel:
                return self.morph_channel_weights[i]
        return self.stack.morph_weight_by_channel(channel)

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.enabled)
        out.integer(self.stack.morph_node)
        out.u32(UInt32(len(self.stack.helpers.joints)))
        for i in range(len(self.stack.helpers.joints)):
            ref h = self.stack.helpers.joints[i]
            out.integer(h.node)
            out.integer(h.source)
            out.integer(h.kind)
            out.f32(h.amount)
            out.vec3(h.axis)
        out.u32(UInt32(len(self.stack.rbf_drivers)))
        for i in range(len(self.stack.rbf_drivers)):
            self.stack.rbf_drivers[i].write_bin(out)
        out.u32(UInt32(len(self.stack.correctives.rows)))
        for i in range(len(self.stack.correctives.rows)):
            ref c = self.stack.correctives.rows[i]
            out.integer(c.node)
            out.integer(c.morph)
            out.f32(c.x)
            out.f32(c.z)
            out.f32(c.twist)
        # v3 payload: multi-primitive extra_morph_nodes
        out.u32(UInt32(len(self.stack.extra_morph_nodes)))
        for i in range(len(self.stack.extra_morph_nodes)):
            out.integer(self.stack.extra_morph_nodes[i])

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var en = reader.boolean()
        var mnode = reader.integer()
        var st = PostIkDeformationStack(mnode)
        var nh = Int(reader.u32())
        if reader.failed or nh < 0 or nh > 4096:
            raise Error("PostIkDeformationComponent: invalid helper count")
        for _ in range(nh):
            var h = HelperJoint()
            h.node = reader.integer()
            h.source = reader.integer()
            h.kind = reader.integer()
            h.amount = reader.f32()
            h.axis = reader.vec3()
            st.helpers.joints.append(h)
        var nr = Int(reader.u32())
        if reader.failed or nr < 0 or nr > 1024:
            raise Error("PostIkDeformationComponent: invalid rbf count")
        for _ in range(nr):
            st.rbf_drivers.append(RbfPoseDriver.read_bin(reader))
        var nc = Int(reader.u32())
        if reader.failed or nc < 0 or nc > 4096:
            raise Error("PostIkDeformationComponent: invalid corrective count")
        for _ in range(nc):
            var cn = reader.integer()
            var cm = reader.integer()
            var cx = reader.f32()
            var cz = reader.f32()
            var ctw = reader.f32() if version >= 2 else Float32(0.0)
            st.correctives.add_row(cn, cm, cx, cz, ctw)
        if version >= 3:
            var nex = Int(reader.u32())
            if reader.failed or nex < 0 or nex > 4096:
                raise Error("PostIkDeformationComponent: invalid extra_morph_nodes count")
            for _ in range(nex):
                st.add_extra_morph_node(reader.integer())
        if reader.failed:
            raise Error("PostIkDeformationComponent: truncated blob")
        return Self(st^, en)

    def write_json(self) -> String:
        var hs = String("[")
        for i in range(len(self.stack.helpers.joints)):
            if i > 0:
                hs += ", "
            ref h = self.stack.helpers.joints[i]
            hs += (
                "{\"node\": " + String(h.node)
                + ", \"source\": " + String(h.source)
                + ", \"kind\": " + String(h.kind)
                + ", \"amount\": " + _f32_s(h.amount)
                + ", \"axis\": " + _vec3_json(h.axis)
                + "}"
            )
        hs += "]"
        var cs = String("[")
        for i in range(len(self.stack.correctives.rows)):
            if i > 0:
                cs += ", "
            ref c = self.stack.correctives.rows[i]
            cs += (
                "{\"node\": " + String(c.node)
                + ", \"morph\": " + String(c.morph)
                + ", \"x\": " + _f32_s(c.x)
                + ", \"z\": " + _f32_s(c.z)
                + ", \"twist\": " + _f32_s(c.twist)
                + "}"
            )
        cs += "]"
        var rs = String("[")
        for i in range(len(self.stack.rbf_drivers)):
            if i > 0:
                rs += ", "
            ref d = self.stack.rbf_drivers[i]
            var dns = String("[")
            for k in range(len(d.driver_nodes)):
                if k > 0:
                    dns += ", "
                dns += String(d.driver_nodes[k])
            dns += "]"
            var mts = String("[")
            for k in range(len(d.morph_targets)):
                if k > 0:
                    mts += ", "
                mts += String(d.morph_targets[k])
            mts += "]"
            var ctrs = String("[")
            for ci in range(len(d.centers)):
                if ci > 0:
                    ctrs += ", "
                ref ctr = d.centers[ci]
                var chs = String("[")
                for k in range(len(ctr.channels)):
                    if k > 0:
                        chs += ", "
                    chs += _f32_s(ctr.channels[k])
                chs += "]"
                var tws = String("[")
                for k in range(len(ctr.target_weights)):
                    if k > 0:
                        tws += ", "
                    tws += _f32_s(ctr.target_weights[k])
                tws += "]"
                ctrs += (
                    "{\"swing_x\": " + _f32_s(ctr.swing_x)
                    + ", \"swing_z\": " + _f32_s(ctr.swing_z)
                    + ", \"twist\": " + _f32_s(ctr.twist)
                    + ", \"channels\": " + chs
                    + ", \"target_weights\": " + tws
                    + "}"
                )
            ctrs += "]"
            rs += (
                "{\"node\": " + String(d.node)
                + ", \"driver_nodes\": " + dns
                + ", \"morph_targets\": " + mts
                + ", \"use_twist\": " + ("true" if d.use_twist else "false")
                + ", \"sigma\": " + _f32_s(d.sigma)
                + ", \"centers\": " + ctrs
                + "}"
            )
        rs += "]"
        var exs = String("[")
        for i in range(len(self.stack.extra_morph_nodes)):
            if i > 0:
                exs += ", "
            exs += String(self.stack.extra_morph_nodes[i])
        exs += "]"
        return (
            "{\"enabled\": " + ("true" if self.enabled else "false")
            + ", \"morph_node\": " + String(self.stack.morph_node)
            + ", \"extra_morph_nodes\": " + exs
            + ", \"helpers\": " + hs
            + ", \"correctives\": " + cs
            + ", \"rbf_drivers\": " + rs
            + ", \"rbf_count\": " + String(len(self.stack.rbf_drivers))
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        var mnode = doc.integer(doc.object_get(node, "morph_node"), 0)
        var st = PostIkDeformationStack(mnode)
        var ex_node = doc.object_get(node, "extra_morph_nodes")
        if ex_node >= 0:
            for i in range(min(4096, doc.array_size(ex_node))):
                st.add_extra_morph_node(doc.integer(doc.at(ex_node, i), -1))
        var hnode = doc.object_get(node, "helpers")
        if hnode >= 0:
            for i in range(min(4096, doc.array_size(hnode))):
                var it = doc.at(hnode, i)
                var h = HelperJoint()
                h.node = doc.integer(doc.object_get(it, "node"), -1)
                h.source = doc.integer(doc.object_get(it, "source"), -1)
                h.kind = doc.integer(doc.object_get(it, "kind"), 1)
                h.amount = Float32(doc.number(doc.object_get(it, "amount"), 0.5))
                h.axis = _read_vec3_json(doc, doc.object_get(it, "axis"), Vec3(0.0, 1.0, 0.0))
                st.helpers.joints.append(h)
        var cnode = doc.object_get(node, "correctives")
        if cnode >= 0:
            for i in range(min(4096, doc.array_size(cnode))):
                var it = doc.at(cnode, i)
                st.correctives.add_row(
                    doc.integer(doc.object_get(it, "node"), -1),
                    doc.integer(doc.object_get(it, "morph"), -1),
                    Float32(doc.number(doc.object_get(it, "x"), 0.0)),
                    Float32(doc.number(doc.object_get(it, "z"), 0.0)),
                    Float32(doc.number(doc.object_get(it, "twist"), 0.0)),
                )
        var rnode = doc.object_get(node, "rbf_drivers")
        if rnode >= 0:
            for i in range(min(1024, doc.array_size(rnode))):
                var it = doc.at(rnode, i)
                var drv_node = doc.integer(doc.object_get(it, "node"), -1)
                var use_tw = doc.boolean(doc.object_get(it, "use_twist"), False)
                var drv = RbfPoseDriver(drv_node, use_tw)
                drv.sigma = Float32(doc.number(doc.object_get(it, "sigma"), 0.0))
                var dn_node = doc.object_get(it, "driver_nodes")
                if dn_node >= 0 and doc.array_size(dn_node) > 0:
                    drv.driver_nodes.clear()
                    for k in range(min(64, doc.array_size(dn_node))):
                        drv.driver_nodes.append(doc.integer(doc.at(dn_node, k), -1))
                var mt_node = doc.object_get(it, "morph_targets")
                if mt_node >= 0:
                    for k in range(min(256, doc.array_size(mt_node))):
                        drv.morph_targets.append(doc.integer(doc.at(mt_node, k), -1))
                var ctr_node = doc.object_get(it, "centers")
                if ctr_node >= 0:
                    for ci in range(min(512, doc.array_size(ctr_node))):
                        var cit = doc.at(ctr_node, ci)
                        var sx = Float32(doc.number(doc.object_get(cit, "swing_x"), 0.0))
                        var sz = Float32(doc.number(doc.object_get(cit, "swing_z"), 0.0))
                        var tw = Float32(doc.number(doc.object_get(cit, "twist"), 0.0))
                        var ch_node = doc.object_get(cit, "channels")
                        var chs = List[Float32]()
                        if ch_node >= 0:
                            for k in range(min(256, doc.array_size(ch_node))):
                                chs.append(Float32(doc.number(doc.at(ch_node, k), 0.0)))
                        var tw_node = doc.object_get(cit, "target_weights")
                        var tws = List[Float32]()
                        if tw_node >= 0:
                            for k in range(min(256, doc.array_size(tw_node))):
                                tws.append(Float32(doc.number(doc.at(tw_node, k), 0.0)))
                        var c = RbfPoseCenter(sx, sz, tw, tws^)
                        c.channels = chs^
                        drv.centers.append(c^)
                if len(drv.centers) > 0:
                    drv.finalize(drv.sigma)
                st.rbf_drivers.append(drv^)
        return Self(st^, en)


struct FullBodyIkComponent(SerializableComponent):
    """Per-entity Full-Body Branched-Tree 6-DOF IK component backed by `FullBodyIkSolver`,
    evaluated in `STAGE_UPDATE` after `flint.anim.foot_plant` and before post-IK deformation.
    Supports named-chain dispatch (`FRIG_IK_TWO_BONE`/`FRIG_IK_FABRIK`/`FRIG_IK_SDLS`) and
    full-body SDLS with v4 binary/JSON serialization (v1/v2/v3 backwards-compatible)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.FullBodyIkComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "FullBodyIkComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("AFBK")
    comptime SCHEMA_VERSION: Int = 4

    var solver: FullBodyIkSolver
    var effectors: List[IkEffectorTarget]
    var max_iters: Int
    var tol: Float32
    var enabled: Bool
    var last_result: FullBodyIkResult
    var solves_executed: Int
    var chain_solves_executed: Int

    def __init__(
        out self,
        pelvis_node: Int = 0,
        max_iters: Int = 16,
        tol: Float32 = Float32(1.0e-3),
        enabled: Bool = True,
    ):
        self.solver = FullBodyIkSolver(pelvis_node)
        self.effectors = List[IkEffectorTarget]()
        self.max_iters = max(1, max_iters)
        self.tol = max(Float32(1.0e-5), tol)
        self.enabled = enabled
        self.last_result = FullBodyIkResult(True, 0, Float32(0.0), Float32(0.0), Vec3(), Vec3())
        self.solves_executed = 0
        self.chain_solves_executed = 0

    def __init__(out self, *, copy: Self):
        self.solver = copy.solver.copy()
        self.effectors = copy.effectors.copy()
        self.max_iters = copy.max_iters
        self.tol = copy.tol
        self.enabled = copy.enabled
        self.last_result = copy.last_result
        self.solves_executed = copy.solves_executed
        self.chain_solves_executed = copy.chain_solves_executed

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.enabled)
        out.integer(self.max_iters)
        out.f32(self.tol)
        out.integer(self.solver.pelvis_node)
        out.vec3(self.solver.com_target)
        out.f32(self.solver.com_weight)
        out.f32(self.solver.pelvis_pull_gain)
        out.f32(self.solver.max_pelvis_shift_m)
        out.f32(self.solver.damping)
        out.f32(self.solver.max_step_rad)
        out.u32(UInt32(len(self.solver.joint_limits)))
        for i in range(len(self.solver.joint_limits)):
            ref jl = self.solver.joint_limits[i]
            out.integer(jl.bone_node)
            out.vec3(jl.twist_axis)
            out.f32(jl.swing_x_rad)
            out.f32(jl.swing_z_rad)
            out.f32(jl.twist_min_rad)
            out.f32(jl.twist_max_rad)
            out.f32(jl.stiffness)
            out.quat(jl.rest_rot)
            out.f32(jl.mass_weight)
            out.boolean(jl.is_hinge)
            out.vec3(jl.hinge_axis)
            out.f32(jl.hinge_min_rad)
            out.f32(jl.hinge_max_rad)
            out.f32(jl.hinge_off_axis_rad)
            out.boolean(jl.hinge_allow_twist)
        out.u32(UInt32(len(self.effectors)))
        for i in range(len(self.effectors)):
            ref ef = self.effectors[i]
            out.integer(ef.bone_node)
            out.integer(ef.chain_root_node)
            out.vec3(ef.target_pos)
            out.f32(ef.pos_weight)
            out.quat(ef.target_rot)
            out.f32(ef.rot_weight)
            out.vec3(ef.look_axis_local)
            out.vec3(ef.look_target)
            out.f32(ef.look_weight)
            out.boolean(ef.is_foot)
            out.boolean(ef.has_pole)
            out.vec3(ef.pole_pos)
            out.f32(ef.pole_weight)
            out.integer(ef.priority)
            out.text(ef.chain_name)
        out.u32(UInt32(len(self.solver.chains)))
        for i in range(len(self.solver.chains)):
            ref ch = self.solver.chains[i]
            out.text(ch.name)
            out.integer(ch.root_node)
            out.integer(ch.mid_node)
            out.integer(ch.end_node)
            out.vec3(ch.pole_local)
            out.integer(ch.chain_kind)
            out.integer(ch.role)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var en = reader.boolean()
        var mi = reader.integer()
        var tol = reader.f32()
        var pnode = reader.integer()
        var out = Self(pnode, mi, tol, en)
        out.solver.com_target = reader.vec3()
        out.solver.com_weight = reader.f32()
        out.solver.pelvis_pull_gain = reader.f32()
        out.solver.max_pelvis_shift_m = reader.f32()
        out.solver.damping = reader.f32()
        out.solver.max_step_rad = reader.f32()
        var nl = Int(reader.u32())
        if reader.failed or nl < 0 or nl > 4096:
            raise Error("FullBodyIkComponent: invalid joint limit count")
        for _ in range(nl):
            var jl = JointConeLimit(
                bone_node=reader.integer(),
                twist_axis=reader.vec3(),
                swing_x_rad=reader.f32(),
                swing_z_rad=reader.f32(),
                twist_min_rad=reader.f32(),
                twist_max_rad=reader.f32(),
                stiffness=reader.f32(),
                rest_rot=reader.quat(),
                mass_weight=reader.f32(),
                is_hinge=reader.boolean(),
                hinge_axis=reader.vec3(),
                hinge_min_rad=reader.f32(),
                hinge_max_rad=reader.f32(),
                hinge_off_axis_rad=reader.f32() if version >= 3 else Float32(0.0),
                hinge_allow_twist=reader.boolean() if version >= 3 else False,
            )
            out.solver.add_joint_limit(jl)
        var ne = Int(reader.u32())
        if reader.failed or ne < 0 or ne > 256:
            raise Error("FullBodyIkComponent: invalid effector count")
        for _ in range(ne):
            var ef = IkEffectorTarget(
                bone_node=reader.integer(),
                chain_root_node=reader.integer(),
                target_pos=reader.vec3(),
                pos_weight=reader.f32(),
                target_rot=reader.quat(),
                rot_weight=reader.f32(),
                look_axis_local=reader.vec3(),
                look_target=reader.vec3(),
                look_weight=reader.f32(),
                is_foot=reader.boolean(),
                has_pole=reader.boolean(),
                pole_pos=reader.vec3(),
                pole_weight=reader.f32(),
                priority=reader.integer() if version >= 2 else 0,
                chain_name=reader.text() if version >= 4 else String(""),
            )
            out.effectors.append(ef^)
        if version >= 4:
            var nc = Int(reader.u32())
            if reader.failed or nc < 0 or nc > 256:
                raise Error("FullBodyIkComponent: invalid chain count")
            for _ in range(nc):
                var ch = FullBodyIkChain(
                    name=reader.text(),
                    root_node=reader.integer(),
                    mid_node=reader.integer(),
                    end_node=reader.integer(),
                    pole_local=reader.vec3(),
                    chain_kind=reader.integer(),
                    role=reader.integer(),
                )
                out.solver.add_chain(ch)
        if reader.failed:
            raise Error("FullBodyIkComponent: truncated blob")
        return out^

    def write_json(self) -> String:
        var lims = String("[")
        for i in range(len(self.solver.joint_limits)):
            if i > 0:
                lims += ", "
            ref jl = self.solver.joint_limits[i]
            lims += (
                "{\"bone_node\": " + String(jl.bone_node)
                + ", \"twist_axis\": " + _vec3_json(jl.twist_axis)
                + ", \"swing_x_rad\": " + _f32_s(jl.swing_x_rad)
                + ", \"swing_z_rad\": " + _f32_s(jl.swing_z_rad)
                + ", \"twist_min_rad\": " + _f32_s(jl.twist_min_rad)
                + ", \"twist_max_rad\": " + _f32_s(jl.twist_max_rad)
                + ", \"stiffness\": " + _f32_s(jl.stiffness)
                + ", \"rest_rot\": " + _quat_json(jl.rest_rot)
                + ", \"mass_weight\": " + _f32_s(jl.mass_weight)
                + ", \"is_hinge\": " + ("true" if jl.is_hinge else "false")
                + ", \"hinge_axis\": " + _vec3_json(jl.hinge_axis)
                + ", \"hinge_min_rad\": " + _f32_s(jl.hinge_min_rad)
                + ", \"hinge_max_rad\": " + _f32_s(jl.hinge_max_rad)
                + ", \"hinge_off_axis_rad\": " + _f32_s(jl.hinge_off_axis_rad)
                + ", \"hinge_allow_twist\": " + ("true" if jl.hinge_allow_twist else "false")
                + "}"
            )
        lims += "]"
        var effs = String("[")
        for i in range(len(self.effectors)):
            if i > 0:
                effs += ", "
            ref ef = self.effectors[i]
            effs += (
                "{\"bone_node\": " + String(ef.bone_node)
                + ", \"chain_root_node\": " + String(ef.chain_root_node)
                + ", \"target_pos\": " + _vec3_json(ef.target_pos)
                + ", \"pos_weight\": " + _f32_s(ef.pos_weight)
                + ", \"target_rot\": " + _quat_json(ef.target_rot)
                + ", \"rot_weight\": " + _f32_s(ef.rot_weight)
                + ", \"look_axis_local\": " + _vec3_json(ef.look_axis_local)
                + ", \"look_target\": " + _vec3_json(ef.look_target)
                + ", \"look_weight\": " + _f32_s(ef.look_weight)
                + ", \"is_foot\": " + ("true" if ef.is_foot else "false")
                + ", \"has_pole\": " + ("true" if ef.has_pole else "false")
                + ", \"pole_pos\": " + _vec3_json(ef.pole_pos)
                + ", \"pole_weight\": " + _f32_s(ef.pole_weight)
                + ", \"priority\": " + String(ef.priority)
                + ", \"chain_name\": " + json_quote(ef.chain_name)
                + "}"
            )
        effs += "]"
        var chs = String("[")
        for i in range(len(self.solver.chains)):
            if i > 0:
                chs += ", "
            ref ch = self.solver.chains[i]
            chs += (
                "{\"name\": " + json_quote(ch.name)
                + ", \"root_node\": " + String(ch.root_node)
                + ", \"mid_node\": " + String(ch.mid_node)
                + ", \"end_node\": " + String(ch.end_node)
                + ", \"pole_local\": " + _vec3_json(ch.pole_local)
                + ", \"chain_kind\": " + String(ch.chain_kind)
                + ", \"role\": " + String(ch.role)
                + "}"
            )
        chs += "]"
        return (
            "{\"enabled\": " + ("true" if self.enabled else "false")
            + ", \"pelvis_node\": " + String(self.solver.pelvis_node)
            + ", \"max_iters\": " + String(self.max_iters)
            + ", \"tol\": " + _f32_s(self.tol)
            + ", \"com_target\": " + _vec3_json(self.solver.com_target)
            + ", \"com_weight\": " + _f32_s(self.solver.com_weight)
            + ", \"pelvis_pull_gain\": " + _f32_s(self.solver.pelvis_pull_gain)
            + ", \"max_pelvis_shift_m\": " + _f32_s(self.solver.max_pelvis_shift_m)
            + ", \"damping\": " + _f32_s(self.solver.damping)
            + ", \"max_step_rad\": " + _f32_s(self.solver.max_step_rad)
            + ", \"joint_limits\": " + lims
            + ", \"effectors\": " + effs
            + ", \"chains\": " + chs
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        var pn = doc.integer(doc.object_get(node, "pelvis_node"), 0)
        var mi = doc.integer(doc.object_get(node, "max_iters"), 16)
        var tol = Float32(doc.number(doc.object_get(node, "tol"), 1.0e-3))
        var out = Self(pn, mi, tol, en)
        out.solver.com_target = _read_vec3_json(doc, doc.object_get(node, "com_target"), Vec3())
        out.solver.com_weight = Float32(doc.number(doc.object_get(node, "com_weight"), 0.0))
        out.solver.pelvis_pull_gain = Float32(doc.number(doc.object_get(node, "pelvis_pull_gain"), 0.25))
        out.solver.max_pelvis_shift_m = Float32(doc.number(doc.object_get(node, "max_pelvis_shift_m"), 0.35))
        out.solver.damping = Float32(doc.number(doc.object_get(node, "damping"), 0.18))
        out.solver.max_step_rad = Float32(doc.number(doc.object_get(node, "max_step_rad"), 0.30))
        var lnode = doc.object_get(node, "joint_limits")
        if lnode >= 0:
            for i in range(min(4096, doc.array_size(lnode))):
                var it = doc.at(lnode, i)
                var jl = JointConeLimit(
                    bone_node=doc.integer(doc.object_get(it, "bone_node"), -1),
                    twist_axis=_read_vec3_json(doc, doc.object_get(it, "twist_axis"), Vec3(0.0, 1.0, 0.0)),
                    swing_x_rad=Float32(doc.number(doc.object_get(it, "swing_x_rad"), 1.13)),
                    swing_z_rad=Float32(doc.number(doc.object_get(it, "swing_z_rad"), 1.13)),
                    twist_min_rad=Float32(doc.number(doc.object_get(it, "twist_min_rad"), -0.78)),
                    twist_max_rad=Float32(doc.number(doc.object_get(it, "twist_max_rad"), 0.78)),
                    stiffness=Float32(doc.number(doc.object_get(it, "stiffness"), 0.15)),
                    rest_rot=_read_quat_json(doc, doc.object_get(it, "rest_rot")),
                    mass_weight=Float32(doc.number(doc.object_get(it, "mass_weight"), 1.0)),
                    is_hinge=doc.boolean(doc.object_get(it, "is_hinge"), False),
                    hinge_axis=_read_vec3_json(doc, doc.object_get(it, "hinge_axis"), Vec3(1.0, 0.0, 0.0)),
                    hinge_min_rad=Float32(doc.number(doc.object_get(it, "hinge_min_rad"), 0.0)),
                    hinge_max_rad=Float32(doc.number(doc.object_get(it, "hinge_max_rad"), 2.6)),
                    hinge_off_axis_rad=Float32(doc.number(doc.object_get(it, "hinge_off_axis_rad"), 0.0)),
                    hinge_allow_twist=doc.boolean(doc.object_get(it, "hinge_allow_twist"), False),
                )
                out.solver.add_joint_limit(jl)
        var enode = doc.object_get(node, "effectors")
        if enode >= 0:
            for i in range(min(256, doc.array_size(enode))):
                var it = doc.at(enode, i)
                var ef = IkEffectorTarget(
                    bone_node=doc.integer(doc.object_get(it, "bone_node"), -1),
                    chain_root_node=doc.integer(doc.object_get(it, "chain_root_node"), -1),
                    target_pos=_read_vec3_json(doc, doc.object_get(it, "target_pos"), Vec3()),
                    pos_weight=Float32(doc.number(doc.object_get(it, "pos_weight"), 1.0)),
                    target_rot=_read_quat_json(doc, doc.object_get(it, "target_rot")),
                    rot_weight=Float32(doc.number(doc.object_get(it, "rot_weight"), 0.0)),
                    look_axis_local=_read_vec3_json(doc, doc.object_get(it, "look_axis_local"), Vec3(0.0, 0.0, 1.0)),
                    look_target=_read_vec3_json(doc, doc.object_get(it, "look_target"), Vec3()),
                    look_weight=Float32(doc.number(doc.object_get(it, "look_weight"), 0.0)),
                    is_foot=doc.boolean(doc.object_get(it, "is_foot"), False),
                    has_pole=doc.boolean(doc.object_get(it, "has_pole"), False),
                    pole_pos=_read_vec3_json(doc, doc.object_get(it, "pole_pos"), Vec3()),
                    pole_weight=Float32(doc.number(doc.object_get(it, "pole_weight"), 0.35)),
                    priority=doc.integer(doc.object_get(it, "priority"), 0),
                    chain_name=doc.text(doc.object_get(it, "chain_name"), ""),
                )
                out.effectors.append(ef^)
        var cnode = doc.object_get(node, "chains")
        if cnode >= 0:
            for i in range(min(256, doc.array_size(cnode))):
                var it = doc.at(cnode, i)
                var ch = FullBodyIkChain(
                    name=doc.text(doc.object_get(it, "name"), ""),
                    root_node=doc.integer(doc.object_get(it, "root_node"), -1),
                    mid_node=doc.integer(doc.object_get(it, "mid_node"), -1),
                    end_node=doc.integer(doc.object_get(it, "end_node"), -1),
                    pole_local=_read_vec3_json(doc, doc.object_get(it, "pole_local"), Vec3(0.0, 0.0, 1.0)),
                    chain_kind=doc.integer(doc.object_get(it, "chain_kind"), 3),
                    role=doc.integer(doc.object_get(it, "role"), 0),
                )
                out.solver.add_chain(ch)
        return out^


struct TwoHandGripComponent(SerializableComponent, ImplicitlyCopyable):
    """Per-entity two-hand prop/weapon grip IK evaluated in `STAGE_UPDATE`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.TwoHandGripComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "TwoHandGripComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("A2HG")
    comptime SCHEMA_VERSION: Int = 1

    var dominant_hand_node: Int
    var off_shoulder_node: Int
    var off_elbow_node: Int
    var off_hand_node: Int
    var foregrip_local_offset: Vec3
    var foregrip_local_rot: Quat
    var off_elbow_pole: Vec3
    var weight: Float32
    var enabled: Bool
    var dominant_chain_root: Int

    def __init__(
        out self,
        dominant_hand_node: Int = -1,
        off_shoulder_node: Int = -1,
        off_elbow_node: Int = -1,
        off_hand_node: Int = -1,
        foregrip_local_offset: Vec3 = Vec3(0.0, 0.0, 0.28),
        foregrip_local_rot: Quat = Quat.identity(),
        off_elbow_pole: Vec3 = Vec3(-0.3, -0.2, 0.2),
        weight: Float32 = 1.0,
        enabled: Bool = True,
        dominant_chain_root: Int = -1,
    ):
        self.dominant_hand_node = dominant_hand_node
        self.off_shoulder_node = off_shoulder_node
        self.off_elbow_node = off_elbow_node
        self.off_hand_node = off_hand_node
        self.foregrip_local_offset = foregrip_local_offset
        self.foregrip_local_rot = foregrip_local_rot
        self.off_elbow_pole = off_elbow_pole
        self.weight = weight
        self.enabled = enabled
        self.dominant_chain_root = dominant_chain_root

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.dominant_hand_node)
        out.integer(self.off_shoulder_node)
        out.integer(self.off_elbow_node)
        out.integer(self.off_hand_node)
        out.vec3(self.foregrip_local_offset)
        out.quat(self.foregrip_local_rot)
        out.vec3(self.off_elbow_pole)
        out.f32(self.weight)
        out.boolean(self.enabled)
        out.integer(self.dominant_chain_root)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var dh = reader.integer()
        var os = reader.integer()
        var oe = reader.integer()
        var oh = reader.integer()
        var foff = reader.vec3()
        var frot = reader.quat()
        var pole = reader.vec3()
        var w = reader.f32()
        var en = reader.boolean()
        var droot = reader.integer()
        if reader.failed:
            raise Error("TwoHandGripComponent: truncated blob")
        return Self(dh, os, oe, oh, foff, frot, pole, w, en, droot)

    def write_json(self) -> String:
        return (
            "{\"dominant_hand_node\": " + String(self.dominant_hand_node)
            + ", \"off_shoulder_node\": " + String(self.off_shoulder_node)
            + ", \"off_elbow_node\": " + String(self.off_elbow_node)
            + ", \"off_hand_node\": " + String(self.off_hand_node)
            + ", \"foregrip_local_offset\": " + _vec3_json(self.foregrip_local_offset)
            + ", \"foregrip_local_rot\": " + _quat_json(self.foregrip_local_rot)
            + ", \"off_elbow_pole\": " + _vec3_json(self.off_elbow_pole)
            + ", \"weight\": " + _f32_s(self.weight)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"dominant_chain_root\": " + String(self.dominant_chain_root)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        return Self(
            dominant_hand_node=doc.integer(doc.object_get(node, "dominant_hand_node"), -1),
            off_shoulder_node=doc.integer(doc.object_get(node, "off_shoulder_node"), -1),
            off_elbow_node=doc.integer(doc.object_get(node, "off_elbow_node"), -1),
            off_hand_node=doc.integer(doc.object_get(node, "off_hand_node"), -1),
            foregrip_local_offset=_read_vec3_json(doc, doc.object_get(node, "foregrip_local_offset"), Vec3(0.0, 0.0, 0.28)),
            foregrip_local_rot=_read_quat_json(doc, doc.object_get(node, "foregrip_local_rot")),
            off_elbow_pole=_read_vec3_json(doc, doc.object_get(node, "off_elbow_pole"), Vec3(-0.3, -0.2, 0.2)),
            weight=Float32(doc.number(doc.object_get(node, "weight"), 1.0)),
            enabled=doc.boolean(doc.object_get(node, "enabled"), True),
            dominant_chain_root=doc.integer(doc.object_get(node, "dominant_chain_root"), -1),
        )


struct FourBarLinkageComponent(SerializableComponent, ImplicitlyCopyable):
    """Per-entity closed-loop 4-bar Freudenstein linkage driver evaluated in `STAGE_UPDATE`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.FourBarLinkageComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "FourBarLinkageComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("A4BL")
    comptime SCHEMA_VERSION: Int = 1

    var driver: FourBarLinkageDriver
    var crank_angle: Float32
    var enabled: Bool

    def __init__(
        out self,
        driver: FourBarLinkageDriver = FourBarLinkageDriver(-1, -1, -1, Vec3(), Vec3(1, 0, 0), 0.5, 0.8, 0.6),
        crank_angle: Float32 = 0.0,
        enabled: Bool = True,
    ):
        self.driver = driver
        self.crank_angle = crank_angle
        self.enabled = enabled

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.driver.crank_node)
        out.integer(self.driver.coupler_node)
        out.integer(self.driver.rocker_node)
        out.vec3(self.driver.ground_a)
        out.vec3(self.driver.ground_d)
        out.f32(self.driver.len_crank_ab)
        out.f32(self.driver.len_coupler_bc)
        out.f32(self.driver.len_rocker_cd)
        out.vec3(self.driver.plane_normal)
        out.f32(self.driver.sign_branch)
        out.f32(self.crank_angle)
        out.boolean(self.enabled)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var cn = reader.integer()
        var pn = reader.integer()
        var rn = reader.integer()
        var ga = reader.vec3()
        var gd = reader.vec3()
        var lab = reader.f32()
        var lbc = reader.f32()
        var lcd = reader.f32()
        var nrm = reader.vec3()
        var sb = reader.f32()
        var ang = reader.f32()
        var en = reader.boolean()
        if reader.failed:
            raise Error("FourBarLinkageComponent: truncated blob")
        return Self(FourBarLinkageDriver(cn, pn, rn, ga, gd, lab, lbc, lcd, nrm, sb), ang, en)

    def write_json(self) -> String:
        return (
            "{\"crank_node\": " + String(self.driver.crank_node)
            + ", \"coupler_node\": " + String(self.driver.coupler_node)
            + ", \"rocker_node\": " + String(self.driver.rocker_node)
            + ", \"ground_a\": " + _vec3_json(self.driver.ground_a)
            + ", \"ground_d\": " + _vec3_json(self.driver.ground_d)
            + ", \"len_crank_ab\": " + _f32_s(self.driver.len_crank_ab)
            + ", \"len_coupler_bc\": " + _f32_s(self.driver.len_coupler_bc)
            + ", \"len_rocker_cd\": " + _f32_s(self.driver.len_rocker_cd)
            + ", \"plane_normal\": " + _vec3_json(self.driver.plane_normal)
            + ", \"sign_branch\": " + _f32_s(self.driver.sign_branch)
            + ", \"crank_angle\": " + _f32_s(self.crank_angle)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var drv = FourBarLinkageDriver(
            crank_node=doc.integer(doc.object_get(node, "crank_node"), -1),
            coupler_node=doc.integer(doc.object_get(node, "coupler_node"), -1),
            rocker_node=doc.integer(doc.object_get(node, "rocker_node"), -1),
            ground_a=_read_vec3_json(doc, doc.object_get(node, "ground_a"), Vec3()),
            ground_d=_read_vec3_json(doc, doc.object_get(node, "ground_d"), Vec3(1.0, 0.0, 0.0)),
            len_crank_ab=Float32(doc.number(doc.object_get(node, "len_crank_ab"), 0.5)),
            len_coupler_bc=Float32(doc.number(doc.object_get(node, "len_coupler_bc"), 0.8)),
            len_rocker_cd=Float32(doc.number(doc.object_get(node, "len_rocker_cd"), 0.6)),
            plane_normal=_read_vec3_json(doc, doc.object_get(node, "plane_normal"), Vec3(1.0, 0.0, 0.0)),
            sign_branch=Float32(doc.number(doc.object_get(node, "sign_branch"), 1.0)),
        )
        return Self(
            drv,
            Float32(doc.number(doc.object_get(node, "crank_angle"), 0.0)),
            doc.boolean(doc.object_get(node, "enabled"), True),
        )


struct DigitigradeLegComponent(SerializableComponent):
    """Per-entity 3-bone digitigrade / reverse-knee walker IK evaluated in `STAGE_UPDATE`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.DigitigradeLegComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "DigitigradeLegComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ADGL")
    comptime SCHEMA_VERSION: Int = 1

    var legs: List[DigitigradeLegDriver]
    var in_stance: List[Bool]
    var ground_y: Float32
    var enabled: Bool

    def __init__(out self, ground_y: Float32 = 0.0, enabled: Bool = True):
        self.legs = List[DigitigradeLegDriver]()
        self.in_stance = List[Bool]()
        self.ground_y = ground_y
        self.enabled = enabled

    def __init__(out self, *, copy: Self):
        self.legs = copy.legs.copy()
        self.in_stance = copy.in_stance.copy()
        self.ground_y = copy.ground_y
        self.enabled = copy.enabled

    def write_bin(self, mut out: BlobWriter):
        out.f32(self.ground_y)
        out.boolean(self.enabled)
        out.u32(UInt32(len(self.legs)))
        for i in range(len(self.legs)):
            ref lg = self.legs[i]
            out.integer(lg.hip)
            out.integer(lg.knee1)
            out.integer(lg.ankle_rev)
            out.integer(lg.foot)
            out.f32(lg.foot_height)
            out.f32(lg.crouch_bias)
        out.u32(UInt32(len(self.in_stance)))
        for i in range(len(self.in_stance)):
            out.boolean(self.in_stance[i])

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var gy = reader.f32()
        var en = reader.boolean()
        var out = Self(gy, en)
        var nl = Int(reader.u32())
        if reader.failed or nl < 0 or nl > 64:
            raise Error("DigitigradeLegComponent: invalid leg count")
        for _ in range(nl):
            var hip = reader.integer()
            var k1 = reader.integer()
            var ar = reader.integer()
            var ft = reader.integer()
            var fh = reader.f32()
            var cb = reader.f32()
            out.legs.append(DigitigradeLegDriver(hip, k1, ar, ft, fh, cb))
        var ns = Int(reader.u32())
        if reader.failed or ns < 0 or ns > 64:
            raise Error("DigitigradeLegComponent: invalid stance count")
        for _ in range(ns):
            out.in_stance.append(reader.boolean())
        if reader.failed:
            raise Error("DigitigradeLegComponent: truncated blob")
        return out^

    def write_json(self) -> String:
        var ls = String("[")
        for i in range(len(self.legs)):
            if i > 0:
                ls += ", "
            ref lg = self.legs[i]
            ls += (
                "{\"hip\": " + String(lg.hip)
                + ", \"knee1\": " + String(lg.knee1)
                + ", \"ankle_rev\": " + String(lg.ankle_rev)
                + ", \"foot\": " + String(lg.foot)
                + ", \"foot_height\": " + _f32_s(lg.foot_height)
                + ", \"crouch_bias\": " + _f32_s(lg.crouch_bias)
                + "}"
            )
        ls += "]"
        var ss = String("[")
        for i in range(len(self.in_stance)):
            if i > 0:
                ss += ", "
            ss += ("true" if self.in_stance[i] else "false")
        ss += "]"
        return (
            "{\"ground_y\": " + _f32_s(self.ground_y)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"legs\": " + ls
            + ", \"in_stance\": " + ss
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var gy = Float32(doc.number(doc.object_get(node, "ground_y"), 0.0))
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        var out = Self(gy, en)
        var lnode = doc.object_get(node, "legs")
        if lnode >= 0:
            for i in range(min(64, doc.array_size(lnode))):
                var it = doc.at(lnode, i)
                out.legs.append(
                    DigitigradeLegDriver(
                        hip=doc.integer(doc.object_get(it, "hip"), -1),
                        knee1=doc.integer(doc.object_get(it, "knee1"), -1),
                        ankle_rev=doc.integer(doc.object_get(it, "ankle_rev"), -1),
                        foot=doc.integer(doc.object_get(it, "foot"), -1),
                        foot_height=Float32(doc.number(doc.object_get(it, "foot_height"), 0.08)),
                        crouch_bias=Float32(doc.number(doc.object_get(it, "crouch_bias"), 0.5)),
                    )
                )
        var snode = doc.object_get(node, "in_stance")
        if snode >= 0:
            for i in range(min(64, doc.array_size(snode))):
                out.in_stance.append(doc.boolean(doc.at(snode, i), True))
        return out^


struct ModularApparelComponent(SerializableComponent, ImplicitlyCopyable):
    """Per-entity modular apparel skin-weight & distance-attenuated morph-delta transfer component (#051).

    Automatically transfers up to 8-influence skeletal weights (`joints`/`weights` +
    `joints_extra`/`weights_extra`) and C1 smoothstep distance-attenuated morph deltas from
    `body_model_id` onto `apparel_model_id` in `AnimAssetCache` whenever attached, marked
    `dirty`, or when either model version increments."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.ModularApparelComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "ModularApparelComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("AAPP")
    comptime SCHEMA_VERSION: Int = 1

    var body_model_id: UInt64            # 0 = resolve from entity's (or Parent's) SkeletonComponent.model_id
    var body_mesh_index: Int
    var apparel_model_id: UInt64
    var apparel_mesh_index: Int          # -1 = transfer all meshes in apparel_model
    var max_distance: Float32
    var smooth_iters: Int
    var smooth_alpha: Float32
    var min_normal_dot: Float32
    var weld_uv_seams: Bool
    var max_influences: Int
    var transfer_morphs: Bool
    var morph_falloff_distance: Float32
    var enabled: Bool
    var dirty: Bool
    var bound_body_version: Int
    var bound_apparel_version: Int
    var transfers_completed: Int
    var last_vertices_transferred: Int
    var last_morph_targets_transferred: Int
    var last_max_influences_used: Int

    def __init__(
        out self,
        apparel_model_id: UInt64 = 0,
        body_model_id: UInt64 = 0,
        body_mesh_index: Int = 0,
        apparel_mesh_index: Int = 0,
        max_distance: Float32 = 1.0e6,
        smooth_iters: Int = 2,
        smooth_alpha: Float32 = 0.35,
        min_normal_dot: Float32 = -1.0,
        weld_uv_seams: Bool = True,
        max_influences: Int = 8,
        transfer_morphs: Bool = True,
        morph_falloff_distance: Float32 = 0.15,
        enabled: Bool = True,
    ):
        self.body_model_id = body_model_id
        self.body_mesh_index = max(0, body_mesh_index)
        self.apparel_model_id = apparel_model_id
        self.apparel_mesh_index = apparel_mesh_index
        self.max_distance = max_distance
        self.smooth_iters = max(0, smooth_iters)
        self.smooth_alpha = smooth_alpha
        self.min_normal_dot = min_normal_dot
        self.weld_uv_seams = weld_uv_seams
        self.max_influences = 8 if max_influences > 4 else 4
        self.transfer_morphs = transfer_morphs
        self.morph_falloff_distance = max(Float32(0.0), morph_falloff_distance)
        self.enabled = enabled
        self.dirty = True
        self.bound_body_version = 0
        self.bound_apparel_version = 0
        self.transfers_completed = 0
        self.last_vertices_transferred = 0
        self.last_morph_targets_transferred = 0
        self.last_max_influences_used = 4

    def write_bin(self, mut out: BlobWriter):
        out.u64(self.body_model_id)
        out.integer(self.body_mesh_index)
        out.u64(self.apparel_model_id)
        out.integer(self.apparel_mesh_index)
        out.f32(self.max_distance)
        out.integer(self.smooth_iters)
        out.f32(self.smooth_alpha)
        out.f32(self.min_normal_dot)
        out.boolean(self.weld_uv_seams)
        out.integer(self.max_influences)
        out.boolean(self.transfer_morphs)
        out.f32(self.morph_falloff_distance)
        out.boolean(self.enabled)
        out.boolean(self.dirty)
        out.integer(self.transfers_completed)
        out.integer(self.last_vertices_transferred)
        out.integer(self.last_morph_targets_transferred)
        out.integer(self.last_max_influences_used)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var bmid = reader.u64()
        var bmi = reader.integer()
        var amid = reader.u64()
        var ami = reader.integer()
        var md = reader.f32()
        var si = reader.integer()
        var sa = reader.f32()
        var mnd = reader.f32()
        var wuv = reader.boolean()
        var mi = reader.integer()
        var tm = reader.boolean()
        var mfd = reader.f32()
        var en = reader.boolean()
        var drt = reader.boolean()
        var tc = reader.integer()
        var lvt = reader.integer()
        var lmt = reader.integer()
        var lmi = reader.integer()
        if reader.failed:
            raise Error("ModularApparelComponent: truncated blob")
        var out = Self(amid, bmid, bmi, ami, md, si, sa, mnd, wuv, mi, tm, mfd, en)
        out.dirty = drt
        out.transfers_completed = tc
        out.last_vertices_transferred = lvt
        out.last_morph_targets_transferred = lmt
        out.last_max_influences_used = lmi
        return out

    def write_json(self) -> String:
        return (
            "{\"body_model_id\": " + String(self.body_model_id)
            + ", \"body_mesh_index\": " + String(self.body_mesh_index)
            + ", \"apparel_model_id\": " + String(self.apparel_model_id)
            + ", \"apparel_mesh_index\": " + String(self.apparel_mesh_index)
            + ", \"max_distance\": " + _f32_s(self.max_distance)
            + ", \"smooth_iters\": " + String(self.smooth_iters)
            + ", \"smooth_alpha\": " + _f32_s(self.smooth_alpha)
            + ", \"min_normal_dot\": " + _f32_s(self.min_normal_dot)
            + ", \"weld_uv_seams\": " + ("true" if self.weld_uv_seams else "false")
            + ", \"max_influences\": " + String(self.max_influences)
            + ", \"transfer_morphs\": " + ("true" if self.transfer_morphs else "false")
            + ", \"morph_falloff_distance\": " + _f32_s(self.morph_falloff_distance)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"dirty\": " + ("true" if self.dirty else "false")
            + ", \"transfers_completed\": " + String(self.transfers_completed)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var out = Self(
            apparel_model_id=doc.u64(doc.object_get(node, "apparel_model_id"), 0),
            body_model_id=doc.u64(doc.object_get(node, "body_model_id"), 0),
            body_mesh_index=doc.integer(doc.object_get(node, "body_mesh_index"), 0),
            apparel_mesh_index=doc.integer(doc.object_get(node, "apparel_mesh_index"), 0),
            max_distance=Float32(doc.number(doc.object_get(node, "max_distance"), 1.0e6)),
            smooth_iters=doc.integer(doc.object_get(node, "smooth_iters"), 2),
            smooth_alpha=Float32(doc.number(doc.object_get(node, "smooth_alpha"), 0.35)),
            min_normal_dot=Float32(doc.number(doc.object_get(node, "min_normal_dot"), -1.0)),
            weld_uv_seams=doc.boolean(doc.object_get(node, "weld_uv_seams"), True),
            max_influences=doc.integer(doc.object_get(node, "max_influences"), 8),
            transfer_morphs=doc.boolean(doc.object_get(node, "transfer_morphs"), True),
            morph_falloff_distance=Float32(doc.number(doc.object_get(node, "morph_falloff_distance"), 0.15)),
            enabled=doc.boolean(doc.object_get(node, "enabled"), True),
        )
        out.dirty = doc.boolean(doc.object_get(node, "dirty"), True)
        out.transfers_completed = doc.integer(doc.object_get(node, "transfers_completed"), 0)
        return out


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register_anim_components(mut world: World):
    """Idempotently registers all animation components + custom binary snapshot hooks."""
    _register_non_trivial_anim[SkeletonComponent](world)
    _register_non_trivial_anim[AnimatorComponent](world)
    _register_non_trivial_anim[RagdollComponent](world)
    _register_non_trivial_anim[PhysicalAnimComponent](world)
    _register_non_trivial_anim[BoneSocketComponent](world)
    _register_non_trivial_anim[RigComponent](world)
    _register_non_trivial_anim[NeuralInbetweenComponent](world)
    _register_non_trivial_anim[FacialRigComponent](world)
    _register_non_trivial_anim[PostIkDeformationComponent](world)
    _register_non_trivial_anim[FullBodyIkComponent](world)
    _register_non_trivial_anim[TwoHandGripComponent](world)
    _register_non_trivial_anim[FourBarLinkageComponent](world)
    _register_non_trivial_anim[DigitigradeLegComponent](world)
    _register_non_trivial_anim[SecondaryMotionComponent](world)
    _register_non_trivial_anim[ModularApparelComponent](world)
    _ = world.register_component[VoiceMorphStream]()
    _ = world.register_component[MotionMatchingComponent]()


def register_anim_codecs(mut reg: ComponentRegistry):
    """Registers all 15 animation `SerializableComponent` codecs on `ComponentRegistry`."""
    reg.register[SkeletonComponent]()
    reg.register[AnimatorComponent]()
    reg.register[RagdollComponent]()
    reg.register[PhysicalAnimComponent]()
    reg.register[BoneSocketComponent]()
    reg.set_slot_hooks[BoneSocketComponent](
        _bone_socket_write_bin_slots,
        _bone_socket_write_json_slots,
        _bone_socket_resolve_slots,
    )
    reg.register[RigComponent]()
    reg.register[NeuralInbetweenComponent]()
    reg.register[FacialRigComponent]()
    reg.register[PostIkDeformationComponent]()
    reg.register[FullBodyIkComponent]()
    reg.register[TwoHandGripComponent]()
    reg.register[FourBarLinkageComponent]()
    reg.register[DigitigradeLegComponent]()
    reg.register[SecondaryMotionComponent]()
    reg.register[ModularApparelComponent]()


# ---------------------------------------------------------------------------
# Systems (`STAGE_UPDATE`, ordered before `STAGE_POST_UPDATE` transforms)
# ---------------------------------------------------------------------------

def _current_world_global_transform(world: World, entity: Entity) -> Tuple[Bool, GlobalTransform]:
    var chain = List[Entity]()
    var cur = entity
    var steps = 0
    while world.is_alive(cur) and steps < 64:
        chain.append(cur)
        var par_opt = world.get_ptr[Parent](cur)
        if not par_opt or not world.is_alive(par_opt.value()[unsafe_offset=0].entity):
            break
        cur = par_opt.value()[unsafe_offset=0].entity
        steps += 1
    if len(chain) == 0:
        return (False, GlobalTransform())
    var acc = GlobalTransform()
    var has_acc = False
    var idx = len(chain) - 1
    while idx >= 0:
        var node = chain[idx]
        var lt_opt = world.get_ptr[LocalTransform](node)
        if lt_opt:
            if not has_acc:
                acc = GlobalTransform.from_local(lt_opt.value()[unsafe_offset=0])
                has_acc = True
            else:
                acc = acc.compose_child(lt_opt.value()[unsafe_offset=0])
        else:
            var gt_opt = world.get_ptr[GlobalTransform](node)
            if gt_opt:
                acc = gt_opt.value()[unsafe_offset=0].copy()
                has_acc = True
        idx -= 1
    return (has_acc, acc^)


def _placement_from_world(world: World, entity: Entity) -> Placement:
    var par_opt = world.get_ptr[Parent](entity)
    if par_opt and world.is_alive(par_opt.value()[unsafe_offset=0].entity):
        var gt_res = _current_world_global_transform(world, entity)
        if gt_res[0]:
            ref gt = gt_res[1]
            return Placement(gt.translation, gt.scale, _quat_yaw_deg(gt.rotation))
    var lt_opt = world.get_ptr[LocalTransform](entity)
    if lt_opt:
        ref lt = lt_opt.value()[unsafe_offset=0]
        return Placement(lt.translation, lt.scale, _quat_yaw_deg(lt.rotation))
    var gt_opt = world.get_ptr[GlobalTransform](entity)
    if gt_opt:
        ref gt = gt_opt.value()[unsafe_offset=0]
        return Placement(gt.translation, gt.scale, _quat_yaw_deg(gt.rotation))
    return Placement()


def _resolve_clip_index(authored: Int, mapping: List[Int], names: List[String]) raises -> Int:
    if authored < 0 or authored >= len(mapping):
        raise Error("Clip index " + String(authored) + " is outside the clip table")
    if mapping[authored] < 0:
        raise Error("Model has no unique clip named " + names[authored])
    return mapping[authored]


def _remap_clip_conditions(mut conditions: List[Condition], mapping: List[Int], names: List[String]) raises:
    for i in range(len(conditions)):
        ref condition = conditions[i]
        if condition.is_clip:
            if not isfinite(condition.value) or condition.value < 0 or condition.value >= Float32(len(mapping)):
                raise Error("Condition references an invalid clip index")
            condition.value = Float32(_resolve_clip_index(Int(condition.value), mapping, names))


def _bind_model_clips(mut graph: AnimGraphDef, model: NativeModel) raises -> List[ClipInfo]:
    """Resolve named FLAN references against this model. Legacy graphs use GLB order."""
    var clips = List[ClipInfo]()
    for anim in model.animations:
        var clip = ClipInfo(anim.name, anim.duration, anim.loop, anim.ground_speed)
        for ev in anim.events:
            clip.events.append(ClipEventInfo(ev.kind, ev.arg, ev.time))
        clips.append(clip^)
    var mapping = List[Int]()
    if len(graph.clip_names) == 0:
        for i in range(len(clips)):
            mapping.append(i)
    else:
        for name in graph.clip_names:
            var idx = -1
            for i in range(len(clips)):
                if clips[i].name == name:
                    if idx >= 0:
                        idx = -1
                        break
                    idx = i
            mapping.append(idx)
    for i in range(len(graph.states)):
        ref st = graph.states[i]
        _remap_clip_conditions(st.when, mapping, graph.clip_names)
        _remap_clip_conditions(st.hold_while, mapping, graph.clip_names)
        if st.blend_node >= 0:
            if st.blend_node >= len(graph.blend_nodes):
                raise Error("Invalid blend_node in state " + st.name)
        elif st.clip >= 0:
            st.clip = _resolve_clip_index(st.clip, mapping, graph.clip_names)
        elif st.blend_2d >= 0:
            if st.blend_2d >= len(graph.blend_spaces_2d) or len(graph.blend_spaces_2d[st.blend_2d].samples) == 0:
                raise Error("Invalid 2D blend space in state " + st.name)
        elif st.blend >= 0:
            if st.blend >= len(graph.blend_spaces) or len(graph.blend_spaces[st.blend].samples) == 0:
                raise Error("Invalid 1D blend space in state " + st.name)
        elif not st.is_composite:
            raise Error("Invalid 1D blend space in state " + st.name)
    for i in range(len(graph.blend_nodes)):
        ref bn = graph.blend_nodes[i]
        if bn.clip >= 0:
            bn.clip = _resolve_clip_index(bn.clip, mapping, graph.clip_names)
    for i in range(len(graph.transitions)):
        _remap_clip_conditions(graph.transitions[i].conditions, mapping, graph.clip_names)
    for i in range(len(graph.blend_spaces)):
        ref space = graph.blend_spaces[i]
        for j in range(len(space.samples)):
            ref sample = space.samples[j]
            sample.clip = _resolve_clip_index(sample.clip, mapping, graph.clip_names)
    for i in range(len(graph.blend_spaces_2d)):
        ref space = graph.blend_spaces_2d[i]
        for j in range(len(space.samples)):
            ref sample = space.samples[j]
            sample.clip = _resolve_clip_index(sample.clip, mapping, graph.clip_names)
    for i in range(len(graph.layers)):
        ref layer = graph.layers[i]
        _remap_clip_conditions(layer.when, mapping, graph.clip_names)
        if layer.blend_node < 0:
            layer.clip = _resolve_clip_index(layer.clip, mapping, graph.clip_names)
    return clips^


def _bind_cached_graph(mut ac: AnimatorComponent, cache: AnimAssetCache, model_slot: Int):
    var g = cache.find_graph(ac.graph_id)
    if g < 0:
        if ac.bound_graph_slot >= 0:
            ac.animator = Animator()
            ac.bound_graph_slot = -1
            ac.bound = False
        return
    if (ac.bound_graph_slot == g and ac.bound_model_slot == model_slot
        and ac.bound_graph_version == cache.graph_versions[g]
        and ac.bound_model_version == cache.model_versions[model_slot]):
        return
    var manual = ac.animator.manual_state
    var state = ac.animator.state
    var previous = ac.animator.previous
    var clocks = (ac.animator.state_time, ac.animator.clip_time, ac.animator.prev_clip_time,
                  ac.animator.phase, ac.animator.prev_phase)
    ac.graph_binding_error = String()
    if len(cache.graph_clips[g]) > 0:
        ac.animator.configure(cache.graphs[g], cache.graph_clips[g])
    else:
        var graph = cache.graphs[g].copy()
        try:
            var clips = _bind_model_clips(graph, cache.models[model_slot])
            ac.animator.configure(graph, clips)
        except err:
            ac.graph_binding_error = ac.graph_ref.rel_path + ": " + String(err)
            ac.animator.configure(graph, List[ClipInfo]())
    if manual >= 0 and manual < len(ac.animator.graph.states):
        ac.animator.set_manual_state(manual)
    if ac.restore_graph_clocks and ac.animator.configured() and state >= 0 and state < len(ac.animator.graph.states):
        ac.animator.state = state
        ac.animator.previous = previous if previous >= 0 and previous < len(ac.animator.graph.states) else -1
        ac.animator.state_time = clocks[0]
        ac.animator.clip_time = clocks[1]
        ac.animator.prev_clip_time = clocks[2]
        ac.animator.phase = clocks[3]
        ac.animator.prev_phase = clocks[4]
    ac.restore_graph_clocks = False
    ac.bound_graph_slot = g
    ac.bound_model_slot = model_slot
    ac.bound_graph_version = cache.graph_versions[g]
    ac.bound_model_version = cache.model_versions[model_slot]
    ac.bound = False


@fieldwise_init
struct _AnimWorkItem(Copyable, ImplicitlyCopyable, Movable):
    var entity: Entity
    var sk_addr: Int
    var ac_addr: Int
    var kcc_addr: Int
    var model_idx: Int
    var eff_dt: Float32
    var dt: Float32
    var fixed_root: Bool
    var fixed_pass: Int
    var interp_alpha: Float32
    var direct_cidx: Int
    var configured: Bool


@fieldwise_init
struct _AnimParallelShared(Copyable, ImplicitlyCopyable, Movable):
    var items_addr: Int
    var models_addr: Int
    var item_count: Int


def _eval_anim_work_item(item: _AnimWorkItem, models: List[NativeModel]):
    ref sk = Pointer[SkeletonComponent, MutAnyOrigin](unsafe_from_address=item.sk_addr)[unsafe_offset=0]
    ref ac = Pointer[AnimatorComponent, MutAnyOrigin](unsafe_from_address=item.ac_addr)[unsafe_offset=0]
    ref model = models[item.model_idx]

    if item.configured:
        if item.fixed_root and item.fixed_pass == 0:
            # Interpolate between previous and current fixed-step poses for render-rate KCC smoothness.
            if ac.animator.pose.count() == 0:
                ac.animator.evaluate_paused(model, item.model_idx)
            if (
                ac.has_prev_fixed_pose
                and ac.prev_fixed_pose.count() == ac.animator.pose.count()
                and item.interp_alpha < Float32(0.9999)
            ):
                sk.skeleton.pose.assign(ac.prev_fixed_pose)
                blend_into(sk.skeleton.pose, ac.animator.pose, item.interp_alpha)
                sk.skeleton.update_matrices(model)
            else:
                ac.animator.apply_to_skeleton(sk.skeleton, model)
            return
        if item.fixed_pass != 0 and ac.animator.pose.count() > 0:
            ac.prev_fixed_pose.assign(ac.animator.pose)
            ac.has_prev_fixed_pose = True
        if item.eff_dt > Float32(0.0):
            ac.animator.update(model, item.model_idx, item.eff_dt)
        else:
            ac.animator.evaluate_paused(model, item.model_idx)
        if item.fixed_pass == 0:
            ac.animator.apply_to_skeleton(sk.skeleton, model)
        ac.bound = True
    else:
        if item.direct_cidx >= 0:
            if ac.playing:
                ac.time += item.dt * ac.speed
            var dur = model.animations[item.direct_cidx].duration
            var sample_t = ac.time
            if ac.loop and dur > Float32(1.0e-5):
                sample_t = ac.time - Float32(Int(ac.time / dur)) * dur
                if sample_t < Float32(0.0):
                    sample_t += dur
            sample_pose(model, item.direct_cidx, sample_t, ac.animator.pose)
            sk.skeleton.apply_pose(ac.animator.pose, model)
            ac.bound = True
        sk.skeleton.update_matrices(model)


def _run_anim_parallel_job(context: Int, job_idx: Int):
    ref shared = Pointer[_AnimParallelShared, MutAnyOrigin](unsafe_from_address=context)[unsafe_offset=0]
    ref items = Pointer[List[_AnimWorkItem], MutAnyOrigin](unsafe_from_address=shared.items_addr)[unsafe_offset=0]
    ref models = Pointer[List[NativeModel], MutAnyOrigin](unsafe_from_address=shared.models_addr)[unsafe_offset=0]
    comptime _ANIM_ITEMS_PER_JOB: Int = 4
    var first = job_idx * _ANIM_ITEMS_PER_JOB
    var end = min(shared.item_count, first + _ANIM_ITEMS_PER_JOB)
    for k in range(first, end):
        _eval_anim_work_item(items[k], models)


def _sys_anim_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    fixed_pass: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]
    var ev_opt = resources.get_ptr_mut[AnimEventsResource]()

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(0.0), ft_opt.value()[unsafe_offset=0].delta_seconds)

    var interp_alpha = Float32(1.0)
    var fixed_opt = resources.get_ptr[FixedTime]()
    if fixed_opt:
        var a = fixed_opt.value()[unsafe_offset=0].overstep_alpha
        if isfinite(a):
            interp_alpha = max(Float32(0.0), min(Float32(1.0), a))

    if fixed_pass != 0:
        dt = fixed_opt.value()[].dt

    var controller_system = resources.has[PhysicsSyncStateResource]()
    var anim_mask = world.bit_for[AnimatorComponent]()

    # Phase 1 (serial): zero-alloc `for_each2/3` over cached chunks; bind graphs, ensure topology, gather work items.
    var work_items = List[_AnimWorkItem]()

    def _gather_anim_entity(
        e: Entity,
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
        ac_ptr: Pointer[AnimatorComponent, MutAnyOrigin],
        kcc_addr_in: Int,
    ) capturing:
        ref sk = sk_ptr[unsafe_offset=0]
        ref ac = ac_ptr[unsafe_offset=0]
        var fixed_root = False
        if kcc_addr_in != 0:
            ref kcc_ref = Pointer[CharacterControllerComponent, MutAnyOrigin](unsafe_from_address=kcc_addr_in)[unsafe_offset=0]
            fixed_root = controller_system and ac.apply_root_motion and kcc_ref.active
            if fixed_root:
                ac.actual_displacement = kcc_ref.actual_displacement
        if fixed_pass != 0 and not fixed_root:
            return
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        ref model = cache.models[m_idx]

        if ac.graph_id != 0:
            _bind_cached_graph(ac, cache, m_idx)
        elif ac.bound_graph_slot >= 0:
            ac.animator = Animator()
            ac.bound_graph_slot = -1
            ac.bound = False
            ac.has_prev_fixed_pose = False

        if sk.dirty_topology:
            sk.skeleton.ensure_topology(model)
            sk.dirty_topology = False

        if fixed_pass == 0:
            sk.skeleton.snapshot_prev_matrices()

        var configured = ac.animator.configured()
        var eff_dt = Float32(0.0)
        var direct_cidx = -1
        if configured:
            if ac.playing and isfinite(ac.speed) and ac.speed > Float32(0.0):
                eff_dt = dt * ac.speed
        else:
            if fixed_pass != 0 or ac.bound_graph_slot >= 0:
                return
            if ac.clip_index >= 0 and ac.clip_index < len(model.animations):
                direct_cidx = ac.clip_index
            elif ac.clip_name.byte_length() > 0 and len(model.animations) > 0:
                var target_lower = _ascii_lower(ac.clip_name)
                for ci in range(len(model.animations)):
                    if model.animations[ci].name == ac.clip_name or _ascii_lower(model.animations[ci].name) == target_lower:
                        direct_cidx = ci
                        break

        work_items.append(
            _AnimWorkItem(
                e,
                Int(sk_ptr),
                Int(ac_ptr),
                kcc_addr_in,
                m_idx,
                eff_dt,
                dt,
                fixed_root,
                fixed_pass,
                interp_alpha,
                direct_cidx,
                configured,
            )
        )

    var mm_mask = world.bit_for[MotionMatchingComponent]()
    if fixed_pass != 0:
        def _visit_fixed(
            e: Entity,
            sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
            ac_ptr: Pointer[AnimatorComponent, MutAnyOrigin],
            kcc_ptr: Pointer[CharacterControllerComponent, MutAnyOrigin],
        ) capturing:
            _gather_anim_entity(e, sk_ptr, ac_ptr, Int(kcc_ptr))

        _ = world.for_each3[SkeletonComponent, AnimatorComponent, CharacterControllerComponent, _visit_fixed](
            without_mask=mm_mask
        )
    else:
        def _visit_var(
            e: Entity,
            sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
            ac_ptr: Pointer[AnimatorComponent, MutAnyOrigin],
        ) capturing:
            var kcc_opt = world_ptr[unsafe_offset=0].get_ptr_mut[CharacterControllerComponent](e)
            _gather_anim_entity(e, sk_ptr, ac_ptr, Int(kcc_opt.value()) if kcc_opt else 0)

        _ = world.for_each2[SkeletonComponent, AnimatorComponent, _visit_var](without_mask=mm_mask)

    # Phase 2 (parallel over JobPool when enough animated rigs are active, else inline serial).
    var n_work = len(work_items)
    if n_work >= 8 and _pool_ptr[unsafe_offset=0].workers > 0:
        comptime _ANIM_ITEMS_PER_JOB: Int = 4
        var n_jobs = (n_work + _ANIM_ITEMS_PER_JOB - 1) // _ANIM_ITEMS_PER_JOB
        var shared = _AnimParallelShared(
            Int(Pointer(to=work_items)),
            Int(Pointer(to=cache.models)),
            n_work,
        )
        run_parallel_ctx(_pool_ptr[unsafe_offset=0], n_jobs, shared, _run_anim_parallel_job)
        _ = shared.item_count
    else:
        for k in range(n_work):
            _eval_anim_work_item(work_items[k], cache.models)

    # Phase 3 (serial, deterministic entity order): emit AnimEvents & apply root motion.
    for k in range(n_work):
        ref item = work_items[k]
        if not item.configured or (item.fixed_root and item.fixed_pass == 0):
            continue
        ref ac = Pointer[AnimatorComponent, MutAnyOrigin](unsafe_from_address=item.ac_addr)[unsafe_offset=0]
        if ev_opt:
            ref ev_res = ev_opt.value()[unsafe_offset=0].events
            for ei in range(len(ac.animator.events)):
                _ = ev_res.send(AnimEventRecord(item.entity, ac.animator.events[ei]))
        if item.fixed_pass != 0:
            var rag = world.get_ptr[RagdollComponent](item.entity)
            if item.kcc_addr != 0 and (not rag or rag.value()[].state_machine.state == RAGDOLL_SM_ANIMATED):
                ref kcc_c = Pointer[CharacterControllerComponent, MutAnyOrigin](unsafe_from_address=item.kcc_addr)[unsafe_offset=0]
                kcc_c.root_motion_local = ac.animator.root_delta
                kcc_c.root_motion_yaw = ac.animator.root_yaw_delta
        elif ac.apply_root_motion:
            var lt_opt = world.get_ptr_mut[LocalTransform](item.entity)
            if lt_opt:
                ref lt = lt_opt.value()[unsafe_offset=0]
                lt.translation = lt.translation + lt.rotation.rotate(ac.animator.root_delta)
                if abs(ac.animator.root_yaw_delta) > Float32(1.0e-6):
                    var dq = angle_axis(ac.animator.root_yaw_delta, Vec3(0.0, 1.0, 0.0))
                    lt.rotation = (dq * lt.rotation).normalized()

    if fixed_pass != 0:
        return

    # Skeleton-only entities (no AnimatorComponent)
    def _visit_skel_only(_e: Entity, sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin]) capturing:
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(cache.models[m_idx])
        ref model = cache.models[m_idx]
        sk.skeleton.snapshot_prev_matrices()
        if sk.dirty_topology:
            sk.skeleton.ensure_topology(model)
            sk.dirty_topology = False
        sk.skeleton.update_matrices(model)

    _ = world.for_each1[SkeletonComponent, _visit_skel_only](without_mask=anim_mask)


def _sys_anim_neural_motion(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Evaluate `NeuralInbetweenComponent` poses (or graceful `Inertializer` fallback) into skeletons."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)

    def _visit_nm(
        e: Entity,
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
        nm_ptr: Pointer[NeuralInbetweenComponent, MutAnyOrigin],
    ) capturing:
        ref sk = sk_ptr[unsafe_offset=0]
        ref nm = nm_ptr[unsafe_offset=0]
        if not nm.enabled:
            return
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        ref model = cache.models[m_idx]
        if sk.dirty_topology:
            sk.skeleton.ensure_topology(model)
            sk.dirty_topology = False

        nm.resolve_joint_map(model, sk.model_id)

        var fallback_pose = Pose()
        var ac_opt = world_ptr[unsafe_offset=0].get_ptr_mut[AnimatorComponent](e)
        if ac_opt and ac_opt.value()[unsafe_offset=0].animator.pose.count() == len(model.nodes):
            fallback_pose = ac_opt.value()[unsafe_offset=0].animator.pose.copy()
        else:
            fallback_pose.rest(model)

        var out_pose = fallback_pose.copy()
        var contacts, used_neural = nm.evaluate_with_fallback(
            dt,
            fallback_pose,
            fallback_pose,
            nm.joint_to_node,
            out_pose,
        )
        sk.skeleton.apply_pose(out_pose, model)
        sk.skeleton.update_matrices(model)
        if ac_opt:
            ref ac = ac_opt.value()[unsafe_offset=0]
            ac.animator.pose.assign(out_pose)
            if used_neural:
                var stance = nm.foot_stance_mask(contacts)
                ac.foot_in_stance = stance^

    _ = world.for_each2[SkeletonComponent, NeuralInbetweenComponent, _visit_nm]()


def _sys_anim_foot_plant(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    var phys_opt = resources.get_ptr[PhysicsWorld]()
    if not cache_opt or not phys_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]
    ref physics = phys_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)

    def _visit_fp(
        e: Entity,
        ac_ptr: Pointer[AnimatorComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref ac = ac_ptr[unsafe_offset=0]
        if not ac.enable_foot_plant or len(ac.foot_plant.legs) == 0:
            return
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(cache.models[m_idx])
        ref w_ro = world_ptr[unsafe_offset=0]
        var rag = w_ro.get_ptr[RagdollComponent](e)
        if rag and rag.value()[].state_machine.state != RAGDOLL_SM_ANIMATED:
            ac.foot_plant.reset()
            return
        var pac = w_ro.get_ptr[PhysicalAnimComponent](e)
        if pac and pac.value()[unsafe_offset=0].enabled and pac.value()[unsafe_offset=0].animator.state != PA_IDLE:
            ac.foot_plant.reset()
            return
        var placement = _placement_from_world(w_ro, e)
        var nm_opt = w_ro.get_ptr[NeuralInbetweenComponent](e)
        if nm_opt and nm_opt.value()[unsafe_offset=0].enabled and nm_opt.value()[unsafe_offset=0].last_used_neural:
            ref nm = nm_opt.value()[unsafe_offset=0]
            var neural_stance = nm.foot_stance_mask(nm.last_contacts)
            ac.foot_in_stance = neural_stance.copy()
            _ = solve_foot_plant_world(
                ac.foot_plant,
                physics,
                sk.skeleton,
                cache.models[m_idx],
                placement,
                neural_stance,
                dt,
                ignore_body_id=ac.ignore_body_id,
            )
            return
        _ = solve_foot_plant_world(
            ac.foot_plant,
            physics,
            sk.skeleton,
            cache.models[m_idx],
            placement,
            ac.foot_in_stance,
            dt,
            ignore_body_id=ac.ignore_body_id,
        )

    _ = world.for_each2[AnimatorComponent, SkeletonComponent, _visit_fp]()


def _sys_anim_ragdoll_cleanup(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
    var sync_opt = resources.get_ptr_mut[AnimSyncStateResource]()
    if not phys_opt or not sync_opt:
        return
    ref physics = phys_opt.value()[unsafe_offset=0]
    ref sync = sync_opt.value()[unsafe_offset=0]

    var keep_rags = List[_TrackedRagdollSync]()
    for i in range(len(sync.tracked_ragdolls)):
        var rec = sync.tracked_ragdolls[i]
        var e = Entity.from_bits(rec.entity_bits)
        var rc_opt = world.get_ptr[RagdollComponent](e)
        var pac_opt = world.get_ptr[PhysicalAnimComponent](e)
        var alive_rag = (
            world.is_alive(e)
            and world.has[SkeletonComponent](e)
            and (
                (Bool(rc_opt) and rc_opt.value()[unsafe_offset=0].state_machine.world_ragdoll_slot == rec.slot)
                or (Bool(pac_opt) and pac_opt.value()[unsafe_offset=0].animator.rsm.world_ragdoll_slot == rec.slot)
            )
        )
        if not alive_rag:
            if rec.slot >= 0 and rec.slot < len(physics.ragdolls):
                physics.set_ragdoll_active(rec.slot, False)
        else:
            keep_rags.append(rec)
    sync.tracked_ragdolls = keep_rags^


def _sys_anim_ragdoll_pd_fixed(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Pushes fresh ragdoll & physical-animation PD motor targets into `PhysicsWorld` in
    `STAGE_FIXED_UPDATE` strictly BEFORE `flint.physics.fixed_step` (`PhysicsWorld.step`) so
    active PD motors never lag by a full frame."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not phys_opt or not cache_opt:
        return
    ref physics = phys_opt.value()[unsafe_offset=0]
    ref cache = cache_opt.value()[unsafe_offset=0]
    var sync_opt = resources.get_ptr_mut[AnimSyncStateResource]()

    var dt = Float32(1.0 / 60.0)
    var fx_opt = resources.get_ptr[FixedTime]()
    if fx_opt:
        dt = max(Float32(1.0e-5), fx_opt.value()[unsafe_offset=0].dt)

    # 1. RagdollComponent active PD target push
    def _visit_rag_pd(
        e: Entity,
        rc_ptr: Pointer[RagdollComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref rc = rc_ptr[unsafe_offset=0]
        if len(rc.state_machine.ragdoll.limbs) == 0:
            return
        if rc.state_machine.state != RAGDOLL_SM_ACTIVE_PD and rc.state_machine.state != RAGDOLL_SM_LIMP:
            return
        var m_idx = cache.find_model(sk_ptr[unsafe_offset=0].model_id)
        if m_idx < 0:
            return
        ref model = cache.models[m_idx]
        if rc.state_machine.world_ragdoll_slot < 0 or rc.state_machine._world_dirty:
            _ = rc.state_machine.attach_to_world(physics)
        physics.set_ragdoll_active(rc.state_machine.world_ragdoll_slot, True)
        if sync_opt and rc.state_machine.world_ragdoll_slot >= 0:
            sync_opt.value()[unsafe_offset=0].record_ragdoll(e, rc.state_machine.world_ragdoll_slot)
        if rc.state_machine.state == RAGDOLL_SM_ACTIVE_PD:
            ref w_ro = world_ptr[unsafe_offset=0]
            var anim_pose = Pose()
            var ac_opt = w_ro.get_ptr[AnimatorComponent](e)
            if ac_opt and ac_opt.value()[unsafe_offset=0].animator.pose.count() == len(model.nodes):
                anim_pose = ac_opt.value()[unsafe_offset=0].animator.pose.copy()
            else:
                anim_pose.rest(model)
            var placement = _placement_from_world(w_ro, e)
            var nm_opt = w_ro.get_ptr[NeuralInbetweenComponent](e)
            if nm_opt and nm_opt.value()[unsafe_offset=0].enabled:
                ref nm = nm_opt.value()[unsafe_offset=0]
                if nm.last_used_neural and len(nm.last_mb_pose) > 0:
                    nm.drive_active_pd_ragdoll(
                        rc.state_machine.ragdoll,
                        nm.last_mb_pose,
                        anim_pose,
                        nm.joint_to_node,
                        placement.yaw * DEG,
                    )
                if nm.last_out_pose.count() == len(model.nodes):
                    anim_pose = nm.last_out_pose.copy()
            rc.state_machine.ragdoll.set_target_pose(anim_pose, placement.yaw * DEG)
            var targets = List[Quat](capacity=len(rc.state_machine.ragdoll.states))
            for k in range(len(rc.state_machine.ragdoll.states)):
                targets.append(rc.state_machine.ragdoll.states[k].target_local_rot)
            physics.set_ragdoll_targets(
                rc.state_machine.world_ragdoll_slot,
                targets,
                rc.state_machine.ragdoll.target_root_world_rot,
                rc.state_machine.ragdoll.motor_scale,
                False,
            )

    _ = world.for_each2[RagdollComponent, SkeletonComponent, _visit_rag_pd]()

    # 2. PhysicalAnimComponent pre-physics PD / world-target push (#050: single evaluation per frame!)
    def _visit_pa_pd(
        e: Entity,
        pac_ptr: Pointer[PhysicalAnimComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref pac = pac_ptr[unsafe_offset=0]
        if not pac.enabled or pac.animator.limb_count() == 0:
            return
        var m_idx = cache.find_model(sk_ptr[unsafe_offset=0].model_id)
        if m_idx < 0:
            return
        ref model = cache.models[m_idx]
        ref w_ro = world_ptr[unsafe_offset=0]
        var anim_pose = Pose()
        var ac_opt = w_ro.get_ptr[AnimatorComponent](e)
        if ac_opt and ac_opt.value()[unsafe_offset=0].animator.pose.count() == len(model.nodes):
            anim_pose = ac_opt.value()[unsafe_offset=0].animator.pose.copy()
        else:
            anim_pose.rest(model)
        if anim_pose.count() != len(model.nodes):
            return
        var placement = _placement_from_world(w_ro, e)
        var slot = pac.animator.push_world_targets(physics, placement, model, anim_pose, dt)
        if sync_opt and slot >= 0:
            sync_opt.value()[unsafe_offset=0].record_ragdoll(e, slot)

    _ = world.for_each2[PhysicalAnimComponent, SkeletonComponent, _visit_pa_pd]()


def _sys_anim_ragdoll(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
    if not phys_opt:
        return
    ref physics = phys_opt.value()[unsafe_offset=0]

    var sync_opt = resources.get_ptr_mut[AnimSyncStateResource]()

    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)

    def _visit_rag(
        e: Entity,
        rc_ptr: Pointer[RagdollComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref rc = rc_ptr[unsafe_offset=0]
        ref sk = sk_ptr[unsafe_offset=0]
        if len(rc.state_machine.ragdoll.limbs) == 0:
            return
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        ref model = cache.models[m_idx]
        ref w_ro = world_ptr[unsafe_offset=0]

        var anim_pose = Pose()
        var ac_opt = w_ro.get_ptr[AnimatorComponent](e)
        if ac_opt:
            anim_pose = ac_opt.value()[unsafe_offset=0].animator.pose.copy()
        else:
            anim_pose.rest(model)

        var placement = _placement_from_world(w_ro, e)
        var nm_opt = w_ro.get_ptr[NeuralInbetweenComponent](e)
        if nm_opt and nm_opt.value()[unsafe_offset=0].enabled:
            ref nm = nm_opt.value()[unsafe_offset=0]
            if nm.last_used_neural and len(nm.last_mb_pose) > 0:
                nm.drive_active_pd_ragdoll(
                    rc.state_machine.ragdoll,
                    nm.last_mb_pose,
                    anim_pose,
                    nm.joint_to_node,
                    placement.yaw * DEG,
                )
            if nm.last_out_pose.count() == len(model.nodes):
                anim_pose = nm.last_out_pose.copy()
        # CRITICAL: step_world=False because PhysicsPlugin already stepped PhysicsWorld in STAGE_FIXED_UPDATE!
        rc.state_machine.update_world(
            physics,
            sk.skeleton,
            placement,
            model,
            anim_pose,
            dt,
            auto_recover=rc.auto_recover,
            step_world=False,
            snapshot_previous=False,
        )
        if sync_opt and rc.state_machine.world_ragdoll_slot >= 0:
            sync_opt.value()[unsafe_offset=0].record_ragdoll(
                e, rc.state_machine.world_ragdoll_slot
            )
        if rc.pelvis_syncs_transform and rc.state_machine.state != RAGDOLL_SM_ANIMATED:
            var lt_opt = w_ro.get_ptr_mut[LocalTransform](e)
            if lt_opt:
                lt_opt.value()[unsafe_offset=0].translation = placement.position
                lt_opt.value()[unsafe_offset=0].rotation = placement.world_yaw_quat()

    _ = world.for_each2[RagdollComponent, SkeletonComponent, _visit_rag]()


def _sys_anim_physical_anim(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Drives entities with `PhysicalAnimComponent` + `SkeletonComponent` exclusively through
    `PhysicsWorld` two-way ragdoll hosting (`PhysicalAnimator.update_world`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
    if not phys_opt:
        return
    ref physics = phys_opt.value()[unsafe_offset=0]
    var sync_opt = resources.get_ptr_mut[AnimSyncStateResource]()
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)

    def _visit_pa(
        e: Entity,
        pac_ptr: Pointer[PhysicalAnimComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref pac = pac_ptr[unsafe_offset=0]
        ref sk = sk_ptr[unsafe_offset=0]
        if not pac.enabled or pac.animator.limb_count() == 0:
            return
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        ref model = cache.models[m_idx]
        ref w_ro = world_ptr[unsafe_offset=0]

        var anim_pose = Pose()
        var ac_opt = w_ro.get_ptr[AnimatorComponent](e)
        if ac_opt:
            anim_pose = ac_opt.value()[unsafe_offset=0].animator.pose.copy()
        else:
            anim_pose.rest(model)

        var placement = _placement_from_world(w_ro, e)
        pac.animator.readback_and_blend(
            physics,
            sk.skeleton,
            placement,
            model,
            anim_pose,
            dt,
        )
        if sync_opt and pac.animator.rsm.world_ragdoll_slot >= 0:
            sync_opt.value()[unsafe_offset=0].record_ragdoll(
                e, pac.animator.rsm.world_ragdoll_slot
            )
        if pac.pelvis_syncs_transform and pac.animator.state != PA_IDLE:
            var lt_opt = w_ro.get_ptr_mut[LocalTransform](e)
            if lt_opt:
                lt_opt.value()[unsafe_offset=0].translation = placement.position
                lt_opt.value()[unsafe_offset=0].rotation = placement.world_yaw_quat()

    _ = world.for_each2[PhysicalAnimComponent, SkeletonComponent, _visit_pa]()


@fieldwise_init
struct _MmWorkItem(Copyable, ImplicitlyCopyable, Movable):
    var mm_addr: Int
    var sk_addr: Int
    var ac_addr: Int
    var lt_addr: Int
    var kcc_addr: Int
    var m_idx: Int
    var ignore_bid: Int
    var dt: Float32
    var phys_addr: Int
    var root_pos: Vec3
    var root_rot: Quat
    var out_ok: Bool
    var out_pos: Vec3
    var out_rot: Quat


@fieldwise_init
struct _MmParallelShared(Copyable, ImplicitlyCopyable, Movable):
    var items_addr: Int
    var models_addr: Int
    var item_count: Int
    var items_per_job: Int


def _eval_mm_work_item(mut item: _MmWorkItem, models: List[NativeModel]):
    ref mm = Pointer[MotionMatchingComponent, MutAnyOrigin](unsafe_from_address=item.mm_addr)[unsafe_offset=0]
    ref sk = Pointer[SkeletonComponent, MutAnyOrigin](unsafe_from_address=item.sk_addr)[unsafe_offset=0]
    ref model = models[item.m_idx]
    var lmm_res = mm.step_mm_controller(
        sk.skeleton,
        model,
        item.dt,
        item.root_pos,
        item.root_rot,
        item.kcc_addr,
        item.phys_addr,
        item.ignore_bid,
    )
    if item.ac_addr != 0:
        ref ac_mm = Pointer[AnimatorComponent, MutAnyOrigin](unsafe_from_address=item.ac_addr)[unsafe_offset=0]
        if len(ac_mm.foot_in_stance) < 2:
            ac_mm.foot_in_stance = [mm.last_contacts[0], mm.last_contacts[1]]
        else:
            ac_mm.foot_in_stance[0] = mm.last_contacts[0]
            ac_mm.foot_in_stance[1] = mm.last_contacts[1]
        # Blend & advance upper-body / masked / additive Animator.layers cleanly on top of MmController (#047/#048)
        if ac_mm.animator.configured() and len(ac_mm.animator.graph.layers) > 0:
            var layer_dt = (
                item.dt * ac_mm.speed
                if (ac_mm.playing and isfinite(ac_mm.speed) and ac_mm.speed > Float32(0.0))
                else Float32(0.0)
            )
            ac_mm.animator.apply_layers_to_skeleton(
                sk.skeleton, model, item.m_idx, layer_dt, advance_layers=True
            )
    item.out_ok = lmm_res[0]
    item.out_pos = lmm_res[1]
    item.out_rot = lmm_res[2]


def _run_mm_parallel_job(shared_addr: Int, job_idx: Int):
    ref shared = Pointer[_MmParallelShared, ImmutAnyOrigin](unsafe_from_address=shared_addr)[unsafe_offset=0]
    ref items = Pointer[List[_MmWorkItem], MutAnyOrigin](unsafe_from_address=shared.items_addr)[unsafe_offset=0]
    ref models = Pointer[List[NativeModel], ImmutAnyOrigin](unsafe_from_address=shared.models_addr)[unsafe_offset=0]
    var first = job_idx * shared.items_per_job
    var end = min(shared.item_count, first + shared.items_per_job)
    for k in range(first, end):
        _eval_mm_work_item(items[k], models)


def _sys_anim_motion_matching(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Unified one-path `MmController`/`MmDatabase` (`MM_BACKEND_MM_DB`/`MM_BACKEND_LMM`) motion
    matching system (#048) with parallel `JobPool` dispatch, KCC clamping, terrain-raycast foot
    locking, spatial stride warping, and upper-body `Animator.apply_layers_to_skeleton`."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)
    var phys_opt = resources.get_ptr[PhysicsWorld]()
    var phys_addr = Int(phys_opt.value()) if phys_opt else 0

    var work_items = List[_MmWorkItem]()

    # Phase 1 (serial): gather enabled MmController entities, ensure topology, snapshot prev mats, bind upper-body layers.
    def _visit_mm(
        e: Entity,
        mm_ptr: Pointer[MotionMatchingComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref mm = mm_ptr[unsafe_offset=0]
        if not mm.enabled or not mm.has_mm_controller():
            return
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        ref model = cache.models[m_idx]
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(model)
            sk.dirty_topology = False
        elif sk.dirty_topology:
            sk.skeleton.ensure_topology(model)
            sk.dirty_topology = False
        sk.skeleton.snapshot_prev_matrices()

        ref w_ro = world_ptr[unsafe_offset=0]
        var root_pos = Vec3()
        var root_rot = Quat.identity()
        var lt_opt = w_ro.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            root_pos = lt_opt.value()[unsafe_offset=0].translation
            root_rot = lt_opt.value()[unsafe_offset=0].rotation.normalized()

        var ac_opt = w_ro.get_ptr_mut[AnimatorComponent](e)
        var ignore_bid = -1
        if ac_opt:
            ref ac = ac_opt.value()[unsafe_offset=0]
            ignore_bid = ac.ignore_body_id
            if ac.graph_id != 0:
                _bind_cached_graph(ac, cache, m_idx)

        var kcc_addr = 0
        if mm.clamp_to_kcc:
            var kcc_opt = w_ro.get_ptr[CharacterControllerComponent](e)
            if kcc_opt and kcc_opt.value()[unsafe_offset=0].active:
                kcc_addr = Int(Pointer(to=kcc_opt.value()[unsafe_offset=0].controller))

        work_items.append(
            _MmWorkItem(
                Int(mm_ptr),
                Int(sk_ptr),
                Int(ac_opt.value()) if ac_opt else 0,
                Int(lt_opt.value()) if (lt_opt and not mm.clamp_to_kcc) else 0,
                kcc_addr,
                m_idx,
                ignore_bid,
                dt,
                phys_addr,
                root_pos,
                root_rot,
                False,
                Vec3(),
                Quat.identity(),
            )
        )

    _ = world.for_each2[MotionMatchingComponent, SkeletonComponent, _visit_mm]()

    # Phase 2 (parallel over JobPool when multiple MM characters are active and pool is ready, else serial).
    var n_work = len(work_items)
    if n_work >= 2 and Int(_pool_ptr) != 0 and _pool_ptr[unsafe_offset=0].ready():
        var workers = max(1, _pool_ptr[unsafe_offset=0].workers)
        var per_job = max(1, (n_work + workers - 1) // workers)
        var n_jobs = (n_work + per_job - 1) // per_job
        var shared = _MmParallelShared(
            Int(Pointer(to=work_items)),
            Int(Pointer(to=cache.models)),
            n_work,
            per_job,
        )
        run_parallel_ctx(_pool_ptr[unsafe_offset=0], n_jobs, shared, _run_mm_parallel_job)
        _ = shared.item_count
    else:
        for k in range(n_work):
            _eval_mm_work_item(work_items[k], cache.models)

    # Phase 3 (serial deterministic writeback): update non-KCC-clamped LocalTransform root motion.
    for k in range(n_work):
        ref item = work_items[k]
        if item.out_ok and item.lt_addr != 0:
            ref lt = Pointer[LocalTransform, MutAnyOrigin](unsafe_from_address=item.lt_addr)[unsafe_offset=0]
            lt.translation = item.out_pos
            lt.rotation = item.out_rot.normalized()
    _ = len(work_items)


def _sys_anim_specialized_ik(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Evaluates `TwoHandGripComponent`, `FourBarLinkageComponent`, and `DigitigradeLegComponent`."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)

    var sync_opt = resources.get_ptr_mut[AnimSyncStateResource]()
    var fallback_solver = FullBodyIkSolver(0)

    def _visit_grip(
        e: Entity,
        g_ptr: Pointer[TwoHandGripComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref g = g_ptr[unsafe_offset=0]
        if not g.enabled or g.weight <= Float32(1.0e-4):
            return
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(cache.models[m_idx])
        var dom_pos = sk.skeleton.global_position(g.dominant_hand_node) if g.dominant_hand_node >= 0 else Vec3()
        var dom_rot = sk.skeleton.global_rotation(g.dominant_hand_node) if g.dominant_hand_node >= 0 else Quat.identity()
        var has_pole = g.off_elbow_pole.length_squared() > Float32(1.0e-8)
        var fbik_opt = world_ptr[unsafe_offset=0].get_ptr_mut[FullBodyIkComponent](e)
        var rig_opt = world_ptr[unsafe_offset=0].get_ptr_mut[RigComponent](e)
        if fbik_opt:
            ref fbik = fbik_opt.value()[unsafe_offset=0]
            if len(fbik.solver.joint_limits) == 0 and rig_opt and len(rig_opt.value()[unsafe_offset=0].joint_limits) > 0:
                ref rlim = rig_opt.value()[unsafe_offset=0].joint_limits
                fbik.solver._prepared_nodes = 0
                for li in range(len(rlim)):
                    fbik.solver.add_joint_limit(rlim[li])
            _ = solve_two_hand_grip_skeleton(
                fbik.solver,
                sk.skeleton,
                cache.models[m_idx],
                g.dominant_hand_node,
                g.off_hand_node,
                dom_pos,
                dom_rot,
                Vec3(),
                g.foregrip_local_offset,
                g.off_shoulder_node,
                max_iters=max(20, fbik.max_iters),
                dominant_chain_root=g.dominant_chain_root,
                off_shoulder_node=g.off_shoulder_node,
                foregrip_local_rot=g.foregrip_local_rot,
                off_elbow_pole=g.off_elbow_pole,
                has_off_pole=has_pole,
                weight=g.weight,
            )
        elif rig_opt and len(rig_opt.value()[unsafe_offset=0].joint_limits) > 0:
            ref rc = rig_opt.value()[unsafe_offset=0]
            rc.sync_grip_solver()
            _ = solve_two_hand_grip_skeleton(
                rc.grip_solver,
                sk.skeleton,
                cache.models[m_idx],
                g.dominant_hand_node,
                g.off_hand_node,
                dom_pos,
                dom_rot,
                Vec3(),
                g.foregrip_local_offset,
                g.off_shoulder_node,
                dominant_chain_root=g.dominant_chain_root,
                off_shoulder_node=g.off_shoulder_node,
                foregrip_local_rot=g.foregrip_local_rot,
                off_elbow_pole=g.off_elbow_pole,
                has_off_pole=has_pole,
                weight=g.weight,
            )
        elif sync_opt:
            _ = solve_two_hand_grip_skeleton(
                sync_opt.value()[unsafe_offset=0].grip_solver,
                sk.skeleton,
                cache.models[m_idx],
                g.dominant_hand_node,
                g.off_hand_node,
                dom_pos,
                dom_rot,
                Vec3(),
                g.foregrip_local_offset,
                g.off_shoulder_node,
                dominant_chain_root=g.dominant_chain_root,
                off_shoulder_node=g.off_shoulder_node,
                foregrip_local_rot=g.foregrip_local_rot,
                off_elbow_pole=g.off_elbow_pole,
                has_off_pole=has_pole,
                weight=g.weight,
            )
        else:
            _ = solve_two_hand_grip_skeleton(
                fallback_solver,
                sk.skeleton,
                cache.models[m_idx],
                g.dominant_hand_node,
                g.off_hand_node,
                dom_pos,
                dom_rot,
                Vec3(),
                g.foregrip_local_offset,
                g.off_shoulder_node,
                dominant_chain_root=g.dominant_chain_root,
                off_shoulder_node=g.off_shoulder_node,
                foregrip_local_rot=g.foregrip_local_rot,
                off_elbow_pole=g.off_elbow_pole,
                has_off_pole=has_pole,
                weight=g.weight,
            )

    _ = world.for_each2[TwoHandGripComponent, SkeletonComponent, _visit_grip]()

    def _visit_fb(
        _e: Entity,
        f_ptr: Pointer[FourBarLinkageComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref f = f_ptr[unsafe_offset=0]
        if not f.enabled:
            return
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(cache.models[m_idx])
        _ = f.driver.apply_to_skeleton(sk.skeleton, cache.models[m_idx], f.crank_angle)

    _ = world.for_each2[FourBarLinkageComponent, SkeletonComponent, _visit_fb]()

    def _visit_dig(
        e: Entity,
        d_ptr: Pointer[DigitigradeLegComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref d = d_ptr[unsafe_offset=0]
        if not d.enabled or len(d.legs) == 0:
            return
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(cache.models[m_idx])
        var placement = _placement_from_world(world_ptr[unsafe_offset=0], e)
        for li in range(len(d.legs)):
            var st = d.in_stance[li] if li < len(d.in_stance) else True
            d.legs[li].apply_to_skeleton(
                sk.skeleton,
                cache.models[m_idx],
                placement,
                st,
                d.ground_y,
                Vec3(0.0, 1.0, 0.0),
                dt,
            )

    _ = world.for_each2[DigitigradeLegComponent, SkeletonComponent, _visit_dig]()


def _sys_anim_full_body_ik(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Evaluates `FullBodyIkComponent` effectors via `FullBodyIkSolver` directly on `SkeletonInstance`:
    - Any effector with non-empty `chain_name` (or matching a dedicated chain in `fbik.solver.chains`)
      dispatches directly through `fbik.solver.solve_chain(...)` (`FRIG_IK_TWO_BONE`/`FRIG_IK_FABRIK`/`FRIG_IK_SDLS`).
    - All other effectors continue through coupled full-body SDLS (`fbik.solver.solve(...)`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]
    var sdls_scratch = List[IkEffectorTarget](capacity=8)

    def _visit_fbik(
        _e: Entity,
        ik_ptr: Pointer[FullBodyIkComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref fbik = ik_ptr[unsafe_offset=0]
        if not fbik.enabled or len(fbik.effectors) == 0:
            return
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(cache.models[m_idx])

        # Fast path when no chains are registered on the solver
        if len(fbik.solver.chains) == 0:
            fbik.last_result = fbik.solver.solve(
                sk.skeleton, cache.models[m_idx], fbik.effectors, fbik.max_iters, fbik.tol
            )
            fbik.solves_executed += 1
            return

        var has_chain_dispatch = False
        var ne = len(fbik.effectors)
        for ei in range(ne):
            if fbik.solver.find_chain_for_effector(fbik.effectors[ei]) >= 0:
                has_chain_dispatch = True
                break

        if not has_chain_dispatch:
            fbik.last_result = fbik.solver.solve(
                sk.skeleton, cache.models[m_idx], fbik.effectors, fbik.max_iters, fbik.tol
            )
            fbik.solves_executed += 1
            return

        # Partition: run coupled full-body SDLS on unnamed/non-chain effectors first (updating pelvis/spine),
        # then dispatch named/matched chain effectors directly via `fbik.solver.solve_chain(...)`.
        sdls_scratch.clear()
        for ei in range(ne):
            if fbik.solver.find_chain_for_effector(fbik.effectors[ei]) < 0:
                sdls_scratch.append(fbik.effectors[ei].copy())

        var all_conv = True
        var max_iters_used = 0
        var max_pos_err = Float32(0.0)
        var max_rot_err = Float32(0.0)
        var pelvis_delta = Vec3()
        if len(sdls_scratch) > 0:
            var r_sdls = fbik.solver.solve(
                sk.skeleton, cache.models[m_idx], sdls_scratch, fbik.max_iters, fbik.tol
            )
            all_conv = all_conv and r_sdls.converged
            max_iters_used = max(max_iters_used, r_sdls.iterations)
            max_pos_err = max(max_pos_err, r_sdls.max_pos_err_m)
            max_rot_err = max(max_rot_err, r_sdls.max_rot_err_rad)
            pelvis_delta = r_sdls.pelvis_delta

        for ei in range(ne):
            var c_idx = fbik.solver.find_chain_for_effector(fbik.effectors[ei])
            if c_idx < 0:
                continue
            if fbik.effectors[ei].pos_weight <= Float32(0.0):
                continue
            var tgt_p = fbik.effectors[ei].target_pos
            var r_ch = fbik.solver.solve_chain(
                sk.skeleton, cache.models[m_idx], c_idx, tgt_p, fbik.max_iters, fbik.tol
            )
            fbik.chain_solves_executed += 1
            all_conv = all_conv and r_ch.converged
            max_iters_used = max(max_iters_used, r_ch.iterations)
            max_pos_err = max(max_pos_err, r_ch.max_pos_err_m)
            max_rot_err = max(max_rot_err, r_ch.max_rot_err_rad)

        fbik.last_result = FullBodyIkResult(
            converged=all_conv,
            iterations=max_iters_used,
            max_pos_err_m=max_pos_err,
            max_rot_err_rad=max_rot_err,
            com_pos=fbik.solver.compute_com(sk.skeleton),
            pelvis_delta=pelvis_delta,
        )
        fbik.solves_executed += 1

    _ = world.for_each2[FullBodyIkComponent, SkeletonComponent, _visit_fbik]()


def _sys_anim_post_ik_deformation(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Post-IK deformation stage executing:
    1. Auto-binding `AssetManifest.rbf_drivers` / `correctives` / helper joints from `AnimAssetCache`.
    2. `HelperJoints -> RbfPoseDriver -> Correctives` (`PostIkDeformationComponent`), syncing
       per-channel corrective weight arrays (`morph_channel_indices`, `morph_channel_weights`,
       scalar `morph_weight`) and writing all active channels to `skel.pose.morphs`.
    3. `FacialRigComponent` hybrid jaw/eye bone & additive `skel.pose.morphs` sync
       (never clobbering post-IK morphs and never mutating shared `AnimAssetCache.models`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    ref cmds = cmds_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]

    def _visit_def(
        _e: Entity,
        dc_ptr: Pointer[PostIkDeformationComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref dc = dc_ptr[unsafe_offset=0]
        if not dc.enabled:
            return
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(cache.models[m_idx])
        var mf_idx = cache.find_manifest(sk.model_id)
        if mf_idx >= 0:
            var mf_ver = cache.manifest_versions[mf_idx]
            if dc.bound_manifest_model_id != sk.model_id or dc.bound_manifest_version != mf_ver:
                _ = dc.stack.bind_manifest(cache.models[m_idx], m_idx + mf_ver * 65536, cache.manifests[mf_idx])
                dc.bound_manifest_model_id = sk.model_id
                dc.bound_manifest_version = mf_ver
        dc.stack.apply_to_skeleton(sk.skeleton, cache.models[m_idx])
        dc.sync_channel_outputs()

    _ = world.for_each2[PostIkDeformationComponent, SkeletonComponent, _visit_def]()

    # Auto-bind & attach `PostIkDeformationComponent` for SkeletonComponents whose registered
    # `AssetManifest` declares `rbf_drivers` or `correctives` (#046)
    if len(cache.manifests) > 0:
        def _visit_skel_manifest(
            e: Entity,
            sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
        ) capturing:
            ref w_ro = world_ptr[unsafe_offset=0]
            if w_ro.has[PostIkDeformationComponent](e):
                return
            ref sk = sk_ptr[unsafe_offset=0]
            var mf_idx = cache.find_manifest(sk.model_id)
            if mf_idx < 0:
                return
            ref mf = cache.manifests[mf_idx]
            if len(mf.rbf_drivers) == 0 and len(mf.correctives) == 0 and len(mf.skeleton) == 0:
                return
            var m_idx = cache.find_model(sk.model_id)
            if m_idx < 0:
                return
            var mf_ver = cache.manifest_versions[mf_idx]
            var dc = PostIkDeformationComponent()
            var bound_cnt = dc.stack.bind_manifest(cache.models[m_idx], m_idx + mf_ver * 65536, mf)
            if bound_cnt > 0:
                dc.bound_manifest_model_id = sk.model_id
                dc.bound_manifest_version = mf_ver
                dc.stack.apply_to_skeleton(sk.skeleton, cache.models[m_idx])
                dc.sync_channel_outputs()
                cmds.insert[PostIkDeformationComponent](0, e, dc^)

        _ = world.for_each1[SkeletonComponent, _visit_skel_manifest]()

    def _visit_fac(
        _e: Entity,
        fp_ptr: Pointer[FacialRigComponent, MutAnyOrigin],
        sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    ) capturing:
        ref fac = fp_ptr[unsafe_offset=0]
        ref sk = sk_ptr[unsafe_offset=0]
        var m_idx = cache.find_model(sk.model_id)
        if m_idx < 0:
            return
        if sk.skeleton.node_count == 0:
            sk.skeleton.reset_to_rest(cache.models[m_idx])
        fac.apply_to_skeleton(sk.skeleton, cache.models[m_idx], additive=True)

    _ = world.for_each2[FacialRigComponent, SkeletonComponent, _visit_fac]()


def _manifest_has_spring_bones(mf: AssetManifest) -> Bool:
    for i in range(len(mf.skeleton)):
        if mf.skeleton[i].spring:
            return True
    return False


def _bone_ancestor_depth(parents: List[Int], node_idx: Int) -> Int:
    var d = 0
    var cur = parents[node_idx] if (node_idx >= 0 and node_idx < len(parents)) else -1
    var guard = 0
    while cur >= 0 and cur < len(parents) and guard < 128:
        d += 1
        cur = parents[cur]
        guard += 1
    return d


def _sys_anim_secondary_motion(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    ref cmds = cmds_ptr[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)

    var cache_opt = resources.get_ptr[AnimAssetCache]()

    def _visit_sm(e: Entity, sm_ptr: Pointer[SecondaryMotionComponent, MutAnyOrigin]) capturing:
        ref sm = sm_ptr[unsafe_offset=0]
        if not sm.enabled:
            return
        ref w_ro = world_ptr[unsafe_offset=0]
        var sk_opt = w_ro.get_ptr_mut[SkeletonComponent](e)
        var m_idx = -1
        if sk_opt and cache_opt:
            ref sk = sk_opt.value()[unsafe_offset=0]
            ref cache = cache_opt.value()[unsafe_offset=0]
            m_idx = cache.find_model(sk.model_id)
            if m_idx >= 0:
                if sk.skeleton.node_count == 0:
                    sk.skeleton.reset_to_rest(cache.models[m_idx])
                sk.skeleton.ensure_topology(cache.models[m_idx])
                if sm.auto_bind_manifest:
                    var mf_idx = cache.find_manifest(sk.model_id)
                    if mf_idx >= 0:
                        var mf_ver = cache.manifest_versions[mf_idx]
                        if sm.bound_manifest_model_id != sk.model_id or sm.bound_manifest_version != mf_ver:
                            ref mf = cache.manifests[mf_idx]
                            if _manifest_has_spring_bones(mf):
                                sm.spring_tree.bind(
                                    cache.models[m_idx],
                                    m_idx + mf_ver * 65536 + 1,
                                    mf.skeleton,
                                    mf.volumes,
                                )
                            sm.bound_manifest_model_id = sk.model_id
                            sm.bound_manifest_version = mf_ver

        var has_chain = sm.chain.link_count() > 0
        var has_tree = sm.spring_tree.count() > 0 and Bool(sk_opt) and cache_opt and m_idx >= 0
        if not has_chain and not has_tree:
            return

        var root_pos = sm.root_local_offset
        var root_rot = Quat.identity()
        var lt_opt = w_ro.get_ptr[LocalTransform](e)
        if lt_opt:
            ref lt = lt_opt.value()[unsafe_offset=0]
            root_rot = lt.rotation.normalized()
            root_pos = lt.translation + root_rot.rotate(sm.root_local_offset)
        else:
            var gt_opt = w_ro.get_ptr[GlobalTransform](e)
            if gt_opt:
                ref gt = gt_opt.value()[unsafe_offset=0]
                root_rot = gt.rotation.normalized()
                root_pos = gt.translation + root_rot.rotate(sm.root_local_offset)

        if has_chain:
            sm.chain.step(dt, root_pos, root_rot, sm.wind)
            var n_targets = min(len(sm.target_bone_nodes), sm.chain.link_count())
            if n_targets > 0 and sk_opt:
                ref sk = sk_opt.value()[unsafe_offset=0]
                # Refresh world_matrices BEFORE reading parent rotations so animated root/parent
                # poses from earlier stages are never stale (#050).
                if cache_opt and m_idx >= 0:
                    sk.skeleton.update_matrices(cache_opt.value()[unsafe_offset=0].models[m_idx])
                # Sort target links in strict parent-before-child depth order so parent writes
                # propagate into child global_rotation/world_matrices before children are evaluated.
                var order = List[Int](capacity=n_targets)
                var depths = List[Int](capacity=n_targets)
                for link_i in range(n_targets):
                    var ni = sm.target_bone_nodes[link_i]
                    var d = _bone_ancestor_depth(sk.skeleton.parents, ni)
                    var pos = len(order)
                    while pos > 0 and depths[pos - 1] > d:
                        pos -= 1
                    order.insert(pos, link_i)
                    depths.insert(pos, d)
                for oi in range(n_targets):
                    var link_i = order[oi]
                    var node_idx = sm.target_bone_nodes[link_i]
                    if node_idx >= 0 and node_idx < sk.skeleton.pose.count():
                        var p_idx = (
                            sk.skeleton.parents[node_idx]
                            if node_idx < len(sk.skeleton.parents)
                            else -1
                        )
                        var parent_world = (
                            (root_rot * sk.skeleton.global_rotation(p_idx)).normalized()
                            if p_idx >= 0
                            else root_rot
                        )
                        var link_world = sm.chain.world_link_rot(link_i)
                        sk.skeleton.pose.r[node_idx] = (parent_world.conjugate() * link_world).normalized()
                        if cache_opt and m_idx >= 0:
                            sk.skeleton.update_matrices(cache_opt.value()[unsafe_offset=0].models[m_idx])

        if has_tree:
            ref sk = sk_opt.value()[unsafe_offset=0]
            ref cache = cache_opt.value()[unsafe_offset=0]
            var place = _placement_from_world(w_ro, e)
            sm.spring_tree.update_skeleton(sk.skeleton, cache.models[m_idx], place, sm.wind, dt)

        sm.steps_executed += 1

    _ = world.for_each1[SecondaryMotionComponent, _visit_sm]()

    # Auto-bind & attach `SecondaryMotionComponent` (branching `SpringBones` tree + `ManifestVolume`
    # colliders) for `SkeletonComponent` entities whose registered `AssetManifest` declares
    # `ManifestBone.spring` entries (#050).
    if cache_opt:
        ref cache = cache_opt.value()[unsafe_offset=0]
        if len(cache.manifests) > 0:
            def _visit_skel_spring_manifest(
                e: Entity,
                sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
            ) capturing:
                ref w_ro = world_ptr[unsafe_offset=0]
                if w_ro.has[SecondaryMotionComponent](e):
                    return
                ref sk = sk_ptr[unsafe_offset=0]
                var mf_idx = cache.find_manifest(sk.model_id)
                if mf_idx < 0:
                    return
                ref mf = cache.manifests[mf_idx]
                if not _manifest_has_spring_bones(mf):
                    return
                var m_idx = cache.find_model(sk.model_id)
                if m_idx < 0:
                    return
                if sk.skeleton.node_count == 0:
                    sk.skeleton.reset_to_rest(cache.models[m_idx])
                var mf_ver = cache.manifest_versions[mf_idx]
                var sm = SecondaryMotionComponent()
                sm.spring_tree.bind(
                    cache.models[m_idx],
                    m_idx + mf_ver * 65536 + 1,
                    mf.skeleton,
                    mf.volumes,
                )
                if sm.spring_tree.count() > 0:
                    sm.bound_manifest_model_id = sk.model_id
                    sm.bound_manifest_version = mf_ver
                    var place = _placement_from_world(w_ro, e)
                    sm.spring_tree.update_skeleton(sk.skeleton, cache.models[m_idx], place, sm.wind, dt)
                    sm.steps_executed = 1
                    cmds.insert[SecondaryMotionComponent](0, e, sm^)

            _ = world.for_each1[SkeletonComponent, _visit_skel_spring_manifest]()


@always_inline
def _flrig_joint_twist_axis(rc: RigComponent, ji: Int) -> Vec3:
    if ji >= 0 and ji < len(rc.twist_axes):
        var ax = rc.twist_axes[ji]
        if ax.length_squared() > Float32(1.0e-8):
            return ax.normalized()
    return Vec3(Float32(0.0), Float32(1.0), Float32(0.0))


@always_inline
def _extract_twist_angle(rot: Quat, rest: Quat, twist_axis: Vec3) -> Float32:
    """Extracts signed twist angle (radians in `[-pi, pi]`) of `rot` relative to `rest` around `twist_axis`."""
    var rel = rest.conjugate().multiply(rot).normalized()
    if rel.w < Float32(0.0):
        rel = Quat(-rel.x, -rel.y, -rel.z, -rel.w)
    var proj = rel.x * twist_axis.x + rel.y * twist_axis.y + rel.z * twist_axis.z
    return Float32(2.0) * det_atan2(proj, max(Float32(1.0e-7), rel.w))


def _solve_flrig_constraints_into_skel(
    rc: RigComponent,
    mut skel: SkeletonInstance,
    model_opt_idx: Int,
    cache_opt: Optional[Pointer[AnimAssetCache, MutAnyOrigin]],
    mut j_pos: List[Vec3],
    mut j_orig: List[Vec3],
    mut j_ang: List[Float32],
    mut j_orig_ang: List[Float32],
    mut j_pin: List[Bool],
    mut rcs: List[RigConstraint],
):
    var nj = skel.node_count
    if len(j_pos) < nj:
        j_pos.resize(nj, Vec3())
        j_orig.resize(nj, Vec3())
        j_ang.resize(nj, Float32(0.0))
        j_orig_ang.resize(nj, Float32(0.0))
        j_pin.resize(nj, False)
    else:
        j_pos.shrink(nj)
        j_orig.shrink(nj)
        j_ang.shrink(nj)
        j_orig_ang.shrink(nj)
        j_pin.shrink(nj)
    for ji in range(nj):
        var gp = skel.pose_global_position(ji)
        j_pos[ji] = gp
        j_orig[ji] = gp
        var rest_r = Quat.identity()
        if cache_opt and model_opt_idx >= 0:
            ref mdl = cache_opt.value()[unsafe_offset=0].models[model_opt_idx]
            if ji < len(mdl.nodes):
                rest_r = mdl.nodes[ji].base_rotation
        var axis = _flrig_joint_twist_axis(rc, ji)
        var ang = _extract_twist_angle(skel.pose.r[ji], rest_r, axis) if ji < skel.pose.count() else Float32(0.0)
        j_ang[ji] = ang
        j_orig_ang[ji] = ang
        j_pin[ji] = skel.parents[ji] < 0
    rcs.clear()
    for ci in range(len(rc.constraints)):
        ref c = rc.constraints[ci]
        if c.node_a >= 0 and c.node_a < nj:
            rcs.append(
                RigConstraint(c.kind, c.node_a, c.node_b, c.target_value, c.min_limit, c.max_limit, c.stiffness)
            )
    if len(rcs) == 0:
        return
    _ = solve_rig_constraints(j_pos, j_ang, j_pin, rcs, 6)
    var wrote_delta = False
    for ji in range(nj):
        var par = skel.parents[ji]
        if par >= 0 and par < nj:
            var delta = j_pos[ji] - j_orig[ji]
            if delta.length_squared() > Float32(1.0e-10):
                var local_delta = skel.global_rotation(par).conjugate().rotate(delta)
                skel.pose.t[ji] = skel.pose.t[ji] + local_delta
                wrote_delta = True
        var d_ang = j_ang[ji] - j_orig_ang[ji]
        if abs(d_ang) > Float32(1.0e-6) and ji < skel.pose.count():
            var axis = _flrig_joint_twist_axis(rc, ji)
            var q_corr = angle_axis(d_ang, axis)
            skel.pose.r[ji] = skel.pose.r[ji].multiply(q_corr).normalized()
            wrote_delta = True
    if wrote_delta and cache_opt and model_opt_idx >= 0:
        skel.update_matrices(cache_opt.value()[unsafe_offset=0].models[model_opt_idx])


def _sys_anim_flrig_runtime(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmd_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Applies `.flrig` v2 IBMs, DOF cone limits, IK chains, `FrigConstraintDef` constraints,
    and `FrigSocketDef` socket bindings live in `STAGE_UPDATE`."""
    _ = _pool_ptr
    _ = cmd_ptr
    _ = _ctx
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr_mut[AnimAssetCache]()

    def _visit_rig(e: Entity, rc_ptr: Pointer[RigComponent, MutAnyOrigin]) capturing:
        ref rc = rc_ptr[unsafe_offset=0]
        ref w_ro = world_ptr[unsafe_offset=0]

        # 1. Lazy one-shot application of `.flrig` v2 payload onto model, FullBodyIk, FootPlant & BoneSockets
        if cache_opt and rc.rig_id != 0 and not rc.v2_applied:
            ref cache = cache_opt.value()[unsafe_offset=0]
            var ridx = cache.find_rig(rc.rig_id)
            if ridx >= 0:
                var rig_copy = cache.rigs[ridx].copy()
                var sk_opt_m = w_ro.get_ptr[SkeletonComponent](e)
                var an_opt = w_ro.get_ptr_mut[AnimatorComponent](e)
                var ik_opt = w_ro.get_ptr_mut[FullBodyIkComponent](e)
                var mid = UInt64(0)
                if sk_opt_m and sk_opt_m.value()[unsafe_offset=0].model_id != 0:
                    mid = sk_opt_m.value()[unsafe_offset=0].model_id
                var m_idx = cache.find_model(mid) if mid != 0 else -1
                var tmp_model = NativeModel()
                var tmp_fbik = FullBodyIkSolver()
                var tmp_fp = FootPlantSolver()
                var prev_ik_lim_n = len(ik_opt.value()[unsafe_offset=0].solver.joint_limits) if ik_opt else 0
                if m_idx >= 0:
                    if ik_opt and an_opt:
                        _ = apply_flrig_v2_to_model_and_ik(
                            rig_copy,
                            cache.models[m_idx],
                            ik_opt.value()[unsafe_offset=0].solver,
                            an_opt.value()[unsafe_offset=0].foot_plant,
                        )
                    elif ik_opt:
                        _ = apply_flrig_v2_to_model_and_ik(
                            rig_copy,
                            cache.models[m_idx],
                            ik_opt.value()[unsafe_offset=0].solver,
                            tmp_fp,
                        )
                    elif an_opt:
                        _ = apply_flrig_v2_to_model_and_ik(
                            rig_copy,
                            cache.models[m_idx],
                            tmp_fbik,
                            an_opt.value()[unsafe_offset=0].foot_plant,
                        )
                    else:
                        _ = apply_flrig_v2_to_model_and_ik(rig_copy, cache.models[m_idx], tmp_fbik, tmp_fp)
                else:
                    if ik_opt and an_opt:
                        _ = apply_flrig_v2_to_model_and_ik(
                            rig_copy,
                            tmp_model,
                            ik_opt.value()[unsafe_offset=0].solver,
                            an_opt.value()[unsafe_offset=0].foot_plant,
                        )
                    elif ik_opt:
                        _ = apply_flrig_v2_to_model_and_ik(
                            rig_copy, tmp_model, ik_opt.value()[unsafe_offset=0].solver, tmp_fp
                        )
                    elif an_opt:
                        _ = apply_flrig_v2_to_model_and_ik(
                            rig_copy, tmp_model, tmp_fbik, an_opt.value()[unsafe_offset=0].foot_plant
                        )
                    else:
                        _ = apply_flrig_v2_to_model_and_ik(rig_copy, tmp_model, tmp_fbik, tmp_fp)
                # Persist `.flrig` JointConeLimits on `RigComponent` and sync `rc.grip_solver`
                # so `_visit_grip` enforces anatomical rig limits even without `FullBodyIkComponent` (#049).
                rc.joint_limits.clear()
                if ik_opt:
                    ref src_lims = ik_opt.value()[unsafe_offset=0].solver.joint_limits
                    for li in range(prev_ik_lim_n, len(src_lims)):
                        rc.joint_limits.append(src_lims[li])
                else:
                    for li in range(len(tmp_fbik.joint_limits)):
                        rc.joint_limits.append(tmp_fbik.joint_limits[li])
                rc.grip_limits_synced = -1
                rc.sync_grip_solver()
                rc.constraints = rig_copy.constraints.copy()
                rc.sockets = rig_copy.sockets.copy()
                rc.twist_axes.clear()
                rc.twist_axes.reserve(len(rig_copy.joints))
                for ji in range(len(rig_copy.joints)):
                    rc.twist_axes.append(rig_copy.joints[ji].twist_axis)
                # Apply FrigSocketDef offsets to any matching BoneSocketComponent referencing this skeleton
                for si in range(len(rc.sockets)):
                    ref sdef = rc.sockets[si]
                    var bnode = (
                        resolve_flrig_socket_node(rig_copy, sdef, cache.models[m_idx])
                        if m_idx >= 0
                        else resolve_flrig_socket_node(rig_copy, sdef, tmp_model)
                    )
                    var s_name = sdef.name
                    var s_pos = sdef.translation
                    var s_rot = sdef.rotation
                    var s_scl = sdef.scale

                    def _apply_sock(_se: Entity, bs_ptr: Pointer[BoneSocketComponent, MutAnyOrigin]) capturing:
                        ref bs = bs_ptr[unsafe_offset=0]
                        if bs.skeleton_entity == e and bs.attachment.name == s_name:
                            if bnode >= 0:
                                bs.attachment.bone_node = bnode
                            bs.attachment.local_pos = s_pos
                            bs.attachment.local_rot = s_rot
                            bs.attachment.local_scale = s_scl

                    _ = world_ptr[unsafe_offset=0].for_each1[BoneSocketComponent, _apply_sock]()
                rc.v2_applied = True

        # 2. Solve active FrigConstraintDef closed-loop rig constraints on SkeletonInstance (zero-alloc)
        if len(rc.constraints) == 0:
            return
        var sk_opt = w_ro.get_ptr_mut[SkeletonComponent](e)
        if not sk_opt:
            return
        ref sk_comp = sk_opt.value()[unsafe_offset=0]
        ref skel = sk_comp.skeleton
        var nj = skel.node_count
        if nj < 2:
            return
        var m_idx_u = cache_opt.value()[unsafe_offset=0].find_model(sk_comp.model_id) if cache_opt else -1
        var sync_opt = resources.get_ptr_mut[AnimSyncStateResource]()
        if sync_opt:
            ref sync = sync_opt.value()[unsafe_offset=0]
            _solve_flrig_constraints_into_skel(
                rc,
                skel,
                m_idx_u,
                cache_opt,
                sync.flrig_pos,
                sync.flrig_orig,
                sync.flrig_ang,
                sync.flrig_orig_ang,
                sync.flrig_pin,
                sync.flrig_rcs,
            )
        else:
            var j_pos = List[Vec3]()
            var j_orig = List[Vec3]()
            var j_ang = List[Float32]()
            var j_orig_ang = List[Float32]()
            var j_pin = List[Bool]()
            var rcs = List[RigConstraint]()
            _solve_flrig_constraints_into_skel(
                rc, skel, m_idx_u, cache_opt, j_pos, j_orig, j_ang, j_orig_ang, j_pin, rcs
            )

    _ = world.for_each1[RigComponent, _visit_rig]()


def _sys_anim_bone_sockets(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)

    def _visit_bs(e: Entity, bs_ptr: Pointer[BoneSocketComponent, MutAnyOrigin]) capturing:
        ref bs = bs_ptr[unsafe_offset=0]
        ref w_ro = world_ptr[unsafe_offset=0]
        if not w_ro.is_alive(bs.skeleton_entity):
            return
        var sk_opt = w_ro.get_ptr[SkeletonComponent](bs.skeleton_entity)
        if not sk_opt:
            return
        var placement = _placement_from_world(w_ro, bs.skeleton_entity)
        ref skel = sk_opt.value()[unsafe_offset=0].skeleton
        if bs.attachment.kinematic_body_id >= 0 and phys_opt:
            bs.attachment.sync_to_physics(skel, placement, phys_opt.value()[unsafe_offset=0], dt)
        else:
            bs.attachment.update(skel, placement)

        var lt_opt = w_ro.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            var wp = bs.attachment.world_pos
            var wr = bs.attachment.world_rot
            var ws = bs.attachment.world_scale
            var par_opt = w_ro.get_ptr[Parent](e)
            if par_opt and w_ro.is_alive(par_opt.value()[unsafe_offset=0].entity):
                var pg_res = _current_world_global_transform(w_ro, par_opt.value()[unsafe_offset=0].entity)
                if pg_res[0]:
                    ref pg = pg_res[1]
                    var inv_q = pg.rotation.conjugate()
                    var rel = inv_q.rotate(wp - pg.translation)
                    var sx = pg.scale.x if abs(pg.scale.x) > Float32(1.0e-6) else Float32(1.0)
                    var sy = pg.scale.y if abs(pg.scale.y) > Float32(1.0e-6) else Float32(1.0)
                    var sz = pg.scale.z if abs(pg.scale.z) > Float32(1.0e-6) else Float32(1.0)
                    lt_opt.value()[unsafe_offset=0].translation = Vec3(rel.x / sx, rel.y / sy, rel.z / sz)
                    lt_opt.value()[unsafe_offset=0].rotation = (inv_q * wr).normalized()
                    lt_opt.value()[unsafe_offset=0].scale = Vec3(ws.x / sx, ws.y / sy, ws.z / sz)
                    return
            lt_opt.value()[unsafe_offset=0].translation = wp
            lt_opt.value()[unsafe_offset=0].rotation = wr
            lt_opt.value()[unsafe_offset=0].scale = ws

    _ = world.for_each1[BoneSocketComponent, _visit_bs]()


def _swap_anim_events(res_ptr: Pointer[Resources, MutAnyOrigin]):
    ref resources = res_ptr[unsafe_offset=0]
    var ev_opt = resources.get_ptr_mut[AnimEventsResource]()
    if ev_opt:
        ev_opt.value()[unsafe_offset=0].events.swap_buffers()


def _sys_anim_modular_apparel(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Automatically transfers up to 8-influence skeletal skin weights and distance-attenuated
    morph-target deltas from body models onto attached modular apparel models whenever a
    `ModularApparelComponent` attaches, is marked `dirty`, or either model version changes (#051)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cache_opt = resources.get_ptr_mut[AnimAssetCache]()
    if not cache_opt:
        return
    ref cache = cache_opt.value()[unsafe_offset=0]

    def _visit_apparel(e: Entity, ap_ptr: Pointer[ModularApparelComponent, MutAnyOrigin]) capturing:
        ref ap = ap_ptr[unsafe_offset=0]
        if not ap.enabled or ap.apparel_model_id == 0:
            return
        ref w_ro = world_ptr[unsafe_offset=0]
        var body_mid = ap.body_model_id
        if body_mid == 0:
            var sk_opt = w_ro.get_ptr[SkeletonComponent](e)
            if sk_opt and sk_opt.value()[unsafe_offset=0].model_id != 0:
                body_mid = sk_opt.value()[unsafe_offset=0].model_id
            else:
                var par_opt = w_ro.get_ptr[Parent](e)
                if par_opt and w_ro.is_alive(par_opt.value()[unsafe_offset=0].entity):
                    var psk_opt = w_ro.get_ptr[SkeletonComponent](par_opt.value()[unsafe_offset=0].entity)
                    if psk_opt and psk_opt.value()[unsafe_offset=0].model_id != 0:
                        body_mid = psk_opt.value()[unsafe_offset=0].model_id
        if body_mid == 0:
            return
        var b_idx = cache.find_model(body_mid)
        var a_idx = cache.find_model(ap.apparel_model_id)
        if b_idx < 0 or a_idx < 0:
            return
        var b_ver = cache.model_versions[b_idx]
        var a_ver = cache.model_versions[a_idx]
        if (not ap.dirty) and ap.bound_body_version == b_ver and ap.bound_apparel_version == a_ver:
            return
        if ap.body_mesh_index < 0 or ap.body_mesh_index >= len(cache.models[b_idx].meshes):
            return
        var n_app_meshes = len(cache.models[a_idx].meshes)
        if n_app_meshes == 0:
            return

        # Copy body mesh first so same-model (`b_idx == a_idx`) multi-mesh transfers never alias
        var body_mesh = cache.models[b_idx].meshes[ap.body_mesh_index].copy()
        var cfg = TransferConfig(
            max_distance=ap.max_distance,
            smooth_iters=ap.smooth_iters,
            smooth_alpha=ap.smooth_alpha,
            min_normal_dot=ap.min_normal_dot,
            weld_uv_seams=ap.weld_uv_seams,
            max_influences=ap.max_influences,
            transfer_morphs=ap.transfer_morphs,
            morph_falloff_distance=ap.morph_falloff_distance,
        )

        var start_mi = 0 if ap.apparel_mesh_index < 0 else ap.apparel_mesh_index
        var end_mi = n_app_meshes if ap.apparel_mesh_index < 0 else min(n_app_meshes, ap.apparel_mesh_index + 1)
        var tot_verts = 0
        var max_morphs = 0
        var max_infs = 4
        for mi in range(start_mi, end_mi):
            if b_idx == a_idx and mi == ap.body_mesh_index:
                continue
            var rep = transfer_skin_weights(cache.models[a_idx].meshes[mi], body_mesh, cfg)
            tot_verts += rep.vertices_transferred
            if rep.morph_targets_transferred > max_morphs:
                max_morphs = rep.morph_targets_transferred
            if rep.max_influences_used > max_infs:
                max_infs = rep.max_influences_used

        # Mirror body skin & morph metadata onto separate apparel model when unpopulated
        if b_idx != a_idx:
            if len(cache.models[a_idx].skins) == 0 and len(cache.models[b_idx].skins) > 0:
                cache.models[a_idx].skins = cache.models[b_idx].skins.copy()
            if max_morphs > 0 and len(cache.models[a_idx].morph_names) == 0 and len(cache.models[b_idx].morph_names) > 0:
                cache.models[a_idx].morph_names = cache.models[b_idx].morph_names.copy()
                cache.models[a_idx].morph_weights = cache.models[b_idx].morph_weights.copy()

        ap.dirty = False
        ap.bound_body_version = b_ver
        ap.bound_apparel_version = a_ver
        ap.transfers_completed += 1
        ap.last_vertices_transferred = tot_verts
        ap.last_morph_targets_transferred = max_morphs
        ap.last_max_influences_used = max_infs

    _ = world.for_each1[ModularApparelComponent, _visit_apparel]()


def _has_anim_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct AnimPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers animation components, `AnimAssetCache`, and `STAGE_UPDATE` systems."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        register_anim_components(app.world)
        if not app.resources.has[AnimAssetCache]():
            app.insert_resource[AnimAssetCache](AnimAssetCache())
        if not app.resources.has[AnimEventsResource]():
            app.insert_resource[AnimEventsResource](AnimEventsResource())
        if not app.resources.has[AnimSyncStateResource]():
            app.insert_resource[AnimSyncStateResource](AnimSyncStateResource())
        if not app.resources.has[Audio2FaceResource]():
            app.insert_resource[Audio2FaceResource](Audio2FaceResource())

        var b_lt = app.world.bit_for[LocalTransform]()
        var b_skel = app.world.bit_for[SkeletonComponent]()
        var b_rig = app.world.bit_for[RigComponent]()
        var b_anim = app.world.bit_for[AnimatorComponent]()
        var b_rag = app.world.bit_for[RagdollComponent]()
        var b_phys_anim = app.world.bit_for[PhysicalAnimComponent]()
        var b_sock = app.world.bit_for[BoneSocketComponent]()
        var b_neural = app.world.bit_for[NeuralInbetweenComponent]()
        var b_sec = app.world.bit_for[SecondaryMotionComponent]()
        var b_post = app.world.bit_for[PostIkDeformationComponent]()
        var b_fbik = app.world.bit_for[FullBodyIkComponent]()
        var b_fac = app.world.bit_for[FacialRigComponent]()
        var b_mm = app.world.bit_for[MotionMatchingComponent]()
        var b_grip = app.world.bit_for[TwoHandGripComponent]()
        var b_fbar = app.world.bit_for[FourBarLinkageComponent]()
        var b_digi = app.world.bit_for[DigitigradeLegComponent]()
        var b_apparel = app.world.bit_for[ModularApparelComponent]()
        var all_anim = (
            b_lt.union(b_skel).union(b_rig).union(b_anim).union(b_rag).union(b_phys_anim).union(b_sock)
            .union(b_neural).union(b_sec).union(b_post).union(b_fbik).union(b_fac)
            .union(b_mm).union(b_grip).union(b_fbar).union(b_digi).union(b_apparel)
        )

        var b_vm = app.world.bit_for[VoiceMorphStream]()
        if not _has_anim_system(app, STAGE_UPDATE, "flint.anim.facial"):
            var fac_r_reads = List[UInt64]()
            fac_r_reads.append(FrameTime.RESOURCE_ID)
            fac_r_reads.append(AudioServer.RESOURCE_ID)
            var fac_r_writes = List[UInt64]()
            fac_r_writes.append(Audio2FaceResource.RESOURCE_ID)
            _ = app.add_system(
                STAGE_UPDATE,
                "flint.anim.facial",
                _sys_facial_rig_update,
                reads=b_fac.union(b_vm),
                writes=b_fac.union(b_vm),
                exclusive=False,
                res_reads=fac_r_reads,
                res_writes=fac_r_writes,
            )
        FacialPlugin().build(app)

        if not _has_anim_system(app, STAGE_PRE_UPDATE, "flint.anim.ragdoll_cleanup"):
            _ = app.add_system(
                STAGE_PRE_UPDATE,
                "flint.anim.ragdoll_cleanup",
                _sys_anim_ragdoll_cleanup,
                reads=b_skel.union(b_rag).union(b_phys_anim),
                exclusive=True,
            )

        if not _has_anim_system(app, STAGE_FIXED_UPDATE, "flint.anim.ragdoll_pd_fixed"):
            var pd_r_reads = List[UInt64]()
            pd_r_reads.append(AnimAssetCache.RESOURCE_ID)
            pd_r_reads.append(FixedTime.RESOURCE_ID)
            var pd_r_writes = List[UInt64]()
            pd_r_writes.append(PhysicsWorld.RESOURCE_ID)
            pd_r_writes.append(AnimSyncStateResource.RESOURCE_ID)
            _ = app.add_system_before_name(
                STAGE_FIXED_UPDATE,
                "flint.anim.ragdoll_pd_fixed",
                "flint.physics.fixed_step",
                _sys_anim_ragdoll_pd_fixed,
                reads=all_anim,
                writes=b_rag.union(b_phys_anim),
                exclusive=False,
                res_reads=pd_r_reads,
                res_writes=pd_r_writes,
            )

        if _has_anim_system(app, STAGE_UPDATE, "flint.anim.update"):
            return

        app.add_event_swap_hook(_swap_anim_events)
        app.insert_resource[CharacterRootMotionSystem](CharacterRootMotionSystem(_sys_anim_update))

        var b_par = app.world.bit_for[Parent]()
        var app_r_writes = List[UInt64]()
        app_r_writes.append(AnimAssetCache.RESOURCE_ID)
        var id_apparel = app.add_system(
            STAGE_UPDATE,
            "flint.anim.modular_apparel",
            _sys_anim_modular_apparel,
            reads=b_par.union(b_skel).union(b_apparel),
            writes=b_apparel,
            exclusive=False,
            res_writes=app_r_writes,
        )

        var anim_r_reads = List[UInt64]()
        anim_r_reads.append(AnimAssetCache.RESOURCE_ID)
        anim_r_reads.append(FrameTime.RESOURCE_ID)
        anim_r_reads.append(FixedTime.RESOURCE_ID)
        var anim_r_writes = List[UInt64]()
        anim_r_writes.append(AnimEventsResource.RESOURCE_ID)
        var id_anim = app.add_system(
            STAGE_UPDATE,
            "flint.anim.update",
            _sys_anim_update,
            reads=all_anim,
            writes=all_anim,
            exclusive=False,
            after_system_id=id_apparel,
            res_reads=anim_r_reads,
            res_writes=anim_r_writes,
        )
        var b_kcc = app.world.bit_for[CharacterControllerComponent]()
        var mm_r_reads = List[UInt64]()
        mm_r_reads.append(AnimAssetCache.RESOURCE_ID)
        mm_r_reads.append(FrameTime.RESOURCE_ID)
        mm_r_reads.append(PhysicsWorld.RESOURCE_ID)
        var id_mm = app.add_system(
            STAGE_UPDATE,
            "flint.anim.motion_matching",
            _sys_anim_motion_matching,
            reads=all_anim.union(b_kcc),
            writes=b_skel.union(b_anim).union(b_mm).union(b_lt),
            exclusive=False,
            after_system_id=id_anim,
            res_reads=mm_r_reads,
        )
        var neural_r_reads = List[UInt64]()
        neural_r_reads.append(AnimAssetCache.RESOURCE_ID)
        neural_r_reads.append(FrameTime.RESOURCE_ID)
        var id_neural = app.add_system(
            STAGE_UPDATE,
            "flint.anim.neural_motion",
            _sys_anim_neural_motion,
            reads=all_anim,
            writes=b_skel.union(b_anim).union(b_neural),
            exclusive=False,
            after_system_id=id_mm,
            res_reads=neural_r_reads,
        )
        var rag_r_reads = List[UInt64]()
        rag_r_reads.append(AnimAssetCache.RESOURCE_ID)
        rag_r_reads.append(FrameTime.RESOURCE_ID)
        var rag_r_writes = List[UInt64]()
        rag_r_writes.append(PhysicsWorld.RESOURCE_ID)
        rag_r_writes.append(AnimSyncStateResource.RESOURCE_ID)
        var id_rag = app.add_system(
            STAGE_UPDATE,
            "flint.anim.ragdoll",
            _sys_anim_ragdoll,
            reads=all_anim,
            writes=b_skel.union(b_rag).union(b_lt),
            exclusive=False,
            after_system_id=id_neural,
            res_reads=rag_r_reads,
            res_writes=rag_r_writes,
        )
        var id_phys_anim = app.add_system(
            STAGE_UPDATE,
            "flint.anim.physical_anim",
            _sys_anim_physical_anim,
            reads=all_anim,
            writes=b_skel.union(b_phys_anim).union(b_lt),
            exclusive=False,
            after_system_id=id_rag,
            res_reads=rag_r_reads,
            res_writes=rag_r_writes,
        )
        var rig_r_writes = List[UInt64]()
        rig_r_writes.append(AnimAssetCache.RESOURCE_ID)
        rig_r_writes.append(AnimSyncStateResource.RESOURCE_ID)
        var id_flrig = app.add_system(
            STAGE_UPDATE,
            "flint.anim.flrig_v2_runtime",
            _sys_anim_flrig_runtime,
            reads=all_anim,
            writes=b_rig.union(b_skel).union(b_anim).union(b_fbik).union(b_sock),
            exclusive=False,
            after_system_id=id_phys_anim,
            res_writes=rig_r_writes,
        )
        var ik_r_reads = List[UInt64]()
        ik_r_reads.append(AnimAssetCache.RESOURCE_ID)
        ik_r_reads.append(PhysicsWorld.RESOURCE_ID)
        ik_r_reads.append(FrameTime.RESOURCE_ID)
        var id_ik = app.add_system(
            STAGE_UPDATE,
            "flint.anim.foot_plant",
            _sys_anim_foot_plant,
            reads=all_anim,
            writes=b_skel.union(b_anim),
            exclusive=False,
            after_system_id=id_flrig,
            res_reads=ik_r_reads,
        )
        var fbik_r_reads = List[UInt64]()
        fbik_r_reads.append(AnimAssetCache.RESOURCE_ID)
        var id_fbik = app.add_system(
            STAGE_UPDATE,
            "flint.anim.full_body_ik",
            _sys_anim_full_body_ik,
            reads=b_skel.union(b_fbik),
            writes=b_skel.union(b_fbik),
            exclusive=False,
            after_system_id=id_ik,
            res_reads=fbik_r_reads,
        )
        var spik_r_reads = List[UInt64]()
        spik_r_reads.append(AnimAssetCache.RESOURCE_ID)
        spik_r_reads.append(FrameTime.RESOURCE_ID)
        var spik_r_writes = List[UInt64]()
        spik_r_writes.append(AnimSyncStateResource.RESOURCE_ID)
        var id_spik = app.add_system(
            STAGE_UPDATE,
            "flint.anim.specialized_ik",
            _sys_anim_specialized_ik,
            reads=b_lt.union(b_skel).union(b_fbik).union(b_rig).union(b_grip).union(b_fbar).union(b_digi),
            writes=b_skel.union(b_fbik).union(b_rig).union(b_digi),
            exclusive=False,
            after_system_id=id_fbik,
            res_reads=spik_r_reads,
            res_writes=spik_r_writes,
        )
        var post_r_reads = List[UInt64]()
        post_r_reads.append(AnimAssetCache.RESOURCE_ID)
        var id_post_ik = app.add_system(
            STAGE_UPDATE,
            "flint.anim.post_ik_deformation",
            _sys_anim_post_ik_deformation,
            reads=b_skel.union(b_post).union(b_fac),
            writes=b_skel.union(b_post),
            exclusive=False,
            after_system_id=id_spik,
            res_reads=post_r_reads,
        )
        var sec_r_reads = List[UInt64]()
        sec_r_reads.append(AnimAssetCache.RESOURCE_ID)
        sec_r_reads.append(FrameTime.RESOURCE_ID)
        var id_sec = app.add_system(
            STAGE_UPDATE,
            "flint.anim.secondary_motion",
            _sys_anim_secondary_motion,
            reads=b_lt.union(b_skel).union(b_sec),
            writes=b_skel.union(b_sec),
            exclusive=False,
            after_system_id=id_post_ik,
            res_reads=sec_r_reads,
        )
        var sock_r_reads = List[UInt64]()
        sock_r_reads.append(FrameTime.RESOURCE_ID)
        _ = app.add_system(
            STAGE_UPDATE,
            "flint.anim.bone_sockets",
            _sys_anim_bone_sockets,
            reads=all_anim,
            writes=b_sock.union(b_lt),
            exclusive=False,
            after_system_id=id_sec,
            res_reads=sock_r_reads,
        )
