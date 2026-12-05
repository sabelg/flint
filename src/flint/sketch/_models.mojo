"""Loaded GLB resources and the node and skin state of independent sketch instances."""
from std.collections import Dict, List
from std.math import floor, isfinite, max, min
from flint.anim.pose import decompose_trs, invert_affine_mat4
from flint.assets.server import AssetServer
from flint.sketch._assets import read_sketch_model
from flint.assets.model import NativeModel, NativeNode
from flint.core.math import Mat4, Vec3, Quat
from flint.sketch.objects import _compute_world_matrix
from flint.ecs.world import Entity, NULL_ENTITY, World
from flint.render.aaa_renderer import AaaSkinnedMeshEntry
from flint.render.aaa_skinning_rt import DualQuat
from flint.render.plugin import _skin_palette
from flint.render.render_world import ScalableRenderer
from flint.scene.transform_hierarchy import LocalTransform, Parent


def node_transform(node: NativeNode) -> LocalTransform:
    if node.has_matrix:
        var trs = decompose_trs(node.matrix)
        return LocalTransform(trs[0], trs[1], trs[2])
    return LocalTransform(node.translation, node.rotation, node.scale)


@fieldwise_init
struct ModelAsset(Movable):
    var model: NativeModel
    var meshes: List[Int]
    var materials: List[Int]


@fieldwise_init
struct ModelSkin(Movable):
    var entry: AaaSkinnedMeshEntry
    var skin: Int
    var node: Int
    var entity: Entity
    var previous: List[DualQuat]


@fieldwise_init
struct _BlendNode(Copyable, Movable):
    var translation: Vec3
    var rotation: Quat
    var scale: Vec3
    var weights: List[Float32]


@fieldwise_init
struct ModelPlayback(Copyable, Movable):
    var clip: String
    var time: Float32
    var rate: Float32
    var looping: Bool
    var playing: Bool
    var outgoing: String
    var outgoing_time: Float32
    var outgoing_loop: Bool
    var fade_elapsed: Float32
    var fade_duration: Float32
    var source_pose: List[_BlendNode]
    var channels: List[UInt8]
    var layout: List[Tuple[String, Int, Int]]


def _clip_clock(t: Float32, duration: Float32, loop: Bool) -> Float32:
    if duration <= 0:
        return 0
    if loop:
        return t - floor(t / duration) * duration
    return max(Float32(0), min(t, duration))


struct ModelInstance(Movable):
    var root: Int
    var root_entity: Entity
    var pose: NativeModel
    var handles: List[Int]
    var entities: List[Entity]
    var skins: List[ModelSkin]
    var last_worlds: List[Mat4]
    var clip: Int
    var time: Float32
    var looping: Bool
    var playing: Bool
    var rate: Float32
    var outgoing: Int
    var outgoing_time: Float32
    var outgoing_loop: Bool
    var fade_duration: Float32
    var fade_elapsed: Float32
    var source_pose: List[_BlendNode]
    var fade_channels: List[UInt8]

    def __init__(out self, root: Int, root_entity: Entity, asset: ModelAsset):
        self.root = root
        self.root_entity = root_entity
        # Only the pose and clip tracks are per-instance. Texture and geometry data stay
        # with the cached asset. Static primitive instances share their renderer slots.
        self.pose = NativeModel()
        self.pose.nodes = asset.model.nodes.copy()
        self.pose.roots = asset.model.roots.copy()
        self.pose.skins = asset.model.skins.copy()
        self.pose.animations = asset.model.animations.copy()
        self.pose.ensure_topology()
        self.handles = List[Int](length=len(self.pose.nodes), fill=-1)
        self.entities = List[Entity](length=len(self.pose.nodes), fill=NULL_ENTITY)
        self.skins = List[ModelSkin]()
        self.last_worlds = List[Mat4]()
        self.clip = -1
        self.time = 0
        self.looping = True
        self.playing = False
        self.rate = 1
        self.outgoing = -1
        self.outgoing_time = 0
        self.outgoing_loop = False
        self.fade_duration = 0
        self.fade_elapsed = 0
        self.source_pose = List[_BlendNode]()
        self.fade_channels = List[UInt8]()

    def sync_skin(mut self, world: World, mut renderer: ScalableRenderer, morphs_changed: Bool = False):
        if len(self.skins) == 0:
            return
        # Use live entity transforms so posing a bone or reparenting a mesh from
        # the sketch affects skinning too. The native topology provides the fast
        # path when the author retains the imported hierarchy.
        var worlds = List[Mat4](length=len(self.entities), fill=Mat4())
        var changed = len(self.last_worlds) != len(self.entities) or morphs_changed
        for index in self.pose.topo_order:
            var entity = self.entities[index]
            if not world.is_alive(entity):
                continue
            var parent = self.pose.parents[index]
            var actual = world.get_ptr[Parent](entity)
            var lt = world.get_ptr[LocalTransform](entity)
            if parent >= 0 and actual and lt and actual.value()[].entity == self.entities[parent]:
                worlds[index] = worlds[parent].multiply(lt.value()[].to_mat4())
            else:
                worlds[index] = _compute_world_matrix(world, entity)
            if not changed:
                for j in range(16):
                    if worlds[index].values[j] != self.last_worlds[index].values[j]:
                        changed = True
                        break
        if not changed:
            return
        for i in range(len(self.skins)):
            ref part = self.skins[i]
            var current = List[DualQuat]()
            if part.skin >= 0:
                var inverse = invert_affine_mat4(_compute_world_matrix(world, part.entity))
                current = _skin_palette(self.pose.skins[part.skin], worlds, mesh_inverse=inverse^)
            else:
                current.append(DualQuat())
            if len(part.previous) == 0:
                part.previous = current.copy()
            renderer.update_skinned_mesh_bones(
                part.entry, current, part.previous, True, self.pose.nodes[part.node].morph_weights
            )
            part.previous = current^
        self.last_worlds = worlds^

    def sync_channels(self, clip: Int, mut world: World):
        if clip < 0:
            return
        for channel in self.pose.animations[clip].channels:
            var node = channel.node
            if node < 0 or node >= len(self.handles):
                continue
            var handle = self.handles[node]
            if handle < 0:
                continue
            var lt = world.get_ptr_mut[LocalTransform](self.entities[node])
            if lt:
                ref transform = lt.value()[unsafe_offset=0]
                if channel.path == 0:
                    transform.translation = self.pose.nodes[node].translation
                elif channel.path == 1:
                    transform.rotation = self.pose.nodes[node].rotation
                elif channel.path == 2:
                    transform.scale = self.pose.nodes[node].scale

    def _clip_named(self, name: String) -> Int:
        for i in range(len(self.pose.animations)):
            if self.pose.animations[i].name == name:
                return i
        return -1

    def _layout(self) -> List[Tuple[String, Int, Int]]:
        var layout = List[Tuple[String, Int, Int]]()
        for i in range(len(self.pose.nodes)):
            layout.append((self.pose.nodes[i].name, self.pose.parents[i], len(self.pose.nodes[i].base_morph_weights)))
        return layout^

    def snapshot(self) -> ModelPlayback:
        var frozen = List[_BlendNode]()
        var layout = List[Tuple[String, Int, Int]]()
        # A previously interrupted transition can only replay its stored source
        # when its node hierarchy and shape-key widths still match the new model.
        if self.fade_duration > 0 and self.outgoing < 0:
            frozen = self.source_pose.copy()
            layout = self._layout()
        return ModelPlayback(
            self.pose.animations[self.clip].name, self.time, self.rate, self.looping, self.playing,
            self.pose.animations[self.outgoing].name if self.outgoing >= 0 else String(),
            self.outgoing_time, self.outgoing_loop, self.fade_elapsed, self.fade_duration,
            frozen^, self.fade_channels.copy(), layout^,
        )

    def restore(mut self, saved: ModelPlayback, mut world: World, mut renderer: ScalableRenderer):
        var clip = self._clip_named(saved.clip)
        if clip < 0:
            return
        self.change_clip(clip, saved.looping, 0, world, renderer)
        self.time = _clip_clock(saved.time, self.pose.animations[clip].duration, False)
        self.playing = saved.playing
        self.rate = saved.rate
        if saved.fade_duration > 0:
            if len(saved.source_pose) > 0:
                if self._layout() == saved.layout:
                    self.source_pose = saved.source_pose.copy()
                    self.fade_channels = saved.channels.copy()
                    self.fade_duration = saved.fade_duration
            else:
                self.outgoing = self._clip_named(saved.outgoing)
                if self.outgoing >= 0:
                    self.outgoing_time = _clip_clock(saved.outgoing_time, self.pose.animations[self.outgoing].duration, False)
                    self.outgoing_loop = saved.outgoing_loop
                    self.fade_channels = List[UInt8](length=len(self.pose.nodes), fill=0)
                    self._mark_channels(self.outgoing)
                    self._mark_channels(self.clip)
                    self.fade_duration = saved.fade_duration
            self.fade_elapsed = min(saved.fade_elapsed, self.fade_duration)
        self.sample(world, renderer)

    def _save_source_pose(mut self):
        self.source_pose.clear()
        for node in self.pose.nodes:
            self.source_pose.append(_BlendNode(node.translation, node.rotation, node.scale, node.morph_weights.copy()))

    def _mark_channels(mut self, clip: Int):
        if clip >= 0:
            for ch in self.pose.animations[clip].channels:
                if ch.node >= 0 and ch.node < len(self.fade_channels) and ch.path >= 0 and ch.path < 4:
                    self.fade_channels[ch.node] |= UInt8(1) << UInt8(ch.path)

    def change_clip(mut self, index: Int, looping: Bool, fade: Float32, mut world: World, mut renderer: ScalableRenderer):
        if self.fade_duration == 0:
            self.fade_channels = List[UInt8](length=len(self.pose.nodes), fill=0)
        self._mark_channels(self.clip)
        self._mark_channels(index)
        if self.fade_duration > 0:
            # An interrupted fade starts at the actual blended pose.
            self._save_source_pose()
            self.outgoing = -1
        else:
            self.outgoing = self.clip
        self.outgoing_time = self.time
        self.outgoing_loop = self.looping
        self.fade_duration = fade if self.clip >= 0 else Float32(0)
        self.fade_elapsed = 0
        self.clip = index
        self.time = 0
        self.looping = looping
        self.playing = True
        self.sample(world, renderer)

    def sample(mut self, mut world: World, mut renderer: ScalableRenderer):
        var blending = self.fade_duration > 0 and self.fade_elapsed < self.fade_duration
        if blending and self.outgoing >= 0:
            self.pose.sample_clip(self.outgoing, self.outgoing_time)
            self._save_source_pose()
        self.pose.sample_clip(self.clip, self.time)
        if blending:
            var t = self.fade_elapsed / self.fade_duration
            for i in range(len(self.pose.nodes)):
                ref a = self.source_pose[i]
                ref b = self.pose.nodes[i]
                b.translation = a.translation + (b.translation - a.translation) * t
                b.rotation = a.rotation.slerp(b.rotation, t)
                b.scale = a.scale + (b.scale - a.scale) * t
                for k in range(min(len(a.weights), len(b.morph_weights))):
                    b.morph_weights[k] = a.weights[k] + (b.morph_weights[k] - a.weights[k]) * t
        if len(self.fade_channels) > 0:
            for i in range(len(self.fade_channels)):
                var mask = self.fade_channels[i]
                if mask == 0:
                    continue
                var lt = world.get_ptr_mut[LocalTransform](self.entities[i])
                if lt:
                    if mask & 1:
                        lt.value()[].translation = self.pose.nodes[i].translation
                    if mask & 2:
                        lt.value()[].rotation = self.pose.nodes[i].rotation
                    if mask & 4:
                        lt.value()[].scale = self.pose.nodes[i].scale
            if not blending:
                self.fade_channels.clear()
                self.source_pose.clear()
                self.outgoing = -1
                self.fade_duration = 0
        else:
            self.sync_channels(self.clip, world)
        self.sync_skin(world, renderer, morphs_changed=True)

    def release(mut self, mut renderer: ScalableRenderer):
        for i in range(len(self.skins)):
            renderer.remove_skinned_mesh(self.skins[i].entry)
        self.skins.clear()


struct StageModels(Movable):
    var paths: Dict[String, Int]
    var assets: List[ModelAsset]
    var instances: List[ModelInstance]

    def __init__(out self):
        self.paths = Dict[String, Int]()
        self.assets = List[ModelAsset]()
        self.instances = List[ModelInstance]()

    def load(
        mut self, path: String, mut renderer: ScalableRenderer,
        mut dependencies: List[String], server: Optional[Pointer[AssetServer, ImmutAnyOrigin]] = None,
    ) -> Int:
        var existing = self.paths.get(path)
        if existing:
            return existing.value()
        var model = read_sketch_model(path, server, dependencies)
        if not model.loaded() or len(model.nodes) == 0:
            return -1
        model.ensure_topology()
        var uploaded = renderer.upload_native_model(model, build_lods=False)
        if len(uploaded.mesh_entries) != len(model.meshes) or len(uploaded.material_ids) != len(model.meshes):
            return -1
        var ids = List[Int](capacity=len(model.meshes))
        for entry in uploaded.mesh_entries:
            if entry.mesh_id < 0:
                return -1
            ids.append(entry.mesh_id)
        var slot = len(self.assets)
        self.assets.append(ModelAsset(model^, ids^, uploaded.material_ids.copy()))
        self.paths[path] = slot
        return slot

    def find(self, root: Int) -> Int:
        for i in range(len(self.instances)):
            if self.instances[i].root == root:
                return i
        return -1

    def prune(mut self, world: World, mut renderer: ScalableRenderer):
        # A mesh reparented out of a deleted model keeps its last palette until
        # its own entity is removed. Release each stream exactly once.
        for i in range(len(self.instances) - 1, -1, -1):
            ref instance = self.instances[i]
            for j in range(len(instance.skins) - 1, -1, -1):
                if not world.is_alive(instance.skins[j].entity):
                    renderer.remove_skinned_mesh(instance.skins[j].entry)
                    _ = instance.skins.pop(j)
            if not world.is_alive(instance.root_entity) and len(instance.skins) == 0:
                _ = self.instances.pop(i)

    def update(mut self, mut world: World, mut renderer: ScalableRenderer, dt: Float32):
        self.prune(world, renderer)
        for i in range(len(self.instances)):
            ref instance = self.instances[i]
            if not world.is_alive(instance.root_entity):
                continue
            if not instance.playing or dt <= 0 or not isfinite(dt):
                instance.sync_skin(world, renderer)
                continue
            var duration = instance.pose.animations[instance.clip].duration
            var next = instance.time + dt * instance.rate
            instance.time = _clip_clock(next, duration, instance.looping)
            if instance.fade_duration > 0:
                instance.fade_elapsed = min(instance.fade_duration, instance.fade_elapsed + dt)
                if instance.outgoing >= 0:
                    var source_duration = instance.pose.animations[instance.outgoing].duration
                    instance.outgoing_time = _clip_clock(instance.outgoing_time + dt * instance.rate, source_duration, instance.outgoing_loop)
            var ended = duration <= 0 or (instance.rate > 0 and next >= duration) or (instance.rate < 0 and next <= 0)
            if not instance.looping and ended and instance.fade_elapsed >= instance.fade_duration:
                instance.playing = False
            instance.sample(world, renderer)

    def clear(mut self, mut renderer: ScalableRenderer):
        for i in range(len(self.instances)):
            self.instances[i].release(renderer)
        self.instances.clear()
        self.assets.clear()
        self.paths.clear()
