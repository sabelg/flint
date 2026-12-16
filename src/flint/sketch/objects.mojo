"""Scene node bookkeeping, reload-safe animation values and geometric picking for sketches."""
from std.collections import Dict, List
from std.math import abs, asin, max, min
from flint.assets.model import NativeMesh
from flint.core.detmath import PI, det_atan2
from flint.core.math import Mat4, Quat, Vec2, Vec3
from flint.ecs.world import Entity, NULL_ENTITY, World
from flint.physics.bvh import MeshTriangle
from flint.scene.transform_hierarchy import LocalTransform, Parent


from flint.sketch._objects_bridge import StageHit


struct StageObjects(Movable):
    var next_handle: Int
    var entities_by_handle: Dict[Int, Entity]
    var handles_by_entity: Dict[UInt64, Int]
    var names: Dict[Int, String]
    var handles_by_name: Dict[String, List[Int]]
    var hidden: Dict[UInt64, Bool]
    var frame_values: Dict[String, Float32]

    def __init__(out self):
        self.next_handle = 0
        self.entities_by_handle = Dict[Int, Entity]()
        self.handles_by_entity = Dict[UInt64, Int]()
        self.names = Dict[Int, String]()
        self.handles_by_name = Dict[String, List[Int]]()
        self.hidden = Dict[UInt64, Bool]()
        self.frame_values = Dict[String, Float32]()

    def append(mut self, mut handles: List[Entity], e: Entity, name: String = "") -> Int:
        var h = self.next_handle
        self.next_handle += 1
        self.entities_by_handle[h] = e
        handles.append(e)
        self.handles_by_entity[e.to_bits()] = h
        if name:
            self.set_name(h, name)
        return h

    def set_name(mut self, handle: Int, name: String):
        var old = self.names.get(handle, String())
        if old == name:
            return
        if old:
            _ = self.names.pop(handle, String())
            var previous = self.handles_by_name.pop(old, List[Int]())
            for i in range(len(previous)):
                if previous[i] == handle:
                    _ = previous.pop(i)
                    break
            if previous:
                self.handles_by_name[old] = previous^
        if name:
            self.names[handle] = name
            var matches = self.handles_by_name.pop(name, List[Int]())
            # Monotonic handles give creation order, even when an older object is renamed.
            var at = len(matches)
            while at > 0 and matches[at - 1] > handle:
                at -= 1
            matches.insert(at, handle)
            self.handles_by_name[name] = matches^

    def find(self, world: World, name: String, index: Int = 0) -> Int:
        if index < 0:
            return -1
        try:
            ref matches = self.handles_by_name[name]
            var seen = 0
            for h in matches:
                if world.is_alive(self.entities_by_handle.get(h, NULL_ENTITY)):
                    if seen == index:
                        return h
                    seen += 1
        except:
            return -1
        return -1

    def reset_scene(mut self):
        # A saved handle must never refer to an unrelated object after a rebuild.
        self.entities_by_handle.clear()
        self.handles_by_entity.clear()
        self.names.clear()
        self.handles_by_name.clear()
        self.hidden.clear()

    def visible(self, world: World, e: Entity) -> Bool:
        var node = e
        while world.is_alive(node):
            if self.hidden.get(node.to_bits(), False):
                return False
            var p = world.get_ptr[Parent](node)
            if not p:
                return True
            node = p.value()[].entity
        return False


def local_euler_degrees(q: Quat) -> Vec3:
    """Inverse of Quat.from_euler's intrinsic Y-X-Z convention."""
    var sin_pitch = max(Float32(-1), min(Float32(1), 2 * (q.w * q.x - q.y * q.z)))
    var pitch = asin(sin_pitch)
    var yaw: Float32
    var roll: Float32
    if abs(sin_pitch) > Float32(0.999999):
        yaw = det_atan2(2 * (q.w * q.y - q.x * q.z), 1 - 2 * (q.y * q.y + q.z * q.z))
        roll = 0
    else:
        yaw = det_atan2(2 * (q.x * q.z + q.w * q.y), 1 - 2 * (q.x * q.x + q.y * q.y))
        roll = det_atan2(2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z))
    return Vec3(pitch, yaw, roll) * (Float32(180) / PI)


def _vertex(mesh: NativeMesh, i: Int) -> Vec3:
    var j = i * 3
    return Vec3(mesh.positions[j], mesh.positions[j + 1], mesh.positions[j + 2])


def within_pick_bounds(
    matrix: Mat4, lo: Vec3, hi: Vec3, origin: Vec3, direction: Vec3, near_t: Float32, far_t: Float32
) -> Bool:
    """Conservative sphere around the transformed local AABB, also valid for shear."""
    var center = matrix.transform_point((lo + hi) * Float32(0.5))
    var half = (hi - lo) * Float32(0.5)
    var extents_squared = Float32(0)
    comptime for row in range(3):
        var extent = (
            abs(matrix.at(row, 0)) * half.x
            + abs(matrix.at(row, 1)) * half.y
            + abs(matrix.at(row, 2)) * half.z
        )
        extents_squared += extent * extent
    var nearest = max(near_t, min(far_t, (center - origin).dot(direction)))
    var delta = center - (origin + direction * nearest)
    return delta.length_squared() <= extents_squared * Float32(1.00001) + Float32(1e-8)


def hit_mesh(
    mesh: NativeMesh,
    matrix: Mat4,
    origin: Vec3,
    direction: Vec3,
    near_t: Float32,
    far_t: Float32,
    handle: Int,
    mut best: StageHit,
):
    """Intersect the rendered triangles. Evaluating in world space handles nonuniform scale."""
    var closest = min(far_t, best.distance) if best.hit() else far_t
    var count = mesh.vertex_count()
    var indexed = len(mesh.indices) > 0
    var corners = len(mesh.indices) if indexed else count
    for tri_idx in range(corners // 3):
        var j = tri_idx * 3
        var a = mesh.indices[j] if indexed else j
        var b = mesh.indices[j + 1] if indexed else j + 1
        var c = mesh.indices[j + 2] if indexed else j + 2
        if min(a, min(b, c)) < 0 or max(a, max(b, c)) >= count:
            continue
        var tri = MeshTriangle(
            matrix.transform_point(_vertex(mesh, a)),
            matrix.transform_point(_vertex(mesh, b)),
            matrix.transform_point(_vertex(mesh, c)),
        )
        var h = tri.ray_barycentric(origin, direction, closest)
        if h[0] and h[1] >= near_t and (not best.hit() or h[1] < closest):
            closest = h[1]
            best = StageHit(handle, origin + direction * closest, tri.normal, closest)
            best.face_index = tri_idx
            if len(mesh.texcoords) >= 2 * count:
                var w = 1 - h[2] - h[3]
                best.uv = Vec2(
                    w * mesh.texcoords[2*a] + h[2] * mesh.texcoords[2*b] + h[3] * mesh.texcoords[2*c],
                    w * mesh.texcoords[2*a+1] + h[2] * mesh.texcoords[2*b+1] + h[3] * mesh.texcoords[2*c+1],
                )
                best.has_uv = True


def _compute_world_matrix(world: World, entity: Entity) -> Mat4:
    var chain = List[Entity]()
    var cur = entity
    var limit = max(1, world.entity_count() + 1)
    var steps = 0
    while not cur.is_null() and steps < limit:
        chain.append(cur)
        var p_opt = world.get_ptr[Parent](cur)
        if not p_opt:
            break
        cur = p_opt.value()[unsafe_offset=0].entity
        steps += 1
    var mat = Mat4()
    for i in range(len(chain) - 1, -1, -1):
        var lt_opt = world.get_ptr[LocalTransform](chain[i])
        if lt_opt:
            mat = mat.multiply(lt_opt.value()[unsafe_offset=0].to_mat4())
    return mat^
