"""Spring bones (package 3.3 / v4): secondary motion chains with root-space
velocity/displacement inertia clamping and intra-substep parent-to-child propagation.

Upgrades in Flint v4:
- `max_root_step: Float32 = 0.35`: clamps world root motion per frame by shifting
  `tails` and `previous` together by any excess root displacement above
  `max_root_step * scale`, so high-speed `120 m/s` mecha flight or `100 m`
  teleports produce natural bounded sweep instead of `10 m` Verlet explosions!
- Intra-substep parent-to-child propagation: inside `step()`, each child spring bone
  updates its `head` and animated `goal` from its parent spring bone's live
  simulated `tail` swing before integrating Verlet and enforcing bone length.
- Non-mutating `update_skeleton` overload for `SkeletonInstance`.
"""
from std.math import abs, max, min, sqrt
from flint.core.detmath import det_cos, det_sin
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.core.transform import Quat
from flint.assets.model import NativeModel
from flint.assets.manifest import ManifestBone, ManifestVolume
from flint.anim.pose import SkeletonInstance
from flint.anim.procedural import Placement, rotation_between

comptime SPRING_STEP: Float32 = 1.0 / 120.0
comptime SPRING_MAX_STEPS: Int = 12


struct SpringBone(Copyable, ImplicitlyCopyable, Movable):
    var node: Int
    var parent: Int
    var parent_spring: Int
    var depth: Int
    var tail_local: Vec3
    var length: Float32
    var stiffness: Float32
    var drag: Float32
    var gravity: Float32
    var radius: Float32
    var wind: Float32
    var max_cone_angle_rad: Float32

    def __init__(out self):
        self.node = -1
        self.parent = -1
        self.parent_spring = -1
        self.depth = 0
        self.tail_local = Vec3()
        self.length = 0
        self.stiffness = 0
        self.drag = 0
        self.gravity = 0
        self.radius = 0
        self.wind = 0
        self.max_cone_angle_rad = 0


struct SpringCollider(Copyable, ImplicitlyCopyable, Movable):
    var node: Int
    var center: Vec3
    var axis: Vec3
    var half: Float32
    var radius: Float32

    def __init__(out self):
        self.node = -1
        self.center = Vec3()
        self.axis = Vec3(0, 1, 0)
        self.half = 0
        self.radius = 0


def rest_rotation(model: NativeModel, parents: List[Int], node: Int) -> Quat:
    var rotation = Quat()
    var current = node
    var iteration_guard = 0
    while current >= 0 and iteration_guard < 128:
        rotation = model.nodes[current].base_rotation.multiply(rotation)
        current = parents[current]
        iteration_guard += 1
    return rotation.normalized()


def closest_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3:
    var ab = b - a
    var length_squared = ab.length_squared()
    if length_squared < Float32(1.0e-10):
        return a
    var t = ((p.x - a.x) * ab.x + (p.y - a.y) * ab.y + (p.z - a.z) * ab.z) / length_squared
    t = max(Float32(0), min(Float32(1), t))
    return a + ab * t


def project_spring_cone_limit(
    head: Vec3,
    goal: Vec3,
    rest_len: Float32,
    candidate: Vec3,
    max_cone_angle_rad: Float32,
) -> Vec3:
    """Shared bone-length & cone-angle swing limiter for `SpringBones` and `DirectSpringChain`."""
    var next = candidate
    var arm0 = next - head
    var arm0_len = arm0.length()
    if arm0_len > Float32(1e-6):
        next = head + arm0 * (rest_len / arm0_len)
    else:
        next = goal
    if max_cone_angle_rad > Float32(1e-4) and max_cone_angle_rad < Float32(3.13):
        var gdir = goal - head
        var glen = gdir.length()
        if glen > Float32(1e-6):
            var u_rest = gdir * (Float32(1.0) / glen)
            var u_cur = (next - head) * (Float32(1.0) / max(Float32(1e-6), rest_len))
            var cos_max = det_cos(max_cone_angle_rad)
            var dp = u_cur.dot(u_rest)
            if dp < cos_max:
                var perp = u_cur - u_rest * dp
                var plen = perp.length()
                var u_perp = (
                    perp * (Float32(1.0) / plen)
                    if plen > Float32(1e-5)
                    else u_rest.cross(Vec3(0.0, 0.0, 1.0) if abs(u_rest.z) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)).normalized()
                )
                var clamped_dir = u_rest * cos_max + u_perp * det_sin(max_cone_angle_rad)
                next = head + clamped_dir * rest_len
    return next


def project_spring_sphere_circle(
    head: Vec3,
    goal: Vec3,
    rest_len: Float32,
    candidate: Vec3,
    center: Vec3,
    reach: Float32,
) -> Vec3:
    """Exact sphere-collider circle-of-intersection projection preserving BOTH
    `|next - head| == rest_len` AND `|next - center| >= reach`."""
    var away = candidate - center
    var dist_c = away.length()
    if dist_c >= reach:
        return candidate
    var push_dir: Vec3
    if dist_c > Float32(1e-5):
        push_dir = away * (Float32(1.0) / dist_c)
    else:
        var fb = goal - center
        push_dir = fb.normalized() if fb.length() > Float32(1e-5) else Vec3(0.0, 1.0, 0.0)
    var next = center + push_dir * reach
    var rel0 = next - head
    var rel0_len = rel0.length()
    if rel0_len > Float32(1e-6):
        next = head + rel0 * (rest_len / rel0_len)
    else:
        next = goal
    var hc = center - head
    var d_hc = hc.length()
    if d_hc > Float32(1e-5):
        var u_hc = hc * (Float32(1.0) / d_hc)
        var rel = next - head
        var x_max = (d_hc * d_hc + rest_len * rest_len - reach * reach) / (Float32(2.0) * d_hc)
        var x_clamped = max(-rest_len, min(rest_len, x_max))
        var x_cur = rel.dot(u_hc)
        if x_cur > x_clamped:
            var perp = rel - u_hc * x_cur
            var v_perp: Vec3
            if perp.length() > Float32(1e-5):
                v_perp = perp.normalized()
            else:
                var alt = Vec3(0.0, 0.0, 1.0) if abs(u_hc.z) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
                v_perp = u_hc.cross(alt).normalized()
            var y_req = sqrt(max(Float32(0.0), rest_len * rest_len - x_clamped * x_clamped))
            next = head + u_hc * x_clamped + v_perp * y_req
    return next


def project_spring_capsule_circle(
    head: Vec3,
    goal: Vec3,
    rest_len: Float32,
    candidate: Vec3,
    cap_a: Vec3,
    cap_b: Vec3,
    reach: Float32,
) -> Vec3:
    """Shared capsule-collider circle-of-intersection projection preserving `|next - head| == rest_len`."""
    var closest = closest_on_segment(candidate, cap_a, cap_b)
    if (candidate - closest).length() >= reach:
        return candidate
    return project_spring_sphere_circle(head, goal, rest_len, candidate, closest, reach)


struct SpringBones(Copyable, Movable):
    var handle: Int
    var bones: List[SpringBone]
    var colliders: List[SpringCollider]
    var tails: List[Vec3]
    var previous: List[Vec3]
    var accumulator: Float32
    var max_root_step: Float32
    var last_root_world: Vec3
    var ready: Bool
    var steps: Int
    var resets: Int
    # Scratch, per bone, this frame (world space).
    var heads: List[Vec3]
    var goals: List[Vec3]
    var anim_heads: List[Vec3]
    var anim_goals: List[Vec3]
    var capsule_a: List[Vec3]
    var capsule_b: List[Vec3]

    def __init__(out self):
        self.handle = -1
        self.bones = List[SpringBone]()
        self.colliders = List[SpringCollider]()
        self.tails = List[Vec3]()
        self.previous = List[Vec3]()
        self.accumulator = 0
        self.max_root_step = 0.35
        self.last_root_world = Vec3()
        self.ready = False
        self.steps = 0
        self.resets = 0
        self.heads = List[Vec3]()
        self.goals = List[Vec3]()
        self.anim_heads = List[Vec3]()
        self.anim_goals = List[Vec3]()
        self.capsule_a = List[Vec3]()
        self.capsule_b = List[Vec3]()

    def count(self) -> Int:
        return len(self.bones)

    def bind(
        mut self,
        model: NativeModel,
        handle: Int,
        skeleton: List[ManifestBone],
        volumes: List[ManifestVolume],
        default_max_cone_angle_rad: Float32 = Float32(1.2217305),
        cone_angles_rad: List[Float32] = List[Float32](),
    ):
        """Spring bones, swing-cone limits, and colliders for this model, from its manifest."""
        if handle == self.handle:
            return
        var same_rig = self.handle > 0
        self.handle = handle
        var parents = List[Int](length=len(model.nodes), fill=-1)
        for index in range(len(model.nodes)):
            for child in model.nodes[index].children:
                if child >= 0 and child < len(parents):
                    parents[child] = index
        var bones = List[SpringBone]()
        var spring_ord = 0
        for sk_i in range(len(skeleton)):
            ref entry = skeleton[sk_i]
            if not entry.spring:
                continue
            var node = model.find_node(entry.name)
            if node < 0:
                continue
            var bone = SpringBone()
            bone.node = node
            bone.parent = parents[node]
            var depth = 0
            var current = parents[node]
            while current >= 0 and depth < 128:
                depth += 1
                current = parents[current]
            bone.depth = depth
            var rest = rest_rotation(model, parents, node)
            bone.tail_local = rest.conjugate().rotate(entry.tail - entry.head)
            bone.length = bone.tail_local.length()
            bone.stiffness = entry.stiffness
            bone.drag = max(Float32(0), min(Float32(1), entry.drag))
            bone.gravity = entry.gravity
            bone.radius = entry.radius
            bone.wind = entry.wind
            var cone_rad = default_max_cone_angle_rad
            if sk_i < len(cone_angles_rad) and cone_angles_rad[sk_i] > Float32(0.0):
                cone_rad = cone_angles_rad[sk_i]
            elif spring_ord < len(cone_angles_rad) and len(cone_angles_rad) < len(skeleton) and cone_angles_rad[spring_ord] > Float32(0.0):
                cone_rad = cone_angles_rad[spring_ord]
            bone.max_cone_angle_rad = max(Float32(0.0), min(Float32(3.13), cone_rad))
            spring_ord += 1
            if bone.length > Float32(0.0001):
                var at = len(bones)
                while at > 0 and bones[at - 1].depth > depth:
                    at -= 1
                bones.insert(at, bone)

        # Resolve nearest ancestor `parent_spring` index (`< i` since `bones` is sorted by ascending `depth`),
        # supporting both direct parent-child chains and branching trees with intermediate non-spring joints.
        for i in range(len(bones)):
            var cur_p = bones[i].parent
            var found_ps = -1
            var iteration_guard = 0
            while cur_p >= 0 and cur_p < len(parents) and iteration_guard < 128 and found_ps < 0:
                for j in range(i):
                    if bones[j].node == cur_p:
                        found_ps = j
                        break
                if found_ps < 0:
                    cur_p = parents[cur_p]
                iteration_guard += 1
            bones[i].parent_spring = found_ps

        var colliders = List[SpringCollider]()
        for volume in volumes:
            if volume.shape != "capsule" and volume.shape != "sphere":
                continue
            var node = model.find_node(volume.bone)
            if node < 0 or len(volume.matrix) != 16:
                continue
            var collider = SpringCollider()
            collider.node = node
            collider.center = Vec3(volume.matrix[12], volume.matrix[13], volume.matrix[14])
            var axis = Vec3(volume.matrix[4], volume.matrix[5], volume.matrix[6])
            collider.axis = axis.normalized() if axis.length() > Float32(0.0001) else Vec3(0, 1, 0)
            collider.radius = volume.size.x * Float32(0.5)
            collider.half = max(Float32(0), volume.size.y * Float32(0.5) - collider.radius) if volume.shape == "capsule" else Float32(0)
            colliders.append(collider)
        var changed = len(bones) != len(self.bones)
        self.bones = bones^
        self.colliders = colliders^
        if changed or not same_rig:
            self.reset()

    def set_cone_limit(mut self, bone_node: Int, max_cone_angle_rad: Float32):
        """Sets per-bone swing-cone angle limit (radians) for a bound spring bone."""
        var clamped = max(Float32(0.0), min(Float32(3.13), max_cone_angle_rad))
        for i in range(len(self.bones)):
            if self.bones[i].node == bone_node:
                self.bones[i].max_cone_angle_rad = clamped

    def reset(mut self):
        self.ready = False
        self.accumulator = 0
        self.resets += 1

    def _clamp_root_inertia(mut self, cur_root_world: Vec3, scale: Float32):
        var delta = cur_root_world - self.last_root_world
        var dist = delta.length()
        var limit = max(Float32(0.001), self.max_root_step * scale)
        if dist > limit and dist > Float32(1.0e-6):
            var excess = delta * ((dist - limit) / dist)
            for i in range(len(self.tails)):
                self.tails[i] = self.tails[i] + excess
                self.previous[i] = self.previous[i] + excess
        self.last_root_world = cur_root_world

    def update(mut self, mut model: NativeModel, placement: Placement, wind: Vec3, dt: Float32):
        var n = len(self.bones)
        if n == 0:
            return
        if len(self.heads) != n:
            self.heads = List[Vec3](length=n, fill=Vec3())
            self.goals = List[Vec3](length=n, fill=Vec3())
            self.anim_heads = List[Vec3](length=n, fill=Vec3())
            self.anim_goals = List[Vec3](length=n, fill=Vec3())
        var scale = (abs(placement.scale.x) + abs(placement.scale.y) + abs(placement.scale.z)) / Float32(3.0)
        for index in range(n):
            var bone = self.bones[index]
            var rotation = model.global_rotation(bone.node)
            var head = model.global_position(bone.node)
            var hw = placement.to_world(head)
            var gw = placement.to_world(head + rotation.rotate(bone.tail_local))
            self.anim_heads[index] = hw
            self.anim_goals[index] = gw
            self.heads[index] = hw
            self.goals[index] = gw

        var root_node = model.roots[0] if len(model.roots) > 0 else 0
        var cur_root_world = placement.to_world(model.global_position(root_node)) if len(model.nodes) > 0 else placement.position

        self.capsule_a.clear()
        self.capsule_b.clear()
        for collider in self.colliders:
            var rotation = model.global_rotation(collider.node)
            var center = model.global_position(collider.node) + rotation.rotate(collider.center)
            var axis = rotation.rotate(collider.axis) * collider.half
            self.capsule_a.append(placement.to_world(center - axis))
            self.capsule_b.append(placement.to_world(center + axis))

        if not self.ready or len(self.tails) != n:
            self.tails = self.goals.copy()
            self.previous = self.goals.copy()
            self.last_root_world = cur_root_world
            self.ready = True
        else:
            self._clamp_root_inertia(cur_root_world, scale)

        self.accumulator += max(Float32(0), dt)
        var steps = 0
        while self.accumulator >= SPRING_STEP and steps < SPRING_MAX_STEPS:
            self.step(wind, scale)
            self.accumulator -= SPRING_STEP
            steps += 1
        if steps == SPRING_MAX_STEPS:
            self.accumulator = 0

        for index in range(n):
            var bone = self.bones[index]
            var rotation = model.global_rotation(bone.node)
            var head = model.global_position(bone.node)
            var current = rotation.rotate(bone.tail_local)
            var wanted = placement.vector_to_model(self.tails[index] - placement.to_world(head))
            if wanted.length() > Float32(0.00001):
                model.rotate_node_model(bone.node, rotation_between(current, wanted))

    def update_skeleton(mut self, mut skel: SkeletonInstance, model: NativeModel, placement: Placement, wind: Vec3, dt: Float32):
        """Non-mutating `SkeletonInstance` overload for `SpringBones`."""
        var n = len(self.bones)
        if n == 0:
            return
        skel.ensure_topology(model)
        skel.update_matrices(model)
        if len(self.heads) != n:
            self.heads = List[Vec3](length=n, fill=Vec3())
            self.goals = List[Vec3](length=n, fill=Vec3())
            self.anim_heads = List[Vec3](length=n, fill=Vec3())
            self.anim_goals = List[Vec3](length=n, fill=Vec3())
        var scale = (abs(placement.scale.x) + abs(placement.scale.y) + abs(placement.scale.z)) / Float32(3.0)
        for index in range(n):
            var bone = self.bones[index]
            var rotation = skel.global_rotation(bone.node)
            var head = skel.global_position(bone.node)
            var hw = placement.to_world(head)
            var gw = placement.to_world(head + rotation.rotate(bone.tail_local))
            self.anim_heads[index] = hw
            self.anim_goals[index] = gw
            self.heads[index] = hw
            self.goals[index] = gw

        var root_node = model.roots[0] if len(model.roots) > 0 else 0
        var cur_root_world = placement.to_world(skel.global_position(root_node)) if skel.node_count > 0 else placement.position

        self.capsule_a.clear()
        self.capsule_b.clear()
        for collider in self.colliders:
            var rotation = skel.global_rotation(collider.node)
            var center = skel.global_position(collider.node) + rotation.rotate(collider.center)
            var axis = rotation.rotate(collider.axis) * collider.half
            self.capsule_a.append(placement.to_world(center - axis))
            self.capsule_b.append(placement.to_world(center + axis))

        if not self.ready or len(self.tails) != n:
            self.tails = self.goals.copy()
            self.previous = self.goals.copy()
            self.last_root_world = cur_root_world
            self.ready = True
        else:
            self._clamp_root_inertia(cur_root_world, scale)

        self.accumulator += max(Float32(0), dt)
        var steps = 0
        while self.accumulator >= SPRING_STEP and steps < SPRING_MAX_STEPS:
            self.step(wind, scale)
            self.accumulator -= SPRING_STEP
            steps += 1
        if steps == SPRING_MAX_STEPS:
            self.accumulator = 0

        for index in range(n):
            var bone = self.bones[index]
            var rotation = skel.global_rotation(bone.node)
            var head = skel.global_position(bone.node)
            var current = rotation.rotate(bone.tail_local)
            var wanted = placement.vector_to_model(self.tails[index] - placement.to_world(head))
            if wanted.length() > Float32(0.00001):
                skel.rotate_node_model(bone.node, rotation_between(current, wanted), model)

    def step(mut self, wind: Vec3, scale: Float32):
        var h = SPRING_STEP
        for index in range(len(self.bones)):
            var bone = self.bones[index]

            # Propagate parent simulated `tail` into child `head` & `goal` inside each substep!
            var head = self.anim_heads[index]
            var goal = self.anim_goals[index]
            var ps = bone.parent_spring
            if ps >= 0 and ps < index:
                var p_anim_arm = self.anim_goals[ps] - self.anim_heads[ps]
                var p_sim_arm = self.tails[ps] - self.heads[ps]
                var p_swing = rotation_between(p_anim_arm, p_sim_arm)
                head = self.heads[ps] + p_swing.rotate(self.anim_heads[index] - self.anim_heads[ps])
                goal = head + p_swing.rotate(self.anim_goals[index] - self.anim_heads[index])
            self.heads[index] = head
            self.goals[index] = goal

            var tail = self.tails[index]
            var inertia = (tail - self.previous[index]) * (Float32(1.0) - bone.drag)
            var pull = (goal - tail) * min(Float32(1.0), bone.stiffness * h)
            var accel = Vec3(0, -bone.gravity, 0) + wind * bone.wind
            var next = tail + inertia + pull + accel * (h * h)

            # Unified bone length + optional cone-angle limit + sphere/capsule circle-of-intersection projection
            var length = bone.length * scale
            next = project_spring_cone_limit(head, goal, length, next, bone.max_cone_angle_rad)

            if len(self.colliders) > 0:
                for _ in range(2):
                    for c in range(len(self.colliders)):
                        var collider = self.colliders[c]
                        if collider.node == bone.node or collider.node == bone.parent:
                            continue
                        var reach = (collider.radius + bone.radius) * scale
                        next = project_spring_capsule_circle(
                            head, goal, length, next, self.capsule_a[c], self.capsule_b[c], reach
                        )
                    var again = next - head
                    if again.length() > Float32(0.00001):
                        next = head + again * (length / again.length())
            self.previous[index] = tail
            self.tails[index] = next
        self.steps += 1

    def write_bin(self, mut out: BlobWriter):
        """Lossless binary snapshot codec for branching `SpringBones` tree save/rollback (#050)."""
        out.integer(self.handle)
        var nb = len(self.bones)
        out.u32(UInt32(nb))
        for i in range(nb):
            ref b = self.bones[i]
            out.integer(b.node)
            out.integer(b.parent)
            out.integer(b.parent_spring)
            out.integer(b.depth)
            out.vec3(b.tail_local)
            out.f32(b.length)
            out.f32(b.stiffness)
            out.f32(b.drag)
            out.f32(b.gravity)
            out.f32(b.radius)
            out.f32(b.wind)
            out.f32(b.max_cone_angle_rad)
        var nc = len(self.colliders)
        out.u32(UInt32(nc))
        for i in range(nc):
            ref c = self.colliders[i]
            out.integer(c.node)
            out.vec3(c.center)
            out.vec3(c.axis)
            out.f32(c.half)
            out.f32(c.radius)
        out.u32(UInt32(len(self.tails)))
        for i in range(len(self.tails)):
            out.vec3(self.tails[i])
        out.u32(UInt32(len(self.previous)))
        for i in range(len(self.previous)):
            out.vec3(self.previous[i])
        out.f32(self.accumulator)
        out.f32(self.max_root_step)
        out.vec3(self.last_root_world)
        out.boolean(self.ready)
        out.integer(self.steps)
        out.integer(self.resets)

    @staticmethod
    def read_bin(mut reader: BlobReader) raises -> Self:
        var sb = Self()
        sb.handle = reader.integer()
        var nb = Int(reader.u32())
        if reader.failed or nb < 0 or nb > 4096:
            raise Error("SpringBones: invalid bone count")
        for _ in range(nb):
            var b = SpringBone()
            b.node = reader.integer()
            b.parent = reader.integer()
            b.parent_spring = reader.integer()
            b.depth = reader.integer()
            b.tail_local = reader.vec3()
            b.length = reader.f32()
            b.stiffness = reader.f32()
            b.drag = reader.f32()
            b.gravity = reader.f32()
            b.radius = reader.f32()
            b.wind = reader.f32()
            b.max_cone_angle_rad = reader.f32()
            sb.bones.append(b)
        var nc = Int(reader.u32())
        if reader.failed or nc < 0 or nc > 2048:
            raise Error("SpringBones: invalid collider count")
        for _ in range(nc):
            var c = SpringCollider()
            c.node = reader.integer()
            c.center = reader.vec3()
            c.axis = reader.vec3()
            c.half = reader.f32()
            c.radius = reader.f32()
            sb.colliders.append(c)
        var nt = Int(reader.u32())
        if reader.failed or nt < 0 or nt > 4096:
            raise Error("SpringBones: invalid tails count")
        for _ in range(nt):
            sb.tails.append(reader.vec3())
        var np = Int(reader.u32())
        if reader.failed or np < 0 or np > 4096:
            raise Error("SpringBones: invalid previous count")
        for _ in range(np):
            sb.previous.append(reader.vec3())
        sb.accumulator = reader.f32()
        sb.max_root_step = reader.f32()
        sb.last_root_world = reader.vec3()
        sb.ready = reader.boolean()
        sb.steps = reader.integer()
        sb.resets = reader.integer()
        if reader.failed:
            raise Error("SpringBones: truncated binary payload")
        return sb^


@fieldwise_init
struct DirectSpringSphereCollider(Copyable, ImplicitlyCopyable, Movable):
    """Sphere collider attached to a `DirectSpringChain` root frame (`local_center`, `radius`)."""
    var local_center: Vec3
    var radius: Float32

    def __init__(out self):
        self.local_center = Vec3()
        self.radius = 0.0


@fieldwise_init
struct DirectSpringCapsuleCollider(Copyable, ImplicitlyCopyable, Movable):
    """Capsule collider in the root frame of a `DirectSpringChain` (torso/thigh/arm blocking)."""
    var local_a: Vec3
    var local_b: Vec3
    var radius: Float32


struct DirectSpringChain(Copyable, Movable):
    """Standalone fixed-`120 Hz` Verlet secondary-motion chain solver for hair, capes, ribbons & tails."""
    var rest_local_offsets: List[Vec3]
    var rest_lengths: List[Float32]
    var heads: List[Vec3]
    var tails: List[Vec3]
    var previous: List[Vec3]
    var colliders: List[DirectSpringSphereCollider]
    var capsule_colliders: List[DirectSpringCapsuleCollider]
    var stiffness: Float32
    var drag: Float32
    var gravity: Float32
    var wind_scale: Float32
    var link_radius: Float32
    var max_root_step: Float32
    var max_cone_angle_rad: Float32
    var accumulator: Float32
    var last_root_pos: Vec3
    var last_root_rot: Quat
    var ready: Bool

    def __init__(
        out self,
        rest_local_offsets: List[Vec3],
        stiffness: Float32 = 18.0,
        drag: Float32 = 0.14,
        gravity: Float32 = -6.5,
        wind_scale: Float32 = 1.0,
        link_radius: Float32 = 0.025,
        max_root_step: Float32 = 0.35,
        max_cone_angle_rad: Float32 = 0.0,
    ):
        var n = len(rest_local_offsets)
        self.rest_local_offsets = List[Vec3](capacity=max(1, n))
        self.rest_lengths = List[Float32](capacity=max(1, n))
        for i in range(n):
            var off = rest_local_offsets[i]
            var l = off.length()
            if l < Float32(1e-5):
                off = Vec3(0.0, -0.001, 0.0)
                l = Float32(0.001)
            self.rest_local_offsets.append(off)
            self.rest_lengths.append(l)

        self.heads = List[Vec3](length=n, fill=Vec3())
        self.tails = List[Vec3](length=n, fill=Vec3())
        self.previous = List[Vec3](length=n, fill=Vec3())
        self.colliders = List[DirectSpringSphereCollider]()
        self.capsule_colliders = List[DirectSpringCapsuleCollider]()
        self.stiffness = max(Float32(0.0), stiffness)
        self.drag = max(Float32(0.0), min(Float32(1.0), drag))
        self.gravity = gravity
        self.wind_scale = wind_scale
        self.link_radius = max(Float32(0.0), link_radius)
        self.max_root_step = max(Float32(1e-4), max_root_step)
        self.max_cone_angle_rad = max(Float32(0.0), max_cone_angle_rad)
        self.accumulator = 0.0
        self.last_root_pos = Vec3()
        self.last_root_rot = Quat()
        self.ready = False
        self.reset(Vec3(), Quat())
        self.ready = False

    def reset(mut self, root_world_pos: Vec3, root_world_rot: Quat):
        var q = root_world_rot.normalized()
        var n = len(self.rest_local_offsets)
        if len(self.heads) != n:
            self.heads = List[Vec3](length=n, fill=Vec3())
            self.tails = List[Vec3](length=n, fill=Vec3())
            self.previous = List[Vec3](length=n, fill=Vec3())
        var cur_head = root_world_pos
        for i in range(n):
            var cur_tail = cur_head + q.rotate(self.rest_local_offsets[i])
            self.heads[i] = cur_head
            self.tails[i] = cur_tail
            self.previous[i] = cur_tail
            cur_head = cur_tail
        self.accumulator = 0.0
        self.last_root_pos = root_world_pos
        self.last_root_rot = q
        self.ready = True

    def add_sphere_collider(mut self, local_center: Vec3, radius: Float32):
        self.colliders.append(DirectSpringSphereCollider(local_center, max(Float32(0.0), radius)))

    def add_capsule_collider(mut self, local_a: Vec3, local_b: Vec3, radius: Float32):
        self.capsule_colliders.append(DirectSpringCapsuleCollider(local_a, local_b, max(Float32(0.0), radius)))

    def _project_link_constraints(
        self,
        head: Vec3,
        goal: Vec3,
        rest_len: Float32,
        candidate: Vec3,
        root_world_pos: Vec3,
        q_root: Quat,
    ) -> Vec3:
        var next = project_spring_cone_limit(head, goal, rest_len, candidate, self.max_cone_angle_rad)

        if len(self.colliders) == 0 and len(self.capsule_colliders) == 0:
            return next

        for _ in range(2):
            for c_idx in range(len(self.colliders)):
                var col = self.colliders[c_idx]
                var c_world = root_world_pos + q_root.rotate(col.local_center)
                var reach = col.radius + self.link_radius
                next = project_spring_sphere_circle(head, goal, rest_len, next, c_world, reach)

            for cap_i in range(len(self.capsule_colliders)):
                var cap = self.capsule_colliders[cap_i]
                var wa = root_world_pos + q_root.rotate(cap.local_a)
                var wb = root_world_pos + q_root.rotate(cap.local_b)
                var reach = cap.radius + self.link_radius
                next = project_spring_capsule_circle(head, goal, rest_len, next, wa, wb, reach)

            var arm_f = next - head
            var arm_f_len = arm_f.length()
            if arm_f_len > Float32(1e-6):
                next = head + arm_f * (rest_len / arm_f_len)
            else:
                next = goal
        return next

    def step(
        mut self,
        dt: Float32,
        root_world_pos: Vec3,
        root_world_rot: Quat,
        wind_world: Vec3 = Vec3(0.0, 0.0, 0.0),
    ):
        var n = len(self.rest_local_offsets)
        if n == 0:
            self.last_root_pos = root_world_pos
            self.last_root_rot = root_world_rot.normalized()
            return

        var q_root = root_world_rot.normalized()
        if not self.ready or len(self.tails) != n:
            self.reset(root_world_pos, q_root)
        else:
            var root_delta = root_world_pos - self.last_root_pos
            var root_dist = root_delta.length()
            var limit = max(Float32(1e-4), self.max_root_step)
            if root_dist > limit:
                var excess = root_delta * ((root_dist - limit) / root_dist)
                for i in range(n):
                    self.tails[i] = self.tails[i] + excess
                    self.previous[i] = self.previous[i] + excess
            self.last_root_pos = root_world_pos
            self.last_root_rot = q_root

        self.accumulator += max(Float32(0.0), dt)
        var substeps = 0
        var h = SPRING_STEP
        var pull_k = min(Float32(1.0), self.stiffness * h)
        var accel_dt2 = (Vec3(0.0, self.gravity, 0.0) + wind_world * self.wind_scale) * (h * h)

        while self.accumulator >= SPRING_STEP and substeps < SPRING_MAX_STEPS:
            for i in range(n):
                var head = root_world_pos if i == 0 else self.tails[i - 1]
                self.heads[i] = head
                var goal = head + q_root.rotate(self.rest_local_offsets[i])
                var rest_len = self.rest_lengths[i]
                var tail = self.tails[i]
                var inertia = (tail - self.previous[i]) * (Float32(1.0) - self.drag)
                var pull = (goal - tail) * pull_k
                var raw_next = tail + inertia + pull + accel_dt2
                var next = self._project_link_constraints(head, goal, rest_len, raw_next, root_world_pos, q_root)
                self.previous[i] = tail
                self.tails[i] = next
            self.accumulator -= SPRING_STEP
            substeps += 1

        if substeps == SPRING_MAX_STEPS:
            self.accumulator = 0.0
        elif substeps == 0:
            for i in range(n):
                var head = root_world_pos if i == 0 else self.tails[i - 1]
                self.heads[i] = head
                var goal = head + q_root.rotate(self.rest_local_offsets[i])
                var old_tail = self.tails[i]
                var new_tail = self._project_link_constraints(
                    head, goal, self.rest_lengths[i], old_tail, root_world_pos, q_root
                )
                self.previous[i] = self.previous[i] + (new_tail - old_tail)
                self.tails[i] = new_tail

    def link_count(self) -> Int:
        return len(self.rest_local_offsets)

    def world_head_pos(self, idx: Int) -> Vec3:
        var n = len(self.heads)
        if n == 0:
            return self.last_root_pos
        var c_idx = max(0, min(n - 1, idx))
        return self.heads[c_idx]

    def world_tail_pos(self, idx: Int) -> Vec3:
        var n = len(self.tails)
        if n == 0:
            return self.last_root_pos
        var c_idx = max(0, min(n - 1, idx))
        return self.tails[c_idx]

    def world_link_rot(self, idx: Int) -> Quat:
        var n = len(self.rest_local_offsets)
        if n == 0:
            return self.last_root_rot
        var c_idx = max(0, min(n - 1, idx))
        var rest_world_dir = self.last_root_rot.rotate(self.rest_local_offsets[c_idx]).normalized()
        var live_world_dir = (self.tails[c_idx] - self.heads[c_idx]).normalized()
        return rotation_between(rest_world_dir, live_world_dir).multiply(self.last_root_rot).normalized()

    def write_bin(self, mut out: BlobWriter):
        """Lossless binary snapshot codec for deterministic save/rollback roundtrips."""
        var n = len(self.rest_local_offsets)
        out.u32(UInt32(n))
        for i in range(n):
            out.vec3(self.rest_local_offsets[i])
            out.f32(self.rest_lengths[i] if i < len(self.rest_lengths) else self.rest_local_offsets[i].length())
            out.vec3(self.heads[i] if i < len(self.heads) else Vec3())
            out.vec3(self.tails[i] if i < len(self.tails) else Vec3())
            out.vec3(self.previous[i] if i < len(self.previous) else Vec3())
        out.u32(UInt32(len(self.colliders)))
        for i in range(len(self.colliders)):
            out.vec3(self.colliders[i].local_center)
            out.f32(self.colliders[i].radius)
        out.u32(UInt32(len(self.capsule_colliders)))
        for i in range(len(self.capsule_colliders)):
            out.vec3(self.capsule_colliders[i].local_a)
            out.vec3(self.capsule_colliders[i].local_b)
            out.f32(self.capsule_colliders[i].radius)
        out.f32(self.stiffness)
        out.f32(self.drag)
        out.f32(self.gravity)
        out.f32(self.wind_scale)
        out.f32(self.link_radius)
        out.f32(self.max_root_step)
        out.f32(self.max_cone_angle_rad)
        out.f32(self.accumulator)
        out.vec3(self.last_root_pos)
        out.quat(self.last_root_rot)
        out.boolean(self.ready)

    @staticmethod
    def read_bin(mut reader: BlobReader) raises -> Self:
        var n = Int(reader.u32())
        if reader.failed or n < 0 or n > 4096:
            raise Error("DirectSpringChain: invalid link count")
        var offsets = List[Vec3](capacity=n)
        var lengths = List[Float32](capacity=n)
        var heads = List[Vec3](capacity=n)
        var tails = List[Vec3](capacity=n)
        var prevs = List[Vec3](capacity=n)
        for _ in range(n):
            offsets.append(reader.vec3())
            lengths.append(reader.f32())
            heads.append(reader.vec3())
            tails.append(reader.vec3())
            prevs.append(reader.vec3())
        var chain = Self(offsets)
        chain.rest_lengths = lengths^
        chain.heads = heads^
        chain.tails = tails^
        chain.previous = prevs^
        var ns = Int(reader.u32())
        if reader.failed or ns < 0 or ns > 1024:
            raise Error("DirectSpringChain: invalid sphere collider count")
        for _ in range(ns):
            var lc = reader.vec3()
            var r = reader.f32()
            chain.colliders.append(DirectSpringSphereCollider(lc, r))
        var nc = Int(reader.u32())
        if reader.failed or nc < 0 or nc > 1024:
            raise Error("DirectSpringChain: invalid capsule collider count")
        for _ in range(nc):
            var la = reader.vec3()
            var lb = reader.vec3()
            var r = reader.f32()
            chain.capsule_colliders.append(DirectSpringCapsuleCollider(la, lb, r))
        chain.stiffness = reader.f32()
        chain.drag = reader.f32()
        chain.gravity = reader.f32()
        chain.wind_scale = reader.f32()
        chain.link_radius = reader.f32()
        chain.max_root_step = reader.f32()
        chain.max_cone_angle_rad = reader.f32()
        chain.accumulator = reader.f32()
        chain.last_root_pos = reader.vec3()
        chain.last_root_rot = reader.quat()
        chain.ready = reader.boolean()
        if reader.failed:
            raise Error("DirectSpringChain: truncated binary payload")
        return chain^
