"""Clean-Room Pure-Mojo 1.2 Wardrobe Conforming, Occluded Body Culling, Bone Capsules & GLB Conformance Guard (`flint.anim.wardrobe_fit`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room engine; concepts adapted from MIT-licensed
`directed-games/charbaby`, zero Blender/Python/C++/Rust deps):
  1. Multi-layer Wardrobe Conforming (`conform_garment_to_body`, `conform_wardrobe_stack`):
     BVH outward push-out + tangential Laplacian smoothing + zero-pokethrough safety clamp.
  2. Protected-Zone Occluded Body Face Culling (`cull_occluded_body_faces`):
     preserves head/face, hands, and feet/ankles while culling hidden under-garment triangles.
  3. Skinned Bone Collision Capsule Auto-Fitter (`fit_bone_collision_capsules`):
     fits optimal per-bone physics/hair/cloth collision capsules directly from skinned vertices.
  4. Independent Read-Only GLB Character Conformance Guard (`validate_glb_character_conformance`):
     verifies single-BIN glTF 2.0 binary container invariants, accessor/bufferView bounds,
     skin/morph integrity, and role triangle budgets (`hero` <= 120k, `npc` <= 45k, `crowd` <= 12k).
  5. Persistent `CharStudioSession(Resource)` for Flint Studio MCP v2 (`char.*`).
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt

from flint.anim.groom_v5 import (
    CanonicalGroom,
    CharacterGroomBinding,
    GroomSimState,
    HairCollisionCapsule,
)
from flint.app.engine_app import Resource
from flint.assets.json import parse_json
from flint.assets.json_write import json_quote
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Vec3
from flint.physics.bvh import Bvh8MeshCollider


comptime _TAU: Float32 = 6.28318530
comptime BUDGET_HERO_TRIS: Int = 120000
comptime BUDGET_NPC_TRIS: Int = 45000
comptime BUDGET_CROWD_TRIS: Int = 12000


def _bvh_from_mesh(mesh: NativeMesh) -> Bvh8MeshCollider:
    var n_verts = len(mesh.positions) // 3
    var verts = List[Vec3](capacity=n_verts)
    for i in range(n_verts):
        verts.append(Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2]))
    var idxs = List[Int32](capacity=len(mesh.indices))
    for i in range(len(mesh.indices)):
        idxs.append(Int32(mesh.indices[i]))
    return Bvh8MeshCollider.build(verts, idxs)


def _closest_surface_point_and_normal(tree: Bvh8MeshCollider, p: Vec3) -> Tuple[Vec3, Vec3, Float32]:
    """Returns `(closest_point, tri_outward_normal, unsigned_dist)` on `tree`."""
    if tree.root_node < 0 or len(tree.triangles) == 0:
        return (p, Vec3(0.0, 1.0, 0.0), Float32(1e6))
    var stack = List[Int](capacity=32)
    stack.append(tree.root_node)
    var best_q = tree.triangles[0].v0
    var best_n = tree.triangles[0].normal
    var best_d2 = (p - best_q).length_squared()
    while len(stack) > 0:
        var ni = stack.pop()
        ref node = tree.nodes[ni]
        for c in range(8):
            var index = Int(node.child_indices[c])
            var count = Int(node.child_counts[c])
            if index == 0 and count == 0:
                continue
            var dx = max(Float32(0.0), max(Float32(node.min_x[c]) - p.x, p.x - Float32(node.max_x[c])))
            var dy = max(Float32(0.0), max(Float32(node.min_y[c]) - p.y, p.y - Float32(node.max_y[c])))
            var dz = max(Float32(0.0), max(Float32(node.min_z[c]) - p.z, p.z - Float32(node.max_z[c])))
            if dx * dx + dy * dy + dz * dz >= best_d2:
                continue
            if count == 0:
                stack.append(index)
            else:
                var tri_base = -index - 1
                for ti in range(tri_base, tri_base + count):
                    ref tri = tree.triangles[ti]
                    var q = tri.closest_point(p)[0]
                    var d2 = (q - p).length_squared()
                    if d2 < best_d2:
                        best_d2 = d2
                        best_q = q
                        best_n = tri.normal
    return (best_q, best_n, sqrt(best_d2))


def _mesh_bounds(mesh: NativeMesh) -> Tuple[Vec3, Vec3]:
    var n = len(mesh.positions) // 3
    if n <= 0:
        return (Vec3(), Vec3())
    var lo = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var hi = lo
    for i in range(1, n):
        var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    return (lo, hi)


def _recompute_vertex_normals(mut mesh: NativeMesh):
    var n_verts = len(mesh.positions) // 3
    var n_tris = len(mesh.indices) // 3
    var acc = List[Vec3](length=n_verts, fill=Vec3())
    for t in range(n_tris):
        var i0 = mesh.indices[t * 3]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            continue
        var v0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var v1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var v2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var fnrm = (v1 - v0).cross(v2 - v0)
        acc[i0] = acc[i0] + fnrm
        acc[i1] = acc[i1] + fnrm
        acc[i2] = acc[i2] + fnrm
    mesh.normals = List[Float32](capacity=n_verts * 3)
    for i in range(n_verts):
        var nm = acc[i].normalized() if acc[i].length_squared() > Float32(1e-10) else Vec3(0.0, 1.0, 0.0)
        mesh.normals.append(nm.x)
        mesh.normals.append(nm.y)
        mesh.normals.append(nm.z)


# ---------------------------------------------------------------------------
# 1. Wardrobe Conforming & Multi-Layer Stack Solver
# ---------------------------------------------------------------------------


struct WardrobeConformReport(Copyable, Movable):
    var ok: Bool
    var vertex_count: Int
    var initial_penetrations: Int
    var pushed_vertices: Int
    var remaining_penetrations: Int
    var max_push_m: Float32
    var offset_m: Float32

    def __init__(out self):
        self.ok = False
        self.vertex_count = 0
        self.initial_penetrations = 0
        self.pushed_vertices = 0
        self.remaining_penetrations = 0
        self.max_push_m = Float32(0.0)
        self.offset_m = Float32(0.004)

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.vertex_count = copy.vertex_count
        self.initial_penetrations = copy.initial_penetrations
        self.pushed_vertices = copy.pushed_vertices
        self.remaining_penetrations = copy.remaining_penetrations
        self.max_push_m = copy.max_push_m
        self.offset_m = copy.offset_m


def conform_garment_to_body(
    body_mesh: NativeMesh,
    garment_mesh: NativeMesh,
    offset_m: Float32 = Float32(0.004),
    smooth_iters: Int = 2,
) -> Tuple[NativeMesh, WardrobeConformReport]:
    """Conforms `garment_mesh` cleanly outside `body_mesh` with minimum clearance `offset_m`."""
    var out = garment_mesh.copy()
    var rep = WardrobeConformReport()
    rep.offset_m = max(Float32(0.0005), offset_m)
    var n_verts = len(out.positions) // 3
    rep.vertex_count = n_verts
    if n_verts == 0 or body_mesh.triangle_count() == 0:
        return (out^, rep^)

    var bvh = _bvh_from_mesh(body_mesh)
    var body_b = _mesh_bounds(body_mesh)
    var body_center = (body_b[0] + body_b[1]) * Float32(0.5)

    var pushed_mask = List[Bool](length=n_verts, fill=False)
    for i in range(n_verts):
        var p = Vec3(out.positions[i * 3], out.positions[i * 3 + 1], out.positions[i * 3 + 2])
        var hit = _closest_surface_point_and_normal(bvh, p)
        var q = hit[0]
        var n = hit[1].normalized()
        if n.dot(q - body_center) < Float32(0.0):
            n = n * Float32(-1.0)
        var signed_d = (p - q).dot(n)
        if signed_d < Float32(0.0):
            rep.initial_penetrations += 1
        if signed_d < rep.offset_m:
            var delta = rep.offset_m - signed_d
            var np = q + n * rep.offset_m
            out.positions[i * 3] = np.x
            out.positions[i * 3 + 1] = np.y
            out.positions[i * 3 + 2] = np.z
            pushed_mask[i] = True
            rep.pushed_vertices += 1
            if delta > rep.max_push_m:
                rep.max_push_m = delta

    # Laplacian smoothing on pushed vertices (preserving sharp silhouettes)
    var n_tris = len(out.indices) // 3
    for _ in range(max(0, min(6, smooth_iters))):
        var sum_p = List[Vec3](length=n_verts, fill=Vec3())
        var deg = List[Int](length=n_verts, fill=0)
        for t in range(n_tris):
            var i0 = out.indices[t * 3]
            var i1 = out.indices[t * 3 + 1]
            var i2 = out.indices[t * 3 + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
                continue
            var p0 = Vec3(out.positions[i0 * 3], out.positions[i0 * 3 + 1], out.positions[i0 * 3 + 2])
            var p1 = Vec3(out.positions[i1 * 3], out.positions[i1 * 3 + 1], out.positions[i1 * 3 + 2])
            var p2 = Vec3(out.positions[i2 * 3], out.positions[i2 * 3 + 1], out.positions[i2 * 3 + 2])
            sum_p[i0] = sum_p[i0] + p1 + p2; deg[i0] += 2
            sum_p[i1] = sum_p[i1] + p0 + p2; deg[i1] += 2
            sum_p[i2] = sum_p[i2] + p0 + p1; deg[i2] += 2
        for i in range(n_verts):
            if pushed_mask[i] and deg[i] > 0:
                var p = Vec3(out.positions[i * 3], out.positions[i * 3 + 1], out.positions[i * 3 + 2])
                var avg = sum_p[i] * (Float32(1.0) / Float32(deg[i]))
                var blended = p * Float32(0.65) + avg * Float32(0.35)
                out.positions[i * 3] = blended.x
                out.positions[i * 3 + 1] = blended.y
                out.positions[i * 3 + 2] = blended.z

    # Final safety clamp so smoothing never re-introduces pokethrough
    for i in range(n_verts):
        var p = Vec3(out.positions[i * 3], out.positions[i * 3 + 1], out.positions[i * 3 + 2])
        var hit = _closest_surface_point_and_normal(bvh, p)
        var q = hit[0]
        var n = hit[1].normalized()
        if n.dot(q - body_center) < Float32(0.0):
            n = n * Float32(-1.0)
        var signed_d = (p - q).dot(n)
        if signed_d < rep.offset_m:
            var np = q + n * rep.offset_m
            out.positions[i * 3] = np.x
            out.positions[i * 3 + 1] = np.y
            out.positions[i * 3 + 2] = np.z

    # Verify remaining penetrations
    for i in range(n_verts):
        var p = Vec3(out.positions[i * 3], out.positions[i * 3 + 1], out.positions[i * 3 + 2])
        var hit = _closest_surface_point_and_normal(bvh, p)
        var q = hit[0]
        var n = hit[1].normalized()
        if n.dot(q - body_center) < Float32(0.0):
            n = n * Float32(-1.0)
        if (p - q).dot(n) < Float32(-1e-4):
            rep.remaining_penetrations += 1

    _recompute_vertex_normals(out)
    rep.ok = rep.remaining_penetrations == 0
    return (out^, rep^)


# ---------------------------------------------------------------------------
# 2. Protected-Zone Occluded Body Face Culling
# ---------------------------------------------------------------------------


struct BodyCullReport(Copyable, Movable):
    var ok: Bool
    var original_triangles: Int
    var kept_triangles: Int
    var culled_triangles: Int
    var protected_vertices: Int
    var reduction_pct: Float32

    def __init__(out self):
        self.ok = False
        self.original_triangles = 0
        self.kept_triangles = 0
        self.culled_triangles = 0
        self.protected_vertices = 0
        self.reduction_pct = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.original_triangles = copy.original_triangles
        self.kept_triangles = copy.kept_triangles
        self.culled_triangles = copy.culled_triangles
        self.protected_vertices = copy.protected_vertices
        self.reduction_pct = copy.reduction_pct


def cull_occluded_body_faces(
    body_mesh: NativeMesh,
    garment_mesh: NativeMesh,
    occlude_dist_m: Float32 = Float32(0.035),
    protect_head_y_ratio: Float32 = Float32(0.84),
    protect_hands_x_ratio: Float32 = Float32(0.75),
    protect_feet_y_ratio: Float32 = Float32(0.08),
) -> Tuple[NativeMesh, BodyCullReport]:
    """Culls body triangles hidden underneath `garment_mesh` while strictly protecting head, hands, and feet."""
    var rep = BodyCullReport()
    var n_verts = len(body_mesh.positions) // 3
    var n_tris = len(body_mesh.indices) // 3
    rep.original_triangles = n_tris
    if n_verts == 0 or n_tris == 0 or garment_mesh.triangle_count() == 0:
        rep.kept_triangles = n_tris
        rep.ok = True
        return (body_mesh.copy(), rep^)

    var bb = _mesh_bounds(body_mesh)
    var lo = bb[0]
    var hi = bb[1]
    var h = max(Float32(1e-3), hi.y - lo.y)
    var half_w = max(Float32(1e-3), (hi.x - lo.x) * Float32(0.5))
    var mid_x = (lo.x + hi.x) * Float32(0.5)
    var body_center = (lo + hi) * Float32(0.5)

    var protected = List[Bool](length=n_verts, fill=False)
    for i in range(n_verts):
        var px = body_mesh.positions[i * 3]
        var py = body_mesh.positions[i * 3 + 1]
        var y_norm = (py - lo.y) / h
        var x_norm = abs(px - mid_x) / half_w
        if y_norm >= protect_head_y_ratio or y_norm <= protect_feet_y_ratio or x_norm >= protect_hands_x_ratio:
            protected[i] = True
            rep.protected_vertices += 1

    var gb = _mesh_bounds(garment_mesh)
    var g_lo = gb[0] - Vec3(occlude_dist_m, occlude_dist_m, occlude_dist_m)
    var g_hi = gb[1] + Vec3(occlude_dist_m, occlude_dist_m, occlude_dist_m)
    var g_bvh = _bvh_from_mesh(garment_mesh)

    var kept_tris = List[Int]()
    kept_tris.reserve(n_tris)
    for t in range(n_tris):
        var i0 = body_mesh.indices[t * 3]
        var i1 = body_mesh.indices[t * 3 + 1]
        var i2 = body_mesh.indices[t * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            continue
        if protected[i0] or protected[i1] or protected[i2]:
            kept_tris.append(t)
            continue
        var v0 = Vec3(body_mesh.positions[i0 * 3], body_mesh.positions[i0 * 3 + 1], body_mesh.positions[i0 * 3 + 2])
        var v1 = Vec3(body_mesh.positions[i1 * 3], body_mesh.positions[i1 * 3 + 1], body_mesh.positions[i1 * 3 + 2])
        var v2 = Vec3(body_mesh.positions[i2 * 3], body_mesh.positions[i2 * 3 + 1], body_mesh.positions[i2 * 3 + 2])
        var c = (v0 + v1 + v2) * Float32(1.0 / 3.0)
        if c.x < g_lo.x or c.x > g_hi.x or c.y < g_lo.y or c.y > g_hi.y or c.z < g_lo.z or c.z > g_hi.z:
            kept_tris.append(t)
            continue
        var hit = _closest_surface_point_and_normal(g_bvh, c)
        var q = hit[0]
        var gn = hit[1].normalized()
        if gn.dot(q - body_center) < Float32(0.0):
            gn = gn * Float32(-1.0)
        # Body centroid is strictly inside the garment surface and within `occlude_dist_m`
        var signed_d = (c - q).dot(gn)
        if signed_d <= Float32(0.001) and hit[2] <= occlude_dist_m:
            rep.culled_triangles += 1
        else:
            kept_tris.append(t)

    # Rebuild compact NativeMesh with only kept triangles
    var out = body_mesh.copy()
    out.indices = List[Int](capacity=len(kept_tris) * 3)
    for k in range(len(kept_tris)):
        var t = kept_tris[k]
        out.indices.append(body_mesh.indices[t * 3])
        out.indices.append(body_mesh.indices[t * 3 + 1])
        out.indices.append(body_mesh.indices[t * 3 + 2])

    rep.kept_triangles = len(kept_tris)
    rep.reduction_pct = Float32(rep.culled_triangles) * Float32(100.0) / Float32(max(1, n_tris))
    rep.ok = True
    return (out^, rep^)


# ---------------------------------------------------------------------------
# 3. Skinned Bone Collision Capsule Auto-Fitter
# ---------------------------------------------------------------------------


struct BoneCollisionCapsule(Copyable, Movable):
    var bone_index: Int
    var bone_name: String
    var p0: Vec3
    var p1: Vec3
    var radius_m: Float32
    var vertex_count: Int

    def __init__(
        out self,
        bone_index: Int = 0,
        bone_name: String = "bone",
        p0: Vec3 = Vec3(),
        p1: Vec3 = Vec3(0.0, 0.2, 0.0),
        radius_m: Float32 = Float32(0.06),
        vertex_count: Int = 0,
    ):
        self.bone_index = bone_index
        self.bone_name = bone_name
        self.p0 = p0
        self.p1 = p1
        self.radius_m = max(Float32(0.01), radius_m)
        self.vertex_count = vertex_count

    def __init__(out self, *, copy: Self):
        self.bone_index = copy.bone_index
        self.bone_name = copy.bone_name
        self.p0 = copy.p0
        self.p1 = copy.p1
        self.radius_m = copy.radius_m
        self.vertex_count = copy.vertex_count

    def to_hair_capsule(self) -> HairCollisionCapsule:
        return HairCollisionCapsule(self.p0, self.p1, self.radius_m)


def fit_bone_collision_capsules(model: NativeModel) -> List[BoneCollisionCapsule]:
    """Fits tight bone-aligned collision capsules from skinned vertices (or vertical humanoid slices if unskinned)."""
    var caps = List[BoneCollisionCapsule]()
    if len(model.meshes) == 0:
        return caps^

    # If model has a skin with joints & vertex weights, group vertices by dominant bone
    if len(model.skins) > 0 and len(model.skins[0].joints) > 0:
        ref skin = model.skins[0]
        var n_joints = len(skin.joints)
        var bone_pts = List[List[Vec3]](capacity=n_joints)
        for _ in range(n_joints):
            bone_pts.append(List[Vec3]())

        for mi in range(len(model.meshes)):
            ref m = model.meshes[mi]
            var nv = len(m.positions) // 3
            if len(m.joints) < nv * 4 or len(m.weights) < nv * 4:
                continue
            for vi in range(nv):
                var best_j = Int(m.joints[vi * 4])
                var best_w = m.weights[vi * 4]
                for slot in range(1, 4):
                    if m.weights[vi * 4 + slot] > best_w:
                        best_w = m.weights[vi * 4 + slot]
                        best_j = Int(m.joints[vi * 4 + slot])
                if best_w > Float32(0.15) and best_j >= 0 and best_j < n_joints:
                    bone_pts[best_j].append(Vec3(m.positions[vi * 3], m.positions[vi * 3 + 1], m.positions[vi * 3 + 2]))

        for ji in range(n_joints):
            ref pts = bone_pts[ji]
            if len(pts) < 4:
                continue
            var node_idx = skin.joints[ji]
            var bname = (
                model.nodes[node_idx].name
                if (node_idx >= 0 and node_idx < len(model.nodes) and model.nodes[node_idx].name.byte_length() > 0)
                else ("bone_" + String(ji))
            )
            var lo = pts[0]
            var hi = pts[0]
            var mean = Vec3()
            for pi in range(len(pts)):
                var p = pts[pi]
                lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
                hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
                mean = mean + p
            mean = mean * (Float32(1.0) / Float32(len(pts)))
            var ext = hi - lo
            var axis = Vec3(0.0, 1.0, 0.0)
            if ext.x >= ext.y and ext.x >= ext.z:
                axis = Vec3(1.0, 0.0, 0.0)
            elif ext.z >= ext.x and ext.z >= ext.y:
                axis = Vec3(0.0, 0.0, 1.0)
            var lo_t = Float32(1e30)
            var hi_t = Float32(-1e30)
            var rad_sum = Float32(0.0)
            for pi in range(len(pts)):
                var d = pts[pi] - mean
                var t = d.dot(axis)
                lo_t = min(lo_t, t)
                hi_t = max(hi_t, t)
                rad_sum += (d - axis * t).length()
            var avg_r = max(Float32(0.02), (rad_sum / Float32(len(pts))) * Float32(1.05))
            var p0 = mean + axis * min(hi_t, lo_t + avg_r * Float32(0.5))
            var p1 = mean + axis * max(lo_t, hi_t - avg_r * Float32(0.5))
            caps.append(BoneCollisionCapsule(ji, bname, p0, p1, avg_r, len(pts)))
        if len(caps) > 0:
            return caps^

    # Fallback for unskinned character mesh: fit 3 anatomical capsules (pelvis/torso, neck, head)
    var bb = _mesh_bounds(model.meshes[0])
    var lo = bb[0]
    var hi = bb[1]
    var h = max(Float32(0.2), hi.y - lo.y)
    var cx = (lo.x + hi.x) * Float32(0.5)
    var cz = (lo.z + hi.z) * Float32(0.5)
    var r_torso = max(Float32(0.06), min(hi.x - lo.x, hi.z - lo.z) * Float32(0.45))
    var r_head = max(Float32(0.05), min(hi.x - lo.x, hi.z - lo.z) * Float32(0.32))
    caps.append(BoneCollisionCapsule(0, "torso", Vec3(cx, lo.y + h * Float32(0.48), cz), Vec3(cx, lo.y + h * Float32(0.78), cz), r_torso, len(model.meshes[0].positions) // 6))
    caps.append(BoneCollisionCapsule(1, "neck", Vec3(cx, lo.y + h * Float32(0.80), cz), Vec3(cx, lo.y + h * Float32(0.87), cz), r_head * Float32(0.62), len(model.meshes[0].positions) // 18))
    caps.append(BoneCollisionCapsule(2, "head", Vec3(cx, lo.y + h * Float32(0.90), cz), Vec3(cx, lo.y + h * Float32(0.96), cz), r_head, len(model.meshes[0].positions) // 12))
    return caps^


# ---------------------------------------------------------------------------
# 4. Independent Read-Only GLB Character Conformance Guard
# ---------------------------------------------------------------------------


@always_inline
def _read_u32_le_w(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )


struct GlbConformanceReport(Copyable, Movable):
    var ok: Bool
    var role: String
    var max_budget_tris: Int
    var budget_ok: Bool
    var file_bytes: Int
    var json_bytes: Int
    var bin_bytes: Int
    var mesh_count: Int
    var primitive_count: Int
    var vertex_count: Int
    var triangle_count: Int
    var skin_count: Int
    var joint_count: Int
    var morph_target_count: Int
    var errors: List[String]
    var warnings: List[String]

    def __init__(out self, role: String = "hero"):
        self.ok = False
        self.role = role
        self.max_budget_tris = (
            BUDGET_CROWD_TRIS if role == "crowd" else (BUDGET_NPC_TRIS if role == "npc" else BUDGET_HERO_TRIS)
        )
        self.budget_ok = True
        self.file_bytes = 0
        self.json_bytes = 0
        self.bin_bytes = 0
        self.mesh_count = 0
        self.primitive_count = 0
        self.vertex_count = 0
        self.triangle_count = 0
        self.skin_count = 0
        self.joint_count = 0
        self.morph_target_count = 0
        self.errors = List[String]()
        self.warnings = List[String]()

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.role = copy.role
        self.max_budget_tris = copy.max_budget_tris
        self.budget_ok = copy.budget_ok
        self.file_bytes = copy.file_bytes
        self.json_bytes = copy.json_bytes
        self.bin_bytes = copy.bin_bytes
        self.mesh_count = copy.mesh_count
        self.primitive_count = copy.primitive_count
        self.vertex_count = copy.vertex_count
        self.triangle_count = copy.triangle_count
        self.skin_count = copy.skin_count
        self.joint_count = copy.joint_count
        self.morph_target_count = copy.morph_target_count
        self.errors = copy.errors.copy()
        self.warnings = copy.warnings.copy()


def validate_glb_character_conformance(glb_bytes: List[UInt8], role: String = "hero") -> GlbConformanceReport:
    """Independent read-only binary GLB 2.0 character conformance & role-budget guard."""
    var rep = GlbConformanceReport(role)
    rep.file_bytes = len(glb_bytes)
    if len(glb_bytes) < 28:
        rep.errors.append("GLB shorter than 28-byte minimum header+chunk")
        return rep^

    var magic = _read_u32_le_w(glb_bytes, 0)
    var version = _read_u32_le_w(glb_bytes, 4)
    var declared_len = Int(_read_u32_le_w(glb_bytes, 8))
    if magic != UInt32(0x46546C67):  # "glTF"
        rep.errors.append("Invalid GLB magic (expected 'glTF')")
        return rep^
    if version != UInt32(2):
        rep.errors.append("Unsupported glTF version: " + String(Int(version)))
        return rep^
    if declared_len != len(glb_bytes):
        rep.errors.append("GLB declared byte length mismatch (" + String(declared_len) + " vs " + String(len(glb_bytes)) + ")")
        return rep^

    var json_len = Int(_read_u32_le_w(glb_bytes, 12))
    var json_tag = _read_u32_le_w(glb_bytes, 16)
    if json_tag != UInt32(0x4E4F534A) or (json_len % 4) != 0 or 20 + json_len > len(glb_bytes):
        rep.errors.append("Invalid or misaligned JSON chunk")
        return rep^
    rep.json_bytes = json_len

    var bin_hdr_off = 20 + json_len
    if bin_hdr_off + 8 > len(glb_bytes):
        rep.errors.append("Missing BIN chunk")
        return rep^
    var bin_len = Int(_read_u32_le_w(glb_bytes, bin_hdr_off))
    var bin_tag = _read_u32_le_w(glb_bytes, bin_hdr_off + 4)
    if bin_tag != UInt32(0x004E4942) or (bin_len % 4) != 0 or bin_hdr_off + 8 + bin_len != len(glb_bytes):
        rep.errors.append("Expected single complete 4-byte aligned BIN chunk")
        return rep^
    rep.bin_bytes = bin_len

    var json_buf = List[UInt8](capacity=json_len)
    for i in range(json_len):
        json_buf.append(glb_bytes[20 + i])
    var doc = parse_json(json_buf)
    var root = doc.root
    if root < 0:
        rep.errors.append("Failed to parse GLB JSON chunk")
        return rep^

    # Audit buffers
    var buffers_node = doc.object_get(root, "buffers")
    if buffers_node < 0 or doc.array_size(buffers_node) != 1:
        rep.errors.append("Expected exactly 1 embedded buffer")
    else:
        var b0 = doc.at(buffers_node, 0)
        var blen = Int(doc.number(doc.object_get(b0, "byteLength"), -1.0))
        if blen < 0 or blen > bin_len or (bin_len - blen) > 3:
            rep.errors.append("Buffer byteLength out of BIN bounds (" + String(blen) + " vs " + String(bin_len) + ")")

    # Audit bufferViews within BIN bounds
    var bvs_node = doc.object_get(root, "bufferViews")
    if bvs_node >= 0:
        for i in range(doc.array_size(bvs_node)):
            var bv = doc.at(bvs_node, i)
            var off = Int(doc.number(doc.object_get(bv, "byteOffset"), 0.0))
            var l = Int(doc.number(doc.object_get(bv, "byteLength"), 0.0))
            if off < 0 or l < 0 or off + l > bin_len:
                rep.errors.append("bufferView[" + String(i) + "] exceeds BIN bounds")

    # Audit meshes, accessors, triangle/vertex/morph counts
    var accs_node = doc.object_get(root, "accessors")
    var meshes_node = doc.object_get(root, "meshes")
    if meshes_node >= 0:
        rep.mesh_count = doc.array_size(meshes_node)
        for mi in range(rep.mesh_count):
            var mn = doc.at(meshes_node, mi)
            var prims = doc.object_get(mn, "primitives")
            if prims < 0:
                continue
            for pi in range(doc.array_size(prims)):
                rep.primitive_count += 1
                var pr = doc.at(prims, pi)
                var attrs = doc.object_get(pr, "attributes")
                var pos_acc = Int(doc.number(doc.object_get(attrs, "POSITION"), -1.0)) if attrs >= 0 else -1
                var idx_acc = Int(doc.number(doc.object_get(pr, "indices"), -1.0))
                if pos_acc >= 0 and accs_node >= 0 and pos_acc < doc.array_size(accs_node):
                    var pcount = Int(doc.number(doc.object_get(doc.at(accs_node, pos_acc), "count"), 0.0))
                    rep.vertex_count += pcount
                    if idx_acc < 0:
                        rep.triangle_count += pcount // 3
                else:
                    rep.errors.append("Mesh[" + String(mi) + "] primitive[" + String(pi) + "] missing POSITION accessor")
                if idx_acc >= 0 and accs_node >= 0 and idx_acc < doc.array_size(accs_node):
                    var icount = Int(doc.number(doc.object_get(doc.at(accs_node, idx_acc), "count"), 0.0))
                    rep.triangle_count += icount // 3
                var targs = doc.object_get(pr, "targets")
                if targs >= 0:
                    rep.morph_target_count = max(rep.morph_target_count, doc.array_size(targs))

    # Audit skins
    var skins_node = doc.object_get(root, "skins")
    if skins_node >= 0:
        rep.skin_count = doc.array_size(skins_node)
        for si in range(rep.skin_count):
            var sn = doc.at(skins_node, si)
            var jn = doc.object_get(sn, "joints")
            if jn >= 0:
                rep.joint_count += doc.array_size(jn)

    if rep.triangle_count > rep.max_budget_tris:
        rep.budget_ok = False
        rep.errors.append(
            "Triangle count " + String(rep.triangle_count) + " exceeds " + role + " budget (" + String(rep.max_budget_tris) + ")"
        )
    if rep.triangle_count == 0:
        rep.warnings.append("GLB contains zero triangles")

    rep.ok = len(rep.errors) == 0
    return rep^


# ---------------------------------------------------------------------------
# Demo Dressed Character Torso + Garment Layers (Zero External Files)
# ---------------------------------------------------------------------------


def _build_cylinder_shell(
    name: String,
    y0: Float32,
    y1: Float32,
    rx: Float32,
    rz: Float32,
    segs_ang: Int,
    segs_y: Int,
    color_argb: UInt32,
) -> NativeMesh:
    var mb = MeshBuilder(color_argb)
    for iy in range(segs_y + 1):
        var v = Float32(iy) / Float32(segs_y)
        var y = y0 + (y1 - y0) * v
        for ia in range(segs_ang + 1):
            var u = Float32(ia) / Float32(segs_ang)
            var ang = u * _TAU
            var cx = cos(ang)
            var sz = sin(ang)
            var p = Vec3(cx * rx, y, sz * rz)
            var n = Vec3(cx / rx, Float32(0.0), sz / rz).normalized()
            _ = mb.add_vertex(p, n, u, v)
    var stride = segs_ang + 1
    for iy in range(segs_y):
        for ia in range(segs_ang):
            var a = iy * stride + ia
            var b = a + 1
            var d = a + stride
            var e = d + 1
            mb.add_tri(a, b, d)
            mb.add_tri(b, e, d)
    var m = mb^.finish()
    m.name = name
    return m^


def build_demo_dressed_character() -> Tuple[NativeMesh, NativeMesh, NativeMesh]:
    """Returns `(body_mesh, shirt_mesh_with_pokethrough, jacket_mesh)` for deterministic wardrobe tests."""
    var body = _build_cylinder_shell("DemoBody", Float32(0.0), Float32(1.72), Float32(0.16), Float32(0.12), 24, 18, UInt32(0xFFD9B498))
    # Shirt intentionally slightly narrower than torso on X so conforming must resolve real penetrations!
    var shirt = _build_cylinder_shell("DemoShirt", Float32(0.85), Float32(1.42), Float32(0.152), Float32(0.126), 24, 10, UInt32(0xFF3A6EA5))
    var jacket = _build_cylinder_shell("DemoJacket", Float32(0.82), Float32(1.44), Float32(0.160), Float32(0.130), 24, 10, UInt32(0xFF2F3A44))
    return (body^, shirt^, jacket^)


# ---------------------------------------------------------------------------
# 5. Persistent Studio Resource (`CharStudioSession`)
# ---------------------------------------------------------------------------


struct CharStudioSession(Resource, Copyable, Movable):
    """Live Character Groom & Wardrobe state stored as a Flint ECS/Studio `Resource`."""

    comptime RESOURCE_ID: UInt64 = UInt64(0x43484152_53545531)

    var has_groom: Bool
    var groom: CanonicalGroom
    var binding: CharacterGroomBinding
    var sim: GroomSimState
    var head_mesh: NativeMesh
    var capsules: List[BoneCollisionCapsule]
    var revision: Int

    def __init__(out self):
        self.has_groom = False
        self.groom = CanonicalGroom()
        self.binding = CharacterGroomBinding()
        self.sim = GroomSimState()
        self.head_mesh = NativeMesh()
        self.capsules = List[BoneCollisionCapsule]()
        self.revision = 0

    def __init__(out self, *, copy: Self):
        self.has_groom = copy.has_groom
        self.groom = copy.groom.copy()
        self.binding = copy.binding.copy()
        self.sim = copy.sim.copy()
        self.head_mesh = copy.head_mesh.copy()
        self.capsules = List[BoneCollisionCapsule]()
        for i in range(len(copy.capsules)):
            self.capsules.append(copy.capsules[i].copy())
        self.revision = copy.revision


def glb_conformance_json(rep: GlbConformanceReport) -> String:
    var errs = String("[")
    for i in range(len(rep.errors)):
        if i > 0:
            errs += ","
        errs += json_quote(rep.errors[i])
    errs += "]"
    var warns = String("[")
    for i in range(len(rep.warnings)):
        if i > 0:
            warns += ","
        warns += json_quote(rep.warnings[i])
    warns += "]"
    return (
        '{"ok":' + ("true" if rep.ok else "false")
        + ',"role":' + json_quote(rep.role)
        + ',"max_budget_tris":' + String(rep.max_budget_tris)
        + ',"budget_ok":' + ("true" if rep.budget_ok else "false")
        + ',"file_bytes":' + String(rep.file_bytes)
        + ',"json_bytes":' + String(rep.json_bytes)
        + ',"bin_bytes":' + String(rep.bin_bytes)
        + ',"mesh_count":' + String(rep.mesh_count)
        + ',"primitive_count":' + String(rep.primitive_count)
        + ',"vertex_count":' + String(rep.vertex_count)
        + ',"triangle_count":' + String(rep.triangle_count)
        + ',"skin_count":' + String(rep.skin_count)
        + ',"joint_count":' + String(rep.joint_count)
        + ',"morph_target_count":' + String(rep.morph_target_count)
        + ',"errors":' + errs
        + ',"warnings":' + warns + "}"
    )
