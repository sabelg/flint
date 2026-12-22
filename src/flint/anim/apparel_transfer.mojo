"""Weight-Transfer Apparel Skinning & Rigid Bone Attachment (`flint.anim.apparel_transfer`).

100% Pure Mojo 1.2:
  - `transfer_skin_weights(apparel, body, cfg)`: Transfers 4-bone skeletal skinning weights
    from a rigged base `body: NativeMesh` onto an unrigged procedural/AI-generated apparel
    mesh using exact closest-point-on-triangle barycentric projection + optional Laplacian
    weight smoothing across apparel edges.
  - `attach_rigid_to_bone(prop, [skin,] bone_index, offset, rot_deg, scale, ...)`: Transforms a
    rigid weapon/prop mesh from bone-local space into mesh bind space (using `bone_bind_world`
    or `inv(skin.inverse_bind)`) and binds 100% weight to `bone_index` for glTF skinning.
"""
from std.collections import List
from std.math import abs, max, min, sqrt
from flint.anim.char_refine import weld_uv_seam_weights as _char_weld_uv_seam_weights
from flint.assets.model import NativeMesh, NativeSkin
from flint.core.math import Mat4, Quat, Vec3
from flint.core.transform import trs


struct TransferConfig(Copyable, Movable):
    var max_distance: Float32
    var smooth_iters: Int
    var smooth_alpha: Float32
    var min_normal_dot: Float32       # <= -1 disables normal culling; e.g. 0.0 rejects backface matches
    var weld_uv_seams: Bool           # averages coincident UV-seam vertices after transfer/smoothing
    var max_influences: Int           # 4 or 8 bone influences per vertex (default 8)
    var transfer_morphs: Bool         # barycentrically transfer body morph position/normal/tangent deltas
    var morph_falloff_distance: Float32  # > 0 enables C1 smoothstep distance attenuation on morph deltas (meters)

    def __init__(
        out self,
        max_distance: Float32 = 1.0e6,
        smooth_iters: Int = 2,
        smooth_alpha: Float32 = 0.35,
        min_normal_dot: Float32 = -1.0,
        weld_uv_seams: Bool = True,
        max_influences: Int = 8,
        transfer_morphs: Bool = True,
        morph_falloff_distance: Float32 = 0.0,
    ):
        self.max_distance = max_distance
        self.smooth_iters = smooth_iters
        self.smooth_alpha = smooth_alpha
        self.min_normal_dot = min_normal_dot
        self.weld_uv_seams = weld_uv_seams
        self.max_influences = 8 if max_influences > 4 else 4
        self.transfer_morphs = transfer_morphs
        self.morph_falloff_distance = max(Float32(0.0), morph_falloff_distance)


@always_inline
def morph_distance_attenuation(dist: Float32, falloff_distance: Float32) -> Float32:
    """C1 smoothstep distance attenuation factor in `[0, 1]` for transferred body morph deltas.
    Returns `1.0` when `falloff_distance <= 0` (attenuation disabled)."""
    if falloff_distance <= Float32(1.0e-5):
        return Float32(1.0)
    var u = max(Float32(0.0), min(Float32(1.0), dist / falloff_distance))
    return Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)


struct TransferReport(Copyable, ImplicitlyCopyable, Movable):
    var vertices_transferred: Int
    var mean_distance: Float32
    var max_distance_observed: Float32
    var smooth_passes: Int
    var max_influences_used: Int
    var extra_influence_vertices: Int
    var morph_targets_transferred: Int

    def __init__(out self):
        self.vertices_transferred = 0
        self.mean_distance = 0.0
        self.max_distance_observed = 0.0
        self.smooth_passes = 0
        self.max_influences_used = 4
        self.extra_influence_vertices = 0
        self.morph_targets_transferred = 0

    def to_json(self) -> String:
        return (
            "{\"ok\":"
            + ("true" if self.vertices_transferred > 0 else "false")
            + ",\"verts\":"
            + String(self.vertices_transferred)
            + ",\"mean_dist\":"
            + String(self.mean_distance)
            + ",\"max_dist\":"
            + String(self.max_distance_observed)
            + ",\"smooth_passes\":"
            + String(self.smooth_passes)
            + ",\"max_influences\":"
            + String(self.max_influences_used)
            + ",\"extra_influence_verts\":"
            + String(self.extra_influence_vertices)
            + ",\"morph_targets\":"
            + String(self.morph_targets_transferred)
            + "}"
        )


def _mesh_pos(m: NativeMesh, vi: Int) -> Vec3:
    var b = vi * 3
    return Vec3(m.positions[b], m.positions[b + 1], m.positions[b + 2])


def _closest_point_on_tri(
    p: Vec3, a: Vec3, b: Vec3, c: Vec3
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Exact Voronoi-region closest point on triangle (a, b, c) to `p`.
    Returns `(dist_sq, w_a, w_b, w_c)` with `w_a + w_b + w_c == 1`."""
    var ab = b - a
    var ac = c - a
    var ap = p - a
    var d1 = ab.dot(ap)
    var d2 = ac.dot(ap)
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return ((p - a).length_squared(), Float32(1.0), Float32(0.0), Float32(0.0))

    var bp = p - b
    var d3 = ab.dot(bp)
    var d4 = ac.dot(bp)
    if d3 >= Float32(0.0) and d4 <= d3:
        return ((p - b).length_squared(), Float32(0.0), Float32(1.0), Float32(0.0))

    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        var v = d1 / (d1 - d3)
        var q = a + ab * v
        return ((p - q).length_squared(), Float32(1.0) - v, v, Float32(0.0))

    var cp = p - c
    var d5 = ab.dot(cp)
    var d6 = ac.dot(cp)
    if d6 >= Float32(0.0) and d5 <= d6:
        return ((p - c).length_squared(), Float32(0.0), Float32(0.0), Float32(1.0))

    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        var w = d2 / (d2 - d6)
        var q = a + ac * w
        return ((p - q).length_squared(), Float32(1.0) - w, Float32(0.0), w)

    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        var denom = (d4 - d3) + (d5 - d6)
        var w = (d4 - d3) / denom
        var q = b + (c - b) * w
        return ((p - q).length_squared(), Float32(0.0), Float32(1.0) - w, w)

    var denom = Float32(1.0) / (va + vb + vc)
    var v = vb * denom
    var w = vc * denom
    var u = Float32(1.0) - v - w
    var q = a * u + b * v + c * w
    return ((p - q).length_squared(), u, v, w)


def _accumulate_top4(
    cand_j: List[UInt16],
    cand_w: List[Float32],
    mut out_joints: List[UInt16],
    mut out_weights: List[Float32],
    dst_v: Int,
):
    var used = List[Bool](length=len(cand_j), fill=False)
    var top_j = List[UInt16](length=4, fill=UInt16(0))
    var top_w = List[Float32](length=4, fill=Float32(0.0))
    var total = Float32(0.0)
    for slot in range(4):
        var best_i = -1
        var best_v = Float32(-1.0)
        for i in range(len(cand_j)):
            if not used[i] and cand_w[i] > best_v:
                best_v = cand_w[i]
                best_i = i
        if best_i < 0 or best_v <= Float32(1.0e-6):
            break
        used[best_i] = True
        top_j[slot] = cand_j[best_i]
        top_w[slot] = best_v
        total += best_v
    var inv = Float32(1.0) / total if total > Float32(1.0e-6) else Float32(0.0)
    for k in range(4):
        out_joints[dst_v * 4 + k] = top_j[k]
        out_weights[dst_v * 4 + k] = (
            top_w[k] * inv if total > Float32(1.0e-6) else (Float32(1.0) if k == 0 else Float32(0.0))
        )


def _accumulate_top8(
    cand_j: List[UInt16],
    cand_w: List[Float32],
    mut out_joints: List[UInt16],
    mut out_weights: List[Float32],
    mut out_joints_extra: List[UInt16],
    mut out_weights_extra: List[Float32],
    dst_v: Int,
):
    var used = List[Bool](length=len(cand_j), fill=False)
    var top_j = List[UInt16](length=8, fill=UInt16(0))
    var top_w = List[Float32](length=8, fill=Float32(0.0))
    var total = Float32(0.0)
    for slot in range(8):
        var best_i = -1
        var best_v = Float32(-1.0)
        for i in range(len(cand_j)):
            if not used[i] and cand_w[i] > best_v:
                best_v = cand_w[i]
                best_i = i
        if best_i < 0 or best_v <= Float32(1.0e-6):
            break
        used[best_i] = True
        top_j[slot] = cand_j[best_i]
        top_w[slot] = best_v
        total += best_v
    var inv = Float32(1.0) / total if total > Float32(1.0e-6) else Float32(0.0)
    for k in range(4):
        out_joints[dst_v * 4 + k] = top_j[k]
        out_weights[dst_v * 4 + k] = (
            top_w[k] * inv if total > Float32(1.0e-6) else (Float32(1.0) if k == 0 else Float32(0.0))
        )
        out_joints_extra[dst_v * 4 + k] = top_j[4 + k]
        out_weights_extra[dst_v * 4 + k] = top_w[4 + k] * inv if total > Float32(1.0e-6) else Float32(0.0)


def _add_joint_weight(mut cj: List[UInt16], mut cw: List[Float32], j: UInt16, w: Float32):
    if w <= Float32(1.0e-6):
        return
    for i in range(len(cj)):
        if cj[i] == j:
            cw[i] += w
            return
    cj.append(j)
    cw.append(w)


@fieldwise_init
struct _TriBvhNode(Copyable, ImplicitlyCopyable, Movable):
    var bmin: Vec3
    var bmax: Vec3
    var left: Int
    var right: Int
    var start: Int
    var count: Int


@always_inline
def _aabb_dist_sq(p: Vec3, bmin: Vec3, bmax: Vec3) -> Float32:
    var dx = (bmin.x - p.x) if p.x < bmin.x else ((p.x - bmax.x) if p.x > bmax.x else Float32(0.0))
    var dy = (bmin.y - p.y) if p.y < bmin.y else ((p.y - bmax.y) if p.y > bmax.y else Float32(0.0))
    var dz = (bmin.z - p.z) if p.z < bmin.z else ((p.z - bmax.z) if p.z > bmax.z else Float32(0.0))
    return dx * dx + dy * dy + dz * dz


def _build_tri_bvh_node(
    mut nodes: List[_TriBvhNode],
    mut order: List[Int],
    bmin: List[Vec3],
    bmax: List[Vec3],
    centroids: List[Vec3],
    start: Int,
    count: Int,
) -> Int:
    var lo = Vec3(1.0e30, 1.0e30, 1.0e30)
    var hi = Vec3(-1.0e30, -1.0e30, -1.0e30)
    var clo = Vec3(1.0e30, 1.0e30, 1.0e30)
    var chi = Vec3(-1.0e30, -1.0e30, -1.0e30)
    for k in range(start, start + count):
        var f = order[k]
        lo = Vec3(min(lo.x, bmin[f].x), min(lo.y, bmin[f].y), min(lo.z, bmin[f].z))
        hi = Vec3(max(hi.x, bmax[f].x), max(hi.y, bmax[f].y), max(hi.z, bmax[f].z))
        var c = centroids[f]
        clo = Vec3(min(clo.x, c.x), min(clo.y, c.y), min(clo.z, c.z))
        chi = Vec3(max(chi.x, c.x), max(chi.y, c.y), max(chi.z, c.z))
    var idx = len(nodes)
    nodes.append(_TriBvhNode(lo, hi, -1, -1, start, count))
    if count <= 8:
        return idx
    var ext = chi - clo
    var axis = 0
    if ext.y >= ext.x and ext.y >= ext.z:
        axis = 1
    elif ext.z >= ext.x and ext.z >= ext.y:
        axis = 2
    var mid_val = (
        (clo.x + chi.x) * Float32(0.5)
        if axis == 0
        else ((clo.y + chi.y) * Float32(0.5) if axis == 1 else (clo.z + chi.z) * Float32(0.5))
    )
    var i = start
    var j = start + count - 1
    while i <= j:
        var cf = centroids[order[i]]
        var cv = cf.x if axis == 0 else (cf.y if axis == 1 else cf.z)
        if cv < mid_val:
            i += 1
        else:
            var tmp = order[i]
            order[i] = order[j]
            order[j] = tmp
            j -= 1
    var left_cnt = i - start
    if left_cnt <= 0 or left_cnt >= count:
        left_cnt = count // 2
    var left_i = _build_tri_bvh_node(nodes, order, bmin, bmax, centroids, start, left_cnt)
    var right_i = _build_tri_bvh_node(nodes, order, bmin, bmax, centroids, start + left_cnt, count - left_cnt)
    nodes[idx].left = left_i
    nodes[idx].right = right_i
    nodes[idx].count = 0
    return idx


def _weld_uv_seam_weights_8(mut mesh: NativeMesh, pos_eps: Float32 = Float32(1.0e-4)) -> Int:
    """Averages 8-influence skin weights (`joints`/`weights` + `joints_extra`/`weights_extra`)
    across coincident UV-split vertices so seams never crack during 8-bone skinning."""
    var vc = mesh.vertex_count()
    if vc == 0 or len(mesh.joints) < vc * 4 or len(mesh.weights) < vc * 4:
        return 0
    if not mesh.has_extra_influences():
        return _char_weld_uv_seam_weights(mesh, pos_eps)
    var eps2 = pos_eps * pos_eps
    var visited = List[Bool](length=vc, fill=False)
    var welded = 0
    var group = List[Int](capacity=8)
    for i in range(vc):
        if visited[i]:
            continue
        visited[i] = True
        var pi = _mesh_pos(mesh, i)
        group.clear()
        group.append(i)
        for j in range(i + 1, vc):
            if visited[j]:
                continue
            var pj = _mesh_pos(mesh, j)
            if (pj - pi).length_squared() <= eps2:
                visited[j] = True
                group.append(j)
        if len(group) <= 1:
            continue
        var cj = List[UInt16](capacity=16)
        var cw = List[Float32](capacity=16)
        var inv_g = Float32(1.0) / Float32(len(group))
        for gi in range(len(group)):
            var vi = group[gi]
            for k in range(4):
                _add_joint_weight(cj, cw, mesh.joints[vi * 4 + k], mesh.weights[vi * 4 + k] * inv_g)
                _add_joint_weight(cj, cw, mesh.joints_extra[vi * 4 + k], mesh.weights_extra[vi * 4 + k] * inv_g)
        for gi in range(len(group)):
            _accumulate_top8(
                cj, cw, mesh.joints, mesh.weights, mesh.joints_extra, mesh.weights_extra, group[gi]
            )
        welded += len(group) - 1
    return welded


def weld_uv_seam_weights(mut mesh: NativeMesh, pos_eps: Float32 = Float32(1.0e-4)) -> Int:
    """Averages 4- or 8-influence skin weights across coincident UV-split vertices."""
    if mesh.has_extra_influences():
        return _weld_uv_seam_weights_8(mesh, pos_eps)
    return _char_weld_uv_seam_weights(mesh, pos_eps)


def transfer_skin_weights(
    mut apparel: NativeMesh, body: NativeMesh, cfg: TransferConfig
) -> TransferReport:
    """Transfers up to 8-bone skeletal skinning weights (`joints`/`weights` + `joints_extra`/`weights_extra`)
    and morph-target deltas (`morph_positions`/`morph_normals`/`morph_tangents`) from `body` onto
    `apparel` via BVH-accelerated closest-triangle barycentric projection, optional normal-dot
    alignment culling, 8-influence Laplacian weight smoothing, and UV-seam weight welding."""
    var rep = TransferReport()
    var avc = len(apparel.positions) // 3
    var bvc = len(body.positions) // 3
    var bfc = len(body.indices) // 3
    if avc == 0 or bvc == 0 or bfc == 0:
        return rep
    if len(body.joints) < bvc * 4 or len(body.weights) < bvc * 4:
        return rep

    var use_8 = cfg.max_influences > 4
    var body_has_8 = body.has_extra_influences()
    apparel.joints = List[UInt16](length=avc * 4, fill=UInt16(0))
    apparel.weights = List[Float32](length=avc * 4, fill=Float32(0.0))
    if use_8:
        apparel.joints_extra = List[UInt16](length=avc * 4, fill=UInt16(0))
        apparel.weights_extra = List[Float32](length=avc * 4, fill=Float32(0.0))
    else:
        apparel.joints_extra.clear()
        apparel.weights_extra.clear()
    apparel.skin = body.skin

    # Optional morph-target delta transfer buffers
    var do_morphs = cfg.transfer_morphs and body.morph_count > 0
    var mc = body.morph_count if do_morphs else 0
    var has_mp = do_morphs and len(body.morph_positions) >= mc * bvc * 3
    var has_mn = do_morphs and len(body.morph_normals) >= mc * bvc * 3
    var has_mt = do_morphs and len(body.morph_tangents) >= mc * bvc * 3
    if do_morphs and (has_mp or has_mn or has_mt):
        apparel.morph_count = mc
        apparel.morph_names = body.morph_names.copy()
        apparel.morph_positions = (
            List[Float32](length=mc * avc * 3, fill=Float32(0.0)) if has_mp else List[Float32]()
        )
        apparel.morph_normals = (
            List[Float32](length=mc * avc * 3, fill=Float32(0.0)) if has_mn else List[Float32]()
        )
        apparel.morph_tangents = (
            List[Float32](length=mc * avc * 3, fill=Float32(0.0)) if has_mt else List[Float32]()
        )
    else:
        do_morphs = False

    # Precompute body triangle positions, normals, centroids & bounding boxes
    var bp0 = List[Vec3](capacity=bfc)
    var bp1 = List[Vec3](capacity=bfc)
    var bp2 = List[Vec3](capacity=bfc)
    var bnorm = List[Vec3](capacity=bfc)
    var bmin = List[Vec3](capacity=bfc)
    var bmax = List[Vec3](capacity=bfc)
    var bcent = List[Vec3](capacity=bfc)
    var order = List[Int](capacity=bfc)
    for f in range(bfc):
        var a = _mesh_pos(body, body.indices[f * 3])
        var b = _mesh_pos(body, body.indices[f * 3 + 1])
        var c = _mesh_pos(body, body.indices[f * 3 + 2])
        bp0.append(a)
        bp1.append(b)
        bp2.append(c)
        var face_n = (b - a).cross(c - a)
        var fl = face_n.length()
        bnorm.append(face_n * (Float32(1.0) / fl) if fl > Float32(1.0e-7) else Vec3(0.0, 1.0, 0.0))
        bmin.append(Vec3(min(a.x, min(b.x, c.x)), min(a.y, min(b.y, c.y)), min(a.z, min(b.z, c.z))))
        bmax.append(Vec3(max(a.x, max(b.x, c.x)), max(a.y, max(b.y, c.y)), max(a.z, max(b.z, c.z))))
        bcent.append((a + b + c) * Float32(1.0 / 3.0))
        order.append(f)

    var bvh_nodes = List[_TriBvhNode](capacity=max(1, bfc // 2))
    _ = _build_tri_bvh_node(bvh_nodes, order, bmin, bmax, bcent, 0, bfc)
    var use_norm_cull = cfg.min_normal_dot > Float32(-0.999) and len(apparel.normals) >= avc * 3

    var max_d = cfg.max_distance
    if max_d != max_d:  # NaN guard
        max_d = Float32(-1.0)
    var max_d_clamped = min(max(Float32(0.0), max_d), Float32(1.0e18))
    var max_d2 = max_d_clamped * max_d_clamped
    var transferred = List[Bool](length=avc, fill=False)

    var sum_dist = Float32(0.0)
    var stack = List[Int](capacity=64)
    for v in range(avc):
        if max_d < Float32(0.0):
            continue
        var p = _mesh_pos(apparel, v)
        var vn = (
            Vec3(apparel.normals[v * 3], apparel.normals[v * 3 + 1], apparel.normals[v * 3 + 2]).normalized()
            if use_norm_cull
            else Vec3(0.0, 1.0, 0.0)
        )
        var best_d2 = Float32(1.0e30)
        var best_f = -1
        var best_wa = Float32(1.0)
        var best_wb = Float32(0.0)
        var best_wc = Float32(0.0)

        stack.clear()
        stack.append(0)
        while len(stack) > 0:
            var ni = stack.pop()
            ref node = bvh_nodes[ni]
            var nd2 = _aabb_dist_sq(p, node.bmin, node.bmax)
            if nd2 > max_d2 or nd2 >= best_d2:
                continue
            if node.count > 0:
                for k in range(node.start, node.start + node.count):
                    var f = order[k]
                    if use_norm_cull and vn.dot(bnorm[f]) < cfg.min_normal_dot:
                        continue
                    var lb_d2 = _aabb_dist_sq(p, bmin[f], bmax[f])
                    if lb_d2 > max_d2 or lb_d2 >= best_d2:
                        continue
                    var cp = _closest_point_on_tri(p, bp0[f], bp1[f], bp2[f])
                    if cp[0] <= max_d2 and cp[0] < best_d2:
                        best_d2 = cp[0]
                        best_f = f
                        best_wa = cp[1]
                        best_wb = cp[2]
                        best_wc = cp[3]
            else:
                var dl = _aabb_dist_sq(p, bvh_nodes[node.left].bmin, bvh_nodes[node.left].bmax)
                var dr = _aabb_dist_sq(p, bvh_nodes[node.right].bmin, bvh_nodes[node.right].bmax)
                if dl <= dr:
                    if dr <= max_d2 and dr < best_d2:
                        stack.append(node.right)
                    if dl <= max_d2 and dl < best_d2:
                        stack.append(node.left)
                else:
                    if dl <= max_d2 and dl < best_d2:
                        stack.append(node.left)
                    if dr <= max_d2 and dr < best_d2:
                        stack.append(node.right)

        if best_f < 0:
            continue

        var dist = sqrt(best_d2)
        if dist > max_d:
            continue
        sum_dist += dist
        if dist > rep.max_distance_observed:
            rep.max_distance_observed = dist

        var i0 = body.indices[best_f * 3]
        var i1 = body.indices[best_f * 3 + 1]
        var i2 = body.indices[best_f * 3 + 2]
        var cj = List[UInt16](capacity=24)
        var cw = List[Float32](capacity=24)
        for k in range(4):
            _add_joint_weight(cj, cw, body.joints[i0 * 4 + k], body.weights[i0 * 4 + k] * best_wa)
            _add_joint_weight(cj, cw, body.joints[i1 * 4 + k], body.weights[i1 * 4 + k] * best_wb)
            _add_joint_weight(cj, cw, body.joints[i2 * 4 + k], body.weights[i2 * 4 + k] * best_wc)
        if body_has_8:
            for k in range(4):
                _add_joint_weight(cj, cw, body.joints_extra[i0 * 4 + k], body.weights_extra[i0 * 4 + k] * best_wa)
                _add_joint_weight(cj, cw, body.joints_extra[i1 * 4 + k], body.weights_extra[i1 * 4 + k] * best_wb)
                _add_joint_weight(cj, cw, body.joints_extra[i2 * 4 + k], body.weights_extra[i2 * 4 + k] * best_wc)
        if use_8:
            _accumulate_top8(
                cj, cw, apparel.joints, apparel.weights, apparel.joints_extra, apparel.weights_extra, v
            )
        else:
            _accumulate_top4(cj, cw, apparel.joints, apparel.weights, v)

        # Transfer morph-target position/normal/tangent deltas using exact triangle barycentrics
        # with optional C1 smoothstep distance attenuation (`cfg.morph_falloff_distance`)
        if do_morphs:
            var m_atten = morph_distance_attenuation(dist, cfg.morph_falloff_distance)
            if m_atten > Float32(1.0e-6):
                var ma = best_wa * m_atten
                var mb = best_wb * m_atten
                var mc_w = best_wc * m_atten
                for m in range(mc):
                    var dst_b = (m * avc + v) * 3
                    var s0 = (m * bvc + i0) * 3
                    var s1 = (m * bvc + i1) * 3
                    var s2 = (m * bvc + i2) * 3
                    if has_mp:
                        for ax in range(3):
                            apparel.morph_positions[dst_b + ax] = (
                                body.morph_positions[s0 + ax] * ma
                                + body.morph_positions[s1 + ax] * mb
                                + body.morph_positions[s2 + ax] * mc_w
                            )
                    if has_mn:
                        for ax in range(3):
                            apparel.morph_normals[dst_b + ax] = (
                                body.morph_normals[s0 + ax] * ma
                                + body.morph_normals[s1 + ax] * mb
                                + body.morph_normals[s2 + ax] * mc_w
                            )
                    if has_mt:
                        for ax in range(3):
                            apparel.morph_tangents[dst_b + ax] = (
                                body.morph_tangents[s0 + ax] * ma
                                + body.morph_tangents[s1 + ax] * mb
                                + body.morph_tangents[s2 + ax] * mc_w
                            )

        transferred[v] = True
        rep.vertices_transferred += 1

    rep.mean_distance = (
        sum_dist / Float32(rep.vertices_transferred)
        if rep.vertices_transferred > 0
        else Float32(0.0)
    )
    if do_morphs and rep.vertices_transferred > 0:
        rep.morph_targets_transferred = mc

    # Optional Laplacian weight smoothing across apparel edges to eliminate garment pinching
    var afc = len(apparel.indices) // 3
    if cfg.smooth_iters > 0 and afc > 0 and rep.vertices_transferred > 0:
        var adj = List[List[Int]](capacity=avc)
        for _ in range(avc):
            adj.append(List[Int]())
        for f in range(afc):
            var a = apparel.indices[f * 3]
            var b = apparel.indices[f * 3 + 1]
            var c = apparel.indices[f * 3 + 2]
            adj[a].append(b); adj[a].append(c)
            adj[b].append(a); adj[b].append(c)
            adj[c].append(a); adj[c].append(b)
        var alpha = max(Float32(0.0), min(Float32(0.85), cfg.smooth_alpha))
        for _ in range(cfg.smooth_iters):
            var nj = apparel.joints.copy()
            var nw = apparel.weights.copy()
            var nj_ex = apparel.joints_extra.copy() if use_8 else List[UInt16]()
            var nw_ex = apparel.weights_extra.copy() if use_8 else List[Float32]()
            for v in range(avc):
                if not transferred[v]:
                    continue
                var deg = len(adj[v])
                if deg == 0:
                    continue
                var valid_deg = 0
                for ni in range(deg):
                    if transferred[adj[v][ni]]:
                        valid_deg += 1
                if valid_deg == 0:
                    continue
                var cj = List[UInt16](capacity=24)
                var cw = List[Float32](capacity=24)
                var self_w = Float32(1.0) - alpha
                for k in range(4):
                    _add_joint_weight(cj, cw, apparel.joints[v * 4 + k], apparel.weights[v * 4 + k] * self_w)
                if use_8:
                    for k in range(4):
                        _add_joint_weight(
                            cj, cw, apparel.joints_extra[v * 4 + k], apparel.weights_extra[v * 4 + k] * self_w
                        )
                var nb_scale = alpha / Float32(valid_deg)
                for ni in range(deg):
                    var nb = adj[v][ni]
                    if not transferred[nb]:
                        continue
                    for k in range(4):
                        _add_joint_weight(cj, cw, apparel.joints[nb * 4 + k], apparel.weights[nb * 4 + k] * nb_scale)
                    if use_8:
                        for k in range(4):
                            _add_joint_weight(
                                cj, cw, apparel.joints_extra[nb * 4 + k], apparel.weights_extra[nb * 4 + k] * nb_scale
                            )
                if use_8:
                    _accumulate_top8(cj, cw, nj, nw, nj_ex, nw_ex, v)
                else:
                    _accumulate_top4(cj, cw, nj, nw, v)
            apparel.joints = nj^
            apparel.weights = nw^
            if use_8:
                apparel.joints_extra = nj_ex^
                apparel.weights_extra = nw_ex^
            rep.smooth_passes += 1

    if cfg.weld_uv_seams and rep.vertices_transferred > 0:
        _ = weld_uv_seam_weights(apparel)

    if use_8:
        var extra_cnt = 0
        for v in range(avc):
            var has_ex = False
            for k in range(4):
                if apparel.weights_extra[v * 4 + k] > Float32(1.0e-6):
                    has_ex = True
                    break
            if has_ex:
                extra_cnt += 1
        rep.extra_influence_vertices = extra_cnt
        if extra_cnt > 0 or body_has_8:
            rep.max_influences_used = 8
        else:
            apparel.joints_extra.clear()
            apparel.weights_extra.clear()
            rep.max_influences_used = 4
    else:
        rep.max_influences_used = 4

    return rep


def _mat4_invert(m: Mat4) -> Tuple[Bool, Mat4]:
    """General 4x4 Gauss-Jordan matrix inversion in Float64 for numerical stability on IBMs."""
    var aug = List[Float64](length=32, fill=0.0)
    for r in range(4):
        for c in range(4):
            aug[r * 8 + c] = Float64(m.at(r, c))
        aug[r * 8 + 4 + r] = 1.0

    for col in range(4):
        var pivot = col
        var best = abs(aug[col * 8 + col])
        for r in range(col + 1, 4):
            var v = abs(aug[r * 8 + col])
            if v > best:
                best = v
                pivot = r
        if best < 1.0e-12:
            return (False, Mat4())
        if pivot != col:
            for k in range(8):
                var tmp = aug[col * 8 + k]
                aug[col * 8 + k] = aug[pivot * 8 + k]
                aug[pivot * 8 + k] = tmp
        var inv_p = 1.0 / aug[col * 8 + col]
        for k in range(8):
            aug[col * 8 + k] *= inv_p
        for r in range(4):
            if r == col:
                continue
            var f = aug[r * 8 + col]
            if f != 0.0:
                for k in range(8):
                    aug[r * 8 + k] -= f * aug[col * 8 + k]

    var inv = Mat4()
    for r in range(4):
        for c in range(4):
            inv.set(r, c, Float32(aug[r * 8 + 4 + c]))
    return (True, inv^)


def attach_rigid_to_bone(
    mut prop: NativeMesh,
    bone_index: Int,
    offset: Vec3 = Vec3(0.0, 0.0, 0.0),
    rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
    scale: Vec3 = Vec3(1.0, 1.0, 1.0),
    skin_index: Int = 0,
    bone_bind_world: Mat4 = Mat4(),
):
    """Transforms a rigid weapon/prop mesh from bone-local space into mesh bind space
    (`bone_bind_world * TRS(offset, rot_deg, scale)`) and assigns 100% skin weight to
    `bone_index` (mirrors FormFrame's `assemble` rigid socket mode).

    Under glTF 2.0 skinning (`M_skin = W_pose * IBM`), passing the bone's bind-pose transform
    `bone_bind_world = W_bind` (or `inv(IBM)`) ensures `W_pose * IBM * p_mesh == W_pose * local_trs * p_prop`.
    Defaults to identity `Mat4()` when the skin uses identity / omitted `inverse_bind`."""
    var vc = len(prop.positions) // 3
    if vc == 0:
        return
    comptime DEG = Float32(0.0174532925)
    var q = Quat.from_euler(rot_deg.x * DEG, rot_deg.y * DEG, rot_deg.z * DEG)
    var local_m = trs(offset, q, scale)
    var m = bone_bind_world.multiply(local_m)
    var has_n = len(prop.normals) >= vc * 3
    var has_t = len(prop.tangents) >= vc * 4

    # Inverse-transpose of upper-left 3x3 (`cof(A) / det(A)`) for exact normal transformation
    # under non-uniform scale, shear, reflections, and bind-pose transforms.
    var a00 = Float64(m.at(0, 0)); var a01 = Float64(m.at(0, 1)); var a02 = Float64(m.at(0, 2))
    var a10 = Float64(m.at(1, 0)); var a11 = Float64(m.at(1, 1)); var a12 = Float64(m.at(1, 2))
    var a20 = Float64(m.at(2, 0)); var a21 = Float64(m.at(2, 1)); var a22 = Float64(m.at(2, 2))
    var c00 = a11 * a22 - a12 * a21
    var c01 = -(a10 * a22 - a12 * a20)
    var c02 = a10 * a21 - a11 * a20
    var c10 = -(a01 * a22 - a02 * a21)
    var c11 = a00 * a22 - a02 * a20
    var c12 = -(a00 * a21 - a01 * a20)
    var c20 = a01 * a12 - a02 * a11
    var c21 = -(a00 * a12 - a02 * a10)
    var c22 = a00 * a11 - a01 * a10
    var det = a00 * c00 + a01 * c01 + a02 * c02

    var n00: Float32; var n01: Float32; var n02: Float32
    var n10: Float32; var n11: Float32; var n12: Float32
    var n20: Float32; var n21: Float32; var n22: Float32
    if abs(det) > 1.0e-12:
        var inv_det = 1.0 / det
        n00 = Float32(c00 * inv_det); n01 = Float32(c01 * inv_det); n02 = Float32(c02 * inv_det)
        n10 = Float32(c10 * inv_det); n11 = Float32(c11 * inv_det); n12 = Float32(c12 * inv_det)
        n20 = Float32(c20 * inv_det); n21 = Float32(c21 * inv_det); n22 = Float32(c22 * inv_det)
    else:
        n00 = m.at(0, 0); n01 = m.at(0, 1); n02 = m.at(0, 2)
        n10 = m.at(1, 0); n11 = m.at(1, 1); n12 = m.at(1, 2)
        n20 = m.at(2, 0); n21 = m.at(2, 1); n22 = m.at(2, 2)
    var flip_handedness = det < 0.0

    for v in range(vc):
        var b = v * 3
        var p = m.transform_point(Vec3(prop.positions[b], prop.positions[b + 1], prop.positions[b + 2]))
        prop.positions[b] = p.x
        prop.positions[b + 1] = p.y
        prop.positions[b + 2] = p.z
        if has_n:
            var nx = prop.normals[b]
            var ny = prop.normals[b + 1]
            var nz = prop.normals[b + 2]
            var rnx = n00 * nx + n01 * ny + n02 * nz
            var rny = n10 * nx + n11 * ny + n12 * nz
            var rnz = n20 * nx + n21 * ny + n22 * nz
            var nl = sqrt(rnx * rnx + rny * rny + rnz * rnz)
            if nl > Float32(1.0e-6):
                prop.normals[b] = rnx / nl
                prop.normals[b + 1] = rny / nl
                prop.normals[b + 2] = rnz / nl
        if has_t:
            var tb = v * 4
            var tv = m.transform_vector(Vec3(prop.tangents[tb], prop.tangents[tb + 1], prop.tangents[tb + 2]))
            var tl = tv.length()
            if tl > Float32(1.0e-6):
                prop.tangents[tb] = tv.x / tl
                prop.tangents[tb + 1] = tv.y / tl
                prop.tangents[tb + 2] = tv.z / tl
            if flip_handedness:
                prop.tangents[tb + 3] = -prop.tangents[tb + 3]

    prop.joints = List[UInt16](length=vc * 4, fill=UInt16(0))
    prop.weights = List[Float32](length=vc * 4, fill=Float32(0.0))
    prop.joints_extra.clear()
    prop.weights_extra.clear()
    prop.skin = skin_index
    prop.bounds_verts = 0
    prop.centers.clear()
    var bi = UInt16(max(0, bone_index))
    for v in range(vc):
        prop.joints[v * 4] = bi
        prop.weights[v * 4] = Float32(1.0)


def attach_rigid_to_bone(
    mut prop: NativeMesh,
    skin: NativeSkin,
    bone_index: Int,
    offset: Vec3 = Vec3(0.0, 0.0, 0.0),
    rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
    scale: Vec3 = Vec3(1.0, 1.0, 1.0),
    skin_index: Int = 0,
):
    """Transforms a rigid prop from bone-local space into mesh bind space using `inv(skin.inverse_bind[bone_index])`
    and binds 100% skin weight to `bone_index`, so glTF skinning (`W_pose * IBM * p_mesh`) aligns the prop
    exactly at `W_pose * TRS(offset, rot_deg, scale) * p_prop`."""
    var bind_world = Mat4()
    if bone_index >= 0 and (bone_index + 1) * 16 <= len(skin.inverse_bind):
        var ibm = Mat4()
        var base = bone_index * 16
        for k in range(16):
            ibm.values[k] = skin.inverse_bind[base + k]
        var inv_res = _mat4_invert(ibm)
        if inv_res[0]:
            bind_world = inv_res[1].copy()
    attach_rigid_to_bone(
        prop,
        bone_index=bone_index,
        offset=offset,
        rot_deg=rot_deg,
        scale=scale,
        skin_index=skin_index,
        bone_bind_world=bind_world,
    )
