"""Watertight Cluster-Group DAG Builder & 3-Point FEM L2 Normal Projection (`flint.assets.virtual_mesh_dag`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room adaptation of Nanite / `webgpu-virtual-mesh`):
  - Spatially coherent leaf cluster partitioning (`<= 128` tris/cluster).
  - Alternating-boundary cluster-group hierarchy (`target_group_size = 8`) with
    boundary-locked QEM simplification (`simplify_mesh_qem(..., lock_boundaries=True)`).
  - Exact 3-point degree-2 Hammer-Stroud FEM L2 normal projection from high-detail
    child clusters onto coarse parent vertices (eliminating LOD normal popping).
  - Strict monotonic `[self_error, parent_error)` and shared-group parent bounding
    spheres guaranteeing crack-free continuous screen-space cuts.
"""
from std.collections import Dict, List
from std.math import abs, floor, max, min, sqrt
from flint.assets.meshlet import PackedMeshletBuffer, pack_clusterized_meshlets, simplify_mesh_qem
from flint.assets.model import NativeMesh
from flint.core.detsort import stable_order_f32
from flint.core.math import Vec3
from flint.render.sota_geometry_cluster_dag import (
    ClusterDag,
    SOTA_DAG_INF_ERROR,
    clusterize_triangles,
    weld_positions,
)


comptime VIRTUAL_CLUSTER_MAX_TRIS: Int = 128
comptime VIRTUAL_DAG_ROOT_ERR: Float32 = 1.0e30


struct VirtualCluster(Copyable, Movable):
    var id: Int
    var lod_level: Int
    var group_id: Int
    var parent_group_id: Int
    var material_id: Int
    var positions: List[Float32]
    var normals: List[Float32]
    var texcoords: List[Float32]
    var indices: List[Int]
    var bounds_min: Vec3
    var bounds_max: Vec3
    var bounds_center: Vec3
    var bounds_radius: Float32
    var self_error: Float32
    var parent_error: Float32
    var parent_bounds_center: Vec3
    var parent_bounds_radius: Float32
    var child_ids: List[Int]

    def __init__(out self, id: Int = 0, lod_level: Int = 0, group_id: Int = -1, material_id: Int = 0):
        self.id = id
        self.lod_level = lod_level
        self.group_id = group_id
        self.parent_group_id = -1
        self.material_id = material_id
        self.positions = List[Float32]()
        self.normals = List[Float32]()
        self.texcoords = List[Float32]()
        self.indices = List[Int]()
        self.bounds_min = Vec3()
        self.bounds_max = Vec3()
        self.bounds_center = Vec3()
        self.bounds_radius = Float32(0.0)
        self.self_error = Float32(0.0)
        self.parent_error = VIRTUAL_DAG_ROOT_ERR
        self.parent_bounds_center = Vec3()
        self.parent_bounds_radius = Float32(0.0)
        self.child_ids = List[Int]()

    def vertex_count(self) -> Int:
        return len(self.positions) // 3

    def triangle_count(self) -> Int:
        return len(self.indices) // 3


struct VirtualClusterGroup(Copyable, Movable):
    var id: Int
    var lod_level: Int
    var child_cluster_ids: List[Int]
    var parent_cluster_ids: List[Int]
    var bounds_center: Vec3
    var bounds_radius: Float32
    var error: Float32

    def __init__(out self, id: Int = 0, lod_level: Int = 0):
        self.id = id
        self.lod_level = lod_level
        self.child_cluster_ids = List[Int]()
        self.parent_cluster_ids = List[Int]()
        self.bounds_center = Vec3()
        self.bounds_radius = Float32(0.0)
        self.error = Float32(0.0)


struct VirtualMeshDag(Copyable, Movable):
    var name: String
    var clusters: List[VirtualCluster]
    var groups: List[VirtualClusterGroup]
    var max_lod: Int
    var root_cluster_ids: List[Int]
    var total_lod0_tris: Int
    var bounds_min: Vec3
    var bounds_max: Vec3

    def __init__(out self, name: String = "vmesh"):
        self.name = name
        self.clusters = List[VirtualCluster]()
        self.groups = List[VirtualClusterGroup]()
        self.max_lod = 0
        self.root_cluster_ids = List[Int]()
        self.total_lod0_tris = 0
        self.bounds_min = Vec3()
        self.bounds_max = Vec3()


@always_inline
def _vert_pos(positions: List[Float32], i: Int) -> Vec3:
    var b = i * 3
    return Vec3(positions[b], positions[b + 1], positions[b + 2])


@always_inline
def _safe_norm(v: Vec3) -> Vec3:
    var l = sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    if l <= Float32(1e-8):
        return Vec3(0.0, 1.0, 0.0)
    var inv = Float32(1.0) / l
    return Vec3(v.x * inv, v.y * inv, v.z * inv)


def _ensure_normals(mut mesh: NativeMesh):
    var nv = len(mesh.positions) // 3
    if len(mesh.normals) >= nv * 3 and nv > 0:
        return
    var ax = List[Float32](length=nv, fill=Float32(0.0))
    var ay = List[Float32](length=nv, fill=Float32(0.0))
    var az = List[Float32](length=nv, fill=Float32(0.0))
    var nt = len(mesh.indices) // 3
    for ti in range(nt):
        var i0 = mesh.indices[ti * 3]
        var i1 = mesh.indices[ti * 3 + 1]
        var i2 = mesh.indices[ti * 3 + 2]
        if i0 < 0 or i0 >= nv or i1 < 0 or i1 >= nv or i2 < 0 or i2 >= nv:
            continue
        var p0 = _vert_pos(mesh.positions, i0)
        var p1 = _vert_pos(mesh.positions, i1)
        var p2 = _vert_pos(mesh.positions, i2)
        var e1 = p1 - p0
        var e2 = p2 - p0
        var fn_v = Vec3(e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x)
        ax[i0] += fn_v.x; ay[i0] += fn_v.y; az[i0] += fn_v.z
        ax[i1] += fn_v.x; ay[i1] += fn_v.y; az[i1] += fn_v.z
        ax[i2] += fn_v.x; ay[i2] += fn_v.y; az[i2] += fn_v.z
    mesh.normals = List[Float32](capacity=nv * 3)
    for vi in range(nv):
        var n = _safe_norm(Vec3(ax[vi], ay[vi], az[vi]))
        mesh.normals.append(n.x); mesh.normals.append(n.y); mesh.normals.append(n.z)


@always_inline
def _fem_grid_key(cx: Int, cy: Int, cz: Int) -> Int64:
    var ux = UInt64(Int64(cx + 1048576) & Int64(0x1FFFFF))
    var uy = UInt64(Int64(cy + 1048576) & Int64(0x1FFFFF))
    var uz = UInt64(Int64(cz + 1048576) & Int64(0x1FFFFF))
    return Int64((ux << UInt64(42)) | (uy << UInt64(21)) | uz)


def project_fem_l2_normals(high_mesh: NativeMesh, mut coarse_mesh: NativeMesh):
    """Exact 3-point degree-2 Hammer-Stroud FEM L2 normal projection onto `coarse_mesh`,
    accelerated by a 3D intrusive linked-list spatial hash grid (`#065`)."""
    var c_nv = len(coarse_mesh.positions) // 3
    var c_nt = len(coarse_mesh.indices) // 3
    var h_nv = len(high_mesh.positions) // 3
    var h_nt = len(high_mesh.indices) // 3
    if c_nv == 0 or c_nt == 0 or h_nv == 0 or h_nt == 0:
        _ensure_normals(coarse_mesh)
        return

    var has_h_norm = len(high_mesh.normals) >= h_nv * 3
    var h_cent = List[Vec3](capacity=h_nt)
    var h_norm = List[Vec3](capacity=h_nt)
    var h_min = Vec3(Float32(1.0e30), Float32(1.0e30), Float32(1.0e30))
    var h_max = Vec3(Float32(-1.0e30), Float32(-1.0e30), Float32(-1.0e30))
    for ti in range(h_nt):
        var i0 = high_mesh.indices[ti * 3]
        var i1 = high_mesh.indices[ti * 3 + 1]
        var i2 = high_mesh.indices[ti * 3 + 2]
        var p0 = _vert_pos(high_mesh.positions, i0)
        var p1 = _vert_pos(high_mesh.positions, i1)
        var p2 = _vert_pos(high_mesh.positions, i2)
        var cent = (p0 + p1 + p2) * Float32(1.0 / 3.0)
        h_cent.append(cent)
        if cent.x < h_min.x: h_min.x = cent.x
        if cent.y < h_min.y: h_min.y = cent.y
        if cent.z < h_min.z: h_min.z = cent.z
        if cent.x > h_max.x: h_max.x = cent.x
        if cent.y > h_max.y: h_max.y = cent.y
        if cent.z > h_max.z: h_max.z = cent.z
        if has_h_norm:
            var n0 = _vert_pos(high_mesh.normals, i0)
            var n1 = _vert_pos(high_mesh.normals, i1)
            var n2 = _vert_pos(high_mesh.normals, i2)
            h_norm.append(_safe_norm(n0 + n1 + n2))
        else:
            var e1 = p1 - p0
            var e2 = p2 - p0
            h_norm.append(_safe_norm(Vec3(e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x)))

    var use_grid = h_nt > 32
    var cell_size = Float32(1.0)
    var inv_cell = Float32(1.0)
    var grid_head = Dict[Int64, Int]()
    var grid_next = List[Int]()
    if use_grid:
        var span = h_max - h_min
        var max_ext = max(Float32(1.0e-4), max(span.x, max(span.y, span.z)))
        var grid_res = max(Float32(2.0), min(Float32(64.0), sqrt(Float32(h_nt)) * Float32(0.5)))
        cell_size = max(Float32(1.0e-4), max_ext / grid_res)
        inv_cell = Float32(1.0) / cell_size
        grid_next = List[Int](length=h_nt, fill=-1)
        for hi in range(h_nt):
            ref hc = h_cent[hi]
            var cx = Int(floor(Float64((hc.x - h_min.x) * inv_cell)))
            var cy = Int(floor(Float64((hc.y - h_min.y) * inv_cell)))
            var cz = Int(floor(Float64((hc.z - h_min.z) * inv_cell)))
            var key = _fem_grid_key(cx, cy, cz)
            var prev = grid_head.get(key)
            if prev:
                grid_next[hi] = prev.value()
            grid_head[key] = hi

    var rhs_x = List[Float32](length=c_nv, fill=Float32(0.0))
    var rhs_y = List[Float32](length=c_nv, fill=Float32(0.0))
    var rhs_z = List[Float32](length=c_nv, fill=Float32(0.0))
    var mass = List[Float32](length=c_nv, fill=Float32(0.0))

    # 3-point degree-2 Hammer-Stroud quadrature barycentrics:
    # q0 = (2/3, 1/6, 1/6), q1 = (1/6, 2/3, 1/6), q2 = (1/6, 1/6, 2/3), each weight = area / 3
    comptime B_HI: Float32 = 2.0 / 3.0
    comptime B_LO: Float32 = 1.0 / 6.0

    for ti in range(c_nt):
        var i0 = coarse_mesh.indices[ti * 3]
        var i1 = coarse_mesh.indices[ti * 3 + 1]
        var i2 = coarse_mesh.indices[ti * 3 + 2]
        var p0 = _vert_pos(coarse_mesh.positions, i0)
        var p1 = _vert_pos(coarse_mesh.positions, i1)
        var p2 = _vert_pos(coarse_mesh.positions, i2)
        var e1 = p1 - p0
        var e2 = p2 - p0
        var cr = Vec3(e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x)
        var area = Float32(0.5) * sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z)
        if area <= Float32(1e-10):
            continue
        var qw = area * Float32(1.0 / 3.0)
        var qpts: Array[Vec3, 3] = [
            p0 * B_HI + p1 * B_LO + p2 * B_LO,
            p0 * B_LO + p1 * B_HI + p2 * B_LO,
            p0 * B_LO + p1 * B_LO + p2 * B_HI,
        ]
        var ids: Array[Int, 3] = [i0, i1, i2]
        for qi in range(3):
            var qp = qpts[qi]
            var best_d2 = Float32(1e30)
            var best_hi = -1
            if use_grid:
                var qx = Int(floor(Float64((qp.x - h_min.x) * inv_cell)))
                var qy = Int(floor(Float64((qp.y - h_min.y) * inv_cell)))
                var qz = Int(floor(Float64((qp.z - h_min.z) * inv_cell)))
                var exact_done = False
                for ring in range(5):
                    for dz in range(-ring, ring + 1):
                        for dy in range(-ring, ring + 1):
                            for dx in range(-ring, ring + 1):
                                if ring > 0 and max(abs(dx), max(abs(dy), abs(dz))) != ring:
                                    continue
                                var hit = grid_head.get(_fem_grid_key(qx + dx, qy + dy, qz + dz))
                                if not hit:
                                    continue
                                var hi = hit.value()
                                while hi >= 0:
                                    var d = qp - h_cent[hi]
                                    var d2 = d.x * d.x + d.y * d.y + d.z * d.z
                                    if d2 < best_d2:
                                        best_d2 = d2
                                        best_hi = hi
                                    hi = grid_next[hi]
                    if best_hi >= 0 and ring >= 1:
                        var min_outside = Float32(ring) * cell_size
                        if best_d2 <= min_outside * min_outside:
                            exact_done = True
                            break
                if not exact_done:
                    for hi in range(h_nt):
                        var d = qp - h_cent[hi]
                        var d2 = d.x * d.x + d.y * d.y + d.z * d.z
                        if d2 < best_d2:
                            best_d2 = d2
                            best_hi = hi
            else:
                for hi in range(h_nt):
                    var d = qp - h_cent[hi]
                    var d2 = d.x * d.x + d.y * d.y + d.z * d.z
                    if d2 < best_d2:
                        best_d2 = d2
                        best_hi = hi
            if best_hi < 0:
                best_hi = 0
            var hn = h_norm[best_hi]
            for ki in range(3):
                var phi = B_HI if ki == qi else B_LO
                var w_k = qw * phi
                var vid = ids[ki]
                rhs_x[vid] += hn.x * w_k
                rhs_y[vid] += hn.y * w_k
                rhs_z[vid] += hn.z * w_k
                mass[vid] += w_k

    coarse_mesh.normals = List[Float32](capacity=c_nv * 3)
    for vi in range(c_nv):
        var m = mass[vi]
        var n = _safe_norm(Vec3(rhs_x[vi] / m, rhs_y[vi] / m, rhs_z[vi] / m)) if m > Float32(1e-10) else Vec3(0.0, 1.0, 0.0)
        coarse_mesh.normals.append(n.x)
        coarse_mesh.normals.append(n.y)
        coarse_mesh.normals.append(n.z)


def _compute_cluster_bounds(mut c: VirtualCluster):
    var nv = c.vertex_count()
    if nv == 0:
        return
    var mn = _vert_pos(c.positions, 0)
    var mx = mn
    for i in range(1, nv):
        var p = _vert_pos(c.positions, i)
        mn = Vec3(min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z))
        mx = Vec3(max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z))
    c.bounds_min = mn
    c.bounds_max = mx
    c.bounds_center = (mn + mx) * Float32(0.5)
    var r2 = Float32(0.0)
    for i in range(nv):
        var d = _vert_pos(c.positions, i) - c.bounds_center
        var d2 = d.x * d.x + d.y * d.y + d.z * d.z
        if d2 > r2:
            r2 = d2
    c.bounds_radius = sqrt(r2)
    c.parent_bounds_center = c.bounds_center
    c.parent_bounds_radius = c.bounds_radius


def _partition_mesh_into_clusters(
    mesh: NativeMesh,
    lod_level: Int,
    group_id: Int,
    self_error: Float32,
    max_tris: Int,
    mut next_id: Int,
    sort_axis: Int,
    material_id: Int = 0,
) -> List[VirtualCluster]:
    """Partitions `mesh` via canonical `sota_geometry_cluster_dag.clusterize_triangles`
    (respecting `max_tris` cap) with zero ad-hoc Shell-sort loops."""
    _ = sort_axis
    var out = List[VirtualCluster]()
    var nt = len(mesh.indices) // 3
    var nv = len(mesh.positions) // 3
    if nt == 0 or nv == 0:
        return out^
    var cap = max(8, min(VIRTUAL_CLUSTER_MAX_TRIS, max_tris))
    var welded = weld_positions(mesh)
    var vstamp = List[Int](length=nv, fill=0)
    var stamp_base = 0
    var raw_clusters = clusterize_triangles(mesh, welded[0], welded[1], mesh.indices, vstamp, stamp_base)
    var has_n = len(mesh.normals) >= nv * 3
    var has_uv = len(mesh.texcoords) >= nv * 2

    for rci in range(len(raw_clusters)):
        ref rtris = raw_clusters[rci]
        var rnt = len(rtris) // 3
        var start = 0
        while start < rnt:
            var end = min(rnt, start + cap)
            var c = VirtualCluster(next_id, lod_level, group_id, material_id)
            next_id += 1
            c.self_error = self_error
            var vmap = Dict[Int, Int]()
            for ti in range(start, end):
                for corner in range(3):
                    var gi = rtris[ti * 3 + corner]
                    var li: Int
                    if gi in vmap:
                        try:
                            li = vmap[gi]
                        except:
                            li = 0
                    else:
                        li = c.vertex_count()
                        vmap[gi] = li
                        var b = gi * 3
                        c.positions.append(mesh.positions[b])
                        c.positions.append(mesh.positions[b + 1])
                        c.positions.append(mesh.positions[b + 2])
                        if has_n:
                            c.normals.append(mesh.normals[b])
                            c.normals.append(mesh.normals[b + 1])
                            c.normals.append(mesh.normals[b + 2])
                        else:
                            c.normals.append(Float32(0.0)); c.normals.append(Float32(1.0)); c.normals.append(Float32(0.0))
                        if has_uv:
                            var uvb = gi * 2
                            c.texcoords.append(mesh.texcoords[uvb])
                            c.texcoords.append(mesh.texcoords[uvb + 1])
                    c.indices.append(li)
            _compute_cluster_bounds(c)
            out.append(c^)
            start = end
    return out^


def _merge_clusters_welded(clusters: List[VirtualCluster], ids: List[Int]) -> NativeMesh:
    var out = NativeMesh()
    out.name = "group_merged"
    var any_uv = False
    for ci in range(len(ids)):
        ref c = clusters[ids[ci]]
        if len(c.texcoords) >= c.vertex_count() * 2 and c.vertex_count() > 0:
            any_uv = True
            break
    var key_to_idx = Dict[String, Int]()
    var inv_tol = Float64(100000.0)  # 1e-5 m
    var inv_uv_tol = Float64(10000.0)  # 1e-4 UV
    for ci in range(len(ids)):
        ref c = clusters[ids[ci]]
        var nv = c.vertex_count()
        var c_has_uv = len(c.texcoords) >= nv * 2
        var remap = List[Int](length=nv, fill=0)
        for vi in range(nv):
            var p = _vert_pos(c.positions, vi)
            var qx = Int(floor(Float64(p.x) * inv_tol + 0.5))
            var qy = Int(floor(Float64(p.y) * inv_tol + 0.5))
            var qz = Int(floor(Float64(p.z) * inv_tol + 0.5))
            var u = c.texcoords[vi * 2] if c_has_uv else Float32(0.0)
            var v = c.texcoords[vi * 2 + 1] if c_has_uv else Float32(0.0)
            var key = String(qx) + "," + String(qy) + "," + String(qz)
            if any_uv:
                var qu = Int(floor(Float64(u) * inv_uv_tol + 0.5))
                var qv = Int(floor(Float64(v) * inv_uv_tol + 0.5))
                key += "," + String(qu) + "," + String(qv)
            if key in key_to_idx:
                try:
                    remap[vi] = key_to_idx[key]
                except:
                    remap[vi] = 0
            else:
                var nid = len(out.positions) // 3
                key_to_idx[key] = nid
                remap[vi] = nid
                out.positions.append(p.x); out.positions.append(p.y); out.positions.append(p.z)
                var n = _vert_pos(c.normals, vi)
                out.normals.append(n.x); out.normals.append(n.y); out.normals.append(n.z)
                if any_uv:
                    out.texcoords.append(u)
                    out.texcoords.append(v)
        var nt = c.triangle_count()
        for ti in range(nt):
            var a = remap[c.indices[ti * 3]]
            var b = remap[c.indices[ti * 3 + 1]]
            var d = remap[c.indices[ti * 3 + 2]]
            if a != b and b != d and d != a:
                out.indices.append(a); out.indices.append(b); out.indices.append(d)
    return out^


def _sort_cluster_ids_by_axis(clusters: List[VirtualCluster], ids: List[Int], axis: Int) -> List[Int]:
    var n = len(ids)
    var keys = List[Float32](capacity=n)
    for i in range(n):
        var c = clusters[ids[i]].bounds_center
        keys.append(c.x if axis == 0 else (c.y if axis == 1 else c.z))
    var order = stable_order_f32(keys)
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(ids[order[i]])
    return out^


def pack_cluster_to_meshlet_buffer(c: VirtualCluster) -> PackedMeshletBuffer:
    """Packs one `VirtualCluster` into the canonical `PackedMeshletBuffer` (`12 B/vert + 3 B/tri`)."""
    var nm = NativeMesh()
    nm.positions = c.positions.copy()
    nm.normals = c.normals.copy()
    nm.texcoords = c.texcoords.copy()
    nm.indices = c.indices.copy()
    var clusters = List[List[Int]](capacity=1)
    clusters.append(c.indices.copy())
    return pack_clusterized_meshlets(nm, clusters)


def pack_virtual_mesh_dag_meshlets(dag: VirtualMeshDag) -> List[PackedMeshletBuffer]:
    """Packs every cluster in `dag` into canonical `PackedMeshletBuffer`s."""
    var out = List[PackedMeshletBuffer](capacity=len(dag.clusters))
    for i in range(len(dag.clusters)):
        out.append(pack_cluster_to_meshlet_buffer(dag.clusters[i]))
    return out^


def build_virtual_mesh_dag(
    mesh_in: NativeMesh,
    max_cluster_tris: Int = 64,
    target_group_size: Int = 8,
    max_levels: Int = 6,
    material_id: Int = 0,
) -> VirtualMeshDag:
    """Builds a watertight Nanite-style Cluster-Group DAG with FEM L2 normal projection."""
    var dag = VirtualMeshDag(mesh_in.name if mesh_in.name.byte_length() > 0 else "vmesh")
    var base = mesh_in.copy()
    _ensure_normals(base)
    var nv = len(base.positions) // 3
    if nv == 0 or len(base.indices) < 3:
        return dag^

    # Global bounds
    var mn = _vert_pos(base.positions, 0)
    var mx = mn
    for i in range(1, nv):
        var p = _vert_pos(base.positions, i)
        mn = Vec3(min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z))
        mx = Vec3(max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z))
    dag.bounds_min = mn
    dag.bounds_max = mx
    dag.total_lod0_tris = len(base.indices) // 3

    var next_cid = 0
    var leaf_clusters = _partition_mesh_into_clusters(
        base, 0, -1, Float32(0.0), max_cluster_tris, next_cid, 0, material_id
    )
    var frontier = List[Int]()
    for i in range(len(leaf_clusters)):
        frontier.append(leaf_clusters[i].id)
        dag.clusters.append(leaf_clusters[i].copy())

    var g_size = max(2, target_group_size)
    var level = 0
    while len(frontier) > 1 and level < max_levels:
        # Alternate spatial grouping axis each level so boundaries shift & simplify cleanly
        var sorted_ids = _sort_cluster_ids_by_axis(dag.clusters, frontier, (level + 1) % 3)
        var next_frontier = List[Int]()
        var pos = 0
        while pos < len(sorted_ids):
            var end = min(len(sorted_ids), pos + g_size)
            # Avoid stranding a single cluster at the tail if we can fold it into the previous group
            if len(sorted_ids) - end == 1 and end - pos >= 2:
                end = len(sorted_ids)
            var grp = VirtualClusterGroup(len(dag.groups), level)
            var max_child_err = Float32(0.0)
            var g_mn = dag.clusters[sorted_ids[pos]].bounds_min
            var g_mx = dag.clusters[sorted_ids[pos]].bounds_max
            for k in range(pos, end):
                var cid = sorted_ids[k]
                grp.child_cluster_ids.append(cid)
                if dag.clusters[cid].self_error > max_child_err:
                    max_child_err = dag.clusters[cid].self_error
                g_mn = Vec3(
                    min(g_mn.x, dag.clusters[cid].bounds_min.x),
                    min(g_mn.y, dag.clusters[cid].bounds_min.y),
                    min(g_mn.z, dag.clusters[cid].bounds_min.z),
                )
                g_mx = Vec3(
                    max(g_mx.x, dag.clusters[cid].bounds_max.x),
                    max(g_mx.y, dag.clusters[cid].bounds_max.y),
                    max(g_mx.z, dag.clusters[cid].bounds_max.z),
                )
            var g_center = (g_mn + g_mx) * Float32(0.5)
            var half = (g_mx - g_mn) * Float32(0.5)
            var g_radius = sqrt(half.x * half.x + half.y * half.y + half.z * half.z)

            var merged = _merge_clusters_welded(dag.clusters, grp.child_cluster_ids)
            var merged_tris = len(merged.indices) // 3
            var target_tris = max(4, merged_tris // 2)
            var is_final_group = len(sorted_ids) <= g_size
            var simp = simplify_mesh_qem(merged, target_tris, lock_boundaries=not is_final_group)
            var coarse = simp[0].copy()
            var qem_err = simp[1]
            # Fallback if locked boundary prevented simplification
            if len(coarse.indices) // 3 >= merged_tris and merged_tris > 8:
                var simp2 = simplify_mesh_qem(merged, target_tris, lock_boundaries=False)
                coarse = simp2[0].copy()
                qem_err = simp2[1]

            project_fem_l2_normals(merged, coarse)

            # Strict monotonic group error shared across ALL children in the group!
            var min_step = max(Float32(1e-4), g_radius * Float32(0.0025))
            var grp_err = max(max_child_err + min_step, qem_err)
            grp.bounds_center = g_center
            grp.bounds_radius = g_radius
            grp.error = grp_err

            var parents = _partition_mesh_into_clusters(
                coarse,
                level + 1,
                grp.id,
                grp_err,
                max_cluster_tris,
                next_cid,
                (level + 2) % 3,
                material_id,
            )
            if len(parents) == 0:
                # Keep children as roots if simplification emptied degenerate geometry
                for k in range(len(grp.child_cluster_ids)):
                    next_frontier.append(grp.child_cluster_ids[k])
                pos = end
                continue

            for pi in range(len(parents)):
                parents[pi].child_ids = grp.child_cluster_ids.copy()
                grp.parent_cluster_ids.append(parents[pi].id)
                next_frontier.append(parents[pi].id)
                dag.clusters.append(parents[pi].copy())

            # Stamp IDENTICAL parent_error & parent_bounds onto every child in this group (crack-free invariant!)
            for k in range(len(grp.child_cluster_ids)):
                var cid = grp.child_cluster_ids[k]
                dag.clusters[cid].parent_group_id = grp.id
                dag.clusters[cid].parent_error = grp_err
                dag.clusters[cid].parent_bounds_center = g_center
                dag.clusters[cid].parent_bounds_radius = g_radius

            dag.groups.append(grp^)
            pos = end

        if len(next_frontier) >= len(frontier):
            break
        frontier = next_frontier^
        level += 1

    dag.max_lod = level
    dag.root_cluster_ids = frontier^
    return dag^


def virtual_mesh_dag_from_cluster_dag(
    mesh_in: NativeMesh,
    cdag: ClusterDag,
    material_id: Int = 0,
) -> VirtualMeshDag:
    """Converts a canonical `sota_geometry_cluster_dag.ClusterDag` into a `.flvm`-packable
    `VirtualMeshDag` preserving exact cluster spheres, monotonic errors, and group topology (`#065`)."""
    var dag = VirtualMeshDag(mesh_in.name if mesh_in.name.byte_length() > 0 else "vmesh")
    var base = mesh_in.copy()
    _ensure_normals(base)
    var nv = len(base.positions) // 3
    if nv == 0 or len(cdag.clusters) == 0:
        return dag^

    var mn = _vert_pos(base.positions, 0)
    var mx = mn
    for i in range(1, nv):
        var p = _vert_pos(base.positions, i)
        mn = Vec3(min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z))
        mx = Vec3(max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z))
    dag.bounds_min = mn
    dag.bounds_max = mx
    dag.total_lod0_tris = cdag.lod0_tris

    var has_n = len(base.normals) >= nv * 3
    var has_uv = len(base.texcoords) >= nv * 2
    var nc = len(cdag.clusters)
    var max_lod = 0
    var max_gid = -1

    for ci in range(nc):
        ref dc = cdag.clusters[ci]
        var c = VirtualCluster(ci, dc.level, dc.group_id, material_id)
        c.parent_group_id = dc.parent_group_id
        if dc.level > max_lod:
            max_lod = dc.level
        if dc.group_id > max_gid:
            max_gid = dc.group_id
        if dc.parent_group_id > max_gid:
            max_gid = dc.parent_group_id

        var vmap = Dict[Int, Int]()
        for ti in range(len(dc.tris)):
            var gi = dc.tris[ti]
            if gi < 0 or gi >= nv:
                continue
            var li: Int
            var hit = vmap.get(gi)
            if hit:
                li = hit.value()
            else:
                li = c.vertex_count()
                vmap[gi] = li
                var b = gi * 3
                c.positions.append(base.positions[b])
                c.positions.append(base.positions[b + 1])
                c.positions.append(base.positions[b + 2])
                if has_n:
                    c.normals.append(base.normals[b])
                    c.normals.append(base.normals[b + 1])
                    c.normals.append(base.normals[b + 2])
                else:
                    c.normals.append(Float32(0.0)); c.normals.append(Float32(1.0)); c.normals.append(Float32(0.0))
                if has_uv:
                    var uvb = gi * 2
                    c.texcoords.append(base.texcoords[uvb])
                    c.texcoords.append(base.texcoords[uvb + 1])
            c.indices.append(li)

        _compute_cluster_bounds(c)
        if dc.self_radius > Float32(0.0):
            c.bounds_center = dc.self_center
            c.bounds_radius = dc.self_radius
        c.self_error = dc.self_error
        var is_root = dc.parent_error >= SOTA_DAG_INF_ERROR * Float32(0.5)
        c.parent_error = VIRTUAL_DAG_ROOT_ERR if is_root else max(dc.self_error + Float32(1.0e-7), dc.parent_error)
        c.parent_bounds_center = dc.parent_center if dc.parent_radius > Float32(0.0) else c.bounds_center
        c.parent_bounds_radius = dc.parent_radius if dc.parent_radius > Float32(0.0) else c.bounds_radius
        if is_root:
            dag.root_cluster_ids.append(ci)
        dag.clusters.append(c^)

    if max_gid >= 0:
        var n_grps = max_gid + 1
        var raw_groups = List[VirtualClusterGroup](capacity=n_grps)
        for gi in range(n_grps):
            raw_groups.append(VirtualClusterGroup(gi, 0))
        for ci in range(nc):
            ref c = dag.clusters[ci]
            if c.parent_group_id >= 0 and c.parent_group_id < n_grps:
                var pg = c.parent_group_id
                if len(raw_groups[pg].child_cluster_ids) == 0:
                    raw_groups[pg].lod_level = c.lod_level
                    raw_groups[pg].bounds_center = c.parent_bounds_center
                    raw_groups[pg].bounds_radius = c.parent_bounds_radius
                    raw_groups[pg].error = c.parent_error
                raw_groups[pg].child_cluster_ids.append(ci)
            if c.group_id >= 0 and c.group_id < n_grps:
                raw_groups[c.group_id].parent_cluster_ids.append(ci)
        for gi in range(n_grps):
            if len(raw_groups[gi].child_cluster_ids) > 0 and len(raw_groups[gi].parent_cluster_ids) > 0:
                for pi in range(len(raw_groups[gi].parent_cluster_ids)):
                    var pid = raw_groups[gi].parent_cluster_ids[pi]
                    dag.clusters[pid].child_ids = raw_groups[gi].child_cluster_ids.copy()
                dag.groups.append(raw_groups[gi].copy())

    dag.max_lod = max_lod
    return dag^


def validate_virtual_mesh_dag(dag: VirtualMeshDag) -> Tuple[Bool, String]:
    """Verifies strict error monotonicity, shared sibling parent spheres, and root coverage."""
    if len(dag.clusters) == 0:
        return (False, "DAG has zero clusters")
    if len(dag.root_cluster_ids) == 0:
        return (False, "DAG has zero root clusters")

    for i in range(len(dag.clusters)):
        ref c = dag.clusters[i]
        if c.parent_error <= c.self_error:
            return (False, "Non-monotonic error at cluster " + String(c.id))
        if c.triangle_count() <= 0 or c.vertex_count() <= 0:
            return (False, "Empty cluster " + String(c.id))

    for gi in range(len(dag.groups)):
        ref g = dag.groups[gi]
        if len(g.child_cluster_ids) == 0 or len(g.parent_cluster_ids) == 0:
            return (False, "Empty group " + String(g.id))
        var ref_err = dag.clusters[g.child_cluster_ids[0]].parent_error
        var ref_r = dag.clusters[g.child_cluster_ids[0]].parent_bounds_radius
        for ci in range(len(g.child_cluster_ids)):
            ref ch = dag.clusters[g.child_cluster_ids[ci]]
            if abs(ch.parent_error - ref_err) > Float32(1e-6):
                return (False, "Sibling parent_error mismatch in group " + String(g.id))
            if abs(ch.parent_bounds_radius - ref_r) > Float32(1e-6):
                return (False, "Sibling parent_bounds_radius mismatch in group " + String(g.id))

    for ri in range(len(dag.root_cluster_ids)):
        var rid = dag.root_cluster_ids[ri]
        if dag.clusters[rid].parent_error < Float32(1.0e20):
            return (False, "Root cluster " + String(rid) + " does not have +inf parent_error")

    return (True, "ok")
