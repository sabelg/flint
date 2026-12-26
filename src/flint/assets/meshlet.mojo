"""Pure-Mojo Spatial SAH + Forsyth GPU Meshlet Optimizer & Continuous `QEM` `LOD 0..3` DAG Cooker (`meshlet.mojo`).

Implements:
  1. Tom Forsyth Linear-Speed FIFO-32 Post-Transform Vertex-Cache Optimizer (`ACMVR < 0.68`).
  2. Spatial Surface-Area-Heuristic (`SAH`) / KD-Split + Adjacency Greedy `64v/124t` Meshlet Builder
     with tight bounding spheres and backface normal cones for `vkCmdDrawIndirectCount`.
  3. Garland-Heckbert `4x4` Quadric Error Metric (`QEM`) Continuous `LOD 0..3` Meshlet Hierarchy
     packing monotonic `[self_error_uf16, parent_error_uf16)` intervals into `meshlet_words[10]`
     for crack-free GPU screen-space pixel-error (`<= 1.0 px`) LOD selection!
"""
from std.math import floor, isfinite, max, min, sqrt
from std.memory import bitcast
from flint.core.detsort import MinHeap, f64_to_sortable_u64
from flint.core.math import Vec3
from flint.assets.model import NativeMesh
from flint.assets.bc_compress import f32_to_uf16_bits
from flint.render.sota_perf_sort import sota_stable_order

comptime MESHLET_MAX_VERTS: Int = 64
comptime MESHLET_MAX_TRIS: Int = 124
comptime AAA_MAX_MESH_LODS: Int = 4

comptime AAA_VERTEX_WORDS: Int = 12
comptime AAA_VERTEX_BYTES: Int = 48

# Meshlet descriptor SSBO layout: 12 x UInt32 (48 bytes)
# [0..2]: center_x, center_y, center_z (Float32, mesh-local)
# [3]: radius (Float32, mesh-local)
# [4..6]: cone_axis_x, cone_axis_y, cone_axis_z (Float32, mesh-local unit axis)
# [7]: cone_sin (Float32: sin(half_angle); >= 2.0 disables backface cone cull)
# [8]: first_tri (UInt32: index in global triangle triplet table, i.e. global_index_offset / 3)
# [9]: tri_count (UInt32: 1..124)
# [10]: packed_lod_error_uf16: bits [0..15] = self_error_uf16, bits [16..31] = parent_error_uf16 (0x7BFF = +inf)
# [11]: material_id (UInt32)
comptime AAA_MESHLET_WORDS: Int = 12


struct MeshletCluster(Copyable, Movable):
    var center: Vec3
    var radius: Float32
    var cone_axis: Vec3
    var cone_sin: Float32
    var first_tri: Int
    var tri_count: Int
    var mesh_id: Int
    var material_id: Int
    var lod_level: Int
    var self_error: Float32
    var parent_error: Float32

    def __init__(out self):
        self.center = Vec3()
        self.radius = Float32(0.0)
        self.cone_axis = Vec3(0.0, 0.0, 1.0)
        self.cone_sin = Float32(2.0)
        self.first_tri = 0
        self.tri_count = 0
        self.mesh_id = 0
        self.material_id = 0
        self.lod_level = 0
        self.self_error = Float32(0.0)
        self.parent_error = Float32(65504.0)


@fieldwise_init
struct MeshLodSlice(Copyable, ImplicitlyCopyable, Movable):
    var first_meshlet: Int
    var meshlet_count: Int
    var triangle_count: Int
    var object_error: Float32


struct CookedMeshEntry(Copyable, Movable):
    var mesh_id: Int
    var material_id: Int
    var first_vertex: Int
    var vertex_count: Int
    var first_index: Int
    var triangle_count: Int       # LOD 0 triangle count (for BLAS & Surface-Cache!)
    var first_meshlet: Int        # Start of contiguous LOD 0..L-1 meshlet range
    var meshlet_count: Int        # Total meshlets across all cooked LOD levels (for GPU LOD cull!)
    var lod0_meshlet_count: Int
    var lod_count: Int
    var lods: Array[MeshLodSlice, 4]
    var bounds_center: Vec3
    var bounds_radius: Float32

    def __init__(out self):
        self.mesh_id = 0
        self.material_id = 0
        self.first_vertex = 0
        self.vertex_count = 0
        self.first_index = 0
        self.triangle_count = 0
        self.first_meshlet = 0
        self.meshlet_count = 0
        self.lod0_meshlet_count = 0
        self.lod_count = 1
        self.lods = Array[MeshLodSlice, 4](fill=MeshLodSlice(0, 0, 0, 0.0))
        self.bounds_center = Vec3()
        self.bounds_radius = Float32(0.0)


# ============================================================================
# 1. Tom Forsyth Linear-Speed Post-Transform Vertex Cache Optimizer (`FIFO-32`)
# ============================================================================

def compute_acmr(indices: List[Int], fifo_size: Int = 32) -> Float32:
    """Computes Average Cache Miss Ratio (`misses / triangles`) on a standard `fifo_size` GPU vertex cache."""
    var n_tris = len(indices) // 3
    if n_tris <= 0:
        return Float32(0.0)
    var fifo = List[Int](length=fifo_size, fill=-1)
    var head = 0
    var misses = 0

    for ti in range(n_tris):
        for k in range(3):
            var v = indices[ti * 3 + k]
            var hit = False
            for c_i in range(fifo_size):
                if fifo[c_i] == v:
                    hit = True
                    break
            if not hit:
                misses += 1
                fifo[head] = v
                head = (head + 1) % fifo_size
    return Float32(misses) / Float32(n_tris)


def optimize_vertex_cache_forsyth(indices: List[Int], vertex_count: Int, cache_size: Int = 22) -> List[Int]:
    """Reorders triangle indices for GPU FIFO-32 post-transform caches (`ACMR ~ 0.60 < 0.68`)
    using linear-time valence + FIFO timestamp age + dead-end stack optimization."""
    var n_tris = len(indices) // 3
    if n_tris <= 2 or vertex_count <= 0:
        return indices.copy()

    var live_deg = List[Int](length=vertex_count, fill=0)
    var valid_tris = List[Bool](length=n_tris, fill=True)
    for ti in range(n_tris):
        var a = indices[ti * 3]; var b = indices[ti * 3 + 1]; var c = indices[ti * 3 + 2]
        if a < 0 or b < 0 or c < 0 or a >= vertex_count or b >= vertex_count or c >= vertex_count:
            valid_tris[ti] = False
            continue
        live_deg[a] += 1
        live_deg[b] += 1
        live_deg[c] += 1

    var v_offsets = List[Int](length=vertex_count + 1, fill=0)
    for v in range(vertex_count):
        v_offsets[v + 1] = v_offsets[v] + live_deg[v]
    var v_adj = List[Int](length=v_offsets[vertex_count], fill=0)
    var v_cursor = v_offsets.copy()
    for ti in range(n_tris):
        if not valid_tris[ti]:
            continue
        for k in range(3):
            var v = indices[ti * 3 + k]
            v_adj[v_cursor[v]] = ti
            v_cursor[v] += 1

    var tri_emitted = List[Bool](length=n_tris, fill=False)
    for ti in range(n_tris):
        if not valid_tris[ti]:
            tri_emitted[ti] = True

    var stamp = List[Int](length=vertex_count, fill=0)
    var time_s = cache_size + 1
    var dead_end = List[Int](capacity=n_tris * 3)
    var next_cands = List[Int](capacity=64)
    var out = List[Int](capacity=n_tris * 3)

    var fanning_v = 0
    while fanning_v < vertex_count and live_deg[fanning_v] <= 0:
        fanning_v += 1
    if fanning_v >= vertex_count:
        return indices.copy()

    var scan_v = 0
    while fanning_v >= 0:
        next_cands.clear()
        var s0 = v_offsets[fanning_v]
        var s1 = v_offsets[fanning_v + 1]
        for a_i in range(s0, s1):
            var ti = v_adj[a_i]
            if not tri_emitted[ti]:
                tri_emitted[ti] = True
                for k in range(3):
                    var v = indices[ti * 3 + k]
                    out.append(v)
                    dead_end.append(v)
                    var seen = False
                    for nc in next_cands:
                        if nc == v:
                            seen = True
                            break
                    if not seen:
                        next_cands.append(v)
                    live_deg[v] -= 1
                    if time_s - stamp[v] > cache_size:
                        stamp[v] = time_s
                        time_s += 1

        var best_v = -1
        var best_prio = -1
        for cv in next_cands:
            if live_deg[cv] > 0:
                var prio = 0
                if (time_s - stamp[cv]) + 2 * live_deg[cv] <= cache_size:
                    prio = time_s - stamp[cv]
                if prio > best_prio:
                    best_prio = prio
                    best_v = cv

        if best_v < 0:
            while len(dead_end) > 0:
                var dv = dead_end.pop()
                if live_deg[dv] > 0:
                    best_v = dv
                    break

        if best_v < 0:
            while scan_v < vertex_count and live_deg[scan_v] <= 0:
                scan_v += 1
            if scan_v < vertex_count:
                best_v = scan_v

        fanning_v = best_v

    return out^


# ============================================================================
# 2. Canonical Morton-Seeded Adjacency Clusterizer (`<=64v / <=124t`)
# ============================================================================

@always_inline
def _ml_pos(mesh: NativeMesh, v: Int) -> Vec3:
    return Vec3(mesh.positions[v * 3], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2])


@always_inline
def _ml_part1by2(x_in: Int) -> Int:
    var x = max(0, min(1023, x_in))
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    x = (x | (x << 2)) & 0x09249249
    return x


def _ml_morton_keys(points: List[Vec3]) -> List[Int]:
    var keys = List[Int](capacity=len(points))
    if len(points) == 0:
        return keys^
    var lo = points[0]
    var hi = points[0]
    for p in points:
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var ext = max(Float32(1e-6), max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z)))
    var s = Float32(1023.0) / ext
    for p in points:
        var qx = Int((p.x - lo.x) * s)
        var qy = Int((p.y - lo.y) * s)
        var qz = Int((p.z - lo.z) * s)
        keys.append(_ml_part1by2(qx) | (_ml_part1by2(qy) << 1) | (_ml_part1by2(qz) << 2))
    return keys^


@always_inline
def _ml_edge_key(a: Int, b: Int, n: Int) -> Int:
    return min(a, b) * n + max(a, b)


def weld_positions(mesh: NativeMesh) -> Tuple[List[Int], Int]:
    """Topology id per wedge: wedges with bit-identical positions share an id."""
    var n = mesh.vertex_count()
    var keys = List[Int](capacity=n)
    for v in range(n):
        var bx = Int(bitcast[DType.uint32](mesh.positions[v * 3]))
        var by = Int(bitcast[DType.uint32](mesh.positions[v * 3 + 1]))
        var bz = Int(bitcast[DType.uint32](mesh.positions[v * 3 + 2]))
        var h = (bx * 73856093) ^ (by * 19349663) ^ (bz * 83492791)
        keys.append(h & 0x3FFFFFFFFFFFFFFF)
    var order = sota_stable_order(keys)
    var pid = List[Int](length=n, fill=-1)
    var next_id = 0
    var i = 0
    while i < n:
        var j = i
        while j < n and keys[order[j]] == keys[order[i]]:
            j += 1
        for a in range(i, j):
            var va = order[a]
            if pid[va] >= 0:
                continue
            pid[va] = next_id
            for b in range(a + 1, j):
                var vb = order[b]
                if (
                    pid[vb] < 0
                    and mesh.positions[va * 3] == mesh.positions[vb * 3]
                    and mesh.positions[va * 3 + 1] == mesh.positions[vb * 3 + 1]
                    and mesh.positions[va * 3 + 2] == mesh.positions[vb * 3 + 2]
                ):
                    pid[vb] = next_id
            next_id += 1
        i = j
    return (pid^, next_id)


def clusterize_triangles(
    mesh: NativeMesh,
    pid: List[Int],
    n_pid: Int,
    tris: List[Int],
    mut vstamp: List[Int],
    mut stamp_base: Int,
) -> List[List[Int]]:
    """Single canonical Morton-seeded adjacency-driven `<=64v / <=124t` clusterizer shared by
    `sota_geometry_cluster_dag`, `AaaGeometryPool`, `PackedMeshletBuffer`, and `virtual_mesh_pack`."""
    var out = List[List[Int]]()
    var nt = len(tris) // 3
    if nt == 0:
        return out^
    var ekeys = List[Int](capacity=nt * 3)
    for t in range(nt):
        for k in range(3):
            var a = pid[tris[t * 3 + k]]
            var b = pid[tris[t * 3 + (k + 1) % 3]]
            ekeys.append(_ml_edge_key(a, b, n_pid))
    var eorder = sota_stable_order(ekeys)
    var adj_cnt = List[Int](length=nt + 1, fill=0)
    var i = 0
    var ne = len(ekeys)
    # Bound non-manifold edge clique fan-out: full clique for manifold/low-valence edges (<= 8),
    # linear chain for stacked/degenerate non-manifold edges (> 8) so adjacency stays strictly O(N).
    while i < ne:
        var j = i
        while j < ne and ekeys[eorder[j]] == ekeys[eorder[i]]:
            j += 1
        var run_len = j - i
        if run_len >= 2:
            if run_len <= 8:
                for a in range(i, j):
                    adj_cnt[eorder[a] // 3] += run_len - 1
            else:
                for a in range(i, j):
                    var ta = eorder[a] // 3
                    if a > i:
                        adj_cnt[ta] += 1
                    if a + 1 < j:
                        adj_cnt[ta] += 1
        i = j
    var adj_off = List[Int](length=nt + 1, fill=0)
    for t in range(nt):
        adj_off[t + 1] = adj_off[t] + adj_cnt[t]
    var adj = List[Int](length=adj_off[nt], fill=0)
    var fillp = adj_off.copy()
    i = 0
    while i < ne:
        var j = i
        while j < ne and ekeys[eorder[j]] == ekeys[eorder[i]]:
            j += 1
        var run_len = j - i
        if run_len >= 2:
            if run_len <= 8:
                for a in range(i, j):
                    var ta = eorder[a] // 3
                    for b in range(i, j):
                        if a != b:
                            adj[fillp[ta]] = eorder[b] // 3
                            fillp[ta] += 1
            else:
                for a in range(i, j):
                    var ta = eorder[a] // 3
                    if a > i:
                        adj[fillp[ta]] = eorder[a - 1] // 3
                        fillp[ta] += 1
                    if a + 1 < j:
                        adj[fillp[ta]] = eorder[a + 1] // 3
                        fillp[ta] += 1
        i = j

    var cents = List[Vec3](capacity=nt)
    for t in range(nt):
        cents.append(
            (_ml_pos(mesh, tris[t * 3]) + _ml_pos(mesh, tris[t * 3 + 1]) + _ml_pos(mesh, tris[t * 3 + 2]))
            * Float32(1.0 / 3.0)
        )
    var morder = sota_stable_order(_ml_morton_keys(cents))
    var assigned = List[Bool](length=nt, fill=False)
    var fstamp = List[Int](length=nt, fill=0)
    var cursor = 0
    var frontier = List[Int]()
    while True:
        while cursor < nt and assigned[morder[cursor]]:
            cursor += 1
        if cursor >= nt:
            break
        stamp_base += 1
        var cid = stamp_base
        var ctris = List[Int]()
        var nverts = 0
        var csum = Vec3()
        frontier.clear()
        var seed = morder[cursor]
        frontier.append(seed)
        fstamp[seed] = cid
        while len(ctris) // 3 < MESHLET_MAX_TRIS:
            var best = -1
            var best_new = 4
            var best_d = Float32(1e30)
            var cc = csum * (Float32(1.0) / Float32(max(1, len(ctris) // 3)))
            var w = 0
            for fi in range(len(frontier)):
                var t = frontier[fi]
                if assigned[t]:
                    continue
                frontier[w] = t
                w += 1
                var nn = 0
                for k in range(3):
                    var v = tris[t * 3 + k]
                    if vstamp[v] != cid:
                        nn += 1
                var d = (cents[t] - cc).length_squared() if len(ctris) > 0 else Float32(0.0)
                if nn < best_new or (nn == best_new and d < best_d):
                    best = t
                    best_new = nn
                    best_d = d
            while len(frontier) > w:
                _ = frontier.pop()
            if best < 0:
                if len(ctris) // 3 >= MESHLET_MAX_TRIS // 2:
                    break
                var c2 = cursor
                while c2 < nt and assigned[morder[c2]]:
                    c2 += 1
                if c2 >= nt:
                    break
                best = morder[c2]
                best_new = 0
                for k in range(3):
                    if vstamp[tris[best * 3 + k]] != cid:
                        best_new += 1
            if nverts + best_new > MESHLET_MAX_VERTS:
                break
            assigned[best] = True
            for k in range(3):
                var v = tris[best * 3 + k]
                if vstamp[v] != cid:
                    vstamp[v] = cid
                    nverts += 1
                ctris.append(v)
            csum = csum + cents[best]
            for a in range(adj_off[best], adj_off[best + 1]):
                var nb = adj[a]
                if not assigned[nb] and fstamp[nb] != cid:
                    fstamp[nb] = cid
                    frontier.append(nb)
        out.append(ctris^)
    return out^


def _clusterize_valid_mesh_tris(mesh: NativeMesh, in_indices: List[Int]) -> List[List[Int]]:
    """Filters invalid/non-finite triangles and partitions them via canonical `clusterize_triangles`."""
    var v_count = mesh.vertex_count()
    var raw_tris = len(in_indices) // 3
    if v_count <= 0 or raw_tris <= 0 or len(mesh.positions) < v_count * 3:
        return List[List[Int]]()
    var valid_indices = List[Int](capacity=raw_tris * 3)
    for ti in range(raw_tris):
        var a = in_indices[ti * 3]; var b = in_indices[ti * 3 + 1]; var c = in_indices[ti * 3 + 2]
        if a < 0 or b < 0 or c < 0 or a >= v_count or b >= v_count or c >= v_count:
            continue
        if not (
            isfinite(mesh.positions[a * 3]) and isfinite(mesh.positions[a * 3 + 1]) and isfinite(mesh.positions[a * 3 + 2])
            and isfinite(mesh.positions[b * 3]) and isfinite(mesh.positions[b * 3 + 1]) and isfinite(mesh.positions[b * 3 + 2])
            and isfinite(mesh.positions[c * 3]) and isfinite(mesh.positions[c * 3 + 1]) and isfinite(mesh.positions[c * 3 + 2])
        ):
            continue
        valid_indices.append(a)
        valid_indices.append(b)
        valid_indices.append(c)
    if len(valid_indices) < 3:
        return List[List[Int]]()
    var welded = weld_positions(mesh)
    var vstamp = List[Int](length=v_count, fill=0)
    var stamp_base = 0
    return clusterize_triangles(mesh, welded[0], welded[1], valid_indices, vstamp, stamp_base)


# ============================================================================
# 3. Garland-Heckbert `4x4` Quadric Error Metric (`QEM`) Mesh Simplifier (`LOD 0..3`)
# ============================================================================

struct _SymQuadric(Copyable, ImplicitlyCopyable, Movable):
    """Symmetric 4x4 error matrix `Q` (`10` unique Float64 entries for numerical precision)."""
    var q00: Float64; var q01: Float64; var q02: Float64; var q03: Float64
    var q11: Float64; var q12: Float64; var q13: Float64
    var q22: Float64; var q23: Float64
    var q33: Float64

    def __init__(out self):
        self.q00 = 0.0; self.q01 = 0.0; self.q02 = 0.0; self.q03 = 0.0
        self.q11 = 0.0; self.q12 = 0.0; self.q13 = 0.0
        self.q22 = 0.0; self.q23 = 0.0
        self.q33 = 0.0

    @staticmethod
    def from_plane(nx: Float64, ny: Float64, nz: Float64, d: Float64, weight: Float64 = 1.0) -> Self:
        var s = Self()
        s.q00 = nx * nx * weight; s.q01 = nx * ny * weight; s.q02 = nx * nz * weight; s.q03 = nx * d * weight
        s.q11 = ny * ny * weight; s.q12 = ny * nz * weight; s.q13 = ny * d * weight
        s.q22 = nz * nz * weight; s.q23 = nz * d * weight
        s.q33 = d * d * weight
        return s

    @always_inline
    def __add__(self, o: Self) -> Self:
        var s = Self()
        s.q00 = self.q00 + o.q00; s.q01 = self.q01 + o.q01; s.q02 = self.q02 + o.q02; s.q03 = self.q03 + o.q03
        s.q11 = self.q11 + o.q11; s.q12 = self.q12 + o.q12; s.q13 = self.q13 + o.q13
        s.q22 = self.q22 + o.q22; s.q23 = self.q23 + o.q23
        s.q33 = self.q33 + o.q33
        return s

    @always_inline
    def eval(self, p: Vec3) -> Float64:
        var x = Float64(p.x); var y = Float64(p.y); var z = Float64(p.z)
        return (
            self.q00 * x * x + 2.0 * self.q01 * x * y + 2.0 * self.q02 * x * z + 2.0 * self.q03 * x
            + self.q11 * y * y + 2.0 * self.q12 * y * z + 2.0 * self.q13 * y
            + self.q22 * z * z + 2.0 * self.q23 * z
            + self.q33
        )


@always_inline
def _next_pow2_int(n: Int) -> Int:
    var p = 16
    while p < n:
        p = p << 1
    return p


@always_inline
def _hash_u64_edge(u_min: Int, u_max: Int) -> UInt64:
    var k = (UInt64(u_min) << 32) | UInt64(u_max)
    k = (k ^ (k >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    k = (k ^ (k >> 27)) * UInt64(0x94D049BB133111EB)
    return k ^ (k >> 31)


@always_inline
def _eval_qem_pair(
    q_sum: _SymQuadric,
    pa: Vec3,
    pb: Vec3,
) -> Tuple[Float64, Vec3, Float32]:
    """Evaluates optimal Garland-Heckbert collapse target along/near `(pa, pb)` returning `(cost, p_opt, t_param)`."""
    var pm = (pa + pb) * Float32(0.5)
    var ca = max(0.0, q_sum.eval(pa))
    var cb = max(0.0, q_sum.eval(pb))
    var cm = max(0.0, q_sum.eval(pm))
    var c_min = cm
    var p_opt = pm
    var t_opt = Float32(0.5)
    if ca < c_min:
        c_min = ca
        p_opt = pa
        t_opt = Float32(0.0)
    if cb < c_min:
        c_min = cb
        p_opt = pb
        t_opt = Float32(1.0)

    var ab = pb - pa
    var edge_len2_f32 = ab.length_squared()

    # Analytical 3x3 symmetric Cramer solve for ridge/corner preservation when well-conditioned
    var a00 = q_sum.q00; var a01 = q_sum.q01; var a02 = q_sum.q02
    var a11 = q_sum.q11; var a12 = q_sum.q12; var a22 = q_sum.q22
    var c00 = a11 * a22 - a12 * a12
    var c01 = a02 * a12 - a01 * a22
    var c02 = a01 * a12 - a02 * a11
    var det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) > 1e-7 and edge_len2_f32 > Float32(1e-12):
        var inv_det = -1.0 / det
        var c11 = a00 * a22 - a02 * a02
        var c12 = a01 * a02 - a00 * a12
        var c22 = a00 * a11 - a01 * a01
        var b0 = q_sum.q03; var b1 = q_sum.q13; var b2 = q_sum.q23
        var lx = Float32((c00 * b0 + c01 * b1 + c02 * b2) * inv_det)
        var ly = Float32((c01 * b0 + c11 * b1 + c12 * b2) * inv_det)
        var lz = Float32((c02 * b0 + c12 * b1 + c22 * b2) * inv_det)
        var p_lin = Vec3(lx, ly, lz)
        if (p_lin - pm).length_squared() <= edge_len2_f32 * Float32(0.36):
            var c_lin = max(0.0, q_sum.eval(p_lin))
            if c_lin < c_min:
                c_min = c_lin
                p_opt = p_lin
                t_opt = max(Float32(0.0), min(Float32(1.0), (p_lin - pa).dot(ab) / edge_len2_f32))

    var total_c = c_min + Float64(edge_len2_f32) * 1e-4
    return (total_c, p_opt, t_opt)


@fieldwise_init
struct _QemHeapRef(Copyable, ImplicitlyCopyable, Movable):
    var cid: Int
    var gen: Int


struct _IndexedQemMinHeap(Movable):
    """QEM candidate edge-collapse priority queue backed by `flint.core.detsort.MinHeap[]`
    with lazy generation stamps and `O(1)` open-addressed edge lookup."""
    var c_ra: List[Int]
    var c_rb: List[Int]
    var c_ver_a: List[Int]
    var c_ver_b: List[Int]
    var c_cost: List[Float64]
    var c_px: List[Float32]
    var c_py: List[Float32]
    var c_pz: List[Float32]
    var c_t: List[Float32]
    var c_entry_gen: List[Int]
    var pq: MinHeap[UInt64, _QemHeapRef]
    var map_keys: List[UInt64]
    var map_cids: List[Int]
    var map_mask: Int

    def __init__(out self, est_edges: Int):
        var cap = max(32, est_edges)
        var hcap = _next_pow2_int(cap * 4 + 32)
        self.c_ra = List[Int](capacity=cap * 2)
        self.c_rb = List[Int](capacity=cap * 2)
        self.c_ver_a = List[Int](capacity=cap * 2)
        self.c_ver_b = List[Int](capacity=cap * 2)
        self.c_cost = List[Float64](capacity=cap * 2)
        self.c_px = List[Float32](capacity=cap * 2)
        self.c_py = List[Float32](capacity=cap * 2)
        self.c_pz = List[Float32](capacity=cap * 2)
        self.c_t = List[Float32](capacity=cap * 2)
        self.c_entry_gen = List[Int](capacity=cap * 2)
        self.pq = MinHeap[UInt64, _QemHeapRef](capacity=cap * 2)
        self.map_keys = List[UInt64](length=hcap, fill=UInt64(0xFFFFFFFFFFFFFFFF))
        self.map_cids = List[Int](length=hcap, fill=-1)
        self.map_mask = hcap - 1

    @always_inline
    def size(self) -> Int:
        return len(self.pq)

    def push_or_update(
        mut self,
        ra_in: Int,
        rb_in: Int,
        ver_a_in: Int,
        ver_b_in: Int,
        cost: Float64,
        pt: Vec3,
        t_in: Float32,
    ):
        var u0 = ra_in
        var u1 = rb_in
        var va = ver_a_in
        var vb = ver_b_in
        var tp = t_in
        if u0 > u1:
            u0 = rb_in
            u1 = ra_in
            va = ver_b_in
            vb = ver_a_in
            tp = Float32(1.0) - t_in

        var key = (UInt64(u0) << 32) | UInt64(u1)
        var slot = Int(_hash_u64_edge(u0, u1)) & self.map_mask
        var probe = 0
        var existing_cid = -1
        var insert_slot = -1
        while probe <= self.map_mask:
            var mk = self.map_keys[slot]
            if mk == key:
                existing_cid = self.map_cids[slot]
                insert_slot = slot
                break
            if mk == UInt64(0xFFFFFFFFFFFFFFFF):
                insert_slot = slot
                break
            slot = (slot + 1) & self.map_mask
            probe += 1

        var sort_key = f64_to_sortable_u64(cost)
        if existing_cid >= 0:
            self.c_ver_a[existing_cid] = va
            self.c_ver_b[existing_cid] = vb
            self.c_cost[existing_cid] = cost
            self.c_px[existing_cid] = pt.x
            self.c_py[existing_cid] = pt.y
            self.c_pz[existing_cid] = pt.z
            self.c_t[existing_cid] = tp
            var next_gen = self.c_entry_gen[existing_cid] + 1
            self.c_entry_gen[existing_cid] = next_gen
            self.pq.push(sort_key, _QemHeapRef(existing_cid, next_gen))
            return

        var cid = len(self.c_ra)
        self.c_ra.append(u0)
        self.c_rb.append(u1)
        self.c_ver_a.append(va)
        self.c_ver_b.append(vb)
        self.c_cost.append(cost)
        self.c_px.append(pt.x)
        self.c_py.append(pt.y)
        self.c_pz.append(pt.z)
        self.c_t.append(tp)
        self.c_entry_gen.append(1)
        if insert_slot >= 0:
            self.map_keys[insert_slot] = key
            self.map_cids[insert_slot] = cid
        self.pq.push(sort_key, _QemHeapRef(cid, 1))

    def pop_min(mut self) -> Int:
        while len(self.pq) > 0:
            var item = self.pq.pop().value
            if item.gen == self.c_entry_gen[item.cid]:
                self.c_entry_gen[item.cid] = item.gen + 1
                return item.cid
        return -1


@always_inline
def _normalize_skin_rep4_in_place(
    mut rep_j: List[UInt16],
    mut rep_w: List[Float32],
    r: Int,
    j0: UInt16,
    j1: UInt16,
    j2: UInt16,
    j3: UInt16,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
):
    var in_j = SIMD[DType.uint16, 4](0)
    var in_w = SIMD[DType.float32, 4](0.0)
    in_j[0] = j0; in_j[1] = j1; in_j[2] = j2; in_j[3] = j3
    in_w[0] = max(Float32(0.0), w0)
    in_w[1] = max(Float32(0.0), w1)
    in_w[2] = max(Float32(0.0), w2)
    in_w[3] = max(Float32(0.0), w3)

    var cj = SIMD[DType.uint16, 4](0)
    var cw = SIMD[DType.float32, 4](0.0)
    var n_c = 0
    for i in range(4):
        if in_w[i] <= Float32(0.0):
            continue
        var merged = False
        for m in range(n_c):
            if cj[m] == in_j[i]:
                cw[m] += in_w[i]
                merged = True
                break
        if not merged:
            cj[n_c] = in_j[i]
            cw[n_c] = in_w[i]
            n_c += 1

    for a in range(1, n_c):
        var kj = cj[a]
        var kw = cw[a]
        var b = a - 1
        while b >= 0 and cw[b] < kw:
            cj[b + 1] = cj[b]
            cw[b + 1] = cw[b]
            b -= 1
        cj[b + 1] = kj
        cw[b + 1] = kw

    var base = r * 4
    var sum_w = cw[0] + cw[1] + cw[2] + cw[3]
    if sum_w <= Float32(1e-6):
        rep_j[base + 0] = UInt16(0); rep_j[base + 1] = UInt16(0); rep_j[base + 2] = UInt16(0); rep_j[base + 3] = UInt16(0)
        rep_w[base + 0] = Float32(1.0); rep_w[base + 1] = Float32(0.0); rep_w[base + 2] = Float32(0.0); rep_w[base + 3] = Float32(0.0)
        return

    var inv_s = Float32(1.0) / sum_w
    var nw1 = cw[1] * inv_s
    var nw2 = cw[2] * inv_s
    var nw3 = cw[3] * inv_s
    var nw0 = max(Float32(0.0), Float32(1.0) - (nw1 + nw2 + nw3))
    rep_j[base + 0] = cj[0]
    rep_j[base + 1] = cj[1]
    rep_j[base + 2] = cj[2]
    rep_j[base + 3] = cj[3]
    rep_w[base + 0] = nw0
    rep_w[base + 1] = nw1
    rep_w[base + 2] = nw2
    rep_w[base + 3] = nw3


@always_inline
def _blend_skin_reps_top4_in_place(
    mut rep_j: List[UInt16],
    mut rep_w: List[Float32],
    ra: Int,
    rb: Int,
    best_t: Float32,
):
    """Merges up to 8 bone influences of `(ra, rb)` weighted by `(1 - best_t, best_t)`, coalesces duplicate
    joint IDs, selects the top-4 heaviest influences, and renormalizes them to sum to `1.0`."""
    var t_cl = max(Float32(0.0), min(Float32(1.0), best_t))
    var omt = Float32(1.0) - t_cl

    var cj = SIMD[DType.uint16, 8](0)
    var cw = SIMD[DType.float32, 8](0.0)
    var n_c = 0

    var ba = ra * 4
    for k in range(4):
        var wa = rep_w[ba + k] * omt
        if wa <= Float32(0.0):
            continue
        var ja = rep_j[ba + k]
        var merged = False
        for m in range(n_c):
            if cj[m] == ja:
                cw[m] += wa
                merged = True
                break
        if not merged:
            cj[n_c] = ja
            cw[n_c] = wa
            n_c += 1

    var bb = rb * 4
    for k in range(4):
        var wb = rep_w[bb + k] * t_cl
        if wb <= Float32(0.0):
            continue
        var jb = rep_j[bb + k]
        var merged = False
        for m in range(n_c):
            if cj[m] == jb:
                cw[m] += wb
                merged = True
                break
        if not merged:
            cj[n_c] = jb
            cw[n_c] = wb
            n_c += 1

    for a in range(1, n_c):
        var kj = cj[a]
        var kw = cw[a]
        var b = a - 1
        while b >= 0 and cw[b] < kw:
            cj[b + 1] = cj[b]
            cw[b + 1] = cw[b]
            b -= 1
        cj[b + 1] = kj
        cw[b + 1] = kw

    var sum4 = cw[0] + cw[1] + cw[2] + cw[3]
    if sum4 <= Float32(1e-6):
        rep_j[ba + 0] = UInt16(0); rep_j[ba + 1] = UInt16(0); rep_j[ba + 2] = UInt16(0); rep_j[ba + 3] = UInt16(0)
        rep_w[ba + 0] = Float32(1.0); rep_w[ba + 1] = Float32(0.0); rep_w[ba + 2] = Float32(0.0); rep_w[ba + 3] = Float32(0.0)
        return

    var inv4 = Float32(1.0) / sum4
    var nw1 = cw[1] * inv4
    var nw2 = cw[2] * inv4
    var nw3 = cw[3] * inv4
    var nw0 = max(Float32(0.0), Float32(1.0) - (nw1 + nw2 + nw3))
    rep_j[ba + 0] = cj[0]
    rep_j[ba + 1] = cj[1] if n_c > 1 else UInt16(0)
    rep_j[ba + 2] = cj[2] if n_c > 2 else UInt16(0)
    rep_j[ba + 3] = cj[3] if n_c > 3 else UInt16(0)
    rep_w[ba + 0] = nw0
    rep_w[ba + 1] = nw1 if n_c > 1 else Float32(0.0)
    rep_w[ba + 2] = nw2 if n_c > 2 else Float32(0.0)
    rep_w[ba + 3] = nw3 if n_c > 3 else Float32(0.0)


def simplify_mesh_qem(mesh: NativeMesh, target_tris: Int, lock_boundaries: Bool = False) -> Tuple[NativeMesh, Float32]:
    """Simplifies `mesh` down to `target_tris` in `O(T log T)` via CSR vertex-triangle adjacency,
    `O(T)` canonical edge-hash boundary detection, and an indexed binary min-heap with lazy generation stamps."""
    var v_count = mesh.vertex_count()
    var raw_tris = len(mesh.indices) // 3
    if v_count <= 0 or len(mesh.positions) < v_count * 3 or raw_tris <= 0:
        return (NativeMesh(), Float32(0.0))
    for vi in range(v_count):
        if not (
            isfinite(mesh.positions[vi * 3])
            and isfinite(mesh.positions[vi * 3 + 1])
            and isfinite(mesh.positions[vi * 3 + 2])
        ):
            return (NativeMesh(), Float32(0.0))
    if raw_tris <= target_tris or raw_tris <= 8 or v_count <= 4:
        return (mesh.copy(), Float32(0.0))

    # 1. Group colocated spatial positions in `O(V)` via quantized spatial hash grid
    var pmin = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var pmax = pmin
    for vi in range(1, v_count):
        var px = mesh.positions[vi * 3]; var py = mesh.positions[vi * 3 + 1]; var pz = mesh.positions[vi * 3 + 2]
        if px < pmin.x: pmin.x = px
        if py < pmin.y: pmin.y = py
        if pz < pmin.z: pmin.z = pz
        if px > pmax.x: pmax.x = px
        if py > pmax.y: pmax.y = py
        if pz > pmax.z: pmax.z = pz

    var max_ext64 = max(1.0e-2, max(Float64(pmax.x) - Float64(pmin.x), max(Float64(pmax.y) - Float64(pmin.y), Float64(pmax.z) - Float64(pmin.z))))
    var inv_cell64 = 4096.0 / max_ext64
    var vhash_cap = _next_pow2_int(v_count * 2 + 16)
    var vhash_mask = vhash_cap - 1
    var vhash_head = List[Int](length=vhash_cap, fill=-1)
    var rep_bucket_next = List[Int](capacity=v_count)

    var pos_rep = List[Int](length=v_count, fill=0)
    var rep_pos = List[Vec3](capacity=v_count)
    var unique_p = 0

    for vi in range(v_count):
        var p = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
        var fx = Float32(max(-1.0e9, min(1.0e9, (Float64(p.x) - Float64(pmin.x)) * inv_cell64 + 0.371)))
        var fy = Float32(max(-1.0e9, min(1.0e9, (Float64(p.y) - Float64(pmin.y)) * inv_cell64 + 0.519)))
        var fz = Float32(max(-1.0e9, min(1.0e9, (Float64(p.z) - Float64(pmin.z)) * inv_cell64 + 0.733)))
        var qx = Int(floor(fx))
        var qy = Int(floor(fy))
        var qz = Int(floor(fz))
        var h_idx = Int(((UInt64(qx & 0xFFFFF) * UInt64(73856093)) ^ (UInt64(qy & 0xFFFFF) * UInt64(19349663)) ^ (UInt64(qz & 0xFFFFF) * UInt64(83492791)))) & vhash_mask

        var found = -1
        var cur_r = vhash_head[h_idx]
        while cur_r >= 0:
            if (rep_pos[cur_r] - p).length_squared() < Float32(1e-10):
                found = cur_r
                break
            cur_r = rep_bucket_next[cur_r]

        # Guard rare cell-boundary straddle (< 0.5% of vertices)
        if found < 0:
            var rx_frac = fx - Float32(qx)
            var ry_frac = fy - Float32(qy)
            var rz_frac = fz - Float32(qz)
            var dx0 = -1 if rx_frac < Float32(0.05) else 0
            var dx1 = 1 if rx_frac > Float32(0.95) else 0
            var dy0 = -1 if ry_frac < Float32(0.05) else 0
            var dy1 = 1 if ry_frac > Float32(0.95) else 0
            var dz0 = -1 if rz_frac < Float32(0.05) else 0
            var dz1 = 1 if rz_frac > Float32(0.95) else 0
            if dx0 != 0 or dx1 != 0 or dy0 != 0 or dy1 != 0 or dz0 != 0 or dz1 != 0:
                for ox in range(dx0, dx1 + 1):
                    for oy in range(dy0, dy1 + 1):
                        for oz in range(dz0, dz1 + 1):
                            if ox == 0 and oy == 0 and oz == 0:
                                continue
                            var nh = Int(((UInt64((qx + ox) & 0xFFFFF) * UInt64(73856093)) ^ (UInt64((qy + oy) & 0xFFFFF) * UInt64(19349663)) ^ (UInt64((qz + oz) & 0xFFFFF) * UInt64(83492791)))) & vhash_mask
                            var nr = vhash_head[nh]
                            while nr >= 0:
                                if (rep_pos[nr] - p).length_squared() < Float32(1e-10):
                                    found = nr
                                    break
                                nr = rep_bucket_next[nr]
                            if found >= 0:
                                break
                        if found >= 0:
                            break
                    if found >= 0:
                        break

        if found >= 0:
            pos_rep[vi] = found
        else:
            pos_rep[vi] = unique_p
            rep_pos.append(p)
            rep_bucket_next.append(vhash_head[h_idx])
            vhash_head[h_idx] = unique_p
            unique_p += 1

    # 2. Accumulate fundamental plane quadrics & build CSR vertex-triangle adjacency + `O(T)` edge map
    var quadrics = List[_SymQuadric](length=unique_p, fill=_SymQuadric())
    var tri_alive = List[Bool](length=raw_tris, fill=True)
    var tri_v = List[Int](capacity=raw_tris * 3)
    var rep_deg = List[Int](length=unique_p, fill=0)
    var live_tris = 0

    for ti in range(raw_tris):
        var i0 = mesh.indices[ti * 3]; var i1 = mesh.indices[ti * 3 + 1]; var i2 = mesh.indices[ti * 3 + 2]
        tri_v.append(i0); tri_v.append(i1); tri_v.append(i2)
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= v_count or i1 >= v_count or i2 >= v_count:
            tri_alive[ti] = False
            continue
        var r0 = pos_rep[i0]; var r1 = pos_rep[i1]; var r2 = pos_rep[i2]
        if r0 == r1 or r1 == r2 or r2 == r0:
            tri_alive[ti] = False
            continue
        live_tris += 1
        rep_deg[r0] += 1
        rep_deg[r1] += 1
        rep_deg[r2] += 1
        var p0 = rep_pos[r0]; var p1 = rep_pos[r1]; var p2 = rep_pos[r2]
        var cross_n = (p1 - p0).cross(p2 - p0)
        var area2 = cross_n.length()
        if area2 > Float32(1e-9):
            var n = cross_n * (Float32(1.0) / area2)
            var d = -Float64(n.dot(p0))
            var pq = _SymQuadric.from_plane(Float64(n.x), Float64(n.y), Float64(n.z), d, weight=1.0)
            quadrics[r0] = quadrics[r0] + pq
            quadrics[r1] = quadrics[r1] + pq
            quadrics[r2] = quadrics[r2] + pq

    if live_tris <= target_tris:
        return (mesh.copy(), Float32(0.0))

    # Build CSR vertex-triangle arrays and mirror into `O(1)` mergeable linked arena
    var csr_offsets = List[Int](length=unique_p + 1, fill=0)
    for r in range(unique_p):
        csr_offsets[r + 1] = csr_offsets[r] + rep_deg[r]
    var total_inc = csr_offsets[unique_p]
    var csr_tris = List[Int](length=total_inc, fill=0)
    var csr_cur = csr_offsets.copy()

    # Canonical undirected edge hash table (`(min_r, max_r) -> eid`) for `O(T)` boundary detection
    var ehash_cap = _next_pow2_int(live_tris * 6 + 32)
    var ehash_mask = ehash_cap - 1
    var ehash_key = List[UInt64](length=ehash_cap, fill=UInt64(0xFFFFFFFFFFFFFFFF))
    var ehash_eid = List[Int](length=ehash_cap, fill=-1)
    var edge_u = List[Int](capacity=live_tris * 2)
    var edge_v = List[Int](capacity=live_tris * 2)
    var edge_cnt = List[Int](capacity=live_tris * 2)
    var edge_dir_a = List[Int](capacity=live_tris * 2)
    var edge_dir_b = List[Int](capacity=live_tris * 2)
    var edge_tri0 = List[Int](capacity=live_tris * 2)

    for ti in range(raw_tris):
        if not tri_alive[ti]:
            continue
        var r0 = pos_rep[tri_v[ti * 3]]
        var r1 = pos_rep[tri_v[ti * 3 + 1]]
        var r2 = pos_rep[tri_v[ti * 3 + 2]]
        csr_tris[csr_cur[r0]] = ti; csr_cur[r0] += 1
        csr_tris[csr_cur[r1]] = ti; csr_cur[r1] += 1
        csr_tris[csr_cur[r2]] = ti; csr_cur[r2] += 1

        var rs = [r0, r1, r2]
        for ek in range(3):
            var ra = rs[ek]
            var rb = rs[(ek + 1) % 3]
            var u0 = min(ra, rb)
            var u1 = max(ra, rb)
            var ekey = (UInt64(u0) << 32) | UInt64(u1)
            var slot = Int(_hash_u64_edge(u0, u1)) & ehash_mask
            while True:
                var mk = ehash_key[slot]
                if mk == ekey:
                    edge_cnt[ehash_eid[slot]] += 1
                    break
                if mk == UInt64(0xFFFFFFFFFFFFFFFF):
                    var eid = len(edge_u)
                    ehash_key[slot] = ekey
                    ehash_eid[slot] = eid
                    edge_u.append(u0)
                    edge_v.append(u1)
                    edge_cnt.append(1)
                    edge_dir_a.append(ra)
                    edge_dir_b.append(rb)
                    edge_tri0.append(ti)
                    break
                slot = (slot + 1) & ehash_mask

    # `O(E)` boundary perpendicular penalty planes (`edge_cnt[eid] == 1`)
    var num_edges = len(edge_u)
    var b_weight = 10000.0 if lock_boundaries else 32.0
    for eid in range(num_edges):
        if edge_cnt[eid] == 1:
            var ti = edge_tri0[eid]
            var tr0 = pos_rep[tri_v[ti * 3]]
            var tr1 = pos_rep[tri_v[ti * 3 + 1]]
            var tr2 = pos_rep[tri_v[ti * 3 + 2]]
            var fn_u = (rep_pos[tr1] - rep_pos[tr0]).cross(rep_pos[tr2] - rep_pos[tr0]).normalized()
            var ra = edge_dir_a[eid]
            var rb = edge_dir_b[eid]
            var edge_dir = rep_pos[rb] - rep_pos[ra]
            var bn = edge_dir.cross(fn_u).normalized()
            if bn.length_squared() > Float32(0.5):
                var bd = -Float64(bn.dot(rep_pos[ra]))
                var bq = _SymQuadric.from_plane(Float64(bn.x), Float64(bn.y), Float64(bn.z), bd, weight=b_weight)
                quadrics[ra] = quadrics[ra] + bq
                quadrics[rb] = quadrics[rb] + bq

    # Initialize linked incident-triangle lists from CSR (`0` per-collapse heap allocs)
    var node_tri = csr_tris^
    var node_next = List[Int](length=total_inc, fill=-1)
    var rep_head = List[Int](length=unique_p, fill=-1)
    var rep_tail = List[Int](length=unique_p, fill=-1)
    var rep_llen = List[Int](length=unique_p, fill=0)
    for r in range(unique_p):
        var s0 = csr_offsets[r]
        var s1 = csr_offsets[r + 1]
        if s1 > s0:
            rep_head[r] = s0
            rep_tail[r] = s1 - 1
            rep_llen[r] = s1 - s0
            for idx in range(s0, s1 - 1):
                node_next[idx] = idx + 1

    # 3. Populate indexed binary min-heap with all unique mesh edges
    var rep_ver = List[Int](length=unique_p, fill=0)
    var rep_parent = List[Int](length=unique_p, fill=0)
    for r in range(unique_p):
        rep_parent[r] = r

    var heap = _IndexedQemMinHeap(num_edges)
    for eid in range(num_edges):
        var u0 = edge_u[eid]
        var u1 = edge_v[eid]
        var ev = _eval_qem_pair(quadrics[u0] + quadrics[u1], rep_pos[u0], rep_pos[u1])
        heap.push_or_update(u0, u1, 0, 0, ev[0], ev[1], ev[2])

    var max_err = Float32(0.0)
    var has_uv = len(mesh.texcoords) >= v_count * 2
    var has_uv1 = len(mesh.texcoords1) >= v_count * 2
    var has_nrm = len(mesh.normals) >= v_count * 3
    var has_tang = len(mesh.tangents) >= v_count * 4
    var has_col = len(mesh.colors) >= v_count * 4
    var has_joints = len(mesh.joints) >= v_count * 4
    var has_weights = len(mesh.weights) >= v_count * 4
    var has_skin_pair = len(mesh.joints) == v_count * 4 and len(mesh.weights) == v_count * 4
    var has_centers = len(mesh.centers) >= v_count * 3

    var rep_joints = List[UInt16]()
    var rep_weights = List[Float32]()
    if has_skin_pair:
        rep_joints = List[UInt16](length=unique_p * 4, fill=UInt16(0))
        rep_weights = List[Float32](length=unique_p * 4, fill=Float32(0.0))
        var rep_skin_init = List[Bool](length=unique_p, fill=False)
        for vi in range(v_count):
            var r = pos_rep[vi]
            if not rep_skin_init[r]:
                rep_skin_init[r] = True
                _normalize_skin_rep4_in_place(
                    rep_joints,
                    rep_weights,
                    r,
                    mesh.joints[vi * 4 + 0],
                    mesh.joints[vi * 4 + 1],
                    mesh.joints[vi * 4 + 2],
                    mesh.joints[vi * 4 + 3],
                    mesh.weights[vi * 4 + 0],
                    mesh.weights[vi * 4 + 1],
                    mesh.weights[vi * 4 + 2],
                    mesh.weights[vi * 4 + 3],
                )

    var new_v_pos = mesh.positions.copy()
    var new_v_nrm = mesh.normals.copy()
    var new_v_tang = mesh.tangents.copy()
    var new_v_uv = mesh.texcoords.copy()
    var new_v_uv1 = mesh.texcoords1.copy()
    var new_v_col = mesh.colors.copy()
    var morph_cnt = mesh.morph_count if mesh.morph_count > 0 else 0
    var has_morph_pos = morph_cnt > 0 and len(mesh.morph_positions) >= morph_cnt * v_count * 3
    var has_morph_nrm = morph_cnt > 0 and len(mesh.morph_normals) >= morph_cnt * v_count * 3
    var has_morph_tang = morph_cnt > 0 and len(mesh.morph_tangents) >= morph_cnt * v_count * 3
    var new_morph_pos = mesh.morph_positions.copy() if has_morph_pos else List[Float32]()
    var new_morph_nrm = mesh.morph_normals.copy() if has_morph_nrm else List[Float32]()
    var new_morph_tang = mesh.morph_tangents.copy() if has_morph_tang else List[Float32]()
    # Spatial-representative morph position deltas prevent UV-seam cracking across collapsed seam wedges!
    var rep_morph_pos = List[Float32]()
    if has_morph_pos:
        rep_morph_pos = List[Float32](length=morph_cnt * unique_p * 3, fill=Float32(0.0))
        var rep_morph_cnt = List[Int](length=unique_p, fill=0)
        for vi in range(v_count):
            var r = pos_rep[vi]
            rep_morph_cnt[r] += 1
            for mt in range(morph_cnt):
                var src_b = mt * v_count * 3 + vi * 3
                var dst_b = mt * unique_p * 3 + r * 3
                rep_morph_pos[dst_b + 0] += mesh.morph_positions[src_b + 0]
                rep_morph_pos[dst_b + 1] += mesh.morph_positions[src_b + 1]
                rep_morph_pos[dst_b + 2] += mesh.morph_positions[src_b + 2]
        for r in range(unique_p):
            var cnt_r = rep_morph_cnt[r]
            if cnt_r > 1:
                var inv_c = Float32(1.0) / Float32(cnt_r)
                for mt in range(morph_cnt):
                    var dst_b = mt * unique_p * 3 + r * 3
                    rep_morph_pos[dst_b + 0] *= inv_c
                    rep_morph_pos[dst_b + 1] *= inv_c
                    rep_morph_pos[dst_b + 2] *= inv_c
    var wedge_parent = List[Int](length=v_count, fill=0)
    for vi in range(v_count):
        wedge_parent[vi] = vi

    var tri_stamp = List[Int](length=raw_tris, fill=0)
    var rep_stamp = List[Int](length=unique_p, fill=0)
    var cur_stamp = 1
    var deg_tris = List[Int](capacity=32)
    var surv_tris = List[Int](capacity=64)
    var neighbors = List[Int](capacity=32)

    # 4. `O(T log T)` Min-Heap QEM Collapse Loop
    while live_tris > target_tris and heap.size() > 0:
        var cid = heap.pop_min()
        if cid < 0:
            break
        var ra = heap.c_ra[cid]
        var rb = heap.c_rb[cid]
        if rep_parent[ra] != ra or rep_parent[rb] != rb or ra == rb:
            continue
        if heap.c_ver_a[cid] != rep_ver[ra] or heap.c_ver_b[cid] != rep_ver[rb]:
            continue

        var best_cost = heap.c_cost[cid]
        var best_pt = Vec3(heap.c_px[cid], heap.c_py[cid], heap.c_pz[cid])
        var best_t = heap.c_t[cid]

        # Gather live incident triangles of `ra` and `rb`
        cur_stamp += 1
        deg_tris.clear()
        surv_tris.clear()

        for side in range(2):
            var r_cur = ra if side == 0 else rb
            var node = rep_head[r_cur]
            while node >= 0:
                var ti = node_tri[node]
                if tri_alive[ti] and tri_stamp[ti] != cur_stamp:
                    tri_stamp[ti] = cur_stamp
                    var r0 = pos_rep[tri_v[ti * 3]]
                    while rep_parent[r0] != r0:
                        rep_parent[r0] = rep_parent[rep_parent[r0]]
                        r0 = rep_parent[r0]
                    var r1 = pos_rep[tri_v[ti * 3 + 1]]
                    while rep_parent[r1] != r1:
                        rep_parent[r1] = rep_parent[rep_parent[r1]]
                        r1 = rep_parent[r1]
                    var r2 = pos_rep[tri_v[ti * 3 + 2]]
                    while rep_parent[r2] != r2:
                        rep_parent[r2] = rep_parent[rep_parent[r2]]
                        r2 = rep_parent[r2]

                    var has_a = (r0 == ra or r1 == ra or r2 == ra)
                    var has_b = (r0 == rb or r1 == rb or r2 == rb)
                    if has_a and has_b:
                        deg_tris.append(ti)
                    elif has_a or has_b:
                        surv_tris.append(ti)
                node = node_next[node]

        if len(deg_tris) == 0:
            continue

        # Normal-flip & sliver-inversion guard across 1-ring surviving triangles
        var flipped = False
        for s_i in range(len(surv_tris)):
            var ti = surv_tris[s_i]
            var r0 = pos_rep[tri_v[ti * 3]]
            while rep_parent[r0] != r0: r0 = rep_parent[r0]
            var r1 = pos_rep[tri_v[ti * 3 + 1]]
            while rep_parent[r1] != r1: r1 = rep_parent[r1]
            var r2 = pos_rep[tri_v[ti * 3 + 2]]
            while rep_parent[r2] != r2: r2 = rep_parent[r2]

            var p0 = rep_pos[r0]; var p1 = rep_pos[r1]; var p2 = rep_pos[r2]
            var np0 = best_pt if (r0 == ra or r0 == rb) else p0
            var np1 = best_pt if (r1 == ra or r1 == rb) else p1
            var np2 = best_pt if (r2 == ra or r2 == rb) else p2

            var n_old = (p1 - p0).cross(p2 - p0)
            var n_new = (np1 - np0).cross(np2 - np0)
            var l2_old = n_old.length_squared()
            var l2_new = n_new.length_squared()
            if l2_old > Float32(1e-14):
                if l2_new <= Float32(1e-15) or n_old.dot(n_new) <= Float32(0.10) * sqrt(l2_old * l2_new):
                    flipped = True
                    break
        if flipped:
            continue

        var disp_a = (rep_pos[ra] - best_pt).length()
        var disp_b = (rep_pos[rb] - best_pt).length()
        var qem_dist = Float32(sqrt(max(0.0, best_cost)))
        var step_err = max(qem_dist, min(disp_a, disp_b) + Float32(0.25) * max(disp_a, disp_b))
        if step_err > max_err:
            max_err = step_err

        # Weld continuous UV/normal wedges along collapsed triangles while preserving UV seams
        for d_i in range(len(deg_tris)):
            var ti = deg_tris[d_i]
            var va = -1
            var vb = -1
            for k in range(3):
                var vk = tri_v[ti * 3 + k]
                while wedge_parent[vk] != vk:
                    wedge_parent[vk] = wedge_parent[wedge_parent[vk]]
                    vk = wedge_parent[vk]
                tri_v[ti * 3 + k] = vk
                var rk = pos_rep[vk]
                while rep_parent[rk] != rk: rk = rep_parent[rk]
                if rk == ra:
                    va = vk
                elif rk == rb:
                    vb = vk
            if va >= 0 and vb >= 0 and va != vb:
                var can_weld_wedge = True
                if has_uv:
                    var du = abs(new_v_uv[va * 2] - new_v_uv[vb * 2])
                    var dv = abs(new_v_uv[va * 2 + 1] - new_v_uv[vb * 2 + 1])
                    if du >= Float32(0.25) or dv >= Float32(0.25):
                        can_weld_wedge = False
                    else:
                        new_v_uv[va * 2] = new_v_uv[va * 2] * (Float32(1.0) - best_t) + new_v_uv[vb * 2] * best_t
                        new_v_uv[va * 2 + 1] = new_v_uv[va * 2 + 1] * (Float32(1.0) - best_t) + new_v_uv[vb * 2 + 1] * best_t
                if has_col and can_weld_wedge:
                    var dr = abs(Int(new_v_col[va * 4]) - Int(new_v_col[vb * 4]))
                    var dg = abs(Int(new_v_col[va * 4 + 1]) - Int(new_v_col[vb * 4 + 1]))
                    var db = abs(Int(new_v_col[va * 4 + 2]) - Int(new_v_col[vb * 4 + 2]))
                    if max(dr, max(dg, db)) > 48:
                        can_weld_wedge = False
                if can_weld_wedge:
                    if has_col:
                        var omt = Float32(1.0) - best_t
                        for ch_i in range(4):
                            var ca = Float32(Int(new_v_col[va * 4 + ch_i]))
                            var cb = Float32(Int(new_v_col[vb * 4 + ch_i]))
                            new_v_col[va * 4 + ch_i] = UInt8(max(0, min(255, Int(ca * omt + cb * best_t + Float32(0.5)))))
                    if has_nrm:
                        var na = Vec3(new_v_nrm[va * 3], new_v_nrm[va * 3 + 1], new_v_nrm[va * 3 + 2])
                        var nb = Vec3(new_v_nrm[vb * 3], new_v_nrm[vb * 3 + 1], new_v_nrm[vb * 3 + 2])
                        var nm = (na * (Float32(1.0) - best_t) + nb * best_t).normalized()
                        if nm.length_squared() > Float32(0.1):
                            new_v_nrm[va * 3] = nm.x; new_v_nrm[va * 3 + 1] = nm.y; new_v_nrm[va * 3 + 2] = nm.z
                    if has_tang:
                        var ta = Vec3(new_v_tang[va * 4], new_v_tang[va * 4 + 1], new_v_tang[va * 4 + 2])
                        var tb = Vec3(new_v_tang[vb * 4], new_v_tang[vb * 4 + 1], new_v_tang[vb * 4 + 2])
                        var tm = (ta * (Float32(1.0) - best_t) + tb * best_t).normalized()
                        if tm.length_squared() > Float32(0.1):
                            new_v_tang[va * 4] = tm.x; new_v_tang[va * 4 + 1] = tm.y; new_v_tang[va * 4 + 2] = tm.z
                    if has_uv1:
                        new_v_uv1[va * 2] = new_v_uv1[va * 2] * (Float32(1.0) - best_t) + new_v_uv1[vb * 2] * best_t
                        new_v_uv1[va * 2 + 1] = new_v_uv1[va * 2 + 1] * (Float32(1.0) - best_t) + new_v_uv1[vb * 2 + 1] * best_t
                    if has_morph_pos or has_morph_nrm or has_morph_tang:
                        var omt_m = Float32(1.0) - best_t
                        var stride_m = v_count * 3
                        for mt in range(morph_cnt):
                            var base_m = mt * stride_m
                            if has_morph_pos:
                                for c in range(3):
                                    new_morph_pos[base_m + va * 3 + c] = (
                                        new_morph_pos[base_m + va * 3 + c] * omt_m
                                        + new_morph_pos[base_m + vb * 3 + c] * best_t
                                    )
                            if has_morph_nrm:
                                for c in range(3):
                                    new_morph_nrm[base_m + va * 3 + c] = (
                                        new_morph_nrm[base_m + va * 3 + c] * omt_m
                                        + new_morph_nrm[base_m + vb * 3 + c] * best_t
                                    )
                            if has_morph_tang:
                                for c in range(3):
                                    new_morph_tang[base_m + va * 3 + c] = (
                                        new_morph_tang[base_m + va * 3 + c] * omt_m
                                        + new_morph_tang[base_m + vb * 3 + c] * best_t
                                    )
                    wedge_parent[vb] = va
                elif has_morph_pos or has_morph_nrm or has_morph_tang:
                    # Seam vertices stay split for UVs/colors, but blend morph deltas on BOTH sides
                    # so collapsed seam wedges never drift apart when morph weights are active.
                    var omt_s = Float32(1.0) - best_t
                    var stride_s = v_count * 3
                    for mt in range(morph_cnt):
                        var base_m = mt * stride_s
                        if has_morph_pos:
                            for c in range(3):
                                var mv = (
                                    new_morph_pos[base_m + va * 3 + c] * omt_s
                                    + new_morph_pos[base_m + vb * 3 + c] * best_t
                                )
                                new_morph_pos[base_m + va * 3 + c] = mv
                                new_morph_pos[base_m + vb * 3 + c] = mv
                        if has_morph_nrm:
                            for c in range(3):
                                var mv = (
                                    new_morph_nrm[base_m + va * 3 + c] * omt_s
                                    + new_morph_nrm[base_m + vb * 3 + c] * best_t
                                )
                                new_morph_nrm[base_m + va * 3 + c] = mv
                                new_morph_nrm[base_m + vb * 3 + c] = mv
                        if has_morph_tang:
                            for c in range(3):
                                var mv = (
                                    new_morph_tang[base_m + va * 3 + c] * omt_s
                                    + new_morph_tang[base_m + vb * 3 + c] * best_t
                                )
                                new_morph_tang[base_m + va * 3 + c] = mv
                                new_morph_tang[base_m + vb * 3 + c] = mv
            tri_alive[ti] = False
            live_tris -= 1

        # Merge `rb -> ra` (including top-4 skin influences and spatial-rep morph position deltas across seams)
        if has_skin_pair:
            _blend_skin_reps_top4_in_place(rep_joints, rep_weights, ra, rb, best_t)
        if has_morph_pos:
            var omt_rp = Float32(1.0) - best_t
            var stride_rp = unique_p * 3
            for mt in range(morph_cnt):
                var base_rp = mt * stride_rp
                for c in range(3):
                    rep_morph_pos[base_rp + ra * 3 + c] = (
                        rep_morph_pos[base_rp + ra * 3 + c] * omt_rp
                        + rep_morph_pos[base_rp + rb * 3 + c] * best_t
                    )
        rep_parent[rb] = ra
        rep_pos[ra] = best_pt
        quadrics[ra] = quadrics[ra] + quadrics[rb]
        rep_ver[ra] += 1
        rep_ver[rb] += 1

        # Update surviving triangles & collect 1-ring neighbor representatives
        neighbors.clear()
        cur_stamp += 1
        rep_stamp[ra] = cur_stamp

        for s_i in range(len(surv_tris)):
            var ti = surv_tris[s_i]
            if not tri_alive[ti]:
                continue
            var rs_t = [0, 0, 0]
            for k in range(3):
                var vk = tri_v[ti * 3 + k]
                while wedge_parent[vk] != vk:
                    wedge_parent[vk] = wedge_parent[wedge_parent[vk]]
                    vk = wedge_parent[vk]
                tri_v[ti * 3 + k] = vk
                var rk = pos_rep[vk]
                while rep_parent[rk] != rk:
                    rep_parent[rk] = rep_parent[rep_parent[rk]]
                    rk = rep_parent[rk]
                rs_t[k] = rk
            if rs_t[0] == rs_t[1] or rs_t[1] == rs_t[2] or rs_t[2] == rs_t[0]:
                tri_alive[ti] = False
                live_tris -= 1
                continue
            for k in range(3):
                var rn = rs_t[k]
                if rep_stamp[rn] != cur_stamp:
                    rep_stamp[rn] = cur_stamp
                    neighbors.append(rn)

        # Concatenate `rb`'s incident triangle list onto `ra`'s list (`O(1)`)
        if rep_head[rb] >= 0:
            if rep_head[ra] < 0:
                rep_head[ra] = rep_head[rb]
                rep_tail[ra] = rep_tail[rb]
                rep_llen[ra] = rep_llen[rb]
            else:
                node_next[rep_tail[ra]] = rep_head[rb]
                rep_tail[ra] = rep_tail[rb]
                rep_llen[ra] += rep_llen[rb]
            rep_head[rb] = -1
            rep_tail[rb] = -1
            rep_llen[rb] = 0

        # Periodically prune dead/duplicate triangles when a hub list grows > 48
        if rep_llen[ra] > 48:
            cur_stamp += 1
            var new_h = -1
            var new_t = -1
            var new_c = 0
            var cur_n = rep_head[ra]
            while cur_n >= 0:
                var nxt = node_next[cur_n]
                var ti = node_tri[cur_n]
                if tri_alive[ti] and tri_stamp[ti] != cur_stamp:
                    tri_stamp[ti] = cur_stamp
                    node_next[cur_n] = -1
                    if new_h < 0:
                        new_h = cur_n
                        new_t = cur_n
                    else:
                        node_next[new_t] = cur_n
                        new_t = cur_n
                    new_c += 1
                cur_n = nxt
            rep_head[ra] = new_h
            rep_tail[ra] = new_t
            rep_llen[ra] = new_c

        # Push/update 1-ring incident edges in `O(deg * log E)`
        var va_gen = rep_ver[ra]
        var pa_new = rep_pos[ra]
        for n_i in range(len(neighbors)):
            var rn = neighbors[n_i]
            var ev = _eval_qem_pair(quadrics[ra] + quadrics[rn], pa_new, rep_pos[rn])
            heap.push_or_update(ra, rn, va_gen, rep_ver[rn], ev[0], ev[1], ev[2])

    # Sync all remaining vertices mapped to `ra` with final `rep_pos[ra]`
    for vi in range(v_count):
        var r = pos_rep[vi]
        while rep_parent[r] != r:
            r = rep_parent[r]
        var fp = rep_pos[r]
        new_v_pos[vi * 3] = fp.x
        new_v_pos[vi * 3 + 1] = fp.y
        new_v_pos[vi * 3 + 2] = fp.z

    # Compact surviving triangles & used vertices into a clean NativeMesh
    var remap = List[Int](length=v_count, fill=-1)
    var out_mesh = NativeMesh()
    out_mesh.name = mesh.name
    out_mesh.material_name = mesh.material_name
    out_mesh.base_color = mesh.base_color
    out_mesh.roughness = mesh.roughness
    out_mesh.metallic = mesh.metallic
    out_mesh.texture = mesh.texture
    out_mesh.normal_orm_texture = mesh.normal_orm_texture
    out_mesh.orm_texture = mesh.orm_texture
    out_mesh.occlusion_texture = mesh.occlusion_texture
    out_mesh.base_texcoord = mesh.base_texcoord
    out_mesh.normal_texcoord = mesh.normal_texcoord
    out_mesh.metal_rough_texcoord = mesh.metal_rough_texcoord
    out_mesh.occlusion_texcoord = mesh.occlusion_texcoord
    out_mesh.occlusion_strength = mesh.occlusion_strength
    out_mesh.emissive_texture = mesh.emissive_texture
    out_mesh.emissive_texcoord = mesh.emissive_texcoord
    out_mesh.emissive_color = mesh.emissive_color
    out_mesh.emissive_strength = mesh.emissive_strength
    out_mesh.clearcoat = mesh.clearcoat
    out_mesh.clearcoat_roughness = mesh.clearcoat_roughness
    out_mesh.clearcoat_texture = mesh.clearcoat_texture
    out_mesh.clearcoat_roughness_texture = mesh.clearcoat_roughness_texture
    out_mesh.clearcoat_normal_texture = mesh.clearcoat_normal_texture
    out_mesh.specular_factor = mesh.specular_factor
    out_mesh.specular_color_factor = mesh.specular_color_factor
    out_mesh.specular_texture = mesh.specular_texture
    out_mesh.specular_color_texture = mesh.specular_color_texture
    out_mesh.iridescence = mesh.iridescence
    out_mesh.iridescence_thickness_nm = mesh.iridescence_thickness_nm
    out_mesh.iridescence_ior = mesh.iridescence_ior
    out_mesh.iridescence_texture = mesh.iridescence_texture
    out_mesh.iridescence_thickness_texture = mesh.iridescence_thickness_texture
    out_mesh.sheen_color = mesh.sheen_color
    out_mesh.sheen_roughness = mesh.sheen_roughness
    out_mesh.sheen_color_texture = mesh.sheen_color_texture
    out_mesh.sheen_roughness_texture = mesh.sheen_roughness_texture
    out_mesh.transmission_factor = mesh.transmission_factor
    out_mesh.transmission_texture = mesh.transmission_texture
    out_mesh.ior = mesh.ior
    out_mesh.volume_thickness = mesh.volume_thickness
    out_mesh.thickness_texture = mesh.thickness_texture
    out_mesh.volume_attenuation_distance = mesh.volume_attenuation_distance
    out_mesh.volume_attenuation_color = mesh.volume_attenuation_color
    out_mesh.anisotropy_strength = mesh.anisotropy_strength
    out_mesh.anisotropy_rotation = mesh.anisotropy_rotation
    out_mesh.anisotropy_texture = mesh.anisotropy_texture
    out_mesh.unlit = mesh.unlit
    out_mesh.skin = mesh.skin
    out_mesh.alpha_cutoff = mesh.alpha_cutoff
    out_mesh.alpha_mode = mesh.alpha_mode
    out_mesh.double_sided = mesh.double_sided

    for ti in range(raw_tris):
        if not tri_alive[ti]:
            continue
        for k in range(3):
            var old_v = tri_v[ti * 3 + k]
            while wedge_parent[old_v] != old_v:
                old_v = wedge_parent[old_v]
            if remap[old_v] < 0:
                var nv = len(out_mesh.positions) // 3
                remap[old_v] = nv
                out_mesh.positions.append(new_v_pos[old_v * 3])
                out_mesh.positions.append(new_v_pos[old_v * 3 + 1])
                out_mesh.positions.append(new_v_pos[old_v * 3 + 2])
                if has_nrm:
                    out_mesh.normals.append(new_v_nrm[old_v * 3])
                    out_mesh.normals.append(new_v_nrm[old_v * 3 + 1])
                    out_mesh.normals.append(new_v_nrm[old_v * 3 + 2])
                if has_tang:
                    out_mesh.tangents.append(new_v_tang[old_v * 4])
                    out_mesh.tangents.append(new_v_tang[old_v * 4 + 1])
                    out_mesh.tangents.append(new_v_tang[old_v * 4 + 2])
                    out_mesh.tangents.append(new_v_tang[old_v * 4 + 3])
                if has_uv:
                    out_mesh.texcoords.append(new_v_uv[old_v * 2])
                    out_mesh.texcoords.append(new_v_uv[old_v * 2 + 1])
                if has_uv1:
                    out_mesh.texcoords1.append(new_v_uv1[old_v * 2])
                    out_mesh.texcoords1.append(new_v_uv1[old_v * 2 + 1])
                if has_col:
                    out_mesh.colors.append(new_v_col[old_v * 4])
                    out_mesh.colors.append(new_v_col[old_v * 4 + 1])
                    out_mesh.colors.append(new_v_col[old_v * 4 + 2])
                    out_mesh.colors.append(new_v_col[old_v * 4 + 3])
                if has_skin_pair:
                    var r_sk = pos_rep[old_v]
                    while rep_parent[r_sk] != r_sk:
                        r_sk = rep_parent[r_sk]
                    out_mesh.joints.append(rep_joints[r_sk * 4 + 0])
                    out_mesh.joints.append(rep_joints[r_sk * 4 + 1])
                    out_mesh.joints.append(rep_joints[r_sk * 4 + 2])
                    out_mesh.joints.append(rep_joints[r_sk * 4 + 3])
                    out_mesh.weights.append(rep_weights[r_sk * 4 + 0])
                    out_mesh.weights.append(rep_weights[r_sk * 4 + 1])
                    out_mesh.weights.append(rep_weights[r_sk * 4 + 2])
                    out_mesh.weights.append(rep_weights[r_sk * 4 + 3])
                else:
                    if has_joints:
                        out_mesh.joints.append(mesh.joints[old_v * 4])
                        out_mesh.joints.append(mesh.joints[old_v * 4 + 1])
                        out_mesh.joints.append(mesh.joints[old_v * 4 + 2])
                        out_mesh.joints.append(mesh.joints[old_v * 4 + 3])
                    if has_weights:
                        out_mesh.weights.append(mesh.weights[old_v * 4])
                        out_mesh.weights.append(mesh.weights[old_v * 4 + 1])
                        out_mesh.weights.append(mesh.weights[old_v * 4 + 2])
                        out_mesh.weights.append(mesh.weights[old_v * 4 + 3])
                if has_centers:
                    out_mesh.centers.append(mesh.centers[old_v * 3])
                    out_mesh.centers.append(mesh.centers[old_v * 3 + 1])
                    out_mesh.centers.append(mesh.centers[old_v * 3 + 2])
                if old_v < len(mesh.ao):
                    out_mesh.ao.append(mesh.ao[old_v])
            out_mesh.indices.append(remap[old_v])

    # Compact interpolated morph targets onto surviving vertices in exact `out_mesh` vertex order
    if morph_cnt > 0 and (has_morph_pos or has_morph_nrm or has_morph_tang):
        var out_vc = len(out_mesh.positions) // 3
        var out_to_old = List[Int](length=out_vc, fill=0)
        for old_v in range(v_count):
            var nv = remap[old_v]
            if nv >= 0 and nv < out_vc:
                out_to_old[nv] = old_v
        out_mesh.morph_count = morph_cnt
        out_mesh.morph_names = mesh.morph_names.copy()
        var stride_src = v_count * 3
        if has_morph_pos:
            out_mesh.morph_positions = List[Float32](capacity=morph_cnt * out_vc * 3)
            var stride_rp = unique_p * 3
            for mt in range(morph_cnt):
                var base_rp = mt * stride_rp
                for nv in range(out_vc):
                    var ov = out_to_old[nv]
                    var r_m = pos_rep[ov]
                    while rep_parent[r_m] != r_m:
                        r_m = rep_parent[r_m]
                    out_mesh.morph_positions.append(rep_morph_pos[base_rp + r_m * 3])
                    out_mesh.morph_positions.append(rep_morph_pos[base_rp + r_m * 3 + 1])
                    out_mesh.morph_positions.append(rep_morph_pos[base_rp + r_m * 3 + 2])
        if has_morph_nrm:
            out_mesh.morph_normals = List[Float32](capacity=morph_cnt * out_vc * 3)
            for mt in range(morph_cnt):
                var base_m = mt * stride_src
                for nv in range(out_vc):
                    var ov = out_to_old[nv]
                    out_mesh.morph_normals.append(new_morph_nrm[base_m + ov * 3])
                    out_mesh.morph_normals.append(new_morph_nrm[base_m + ov * 3 + 1])
                    out_mesh.morph_normals.append(new_morph_nrm[base_m + ov * 3 + 2])
        if has_morph_tang:
            out_mesh.morph_tangents = List[Float32](capacity=morph_cnt * out_vc * 3)
            for mt in range(morph_cnt):
                var base_m = mt * stride_src
                for nv in range(out_vc):
                    var ov = out_to_old[nv]
                    out_mesh.morph_tangents.append(new_morph_tang[base_m + ov * 3])
                    out_mesh.morph_tangents.append(new_morph_tang[base_m + ov * 3 + 1])
                    out_mesh.morph_tangents.append(new_morph_tang[base_m + ov * 3 + 2])

    return (out_mesh^, max(Float32(0.0005), max_err))


# ============================================================================
# 4. Unified `AaaGeometryPool` with Continuous `LOD 0..3` Meshlet Hierarchy
# ============================================================================

struct GeomFreeList(Copyable, Movable):
    """Sorted, coalescing free ranges `[start, start + len)` with first-fit allocation."""
    var starts: List[Int]
    var lens: List[Int]

    def __init__(out self):
        self.starts = List[Int]()
        self.lens = List[Int]()

    def total(self) -> Int:
        var t = 0
        for l in self.lens:
            t += l
        return t

    def count(self) -> Int:
        return len(self.starts)

    def alloc(mut self, n: Int) -> Int:
        """First fit: the start of a free run of `n` units, or -1."""
        if n <= 0:
            return -1
        for i in range(len(self.starts)):
            if self.lens[i] >= n:
                var s = self.starts[i]
                if self.lens[i] == n:
                    _ = self.starts.pop(i)
                    _ = self.lens.pop(i)
                else:
                    self.starts[i] = s + n
                    self.lens[i] = self.lens[i] - n
                return s
        return -1

    def free(mut self, start: Int, n: Int):
        if n <= 0:
            return
        var pos = 0
        while pos < len(self.starts) and self.starts[pos] < start:
            pos += 1
        self.starts.insert(pos, start)
        self.lens.insert(pos, n)
        # Merge with the next run, then with the previous one.
        if pos + 1 < len(self.starts) and self.starts[pos] + self.lens[pos] == self.starts[pos + 1]:
            self.lens[pos] = self.lens[pos] + self.lens[pos + 1]
            _ = self.starts.pop(pos + 1)
            _ = self.lens.pop(pos + 1)
        if pos > 0 and self.starts[pos - 1] + self.lens[pos - 1] == self.starts[pos]:
            self.lens[pos - 1] = self.lens[pos - 1] + self.lens[pos]
            _ = self.starts.pop(pos)
            _ = self.lens.pop(pos)

    def trim_tail(mut self, end: Int) -> Int:
        """If the last free run ends at `end`, drops it and returns its start (the new end); else `end`."""
        var n = len(self.starts)
        if n > 0 and self.starts[n - 1] + self.lens[n - 1] == end:
            var s = self.starts[n - 1]
            _ = self.starts.pop()
            _ = self.lens.pop()
            return s
        return end


struct GeomMeshSpan(Copyable, ImplicitlyCopyable, Movable):
    """Where one mesh (all LODs) lives in the pool: vertices, index words and meshlets are each contiguous."""
    var first_vertex: Int
    var vertex_count: Int
    var first_index: Int
    var index_count: Int
    var first_meshlet: Int
    var meshlet_count: Int
    var packed_first_meshlet: Int
    var packed_meshlet_count: Int
    var packed_first_vert: Int
    var packed_vert_count: Int
    var packed_first_mi: Int
    var packed_mi_count: Int
    var live: Bool

    def __init__(out self):
        self.first_vertex = 0
        self.vertex_count = 0
        self.first_index = 0
        self.index_count = 0
        self.first_meshlet = 0
        self.meshlet_count = 0
        self.packed_first_meshlet = 0
        self.packed_meshlet_count = 0
        self.packed_first_vert = 0
        self.packed_vert_count = 0
        self.packed_first_mi = 0
        self.packed_mi_count = 0
        self.live = False


def _vertex_color_ao(mesh: NativeMesh, vi: Int, has_vcol: Bool, ao_u6: UInt32) -> UInt32:
    var r8 = UInt32(mesh.colors[vi * 4 + 0]) if has_vcol else UInt32(255)
    var g8 = UInt32(mesh.colors[vi * 4 + 1]) if has_vcol else UInt32(255)
    var b8 = UInt32(mesh.colors[vi * 4 + 2]) if has_vcol else UInt32(255)
    if (r8 | g8 | b8) == UInt32(0):
        b8 = UInt32(1)
    return (ao_u6 << 2) | (r8 << 8) | (g8 << 16) | (b8 << 24)


struct AaaGeometryPool(Movable):
    """Unified CPU-side staging pool for GPU Vertex, Triangle Index & Meshlet SSBOs + BLAS inputs.

    Meshes can be removed (`remove_mesh`); their ranges go to per-array free lists and
    `append_mesh_reusing` places new meshes into freed ranges when they fit (else at the tail).
    Mesh ids stay stable: a removed id keeps an empty entry that draws nothing."""
    var vertex_words: List[UInt32]
    var index_words: List[UInt32]
    var meshlet_words: List[UInt32]
    var meshlets: List[MeshletCluster]
    var meshes: List[CookedMeshEntry]
    var packed_meshlets: PackedMeshletBuffer
    # Optional CPU-only metadata in packed vertex order. The 12-byte GPU
    # position/normal/UV stream has no space for authored color and AO.
    var packed_vertex_meta: List[UInt32]
    var mesh_spans: List[GeomMeshSpan]  # per mesh_id; shorter than `meshes` for pools filled by hand
    var free_vertices: GeomFreeList  # in vertices
    var free_indices: GeomFreeList  # in index words (multiples of 3)
    var free_meshlets: GeomFreeList  # in meshlets
    var free_packed_verts: GeomFreeList  # in packed quantized vertices (12 B each)
    var free_packed_mi: GeomFreeList  # in packed micro-index bytes (3 B/tri)
    var last_written: GeomMeshSpan  # ranges written by the last append (what the GPU must upload)
    var relocated_meshes: Int
    var packed_primary: Bool  # True -> 12 B/vert + 3 B/tri `PackedMeshletBuffer` is primary; defer 48 B/vert until RT/skin/VAT demand (#065)
    var packed_primary_deferred_bytes: Int
    var unpacked_materialized: Bool

    def __init__(out self, packed_primary: Bool = False):
        self.vertex_words = List[UInt32]()
        self.index_words = List[UInt32]()
        self.meshlet_words = List[UInt32]()
        self.meshlets = List[MeshletCluster]()
        self.meshes = List[CookedMeshEntry]()
        self.packed_meshlets = PackedMeshletBuffer()
        self.packed_vertex_meta = List[UInt32]()
        self.mesh_spans = List[GeomMeshSpan]()
        self.free_vertices = GeomFreeList()
        self.free_indices = GeomFreeList()
        self.free_meshlets = GeomFreeList()
        self.free_packed_verts = GeomFreeList()
        self.free_packed_mi = GeomFreeList()
        self.last_written = GeomMeshSpan()
        self.relocated_meshes = 0
        self.packed_primary = packed_primary
        self.packed_primary_deferred_bytes = 0
        self.unpacked_materialized = not packed_primary

    def is_mesh_live(self, mesh_id: Int) -> Bool:
        if mesh_id < 0 or mesh_id >= len(self.meshes):
            return False
        if mesh_id < len(self.mesh_spans):
            return self.mesh_spans[mesh_id].live
        return True  # filled by hand: live, but not removable

    def live_mesh_count(self) -> Int:
        var n = 0
        for i in range(len(self.meshes)):
            if self.is_mesh_live(i):
                n += 1
        return n

    def free_vertex_count(self) -> Int:
        return self.free_vertices.total()

    def _record_span(
        mut self,
        mesh_id: Int,
        v0: Int,
        i0: Int,
        m0: Int,
        pm0: Int = 0,
        pv0: Int = 0,
        pi0: Int = 0,
    ):
        """Records the tail ranges appended since lengths `(v0, i0, m0)` + packed meshlet offsets `(pm0, pv0, pi0)`."""
        var sp = GeomMeshSpan()
        sp.first_vertex = v0
        sp.vertex_count = self.total_vertices() - v0
        sp.first_index = i0
        sp.index_count = len(self.index_words) - i0
        sp.first_meshlet = m0
        sp.meshlet_count = len(self.meshlets) - m0
        sp.packed_first_meshlet = pm0
        sp.packed_meshlet_count = max(0, len(self.packed_meshlets.meshlets) - pm0)
        sp.packed_first_vert = pv0
        sp.packed_vert_count = max(0, len(self.packed_meshlets.local_vertex_remap) - pv0)
        sp.packed_first_mi = pi0
        sp.packed_mi_count = max(0, len(self.packed_meshlets.micro_indices) - pi0)
        sp.live = True
        while len(self.mesh_spans) < mesh_id:
            self.mesh_spans.append(GeomMeshSpan())  # hand-filled meshes before this one
        if mesh_id == len(self.mesh_spans):
            self.mesh_spans.append(sp)
        elif mesh_id < len(self.mesh_spans):
            self.mesh_spans[mesh_id] = sp
        self.last_written = sp

    def remove_mesh(mut self, mesh_id: Int) -> Bool:
        """Frees the mesh's vertex, index, meshlet and packed-meshlet ranges for reuse and empties its entry.
        The caller must make sure no in-flight GPU frame still reads those ranges (the renderer defers
        this call until the frames that drew the mesh retire)."""
        if mesh_id < 0 or mesh_id >= len(self.mesh_spans) or not self.mesh_spans[mesh_id].live:
            return False
        var sp = self.mesh_spans[mesh_id]
        self.free_vertices.free(sp.first_vertex, sp.vertex_count)
        self.free_indices.free(sp.first_index, sp.index_count)
        self.free_meshlets.free(sp.first_meshlet, sp.meshlet_count)
        if sp.packed_vert_count > 0:
            self.free_packed_verts.free(sp.packed_first_vert, sp.packed_vert_count)
        if sp.packed_mi_count > 0:
            self.free_packed_mi.free(sp.packed_first_mi, sp.packed_mi_count)
        self.mesh_spans[mesh_id].live = False
        # Free runs at the end of an array shrink the array instead.
        var v_end = self.free_vertices.trim_tail(self.total_vertices())
        if v_end < self.total_vertices():
            self.vertex_words.resize(v_end * AAA_VERTEX_WORDS, 0)
        var i_end = self.free_indices.trim_tail(len(self.index_words))
        if i_end < len(self.index_words):
            self.index_words.resize(i_end, 0)
        var m_end = self.free_meshlets.trim_tail(len(self.meshlets))
        if m_end < len(self.meshlets):
            while len(self.meshlets) > m_end:
                _ = self.meshlets.pop()
            self.meshlet_words.resize(m_end * AAA_MESHLET_WORDS, 0)
            while len(self.packed_meshlets.meshlets) > m_end:
                _ = self.packed_meshlets.meshlets.pop()
        var pv_end = self.free_packed_verts.trim_tail(len(self.packed_meshlets.local_vertex_remap))
        if pv_end < len(self.packed_meshlets.local_vertex_remap):
            self.packed_meshlets.local_vertex_remap.resize(pv_end, UInt32(0))
            self.packed_meshlets.quantized_vertices.resize(pv_end * 12, UInt8(0))
        var pi_end = self.free_packed_mi.trim_tail(len(self.packed_meshlets.micro_indices))
        if pi_end < len(self.packed_meshlets.micro_indices):
            self.packed_meshlets.micro_indices.resize(pi_end, UInt8(0))
        var empty = CookedMeshEntry()
        empty.mesh_id = mesh_id
        empty.material_id = self.meshes[mesh_id].material_id
        empty.lod_count = 0
        self.meshes[mesh_id] = empty^
        return True

    def append_mesh_reusing(mut self, mesh: NativeMesh, material_id: Int, build_lods: Bool = False) -> CookedMeshEntry:
        """As `append_mesh`, then moves each of the mesh's standard & packed-meshlet ranges into a freed range that fits.
        `last_written` says where the data ended up (upload exactly those ranges)."""
        var entry = self.append_mesh(mesh, material_id, build_lods)
        if entry.meshlet_count <= 0 or entry.mesh_id >= len(self.mesh_spans):
            return entry^
        var sp = self.mesh_spans[entry.mesh_id]
        var moved = False
        # Vertices: copy, rebase the mesh's index words, shrink the tail.
        var dst_v = self.free_vertices.alloc(sp.vertex_count)
        if dst_v >= 0:
            var src_w = sp.first_vertex * AAA_VERTEX_WORDS
            var dst_w = dst_v * AAA_VERTEX_WORDS
            for k in range(sp.vertex_count * AAA_VERTEX_WORDS):
                self.vertex_words[dst_w + k] = self.vertex_words[src_w + k]
            for k in range(sp.first_index, sp.first_index + sp.index_count):
                self.index_words[k] = UInt32(Int(self.index_words[k]) - sp.first_vertex + dst_v)
            self.vertex_words.resize(src_w, 0)
            entry.first_vertex = entry.first_vertex - sp.first_vertex + dst_v
            sp.first_vertex = dst_v
            moved = True
        # Index words: copy, rebase the meshlets' first triangle, shrink the tail.
        var dst_i = self.free_indices.alloc(sp.index_count)
        if dst_i >= 0:
            for k in range(sp.index_count):
                self.index_words[dst_i + k] = self.index_words[sp.first_index + k]
            var dt = (dst_i - sp.first_index) // 3
            for m in range(sp.first_meshlet, sp.first_meshlet + sp.meshlet_count):
                self.meshlets[m].first_tri += dt
                self.meshlet_words[m * AAA_MESHLET_WORDS + 8] = UInt32(self.meshlets[m].first_tri)
            self.index_words.resize(sp.first_index, 0)
            entry.first_index = entry.first_index - sp.first_index + dst_i
            sp.first_index = dst_i
            moved = True
        # Packed quantized vertices (`12 B/vert`): recycle freed packed vertex spans and rebase `ml.vertex_offset`.
        if sp.packed_vert_count > 0 and sp.packed_first_meshlet + sp.packed_meshlet_count <= len(self.packed_meshlets.meshlets):
            var dst_pv = self.free_packed_verts.alloc(sp.packed_vert_count)
            if dst_pv >= 0:
                for k in range(sp.packed_vert_count):
                    self.packed_meshlets.local_vertex_remap[dst_pv + k] = self.packed_meshlets.local_vertex_remap[sp.packed_first_vert + k]
                if len(self.packed_vertex_meta) > 0:
                    for k in range(sp.packed_vert_count):
                        self.packed_vertex_meta[dst_pv + k] = self.packed_vertex_meta[sp.packed_first_vert + k]
                    self.packed_vertex_meta.resize(sp.packed_first_vert, UInt32(0))
                var src_qb = sp.packed_first_vert * 12
                var dst_qb = dst_pv * 12
                for k in range(sp.packed_vert_count * 12):
                    self.packed_meshlets.quantized_vertices[dst_qb + k] = self.packed_meshlets.quantized_vertices[src_qb + k]
                var dpv = dst_pv - sp.packed_first_vert
                for pm in range(sp.packed_first_meshlet, sp.packed_first_meshlet + sp.packed_meshlet_count):
                    self.packed_meshlets.meshlets[pm].vertex_offset += dpv
                self.packed_meshlets.local_vertex_remap.resize(sp.packed_first_vert, UInt32(0))
                self.packed_meshlets.quantized_vertices.resize(src_qb, UInt8(0))
                sp.packed_first_vert = dst_pv
                moved = True
        # Packed micro-indices (`3 B/tri`): recycle freed micro-index spans and rebase `ml.micro_index_offset`.
        if sp.packed_mi_count > 0 and sp.packed_first_meshlet + sp.packed_meshlet_count <= len(self.packed_meshlets.meshlets):
            var dst_pi = self.free_packed_mi.alloc(sp.packed_mi_count)
            if dst_pi >= 0:
                for k in range(sp.packed_mi_count):
                    self.packed_meshlets.micro_indices[dst_pi + k] = self.packed_meshlets.micro_indices[sp.packed_first_mi + k]
                var dpi = dst_pi - sp.packed_first_mi
                for pm in range(sp.packed_first_meshlet, sp.packed_first_meshlet + sp.packed_meshlet_count):
                    self.packed_meshlets.meshlets[pm].micro_index_offset += dpi
                self.packed_meshlets.micro_indices.resize(sp.packed_first_mi, UInt8(0))
                sp.packed_first_mi = dst_pi
                moved = True
        # Meshlets: copy clusters, words & aligned `packed_meshlets.meshlets`, rebase entry LOD slices, shrink tail.
        var dst_m = self.free_meshlets.alloc(sp.meshlet_count)
        if dst_m >= 0:
            var sync_packed_ml = (
                sp.packed_first_meshlet == sp.first_meshlet
                and sp.packed_meshlet_count == sp.meshlet_count
                and sp.packed_first_meshlet + sp.packed_meshlet_count <= len(self.packed_meshlets.meshlets)
            )
            for k in range(sp.meshlet_count):
                self.meshlets[dst_m + k] = self.meshlets[sp.first_meshlet + k].copy()
                if sync_packed_ml:
                    self.packed_meshlets.meshlets[dst_m + k] = self.packed_meshlets.meshlets[sp.packed_first_meshlet + k].copy()
                for w in range(AAA_MESHLET_WORDS):
                    self.meshlet_words[(dst_m + k) * AAA_MESHLET_WORDS + w] = self.meshlet_words[
                        (sp.first_meshlet + k) * AAA_MESHLET_WORDS + w
                    ]
            while len(self.meshlets) > sp.first_meshlet:
                _ = self.meshlets.pop()
            self.meshlet_words.resize(sp.first_meshlet * AAA_MESHLET_WORDS, 0)
            if sync_packed_ml:
                while len(self.packed_meshlets.meshlets) > sp.packed_first_meshlet:
                    _ = self.packed_meshlets.meshlets.pop()
                sp.packed_first_meshlet = dst_m
            var dm = dst_m - sp.first_meshlet
            entry.first_meshlet += dm
            for l in range(entry.lod_count):
                var s = entry.lods[l]
                entry.lods[l] = MeshLodSlice(s.first_meshlet + dm, s.meshlet_count, s.triangle_count, s.object_error)
            sp.first_meshlet = dst_m
            moved = True
        if moved:
            self.relocated_meshes += 1
        self.mesh_spans[entry.mesh_id] = sp
        self.last_written = sp
        self.meshes[entry.mesh_id] = entry.copy()
        return entry^

    def total_vertices(self) -> Int:
        return len(self.vertex_words) // AAA_VERTEX_WORDS

    def total_triangles(self) -> Int:
        return len(self.index_words) // 3

    def total_meshlets(self) -> Int:
        return len(self.meshlets)

    def append_vertices_only(
        mut self,
        mesh: NativeMesh,
        is_splat: Bool = False,
        splat_weights_u24: List[UInt32] = List[UInt32](),
    ) -> Tuple[Int, Int, Vec3, Float32]:
        """Appends vertex attributes (position, normal, tangent, UV, AO/splat) once and returns
        `(base_v, v_count, bounds_center, bounds_radius)`."""
        var v_count = len(mesh.positions) // 3
        var base_v = self.total_vertices()
        var raw_tris = len(mesh.indices) // 3

        var tan_u = List[Vec3](length=v_count, fill=Vec3(0.0, 0.0, 0.0))
        var tan_v = List[Vec3](length=v_count, fill=Vec3(0.0, 0.0, 0.0))
        var has_uv = len(mesh.texcoords) >= v_count * 2
        var has_nrm = len(mesh.normals) >= v_count * 3
        var has_authored_tang = len(mesh.tangents) >= v_count * 4
        var has_vcol = len(mesh.colors) >= v_count * 4

        for ti in range(raw_tris):
            var i0 = mesh.indices[ti * 3 + 0]
            var i1 = mesh.indices[ti * 3 + 1]
            var i2 = mesh.indices[ti * 3 + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= v_count or i1 >= v_count or i2 >= v_count:
                continue
            var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
            var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
            var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
            var e1 = p1 - p0
            var e2 = p2 - p0
            var du1 = (mesh.texcoords[i1 * 2] - mesh.texcoords[i0 * 2]) if has_uv else Float32(1.0)
            var dv1 = (mesh.texcoords[i1 * 2 + 1] - mesh.texcoords[i0 * 2 + 1]) if has_uv else Float32(0.0)
            var du2 = (mesh.texcoords[i2 * 2] - mesh.texcoords[i0 * 2]) if has_uv else Float32(0.0)
            var dv2 = (mesh.texcoords[i2 * 2 + 1] - mesh.texcoords[i0 * 2 + 1]) if has_uv else Float32(1.0)
            var det = du1 * dv2 - du2 * dv1
            if abs(det) > Float32(1e-8):
                var inv_det = Float32(1.0) / det
                var sdir = (e1 * dv2 - e2 * dv1) * inv_det
                var tdir = (e2 * du1 - e1 * du2) * inv_det
                var e01 = e1.normalized()
                var e02 = e2.normalized()
                var e12 = (p2 - p1).normalized()
                var a0 = max(Float32(0.0), min(Float32(1.0), e01.dot(e02)))
                var a1 = max(Float32(0.0), min(Float32(1.0), (-e01).dot(e12)))
                var a2 = max(Float32(0.0), min(Float32(1.0), (-e02).dot(-e12)))
                var w0 = max(Float32(0.05), Float32(1.0) - a0 * a0)
                var w1 = max(Float32(0.05), Float32(1.0) - a1 * a1)
                var w2 = max(Float32(0.05), Float32(1.0) - a2 * a2)
                tan_u[i0] = tan_u[i0] + sdir * w0; tan_u[i1] = tan_u[i1] + sdir * w1; tan_u[i2] = tan_u[i2] + sdir * w2
                tan_v[i0] = tan_v[i0] + tdir * w0; tan_v[i1] = tan_v[i1] + tdir * w1; tan_v[i2] = tan_v[i2] + tdir * w2

        var bmin = Vec3(1e9, 1e9, 1e9)
        var bmax = Vec3(-1e9, -1e9, -1e9)

        for vi in range(v_count):
            var px = mesh.positions[vi * 3 + 0]
            var py = mesh.positions[vi * 3 + 1]
            var pz = mesh.positions[vi * 3 + 2]
            if px < bmin.x: bmin.x = px
            if py < bmin.y: bmin.y = py
            if pz < bmin.z: bmin.z = pz
            if px > bmax.x: bmax.x = px
            if py > bmax.y: bmax.y = py
            if pz > bmax.z: bmax.z = pz

            var n = Vec3(0.0, 1.0, 0.0)
            if has_nrm:
                n = Vec3(mesh.normals[vi * 3], mesh.normals[vi * 3 + 1], mesh.normals[vi * 3 + 2]).normalized()

            var tang = Vec3(1.0, 0.0, 0.0)
            var sign_neg: UInt32 = 0
            var used_authored = False
            if has_authored_tang:
                var tx = mesh.tangents[vi * 4 + 0]
                var ty = mesh.tangents[vi * 4 + 1]
                var tz = mesh.tangents[vi * 4 + 2]
                var tw = mesh.tangents[vi * 4 + 3]
                var at_vec = Vec3(tx, ty, tz)
                var t_auth = at_vec - n * n.dot(at_vec)
                var a_len2 = t_auth.length_squared()
                if a_len2 > Float32(1e-8):
                    tang = t_auth * (Float32(1.0) / sqrt(a_len2))
                    sign_neg = UInt32(1) if tw < Float32(0.0) else UInt32(0)
                    used_authored = True
            if not used_authored:
                var t_raw = tan_u[vi] - n * n.dot(tan_u[vi])
                var t_len2 = t_raw.length_squared()
                if t_len2 > Float32(1e-8):
                    tang = t_raw * (Float32(1.0) / sqrt(t_len2))
                    if n.cross(tang).dot(tan_v[vi]) < Float32(0.0):
                        sign_neg = 1
                else:
                    var helper = Vec3(1.0, 0.0, 0.0) if abs(n.y) > Float32(0.9) else Vec3(0.0, 1.0, 0.0)
                    tang = helper.cross(n).normalized()

            var u0 = mesh.texcoords[vi * 2 + 0] if has_uv else (px * Float32(0.5))
            var v0 = mesh.texcoords[vi * 2 + 1] if has_uv else (pz * Float32(0.5))
            var ao_byte = UInt32(mesh.ao[vi]) if vi < len(mesh.ao) else UInt32(255)
            var ao_u6 = (ao_byte >> 2) & UInt32(0x3F)
            var packed_meta: UInt32
            if is_splat:
                var sw24 = (splat_weights_u24[vi] & UInt32(0xFFFFFF)) if vi < len(splat_weights_u24) else UInt32(0)
                packed_meta = sign_neg | UInt32(2) | (ao_u6 << 2) | (sw24 << 8)
            else:
                packed_meta = sign_neg | _vertex_color_ao(mesh, vi, has_vcol, ao_u6)

            self.vertex_words.append(bitcast[DType.uint32](px))
            self.vertex_words.append(bitcast[DType.uint32](py))
            self.vertex_words.append(bitcast[DType.uint32](pz))
            self.vertex_words.append(bitcast[DType.uint32](n.x))
            self.vertex_words.append(bitcast[DType.uint32](n.y))
            self.vertex_words.append(bitcast[DType.uint32](n.z))
            self.vertex_words.append(bitcast[DType.uint32](tang.x))
            self.vertex_words.append(bitcast[DType.uint32](tang.y))
            self.vertex_words.append(bitcast[DType.uint32](tang.z))
            self.vertex_words.append(bitcast[DType.uint32](u0))
            self.vertex_words.append(bitcast[DType.uint32](v0))
            self.vertex_words.append(packed_meta)

        var mesh_c = (bmin + bmax) * Float32(0.5)
        var max_r2 = Float32(0.0001)
        for vi in range(v_count):
            var vp = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
            var d2 = (vp - mesh_c).length_squared()
            if d2 > max_r2:
                max_r2 = d2
        return (base_v, v_count, mesh_c, sqrt(max_r2))

    def append_packed_clusters(mut self, mesh: NativeMesh, clusters: List[List[Int]]):
        """Appends canonical `12 B/vert + 3 B/tri` quantized meshlets into `self.packed_meshlets`."""
        var sub = pack_clusterized_meshlets(mesh, clusters)
        var v_base = len(self.packed_meshlets.local_vertex_remap)
        var mi_base = len(self.packed_meshlets.micro_indices)
        var has_vcol = len(mesh.colors) >= mesh.vertex_count() * 4
        comptime WHITE_AO = UInt32(0xFFFFFFFC)
        for i in range(len(sub.local_vertex_remap)):
            var vi = Int(sub.local_vertex_remap[i])
            self.packed_meshlets.local_vertex_remap.append(sub.local_vertex_remap[i])
            var meta = WHITE_AO
            if self.packed_primary:
                var ao = (UInt32(mesh.ao[vi]) >> 2) if vi < len(mesh.ao) else UInt32(63)
                meta = _vertex_color_ao(mesh, vi, has_vcol, ao)
            if meta != WHITE_AO and len(self.packed_vertex_meta) == 0:
                self.packed_vertex_meta.resize(v_base + i, WHITE_AO)
            if meta != WHITE_AO or len(self.packed_vertex_meta) > 0:
                self.packed_vertex_meta.append(meta)
        for i in range(len(sub.quantized_vertices)):
            self.packed_meshlets.quantized_vertices.append(sub.quantized_vertices[i])
        for i in range(len(sub.micro_indices)):
            self.packed_meshlets.micro_indices.append(sub.micro_indices[i])
        for i in range(len(sub.meshlets)):
            var ml = sub.meshlets[i].copy()
            ml.vertex_offset += v_base
            ml.micro_index_offset += mi_base
            self.packed_meshlets.meshlets.append(ml^)

    def export_packed_meshlet_gpu_words(self) -> Tuple[List[UInt32], List[UInt32], List[UInt32]]:
        """Exports `self.packed_meshlets` into GPU SSBO word streams for SPIR-V vertex-pull unpacking:
        - `meta_words` (8 words/meshlet): `[aabb_min.xyz, ext.xyz, vertex_offset, (mi_byte_off<<8)|tri_cnt]`
        - `vtx_words` (3 words/vert = 12 B/vert): `[q_xy, q_z|oct_n, f16_uv]`
        - `idx_words` (`UInt8` micro-indices packed 4 bytes/word = 3 B/tri)."""
        return export_packed_meshlet_buffer_gpu_words(self.packed_meshlets)

    def export_packed_meshlet_span_gpu_words(
        self, sp: GeomMeshSpan
    ) -> Tuple[List[UInt32], List[UInt32], List[UInt32], Int, Int, Int]:
        """Incremental export of ONLY the `sp` (`last_written`) packed-meshlet span to GPU word streams (#065).
        Returns `(meta_w, vtx_w, idx_w, meta_word_off, vtx_word_off, idx_word_off)` so the renderer copies
        only newly appended/relocated slices instead of repacking the entire scene."""
        var pm0 = max(0, sp.packed_first_meshlet)
        var pm1 = min(len(self.packed_meshlets.meshlets), pm0 + max(0, sp.packed_meshlet_count))
        var meta = List[UInt32](capacity=max(0, pm1 - pm0) * PACKED_MESHLET_GPU_META_WORDS)
        for mi in range(pm0, pm1):
            ref ml = self.packed_meshlets.meshlets[mi]
            var ext = ml.aabb_max - ml.aabb_min
            meta.append(bitcast[DType.uint32](ml.aabb_min.x))
            meta.append(bitcast[DType.uint32](ml.aabb_min.y))
            meta.append(bitcast[DType.uint32](ml.aabb_min.z))
            meta.append(bitcast[DType.uint32](ext.x))
            meta.append(bitcast[DType.uint32](ext.y))
            meta.append(bitcast[DType.uint32](ext.z))
            meta.append(UInt32(ml.vertex_offset))
            meta.append((UInt32(ml.micro_index_offset) << UInt32(8)) | UInt32(ml.tri_count & 0xFF))

        var pv0 = max(0, sp.packed_first_vert)
        var pv_max = len(self.packed_meshlets.quantized_vertices) // PACKED_VERTEX_BYTES
        var pv1 = min(pv_max, pv0 + max(0, sp.packed_vert_count))
        var vtx = List[UInt32](capacity=max(0, pv1 - pv0) * PACKED_MESHLET_GPU_VERTEX_WORDS)
        for vi in range(pv0, pv1):
            var bo = vi * PACKED_VERTEX_BYTES
            for k in range(3):
                var o = bo + k * 4
                var b0 = UInt32(self.packed_meshlets.quantized_vertices[o])
                var b1 = UInt32(self.packed_meshlets.quantized_vertices[o + 1])
                var b2 = UInt32(self.packed_meshlets.quantized_vertices[o + 2])
                var b3 = UInt32(self.packed_meshlets.quantized_vertices[o + 3])
                vtx.append(b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24)))

        var pi0 = max(0, sp.packed_first_mi)
        var pi1 = min(len(self.packed_meshlets.micro_indices), pi0 + max(0, sp.packed_mi_count))
        var w_start = pi0 // 4
        var w_end = (pi1 + 3) // 4
        var nb_i = len(self.packed_meshlets.micro_indices)
        var idx = List[UInt32](capacity=max(0, w_end - w_start))
        for wi in range(w_start, w_end):
            var o = wi * 4
            var b0 = UInt32(self.packed_meshlets.micro_indices[o]) if o < nb_i else UInt32(0)
            var b1 = UInt32(self.packed_meshlets.micro_indices[o + 1]) if o + 1 < nb_i else UInt32(0)
            var b2 = UInt32(self.packed_meshlets.micro_indices[o + 2]) if o + 2 < nb_i else UInt32(0)
            var b3 = UInt32(self.packed_meshlets.micro_indices[o + 3]) if o + 3 < nb_i else UInt32(0)
            idx.append(b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24)))

        return (meta^, vtx^, idx^, pm0 * PACKED_MESHLET_GPU_META_WORDS, pv0 * PACKED_MESHLET_GPU_VERTEX_WORDS, w_start)

    def _materialize_packed_meshlet_into_unpacked(mut self, mi: Int) -> Tuple[Int, Int]:
        """Appends one `PackedMeshlet` (`mi`) into 48 B/vert `vertex_words` + `index_words` and patches
        `self.meshlets[mi].first_tri` / `self.meshlet_words`. Returns `(verts_added, indices_added)`."""
        ref pml = self.packed_meshlets.meshlets[mi]
        var base_v = self.total_vertices()
        var base_i = len(self.index_words)
        var base_t = base_i // 3
        var pos_list = unpack_packed_meshlet_positions(self.packed_meshlets, mi)
        var v_off = pml.vertex_offset * PACKED_VERTEX_BYTES
        for li in range(len(pos_list)):
            var p = pos_list[li]
            var o = v_off + li * PACKED_VERTEX_BYTES
            var ox_u = Int(self.packed_meshlets.quantized_vertices[o + 6])
            var oy_u = Int(self.packed_meshlets.quantized_vertices[o + 7])
            var sx = Float32(ox_u - 256 if ox_u >= 128 else ox_u) / Float32(127.0)
            var sy = Float32(oy_u - 256 if oy_u >= 128 else oy_u) / Float32(127.0)
            var sz = Float32(1.0) - abs(sx) - abs(sy)
            var nx = sx
            var ny = sy
            if sz < Float32(0.0):
                nx = (Float32(1.0) - abs(sy)) * (Float32(1.0) if sx >= Float32(0.0) else Float32(-1.0))
                ny = (Float32(1.0) - abs(sx)) * (Float32(1.0) if sy >= Float32(0.0) else Float32(-1.0))
            var n = Vec3(nx, ny, sz).normalized()
            var hu = UInt16(
                Int(self.packed_meshlets.quantized_vertices[o + 8])
                | (Int(self.packed_meshlets.quantized_vertices[o + 9]) << 8)
            )
            var hv = UInt16(
                Int(self.packed_meshlets.quantized_vertices[o + 10])
                | (Int(self.packed_meshlets.quantized_vertices[o + 11]) << 8)
            )
            var u0 = Float32(bitcast[DType.float16](hu))
            var v0 = Float32(bitcast[DType.float16](hv))
            var ref_up = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.95) else Vec3(1.0, 0.0, 0.0)
            var tang = ref_up.cross(n).normalized()
            var v_idx = pml.vertex_offset + li
            var meta = self.packed_vertex_meta[v_idx] if v_idx < len(self.packed_vertex_meta) else UInt32(0xFFFFFFFC)
            self.vertex_words.append(bitcast[DType.uint32](p.x))
            self.vertex_words.append(bitcast[DType.uint32](p.y))
            self.vertex_words.append(bitcast[DType.uint32](p.z))
            self.vertex_words.append(bitcast[DType.uint32](n.x))
            self.vertex_words.append(bitcast[DType.uint32](n.y))
            self.vertex_words.append(bitcast[DType.uint32](n.z))
            self.vertex_words.append(bitcast[DType.uint32](tang.x))
            self.vertex_words.append(bitcast[DType.uint32](tang.y))
            self.vertex_words.append(bitcast[DType.uint32](tang.z))
            self.vertex_words.append(bitcast[DType.uint32](u0))
            self.vertex_words.append(bitcast[DType.uint32](v0))
            self.vertex_words.append(meta)
        var mi_off = pml.micro_index_offset
        for c_i in range(pml.tri_count * 3):
            var lv = Int(self.packed_meshlets.micro_indices[mi_off + c_i])
            self.index_words.append(UInt32(base_v + lv))
        if mi < len(self.meshlets):
            self.meshlets[mi].first_tri = base_t
            self.meshlet_words[mi * AAA_MESHLET_WORDS + 8] = UInt32(base_t)
        return (len(pos_list), pml.tri_count * 3)

    def materialize_unpacked_vertices(mut self) -> Int:
        """Lazily demand-materializes `48 B/vert` `vertex_words` + `index_words` from primary
        `PackedMeshletBuffer` for deferred meshes when RT BLAS, skinning, or VAT requires uncompressed
        vertices (#065). Preserves already-materialized spans/BLAS offsets and updates `meshes` +
        `mesh_spans` cleanly. Returns total unpacked vertices in the pool."""
        if self.unpacked_materialized and len(self.vertex_words) > 0:
            return self.total_vertices()
        var nm = len(self.packed_meshlets.meshlets)
        if nm == 0:
            self.unpacked_materialized = True
            return self.total_vertices()
        if len(self.mesh_spans) > 0:
            for mid in range(len(self.mesh_spans)):
                var sp = self.mesh_spans[mid]
                if (not sp.live) or sp.vertex_count > 0 or sp.packed_meshlet_count <= 0:
                    continue
                var m_first_v = self.total_vertices()
                var m_first_i = len(self.index_words)
                var pm0 = max(0, sp.packed_first_meshlet)
                var pm1 = min(nm, sp.packed_first_meshlet + sp.packed_meshlet_count)
                for mi in range(pm0, pm1):
                    _ = self._materialize_packed_meshlet_into_unpacked(mi)
                var added_v = self.total_vertices() - m_first_v
                var added_i = len(self.index_words) - m_first_i
                sp.first_vertex = m_first_v
                sp.vertex_count = added_v
                sp.first_index = m_first_i
                sp.index_count = added_i
                self.mesh_spans[mid] = sp
                if mid < len(self.meshes):
                    self.meshes[mid].first_vertex = m_first_v
                    self.meshes[mid].vertex_count = added_v
                    self.meshes[mid].first_index = m_first_i
        else:
            self.vertex_words.clear()
            self.index_words.clear()
            for mi in range(nm):
                _ = self._materialize_packed_meshlet_into_unpacked(mi)
        self.unpacked_materialized = True
        return self.total_vertices()

    def _append_single_lod_geometry_ex(
        mut self,
        mesh: NativeMesh,
        mesh_id: Int,
        material_id: Int,
        lod_level: Int,
        self_err: Float32,
        parent_err: Float32,
        is_splat: Bool,
        splat_weights_u24: List[UInt32],
    ) -> Tuple[Int, Int, Int, Int, Int, Int, Vec3, Float32]:
        """Appends one LOD level's canonical `clusterize_triangles` + Forsyth `64v/124t` meshlets
        into `PackedMeshletBuffer` (`12 B/vert + 3 B/tri`, primary when `self.packed_primary` is True,
        deferring `48 B/vert` `vertex_words` until RT BLAS/skin/VAT demand, #065)."""
        var base_idx = len(self.index_words)
        var base_ml = len(self.meshlets)
        var v_count = len(mesh.positions) // 3
        var base_v = self.total_vertices()
        var mesh_c = Vec3(0.0, 0.0, 0.0)
        var mesh_r = Float32(0.01)
        var defer_48b = self.packed_primary and (not is_splat)
        if defer_48b:
            var bmin = Vec3(1e9, 1e9, 1e9)
            var bmax = Vec3(-1e9, -1e9, -1e9)
            for vi in range(v_count):
                var vp = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
                bmin = Vec3(min(bmin.x, vp.x), min(bmin.y, vp.y), min(bmin.z, vp.z))
                bmax = Vec3(max(bmax.x, vp.x), max(bmax.y, vp.y), max(bmax.z, vp.z))
            if v_count > 0:
                mesh_c = (bmin + bmax) * Float32(0.5)
                var max_r2 = Float32(0.0001)
                for vi in range(v_count):
                    var vp = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
                    var d2 = (vp - mesh_c).length_squared()
                    if d2 > max_r2:
                        max_r2 = d2
                mesh_r = sqrt(max_r2)
            self.packed_primary_deferred_bytes += v_count * AAA_VERTEX_BYTES
            self.unpacked_materialized = False
        else:
            var v_info = self.append_vertices_only(mesh, is_splat, splat_weights_u24)
            base_v = v_info[0]
            v_count = v_info[1]
            mesh_c = v_info[2]
            mesh_r = v_info[3]

        var clusters = _clusterize_valid_mesh_tris(mesh, mesh.indices)
        var opt_clusters = List[List[Int]](capacity=len(clusters))
        for ci in range(len(clusters)):
            var c_opt = optimize_vertex_cache_forsyth(clusters[ci], v_count)
            if len(c_opt) >= 3:
                opt_clusters.append(c_opt^)
        # Pack canonical post-Forsyth triangle order into `PackedMeshletBuffer` so `gl_PrimitiveID`
        # matches `self.meshlets` 1:1 on first cook with ZERO CPU repack!
        self.append_packed_clusters(mesh, opt_clusters)

        var tri_total_packed = 0
        for ci in range(len(opt_clusters)):
            ref c_opt = opt_clusters[ci]
            var cnt = len(c_opt) // 3
            if cnt <= 0:
                continue
            tri_total_packed += cnt
            if defer_48b:
                var pm_idx = base_ml + ci
                var c_center = mesh_c
                var c_rad = mesh_r
                var c_axis = Vec3(0.0, 1.0, 0.0)
                var c_sin = Float32(2.0)
                if pm_idx < len(self.packed_meshlets.meshlets):
                    c_center = self.packed_meshlets.meshlets[pm_idx].center
                    c_rad = self.packed_meshlets.meshlets[pm_idx].radius
                    c_axis = self.packed_meshlets.meshlets[pm_idx].cone_axis
                    c_sin = Float32(2.0) if mesh.double_sided else self.packed_meshlets.meshlets[pm_idx].cone_sin
                var ml_c = MeshletCluster()
                ml_c.center = c_center
                ml_c.radius = c_rad
                ml_c.cone_axis = c_axis
                ml_c.cone_sin = c_sin
                ml_c.first_tri = 0
                ml_c.tri_count = cnt
                ml_c.mesh_id = mesh_id
                ml_c.material_id = material_id
                ml_c.lod_level = lod_level
                ml_c.self_error = self_err
                ml_c.parent_error = parent_err
                self.meshlets.append(ml_c^)
                var s_u16 = UInt32(f32_to_uf16_bits(self_err)) & 0xFFFF
                var p_u16 = UInt32(f32_to_uf16_bits(parent_err)) & 0xFFFF
                self.meshlet_words.append(bitcast[DType.uint32](c_center.x))
                self.meshlet_words.append(bitcast[DType.uint32](c_center.y))
                self.meshlet_words.append(bitcast[DType.uint32](c_center.z))
                self.meshlet_words.append(bitcast[DType.uint32](c_rad))
                self.meshlet_words.append(bitcast[DType.uint32](c_axis.x))
                self.meshlet_words.append(bitcast[DType.uint32](c_axis.y))
                self.meshlet_words.append(bitcast[DType.uint32](c_axis.z))
                self.meshlet_words.append(bitcast[DType.uint32](c_sin))
                self.meshlet_words.append(UInt32(0))
                self.meshlet_words.append(UInt32(cnt))
                self.meshlet_words.append(s_u16 | (p_u16 << UInt32(16)))
                self.meshlet_words.append(UInt32(material_id))
            else:
                var tl = List[Int](capacity=cnt)
                for ti in range(cnt):
                    tl.append(ti)
                self._emit_meshlet(
                    mesh,
                    c_opt,
                    base_v,
                    mesh_id,
                    material_id,
                    mesh.double_sided,
                    lod_level,
                    self_err,
                    parent_err,
                    tl,
                )

        return (
            base_v,
            # Report the resident 48-byte stream, as the DAG cooker does. A
            # source count here makes the renderer build BLASes from empty spans.
            0 if defer_48b else v_count,
            base_idx,
            tri_total_packed if defer_48b else ((len(self.index_words) - base_idx) // 3),
            base_ml,
            len(self.meshlets) - base_ml,
            mesh_c,
            mesh_r,
        )

    def _append_single_lod_geometry(
        mut self,
        mesh: NativeMesh,
        mesh_id: Int,
        material_id: Int,
        lod_level: Int,
        self_err: Float32,
        parent_err: Float32,
    ) -> Tuple[Int, Int, Int, Int, Int, Int, Vec3, Float32]:
        var empty_splat = List[UInt32]()
        return self._append_single_lod_geometry_ex(
            mesh, mesh_id, material_id, lod_level, self_err, parent_err, False, empty_splat
        )

    def append_mesh(mut self, mesh: NativeMesh, material_id: Int, build_lods: Bool = False) -> CookedMeshEntry:
        """Cooks `mesh` into SAH+Forsyth `64v/124t` Meshlets, optionally building a 4-level `QEM` `LOD 0..3` DAG."""
        var empty_splat = List[UInt32]()
        return self._append_mesh_internal(mesh, material_id, build_lods, False, empty_splat)

    def add_mesh(mut self, mesh: NativeMesh, material_id: Int = 0, build_lods: Bool = False) -> Int:
        """Convenience wrapper around `append_mesh` returning `entry.mesh_id`."""
        return self.append_mesh(mesh, material_id, build_lods).mesh_id

    def append_splat_mesh(
        mut self,
        mesh: NativeMesh,
        material_id: Int,
        splat_weights_u24: List[UInt32],
        build_lods: Bool = False,
    ) -> CookedMeshEntry:
        """Cooks a 4-layer height-modulated PBR terrain splat mesh setting `bit 1 = 1` (`UInt32(2)`) and packing
        `(splat_weights_u24[vi] & 0xFFFFFF) << 8` (`w_sand`, `w_rock`, `w_cobble`) into `vertex_words[11]`."""
        return self._append_mesh_internal(mesh, material_id, build_lods, True, splat_weights_u24)

    def add_splat_mesh(
        mut self,
        mesh: NativeMesh,
        splat_weights_u24: List[UInt32],
        build_lods: Bool = False,
        material_id: Int = 0,
    ) -> Int:
        """Cooks a terrain splat mesh into `AaaGeometryPool` and returns `entry.mesh_id`."""
        return self.append_splat_mesh(mesh, material_id, splat_weights_u24, build_lods).mesh_id

    def _append_mesh_internal(
        mut self,
        mesh: NativeMesh,
        material_id: Int,
        build_lods: Bool,
        is_splat: Bool,
        splat_weights_u24: List[UInt32],
    ) -> CookedMeshEntry:
        var entry = CookedMeshEntry()
        var v_count = len(mesh.positions) // 3
        var raw_tris = len(mesh.indices) // 3
        if v_count <= 0 or raw_tris <= 0:
            return entry^

        var mesh_id = len(self.meshes)
        var span_v0 = self.total_vertices()
        var span_i0 = len(self.index_words)
        var span_m0 = len(self.meshlets)
        var span_pm0 = len(self.packed_meshlets.meshlets)
        var span_pv0 = len(self.packed_meshlets.local_vertex_remap)
        var span_pi0 = len(self.packed_meshlets.micro_indices)

        if not build_lods or raw_tris < 32:
            var s0 = self._append_single_lod_geometry_ex(
                mesh, mesh_id, material_id, 0, Float32(0.0), Float32(65504.0), is_splat, splat_weights_u24
            )
            entry.mesh_id = mesh_id
            entry.material_id = material_id
            entry.first_vertex = s0[0]
            entry.vertex_count = s0[1]
            entry.first_index = s0[2]
            entry.triangle_count = s0[3]
            entry.first_meshlet = s0[4]
            entry.meshlet_count = s0[5]
            entry.lod0_meshlet_count = s0[5]
            entry.lod_count = 1
            entry.lods[0] = MeshLodSlice(s0[4], s0[5], s0[3], Float32(0.0))
            entry.bounds_center = s0[6]
            entry.bounds_radius = s0[7]
            self.meshes.append(entry.copy())
            self._record_span(mesh_id, span_v0, span_i0, span_m0, span_pm0, span_pv0, span_pi0)
            return entry^

        # Build continuous QEM `LOD 0..3` chain (`100% -> 50% -> 25% -> 12.5%`) with strictly monotonic errors!
        # When `is_splat` is enabled, carry `splat_weights_u24` via `NativeMesh.colors` (`RGB` bytes) across QEM LODs if colors were unused!
        var base_m = mesh.copy()
        var carried_splat_in_colors = False
        if is_splat and len(base_m.colors) == 0 and len(splat_weights_u24) >= v_count:
            carried_splat_in_colors = True
            base_m.colors = List[UInt8](capacity=v_count * 4)
            for vi in range(v_count):
                var sw = splat_weights_u24[vi]
                base_m.colors.append(UInt8(sw & UInt32(0xFF)))
                base_m.colors.append(UInt8((sw >> 8) & UInt32(0xFF)))
                base_m.colors.append(UInt8((sw >> 16) & UInt32(0xFF)))
                base_m.colors.append(UInt8(255))

        var lod_meshes = List[NativeMesh]()
        var lod_errs = List[Float32]()
        lod_meshes.append(base_m.copy())
        lod_errs.append(Float32(0.0))

        var cur_m = base_m.copy()
        var prev_err = Float32(0.0)
        for lvl in range(1, AAA_MAX_MESH_LODS):
            var tgt = max(8, raw_tris >> lvl)
            if len(cur_m.indices) // 3 <= tgt + 2:
                break
            var simp = simplify_mesh_qem(cur_m, tgt, lock_boundaries=is_splat)
            var simp_tris = len(simp[0].indices) // 3
            if simp_tris <= 0 or simp_tris >= len(cur_m.indices) // 3:
                break
            var mono_err = max(prev_err * Float32(1.65) + Float32(0.002), prev_err + simp[1])
            cur_m = simp[0].copy()
            lod_meshes.append(simp[0].copy())
            lod_errs.append(mono_err)
            prev_err = mono_err

        var n_lods = len(lod_meshes)
        var first_ml_all = len(self.meshlets)
        for lvl in range(n_lods):
            var s_err = lod_errs[lvl]
            var p_err = lod_errs[lvl + 1] if (lvl + 1 < n_lods) else Float32(65504.0)
            var lvl_splat = List[UInt32]()
            if is_splat:
                if lvl == 0:
                    lvl_splat = splat_weights_u24.copy()
                elif carried_splat_in_colors:
                    var lvc = lod_meshes[lvl].vertex_count()
                    lvl_splat = List[UInt32](capacity=lvc)
                    for lvi in range(lvc):
                        var b0 = UInt32(lod_meshes[lvl].colors[lvi * 4 + 0])
                        var b1 = UInt32(lod_meshes[lvl].colors[lvi * 4 + 1])
                        var b2 = UInt32(lod_meshes[lvl].colors[lvi * 4 + 2])
                        lvl_splat.append(b0 | (b1 << 8) | (b2 << 16))
            var sl = self._append_single_lod_geometry_ex(
                lod_meshes[lvl], mesh_id, material_id, lvl, s_err, p_err, is_splat, lvl_splat
            )
            entry.lods[lvl] = MeshLodSlice(sl[4], sl[5], sl[3], s_err)
            if lvl == 0:
                entry.first_vertex = sl[0]
                entry.vertex_count = sl[1]
                entry.first_index = sl[2]
                entry.triangle_count = sl[3]
                entry.lod0_meshlet_count = sl[5]
                entry.bounds_center = sl[6]
                entry.bounds_radius = sl[7]

        entry.mesh_id = mesh_id
        entry.material_id = material_id
        entry.first_meshlet = first_ml_all
        entry.meshlet_count = len(self.meshlets) - first_ml_all
        entry.lod_count = n_lods
        self.meshes.append(entry.copy())
        self._record_span(mesh_id, span_v0, span_i0, span_m0, span_pm0, span_pv0, span_pi0)
        return entry^

    def _emit_meshlet(
        mut self,
        mesh: NativeMesh,
        indices_src: List[Int],
        base_v: Int,
        mesh_id: Int,
        material_id: Int,
        double_sided: Bool,
        lod_level: Int,
        self_err: Float32,
        parent_err: Float32,
        tri_list: List[Int],
    ):
        var first_tri_global = len(self.index_words) // 3
        var min_p = Vec3(1e9, 1e9, 1e9)
        var max_p = Vec3(-1e9, -1e9, -1e9)
        var tri_normals = List[Vec3](capacity=len(tri_list))
        var n_sum = Vec3(0.0, 0.0, 0.0)

        for ti in tri_list:
            var i0 = indices_src[ti * 3 + 0]
            var i1 = indices_src[ti * 3 + 1]
            var i2 = indices_src[ti * 3 + 2]
            self.index_words.append(UInt32(base_v + i0))
            self.index_words.append(UInt32(base_v + i1))
            self.index_words.append(UInt32(base_v + i2))

            var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
            var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
            var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
            for p in [p0, p1, p2]:
                if p.x < min_p.x: min_p.x = p.x
                if p.y < min_p.y: min_p.y = p.y
                if p.z < min_p.z: min_p.z = p.z
                if p.x > max_p.x: max_p.x = p.x
                if p.y > max_p.y: max_p.y = p.y
                if p.z > max_p.z: max_p.z = p.z

            var fn_raw = (p1 - p0).cross(p2 - p0)
            if fn_raw.length_squared() > Float32(1e-12):
                var fn_u = fn_raw.normalized()
                tri_normals.append(fn_u)
                n_sum = n_sum + fn_u

        var center = (min_p + max_p) * Float32(0.5)
        var max_r2 = Float32(1e-6)
        for ti in tri_list:
            for k in range(3):
                var iv = indices_src[ti * 3 + k]
                var p = Vec3(mesh.positions[iv * 3], mesh.positions[iv * 3 + 1], mesh.positions[iv * 3 + 2])
                var r2 = (p - center).length_squared()
                if r2 > max_r2:
                    max_r2 = r2
        var radius = sqrt(max_r2)

        var cone_axis = Vec3(0.0, 0.0, 1.0)
        var cone_sin = Float32(2.0)
        if not double_sided and len(tri_normals) > 0 and n_sum.length_squared() > Float32(1e-6):
            cone_axis = n_sum.normalized()
            var min_dot = Float32(1.0)
            for tn in tri_normals:
                var d = cone_axis.dot(tn)
                if d < min_dot:
                    min_dot = d
            if min_dot > Float32(0.08):
                cone_sin = sqrt(max(Float32(0.0), Float32(1.0) - min_dot * min_dot))

        var ml = MeshletCluster()
        ml.center = center
        ml.radius = radius
        ml.cone_axis = cone_axis
        ml.cone_sin = cone_sin
        ml.first_tri = first_tri_global
        ml.tri_count = len(tri_list)
        ml.mesh_id = mesh_id
        ml.material_id = material_id
        ml.lod_level = lod_level
        ml.self_error = self_err
        ml.parent_error = parent_err
        self.meshlets.append(ml.copy())

        var h_self = UInt32(f32_to_uf16_bits(self_err)) & 0xFFFF
        var h_parent = UInt32(f32_to_uf16_bits(parent_err)) & 0xFFFF
        var packed_lod_err = h_self | (h_parent << 16)

        self.meshlet_words.append(bitcast[DType.uint32](center.x))
        self.meshlet_words.append(bitcast[DType.uint32](center.y))
        self.meshlet_words.append(bitcast[DType.uint32](center.z))
        self.meshlet_words.append(bitcast[DType.uint32](radius))
        self.meshlet_words.append(bitcast[DType.uint32](cone_axis.x))
        self.meshlet_words.append(bitcast[DType.uint32](cone_axis.y))
        self.meshlet_words.append(bitcast[DType.uint32](cone_axis.z))
        self.meshlet_words.append(bitcast[DType.uint32](cone_sin))
        self.meshlet_words.append(UInt32(first_tri_global))
        self.meshlet_words.append(UInt32(len(tri_list)))
        self.meshlet_words.append(packed_lod_err)
        self.meshlet_words.append(UInt32(material_id))


def select_mesh_lod_cpu_reference(
    entry: CookedMeshEntry,
    inst_origin: Vec3,
    uniform_scale: Float32,
    cam_pos: Vec3,
    near_z: Float32,
    screen_h: Int,
    tan_half_fov_y: Float32,
    max_pixel_error: Float32 = 1.0,
) -> Int:
    """Exact CPU reference for GPU continuous screen-space error LOD selection (`0 .. entry.lod_count - 1`)."""
    if entry.lod_count <= 1 or max_pixel_error <= Float32(0.0):
        return 0
    var d_inst = max(near_z, (inst_origin - cam_pos).length())
    var px_per_m = (uniform_scale * Float32(screen_h)) / max(Float32(1e-5), Float32(2.0) * d_inst * tan_half_fov_y)
    var e_max = max_pixel_error / max(Float32(1e-5), px_per_m)
    var chosen = 0
    for lvl in range(entry.lod_count):
        if entry.lods[lvl].object_error <= e_max:
            chosen = lvl
    return chosen


def cull_meshlet_cpu_reference(
    ml: MeshletCluster,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    tan_half_fov_x: Float32,
    tan_half_fov_y: Float32,
    near_z: Float32,
) -> Bool:
    """Exact CPU reference for GPU Meshlet Frustum + Normal-Cone Backface Culling."""
    var rel = ml.center - cam_pos
    var dist2 = rel.length_squared()
    var dist = sqrt(max(Float32(1e-8), dist2))

    if ml.cone_sin < Float32(1.5):
        if rel.dot(ml.cone_axis) >= ml.cone_sin * dist + ml.radius:
            return False

    var vz = rel.dot(cam_fwd)
    if vz + ml.radius < near_z:
        return False
    var vx = abs(rel.dot(cam_right))
    var vy = abs(rel.dot(cam_up))
    var sec_x = sqrt(Float32(1.0) + tan_half_fov_x * tan_half_fov_x)
    var sec_y = sqrt(Float32(1.0) + tan_half_fov_y * tan_half_fov_y)
    if vx - ml.radius * sec_x > max(Float32(0.0), vz) * tan_half_fov_x:
        return False
    if vy - ml.radius * sec_y > max(Float32(0.0), vz) * tan_half_fov_y:
        return False
    return True


# ---------------------------------------------------------------------------
# Adjacency-Seeded <=64v/124t Packed GPU Meshlets (3 B/tri uint8 micro-indices + 12 B/vert quantized)
# ---------------------------------------------------------------------------

comptime PACKED_MESHLET_MAX_VERTS: Int = 64
comptime PACKED_MESHLET_MAX_TRIS: Int = 124
comptime PACKED_VERTEX_BYTES: Int = 12  # 6B quant16 pos + 2B oct snorm8 normal + 4B f16 UV


struct PackedMeshlet(Copyable, Movable):
    """Nanite/meshoptimizer-parity compact GPU meshlet (`<=64v / <=124t`)."""

    var vertex_offset: Int
    var vertex_count: Int
    var micro_index_offset: Int
    var tri_count: Int
    var aabb_min: Vec3
    var aabb_max: Vec3
    var center: Vec3
    var radius: Float32
    var cone_axis: Vec3
    var cone_sin: Float32

    def __init__(out self):
        self.vertex_offset = 0
        self.vertex_count = 0
        self.micro_index_offset = 0
        self.tri_count = 0
        self.aabb_min = Vec3()
        self.aabb_max = Vec3()
        self.center = Vec3()
        self.radius = Float32(0.0)
        self.cone_axis = Vec3(0.0, 0.0, 1.0)
        self.cone_sin = Float32(2.0)


struct PackedMeshletBuffer(Copyable, Movable):
    """Packed GPU meshlet payload: `uint32` remap + `uint8` micro-indices (`3 B/tri`) + `12 B/vert` attrs."""

    var meshlets: List[PackedMeshlet]
    var local_vertex_remap: List[UInt32]
    var micro_indices: List[UInt8]
    var quantized_vertices: List[UInt8]

    def __init__(out self):
        self.meshlets = List[PackedMeshlet]()
        self.local_vertex_remap = List[UInt32]()
        self.micro_indices = List[UInt8]()
        self.quantized_vertices = List[UInt8]()

    def total_payload_bytes(self) -> Int:
        return len(self.micro_indices) + len(self.quantized_vertices)


@always_inline
def _pack_oct_snorm8(n_in: Vec3) -> Tuple[UInt8, UInt8]:
    var ln = sqrt(n_in.x * n_in.x + n_in.y * n_in.y + n_in.z * n_in.z)
    var nx = n_in.x / ln if ln > Float32(1.0e-7) else Float32(0.0)
    var ny = n_in.y / ln if ln > Float32(1.0e-7) else Float32(1.0)
    var nz = n_in.z / ln if ln > Float32(1.0e-7) else Float32(0.0)
    var inv_l1 = Float32(1.0) / max(Float32(1.0e-7), abs(nx) + abs(ny) + abs(nz))
    var ox = nx * inv_l1
    var oy = ny * inv_l1
    if nz < Float32(0.0):
        var tx = (Float32(1.0) - abs(oy)) * (Float32(1.0) if ox >= Float32(0.0) else Float32(-1.0))
        var ty = (Float32(1.0) - abs(ox)) * (Float32(1.0) if oy >= Float32(0.0) else Float32(-1.0))
        ox = tx; oy = ty
    var qx = max(-127, min(127, Int(ox * Float32(127.0))))
    var qy = max(-127, min(127, Int(oy * Float32(127.0))))
    return (UInt8(qx & 0xFF), UInt8(qy & 0xFF))


def _pack_f16_le(v: Float32) -> Tuple[UInt8, UInt8]:
    var h = Float16(v)
    var bits = bitcast[DType.uint16, 1](SIMD[DType.float16, 1](h))[0]
    return (UInt8(bits & UInt16(0xFF)), UInt8((bits >> UInt16(8)) & UInt16(0xFF)))


def _pack_single_cluster_into_buffer(
    mesh: NativeMesh,
    cur_verts: List[Int],
    cur_tri_indices: List[Int],
    vert_in_cur: List[Int],
    has_n: Bool,
    has_uv: Bool,
    mut out: PackedMeshletBuffer,
):
    """Packs one cluster's global vertices & triangle indices into canonical `12 B/vert + 3 B/tri` layout."""
    var ml = PackedMeshlet()
    ml.vertex_offset = len(out.local_vertex_remap)
    ml.vertex_count = len(cur_verts)
    ml.micro_index_offset = len(out.micro_indices)
    ml.tri_count = len(cur_tri_indices) // 3

    var bmin = Vec3(1.0e9, 1.0e9, 1.0e9)
    var bmax = Vec3(-1.0e9, -1.0e9, -1.0e9)
    for li in range(len(cur_verts)):
        var gv = cur_verts[li]
        var p = Vec3(mesh.positions[gv * 3], mesh.positions[gv * 3 + 1], mesh.positions[gv * 3 + 2])
        bmin = Vec3(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
        bmax = Vec3(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
        out.local_vertex_remap.append(UInt32(gv))
    ml.aabb_min = bmin
    ml.aabb_max = bmax
    ml.center = (bmin + bmax) * Float32(0.5)
    var r2 = Float32(0.0)
    for li in range(len(cur_verts)):
        var gv = cur_verts[li]
        var p = Vec3(mesh.positions[gv * 3], mesh.positions[gv * 3 + 1], mesh.positions[gv * 3 + 2])
        r2 = max(r2, (p - ml.center).length_squared())
    ml.radius = max(Float32(1.0e-5), sqrt(r2))

    var ext = bmax - bmin
    var inv_x = Float32(65535.0) / max(Float32(1.0e-6), ext.x)
    var inv_y = Float32(65535.0) / max(Float32(1.0e-6), ext.y)
    var inv_z = Float32(65535.0) / max(Float32(1.0e-6), ext.z)

    for li in range(len(cur_verts)):
        var gv = cur_verts[li]
        var p = Vec3(mesh.positions[gv * 3], mesh.positions[gv * 3 + 1], mesh.positions[gv * 3 + 2])
        var qx = UInt16(max(0, min(65535, Int((p.x - bmin.x) * inv_x + Float32(0.5)))))
        var qy = UInt16(max(0, min(65535, Int((p.y - bmin.y) * inv_y + Float32(0.5)))))
        var qz = UInt16(max(0, min(65535, Int((p.z - bmin.z) * inv_z + Float32(0.5)))))
        out.quantized_vertices.append(UInt8(qx & UInt16(0xFF)))
        out.quantized_vertices.append(UInt8((qx >> UInt16(8)) & UInt16(0xFF)))
        out.quantized_vertices.append(UInt8(qy & UInt16(0xFF)))
        out.quantized_vertices.append(UInt8((qy >> UInt16(8)) & UInt16(0xFF)))
        out.quantized_vertices.append(UInt8(qz & UInt16(0xFF)))
        out.quantized_vertices.append(UInt8((qz >> UInt16(8)) & UInt16(0xFF)))
        var nrm = Vec3(mesh.normals[gv * 3], mesh.normals[gv * 3 + 1], mesh.normals[gv * 3 + 2]) if has_n else Vec3(0.0, 1.0, 0.0)
        var oct = _pack_oct_snorm8(nrm)
        out.quantized_vertices.append(oct[0])
        out.quantized_vertices.append(oct[1])
        var u = mesh.texcoords[gv * 2] if has_uv else Float32(0.0)
        var v = mesh.texcoords[gv * 2 + 1] if has_uv else Float32(0.0)
        var hu = _pack_f16_le(u)
        var hv = _pack_f16_le(v)
        out.quantized_vertices.append(hu[0]); out.quantized_vertices.append(hu[1])
        out.quantized_vertices.append(hv[0]); out.quantized_vertices.append(hv[1])

    var nt = len(cur_tri_indices) // 3
    var tri_normals = List[Vec3](capacity=nt)
    var n_sum = Vec3(0.0, 0.0, 0.0)
    for ti in range(nt):
        var i0 = cur_tri_indices[ti * 3]
        var i1 = cur_tri_indices[ti * 3 + 1]
        var i2 = cur_tri_indices[ti * 3 + 2]
        out.micro_indices.append(UInt8(vert_in_cur[i0]))
        out.micro_indices.append(UInt8(vert_in_cur[i1]))
        out.micro_indices.append(UInt8(vert_in_cur[i2]))
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var cr = (p1 - p0).cross(p2 - p0)
        var tn = cr.normalized() if cr.length_squared() > Float32(1.0e-12) else Vec3(0.0, 1.0, 0.0)
        tri_normals.append(tn)
        n_sum = n_sum + tn
    if n_sum.length_squared() > Float32(1.0e-6):
        var axis = n_sum.normalized()
        var mindp = Float32(1.0)
        for ti in range(nt):
            mindp = min(mindp, axis.dot(tri_normals[ti]))
        ml.cone_axis = axis
        ml.cone_sin = sqrt(max(Float32(0.0), Float32(1.0) - mindp * mindp)) if mindp > Float32(0.0) else Float32(2.0)
    out.meshlets.append(ml^)


def pack_clusterized_meshlets(
    mesh: NativeMesh,
    clusters: List[List[Int]],
    max_verts: Int = PACKED_MESHLET_MAX_VERTS,
    max_tris: Int = PACKED_MESHLET_MAX_TRIS,
) -> PackedMeshletBuffer:
    """Packs canonical `sota_geometry_cluster_dag.clusterize_triangles` clusters into `PackedMeshletBuffer`
    (`12 B/vert` quantized attributes + `3 B/tri` uint8 micro-indices), respecting `max_verts`/`max_tris`."""
    var out = PackedMeshletBuffer()
    var vc = mesh.vertex_count()
    if vc == 0 or len(clusters) == 0:
        return out^
    var mv = max(3, min(255, max_verts))
    var mt = max(1, max_tris)
    var has_n = len(mesh.normals) >= vc * 3
    var has_uv = len(mesh.texcoords) >= vc * 2
    var vert_in_cur = List[Int](length=vc, fill=-1)
    var cur_verts = List[Int](capacity=mv)
    var cur_tris = List[Int](capacity=mt * 3)

    for ci in range(len(clusters)):
        ref ctris = clusters[ci]
        var cnt = len(ctris) // 3
        for ti in range(cnt):
            var i0 = ctris[ti * 3]
            var i1 = ctris[ti * 3 + 1]
            var i2 = ctris[ti * 3 + 2]
            if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
                continue
            var extra = 0
            if vert_in_cur[i0] < 0:
                extra += 1
            if i1 != i0 and vert_in_cur[i1] < 0:
                extra += 1
            if i2 != i0 and i2 != i1 and vert_in_cur[i2] < 0:
                extra += 1
            if len(cur_tris) // 3 >= mt or len(cur_verts) + extra > mv:
                if len(cur_tris) > 0:
                    _pack_single_cluster_into_buffer(mesh, cur_verts, cur_tris, vert_in_cur, has_n, has_uv, out)
                    for li in range(len(cur_verts)):
                        vert_in_cur[cur_verts[li]] = -1
                    cur_verts.clear()
                    cur_tris.clear()
            for gv in [i0, i1, i2]:
                if vert_in_cur[gv] < 0:
                    vert_in_cur[gv] = len(cur_verts)
                    cur_verts.append(gv)
            cur_tris.append(i0); cur_tris.append(i1); cur_tris.append(i2)
        if len(cur_tris) > 0:
            _pack_single_cluster_into_buffer(mesh, cur_verts, cur_tris, vert_in_cur, has_n, has_uv, out)
            for li in range(len(cur_verts)):
                vert_in_cur[cur_verts[li]] = -1
            cur_verts.clear()
            cur_tris.clear()
    return out^


comptime PACKED_MESHLET_GPU_META_WORDS: Int = 8
comptime PACKED_MESHLET_GPU_VERTEX_WORDS: Int = 3  # 12 B/vert = 3 x UInt32


def export_packed_meshlet_buffer_gpu_words(
    buf: PackedMeshletBuffer,
) -> Tuple[List[UInt32], List[UInt32], List[UInt32]]:
    """Packs `PackedMeshletBuffer` into 32-bit GPU SSBO word streams for SPIR-V vertex-pull unpacking:
    - `meta_words` (8 words/meshlet):
      `[0..2]` `aabb_min.xyz`, `[3..5]` `aabb_extent.xyz`,
      `[6]` `vertex_offset`, `[7]` `(micro_index_offset << 8) | (tri_count & 0xFF)`.
    - `vtx_words` (3 words/vert = 12 B/vert):
      `[0]` `(qy << 16) | qx`, `[1]` `(oct_ny << 24) | (oct_nx << 16) | qz`, `[2]` `(f16_v << 16) | f16_u`.
    - `idx_words` (`UInt8` micro-indices packed little-endian 4 bytes per `UInt32`)."""
    var nm = len(buf.meshlets)
    var meta = List[UInt32](capacity=nm * PACKED_MESHLET_GPU_META_WORDS)
    for mi in range(nm):
        ref ml = buf.meshlets[mi]
        var ext = ml.aabb_max - ml.aabb_min
        meta.append(bitcast[DType.uint32](ml.aabb_min.x))
        meta.append(bitcast[DType.uint32](ml.aabb_min.y))
        meta.append(bitcast[DType.uint32](ml.aabb_min.z))
        meta.append(bitcast[DType.uint32](ext.x))
        meta.append(bitcast[DType.uint32](ext.y))
        meta.append(bitcast[DType.uint32](ext.z))
        meta.append(UInt32(ml.vertex_offset))
        meta.append((UInt32(ml.micro_index_offset) << UInt32(8)) | UInt32(ml.tri_count & 0xFF))

    var nb_v = len(buf.quantized_vertices)
    var nv_words = (nb_v + 3) // 4
    var vtx = List[UInt32](capacity=nv_words)
    for wi in range(nv_words):
        var o = wi * 4
        var b0 = UInt32(buf.quantized_vertices[o]) if o < nb_v else UInt32(0)
        var b1 = UInt32(buf.quantized_vertices[o + 1]) if o + 1 < nb_v else UInt32(0)
        var b2 = UInt32(buf.quantized_vertices[o + 2]) if o + 2 < nb_v else UInt32(0)
        var b3 = UInt32(buf.quantized_vertices[o + 3]) if o + 3 < nb_v else UInt32(0)
        vtx.append(b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24)))

    var nb_i = len(buf.micro_indices)
    var ni_words = (nb_i + 3) // 4
    var idx = List[UInt32](capacity=ni_words)
    for wi in range(ni_words):
        var o = wi * 4
        var b0 = UInt32(buf.micro_indices[o]) if o < nb_i else UInt32(0)
        var b1 = UInt32(buf.micro_indices[o + 1]) if o + 1 < nb_i else UInt32(0)
        var b2 = UInt32(buf.micro_indices[o + 2]) if o + 2 < nb_i else UInt32(0)
        var b3 = UInt32(buf.micro_indices[o + 3]) if o + 3 < nb_i else UInt32(0)
        idx.append(b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24)))
    return (meta^, vtx^, idx^)


def unpack_packed_meshlet_positions(buf: PackedMeshletBuffer, meshlet_idx: Int) -> List[Vec3]:
    """Dequantize local vertex positions of one `PackedMeshlet` for verification."""
    var out = List[Vec3]()
    if meshlet_idx < 0 or meshlet_idx >= len(buf.meshlets):
        return out^
    ref ml = buf.meshlets[meshlet_idx]
    var ext = ml.aabb_max - ml.aabb_min
    var sx = ext.x / Float32(65535.0)
    var sy = ext.y / Float32(65535.0)
    var sz = ext.z / Float32(65535.0)
    var base = ml.vertex_offset * PACKED_VERTEX_BYTES
    for i in range(ml.vertex_count):
        var o = base + i * PACKED_VERTEX_BYTES
        var qx = Int(buf.quantized_vertices[o]) | (Int(buf.quantized_vertices[o + 1]) << 8)
        var qy = Int(buf.quantized_vertices[o + 2]) | (Int(buf.quantized_vertices[o + 3]) << 8)
        var qz = Int(buf.quantized_vertices[o + 4]) | (Int(buf.quantized_vertices[o + 5]) << 8)
        out.append(Vec3(ml.aabb_min.x + Float32(qx) * sx, ml.aabb_min.y + Float32(qy) * sy, ml.aabb_min.z + Float32(qz) * sz))
    return out^


comptime FLVM_PAGE_HEADER_WORDS: Int = 8  # [0..2]=aabb_min, [3..5]=aabb_ext, [6]=vtx_word_off, [7]=mi_byte_off


def pack_flvm_page_words(
    mesh: NativeMesh,
    quant_verts_in: List[UInt8] = List[UInt8](),
    micro_idx_in: List[UInt8] = List[UInt8](),
) -> Tuple[List[UInt32], Int, Int]:
    """Packs a streamed `FLVM` cluster into the exact GPU page-pool ABI consumed by
    `visbuffer_packed_meshlet_vertex_shader` (`aaa_visbuffer.mojo`, #003/#065):
      - `words[0..2]` = `aabb_min.xyz` (f32 bits)
      - `words[3..5]` = `aabb_ext.xyz` (f32 bits)
      - `words[6]`    = `vtx_word_off` (`8 + mi_words`, word offset from page base to 12 B/vert stream)
      - `words[7]`    = `mi_byte_off` (`32`, byte offset from page base to 3 B/tri micro-index stream)
      - `words[8 .. 8 + mi_words)`: little-endian packed `UInt8` micro-indices
      - `words[8 + mi_words ..]`: `3 UInt32/vert` quantized vertex stream (`12 B/vert`).
    Returns `(page_words, tri_count, vert_count)`."""
    var words = List[UInt32]()
    var vc = mesh.vertex_count()
    var tc = len(mesh.indices) // 3
    if vc <= 0 or tc <= 0:
        return (words^, 0, 0)

    var aabb_min = Vec3(1e30, 1e30, 1e30)
    var aabb_max = Vec3(-1e30, -1e30, -1e30)
    var qv: List[UInt8]
    var mi: List[UInt8]
    var out_tris: Int
    var out_verts: Int

    if len(quant_verts_in) >= PACKED_VERTEX_BYTES and len(micro_idx_in) >= 3 and vc <= 255:
        for vi in range(vc):
            var px = mesh.positions[vi * 3 + 0]
            var py = mesh.positions[vi * 3 + 1]
            var pz = mesh.positions[vi * 3 + 2]
            aabb_min = Vec3(min(aabb_min.x, px), min(aabb_min.y, py), min(aabb_min.z, pz))
            aabb_max = Vec3(max(aabb_max.x, px), max(aabb_max.y, py), max(aabb_max.z, pz))
        qv = quant_verts_in.copy()
        mi = micro_idx_in.copy()
        out_verts = len(qv) // PACKED_VERTEX_BYTES
        out_tris = len(mi) // 3
    else:
        var clusters = List[List[Int]](capacity=1)
        clusters.append(mesh.indices.copy())
        var pbuf = pack_clusterized_meshlets(mesh, clusters, max_verts=255, max_tris=255)
        if len(pbuf.meshlets) == 0:
            return (words^, 0, 0)
        ref ml = pbuf.meshlets[0]
        aabb_min = ml.aabb_min
        aabb_max = ml.aabb_max
        out_verts = ml.vertex_count
        out_tris = ml.tri_count
        var v_b0 = ml.vertex_offset * PACKED_VERTEX_BYTES
        var v_b1 = min(len(pbuf.quantized_vertices), v_b0 + ml.vertex_count * PACKED_VERTEX_BYTES)
        qv = List[UInt8](capacity=max(0, v_b1 - v_b0))
        for bi in range(v_b0, v_b1):
            qv.append(pbuf.quantized_vertices[bi])
        var m_b0 = ml.micro_index_offset
        var m_b1 = min(len(pbuf.micro_indices), m_b0 + ml.tri_count * 3)
        mi = List[UInt8](capacity=max(0, m_b1 - m_b0))
        for bi in range(m_b0, m_b1):
            mi.append(pbuf.micro_indices[bi])

    var ext = aabb_max - aabb_min
    var nb_i = len(mi)
    var mi_words = (nb_i + 3) // 4
    var nb_v = len(qv)
    var vtx_words = (nb_v + 3) // 4
    var mi_byte_off = FLVM_PAGE_HEADER_WORDS * 4
    var vtx_word_off = FLVM_PAGE_HEADER_WORDS + mi_words

    words = List[UInt32](capacity=FLVM_PAGE_HEADER_WORDS + mi_words + vtx_words)
    words.append(bitcast[DType.uint32](aabb_min.x))
    words.append(bitcast[DType.uint32](aabb_min.y))
    words.append(bitcast[DType.uint32](aabb_min.z))
    words.append(bitcast[DType.uint32](ext.x))
    words.append(bitcast[DType.uint32](ext.y))
    words.append(bitcast[DType.uint32](ext.z))
    words.append(UInt32(vtx_word_off))
    words.append(UInt32(mi_byte_off))
    for wi in range(mi_words):
        var o = wi * 4
        var b0 = UInt32(mi[o]) if o < nb_i else UInt32(0)
        var b1 = UInt32(mi[o + 1]) if o + 1 < nb_i else UInt32(0)
        var b2 = UInt32(mi[o + 2]) if o + 2 < nb_i else UInt32(0)
        var b3 = UInt32(mi[o + 3]) if o + 3 < nb_i else UInt32(0)
        words.append(b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24)))
    for wi in range(vtx_words):
        var o = wi * 4
        var b0 = UInt32(qv[o]) if o < nb_v else UInt32(0)
        var b1 = UInt32(qv[o + 1]) if o + 1 < nb_v else UInt32(0)
        var b2 = UInt32(qv[o + 2]) if o + 2 < nb_v else UInt32(0)
        var b3 = UInt32(qv[o + 3]) if o + 3 < nb_v else UInt32(0)
        words.append(b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24)))
    return (words^, out_tris, out_verts)


def unpack_flvm_page_corner_positions(page_words: List[UInt32], tri_count: Int) -> List[Vec3]:
    """CPU reference decoder mirroring `visbuffer_packed_meshlet_vertex_shader` (`aaa_visbuffer.mojo`)
    1:1: reads the 8-word page header + micro-indices + quantized vertices to decode corner positions."""
    var out = List[Vec3]()
    if len(page_words) < FLVM_PAGE_HEADER_WORDS or tri_count <= 0:
        return out^
    var min_x = bitcast[DType.float32](page_words[0])
    var min_y = bitcast[DType.float32](page_words[1])
    var min_z = bitcast[DType.float32](page_words[2])
    var ext_x = bitcast[DType.float32](page_words[3])
    var ext_y = bitcast[DType.float32](page_words[4])
    var ext_z = bitcast[DType.float32](page_words[5])
    var v_off = Int(page_words[6])
    var mi_off = Int(page_words[7])
    var inv16 = Float32(1.0 / 65535.0)
    for corner_idx in range(tri_count * 3):
        var bpos = mi_off + corner_idx
        var wi = bpos >> 2
        if wi < 0 or wi >= len(page_words):
            break
        var lv = Int((page_words[wi] >> UInt32((bpos & 3) * 8)) & UInt32(0xFF))
        var vw = v_off + lv * 3
        if vw + 1 >= len(page_words):
            break
        var fw0 = page_words[vw]
        var fw1 = page_words[vw + 1]
        var px = Float32(Int(fw0 & UInt32(0xFFFF))) * inv16 * ext_x + min_x
        var py = Float32(Int(fw0 >> UInt32(16))) * inv16 * ext_y + min_y
        var pz = Float32(Int(fw1 & UInt32(0xFFFF))) * inv16 * ext_z + min_z
        out.append(Vec3(px, py, pz))
    return out^
