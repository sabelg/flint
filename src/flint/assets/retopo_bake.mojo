"""Skin-Aware QEM Retopology & High-to-Low-Poly Ray-Cage Texture Baking (`flint.assets.retopo_bake`).

100% Pure Mojo 1.2 (MIT-clean algorithms, zero C/C++/Rust dependencies):
  - `retopo_mesh(src, cfg)`: Garland-Heckbert Quadric Error Metric (QEM) edge-collapse
    decimation with joint-protecting skin-weight weighting, UV/boundary seam protection,
    4-influence bone weight blending & renormalization, and manifold/watertightness diagnostics.
  - `bake_maps(high, low, cfg)`: Spatial-grid accelerated ray-cage projection baking
    tangent-space `normal`, `base_color` albedo, and hemisphere raycast `ao` maps with
    multi-pass UV island border dilation padding (`pad_px`).
"""
from std.collections import Dict, List
from std.math import abs, cos, floor, max, min, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3


struct _QemEdgeCand(Copyable, ImplicitlyCopyable, Movable):
    var cost: Float64
    var raw_err: Float64
    var u: Int
    var v: Int
    var epoch_u: Int
    var epoch_v: Int
    var opt_p: Vec3

    def __init__(
        out self,
        cost: Float64 = 0.0,
        raw_err: Float64 = 0.0,
        u: Int = -1,
        v: Int = -1,
        epoch_u: Int = 0,
        epoch_v: Int = 0,
        opt_p: Vec3 = Vec3(),
    ):
        self.cost = cost
        self.raw_err = raw_err
        self.u = u
        self.v = v
        self.epoch_u = epoch_u
        self.epoch_v = epoch_v
        self.opt_p = opt_p


struct _QemMinHeap(Movable):
    var data: List[_QemEdgeCand]

    def __init__(out self, cap: Int = 64):
        self.data = List[_QemEdgeCand](capacity=cap)

    def push(mut self, item: _QemEdgeCand):
        var i = len(self.data)
        self.data.append(item)
        while i > 0:
            var parent = (i - 1) // 2
            if self.data[i].cost < self.data[parent].cost:
                var tmp = self.data[parent]
                self.data[parent] = self.data[i]
                self.data[i] = tmp
                i = parent
            else:
                break

    def pop(mut self) -> _QemEdgeCand:
        var top = self.data[0]
        var last = self.data.pop()
        var n = len(self.data)
        if n > 0:
            self.data[0] = last
            var i = 0
            while True:
                var l = i * 2 + 1
                var r = l + 1
                var best = i
                if l < n and self.data[l].cost < self.data[best].cost:
                    best = l
                if r < n and self.data[r].cost < self.data[best].cost:
                    best = r
                if best == i:
                    break
                var tmp = self.data[i]
                self.data[i] = self.data[best]
                self.data[best] = tmp
                i = best
        return top

    def empty(self) -> Bool:
        return len(self.data) == 0


# ---------------------------------------------------------------------------
# 1. Symmetric 4x4 Quadric Matrix (Garland-Heckbert QEM)
# ---------------------------------------------------------------------------


struct Quadric4(Copyable, ImplicitlyCopyable, Movable):
    """Symmetric 4x4 quadric error matrix stored in 10 upper-triangular floats."""

    var a00: Float64
    var a01: Float64
    var a02: Float64
    var a03: Float64
    var a11: Float64
    var a12: Float64
    var a13: Float64
    var a22: Float64
    var a23: Float64
    var a33: Float64

    def __init__(out self):
        self.a00 = 0.0
        self.a01 = 0.0
        self.a02 = 0.0
        self.a03 = 0.0
        self.a11 = 0.0
        self.a12 = 0.0
        self.a13 = 0.0
        self.a22 = 0.0
        self.a23 = 0.0
        self.a33 = 0.0

    @staticmethod
    def from_plane(a: Float64, b: Float64, c: Float64, d: Float64) -> Self:
        var q = Self()
        q.a00 = a * a
        q.a01 = a * b
        q.a02 = a * c
        q.a03 = a * d
        q.a11 = b * b
        q.a12 = b * c
        q.a13 = b * d
        q.a22 = c * c
        q.a23 = c * d
        q.a33 = d * d
        return q

    def add_inplace(mut self, other: Self, weight: Float64 = 1.0):
        self.a00 += other.a00 * weight
        self.a01 += other.a01 * weight
        self.a02 += other.a02 * weight
        self.a03 += other.a03 * weight
        self.a11 += other.a11 * weight
        self.a12 += other.a12 * weight
        self.a13 += other.a13 * weight
        self.a22 += other.a22 * weight
        self.a23 += other.a23 * weight
        self.a33 += other.a33 * weight

    def __add__(self, other: Self) -> Self:
        var r = self
        r.add_inplace(other, 1.0)
        return r

    def eval(self, p: Vec3) -> Float64:
        var x = Float64(p.x)
        var y = Float64(p.y)
        var z = Float64(p.z)
        var err = (
            self.a00 * x * x
            + 2.0 * self.a01 * x * y
            + 2.0 * self.a02 * x * z
            + 2.0 * self.a03 * x
            + self.a11 * y * y
            + 2.0 * self.a12 * y * z
            + 2.0 * self.a13 * y
            + self.a22 * z * z
            + 2.0 * self.a23 * z
            + self.a33
        )
        return err if err > 0.0 else 0.0

    def optimal_point(self, p0: Vec3, p1: Vec3) -> Tuple[Vec3, Float64]:
        """Solves Q*v = 0 via Cramer's rule; falls back to best of {p0, p1, mid}."""
        var det = (
            self.a00 * (self.a11 * self.a22 - self.a12 * self.a12)
            - self.a01 * (self.a01 * self.a22 - self.a12 * self.a02)
            + self.a02 * (self.a01 * self.a12 - self.a11 * self.a02)
        )
        var mid = (p0 + p1) * Float32(0.5)
        var best_p = mid
        var best_e = self.eval(mid)
        var e0 = self.eval(p0)
        if e0 < best_e:
            best_e = e0
            best_p = p0
        var e1 = self.eval(p1)
        if e1 < best_e:
            best_e = e1
            best_p = p1
        if abs(det) > 1.0e-10:
            var rx = -(
                self.a03 * (self.a11 * self.a22 - self.a12 * self.a12)
                - self.a01 * (self.a13 * self.a22 - self.a12 * self.a23)
                + self.a02 * (self.a13 * self.a12 - self.a11 * self.a23)
            ) / det
            var ry = -(
                self.a00 * (self.a13 * self.a22 - self.a12 * self.a23)
                - self.a03 * (self.a01 * self.a22 - self.a12 * self.a02)
                + self.a02 * (self.a01 * self.a23 - self.a13 * self.a02)
            ) / det
            var rz = -(
                self.a00 * (self.a11 * self.a23 - self.a13 * self.a12)
                - self.a01 * (self.a01 * self.a23 - self.a13 * self.a02)
                + self.a03 * (self.a01 * self.a12 - self.a11 * self.a02)
            ) / det
            var cand = Vec3(Float32(rx), Float32(ry), Float32(rz))
            # Guard against far-off singular solutions
            var edge_len = max(Float32(1.0e-4), (p1 - p0).length())
            if (cand - mid).length() <= edge_len * Float32(1.5):
                var ec = self.eval(cand)
                if ec <= best_e + 1.0e-12:
                    best_e = ec
                    best_p = cand
        return (best_p, best_e)


# ---------------------------------------------------------------------------
# 2. Skin-Aware QEM Retopology
# ---------------------------------------------------------------------------


struct RetopoConfig(Copyable, Movable):
    var target_faces: Int
    var ratio: Float32
    var joint_protect: Float32
    var boundary_weight: Float32
    var uv_seam_weight: Float32
    var preserve_skin: Bool
    var max_error: Float64
    var retain_endpoints: Bool
    var fixed_vertices: List[Int]

    def __init__(
        out self,
        target_faces: Int = 0,
        ratio: Float32 = 0.5,
        joint_protect: Float32 = 4.0,
        boundary_weight: Float32 = 8.0,
        uv_seam_weight: Float32 = 2.0,
        preserve_skin: Bool = True,
        max_error: Float64 = 1.0e9,
    ):
        self.target_faces = target_faces
        self.ratio = ratio
        self.joint_protect = joint_protect
        self.boundary_weight = boundary_weight
        self.uv_seam_weight = uv_seam_weight
        self.preserve_skin = preserve_skin
        self.max_error = max_error
        self.retain_endpoints = False
        self.fixed_vertices = List[Int]()


struct MeshTopologyStats(Copyable, ImplicitlyCopyable, Movable):
    var vertices: Int
    var faces: Int
    var boundary_edges: Int
    var non_manifold_edges: Int
    var watertight: Bool

    def __init__(out self):
        self.vertices = 0
        self.faces = 0
        self.boundary_edges = 0
        self.non_manifold_edges = 0
        self.watertight = False


struct RetopoResult(Copyable, Movable):
    var mesh: NativeMesh
    var source_vertices: List[Int]
    var input_faces: Int
    var output_faces: Int
    var collapses_performed: Int
    var max_collapse_error: Float64
    var stats: MeshTopologyStats

    def __init__(out self):
        self.mesh = NativeMesh()
        self.source_vertices = List[Int]()
        self.input_faces = 0
        self.output_faces = 0
        self.collapses_performed = 0
        self.max_collapse_error = 0.0
        self.stats = MeshTopologyStats()

    def to_json(self, compact: Bool = True) -> String:
        var wt = "true" if self.stats.watertight else "false"
        if compact and self.stats.watertight and self.stats.non_manifold_edges == 0:
            return (
                "{\"ok\":true,\"in_faces\":"
                + String(self.input_faces)
                + ",\"out_faces\":"
                + String(self.output_faces)
                + ",\"verts\":"
                + String(self.stats.vertices)
                + ",\"watertight\":true}"
            )
        return (
            "{\"ok\":"
            + ("true" if self.output_faces > 0 else "false")
            + ",\"in_faces\":"
            + String(self.input_faces)
            + ",\"out_faces\":"
            + String(self.output_faces)
            + ",\"verts\":"
            + String(self.stats.vertices)
            + ",\"collapses\":"
            + String(self.collapses_performed)
            + ",\"boundary_edges\":"
            + String(self.stats.boundary_edges)
            + ",\"non_manifold_edges\":"
            + String(self.stats.non_manifold_edges)
            + ",\"watertight\":"
            + wt
            + "}"
        )


def _pos_of(mesh: NativeMesh, vi: Int) -> Vec3:
    var b = vi * 3
    return Vec3(mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2])


def _uv_of(mesh: NativeMesh, vi: Int) -> Vec2:
    if len(mesh.texcoords) >= (vi + 1) * 2:
        return Vec2(mesh.texcoords[vi * 2], mesh.texcoords[vi * 2 + 1])
    return Vec2(0.0, 0.0)


def _edge_key(a: Int, b: Int) -> UInt64:
    var lo = UInt64(a if a < b else b)
    var hi = UInt64(b if a < b else a)
    return (lo << UInt64(32)) | hi


def _sort_u64(mut arr: List[UInt64]):
    """In-place Shell sort on UInt64 edge keys (deterministic, zero-alloc)."""
    var n = len(arr)
    var gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            var temp = arr[i]
            var j = i
            while j >= gap and arr[j - gap] > temp:
                arr[j] = arr[j - gap]
                j -= gap
            arr[j] = temp
        gap //= 2


def inspect_mesh_topology(mesh: NativeMesh) -> MeshTopologyStats:
    """Computes vertex/face counts, boundary edges, non-manifold edges & watertightness."""
    var st = MeshTopologyStats()
    st.vertices = len(mesh.positions) // 3
    st.faces = len(mesh.indices) // 3
    if st.faces == 0:
        return st
    var edges = List[UInt64](capacity=st.faces * 3)
    for f in range(st.faces):
        var i0 = mesh.indices[f * 3]
        var i1 = mesh.indices[f * 3 + 1]
        var i2 = mesh.indices[f * 3 + 2]
        if i0 == i1 or i1 == i2 or i2 == i0:
            continue
        edges.append(_edge_key(i0, i1))
        edges.append(_edge_key(i1, i2))
        edges.append(_edge_key(i2, i0))
    _sort_u64(edges)
    var i = 0
    while i < len(edges):
        var k = edges[i]
        var cnt = 1
        while i + cnt < len(edges) and edges[i + cnt] == k:
            cnt += 1
        if cnt == 1:
            st.boundary_edges += 1
        elif cnt > 2:
            st.non_manifold_edges += 1
        i += cnt
    st.watertight = st.faces > 0 and st.boundary_edges == 0 and st.non_manifold_edges == 0
    return st


def _joint_transition_factor(
    joints: List[UInt16], weights: List[Float32], v0: Int, v1: Int
) -> Float64:
    """Measures bone-blend complexity across an edge (0 on rigid single-bone area,
    up to 2.0 across an elbow/knee/shoulder articulation boundary)."""
    if len(joints) < (max(v0, v1) + 1) * 4 or len(weights) < (max(v0, v1) + 1) * 4:
        return 0.0
    var max_w0 = Float32(0.0)
    var dom_j0 = UInt16(0)
    var max_w1 = Float32(0.0)
    var dom_j1 = UInt16(0)
    for k in range(4):
        var w0 = weights[v0 * 4 + k]
        if w0 > max_w0:
            max_w0 = w0
            dom_j0 = joints[v0 * 4 + k]
        var w1 = weights[v1 * 4 + k]
        if w1 > max_w1:
            max_w1 = w1
            dom_j1 = joints[v1 * 4 + k]
    var blend_entropy = Float64((Float32(1.0) - max_w0) + (Float32(1.0) - max_w1))
    var cross_joint = 1.0 if dom_j0 != dom_j1 else 0.0
    return blend_entropy + cross_joint


def _blend_skin_weights(
    mut joints: List[UInt16],
    mut weights: List[Float32],
    dst: Int,
    v0: Int,
    v1: Int,
    alpha: Float32,
):
    """Blends top-4 bone weights between v0 (1-alpha) and v1 (alpha), renormalized to 1."""
    if len(joints) < (max(dst, max(v0, v1)) + 1) * 4:
        return
    var cand_j = List[UInt16](capacity=8)
    var cand_w = List[Float32](capacity=8)
    var w_a = Float32(1.0) - alpha
    var w_b = alpha
    for side in range(2):
        var v = v0 if side == 0 else v1
        var mult = w_a if side == 0 else w_b
        for k in range(4):
            var w = weights[v * 4 + k] * mult
            if w <= Float32(1.0e-6):
                continue
            var j = joints[v * 4 + k]
            var found = False
            for c in range(len(cand_j)):
                if cand_j[c] == j:
                    cand_w[c] += w
                    found = True
                    break
            if not found:
                cand_j.append(j)
                cand_w.append(w)
    # Selection-sort top 4 influences
    var top_j = List[UInt16](length=4, fill=UInt16(0))
    var top_w = List[Float32](length=4, fill=Float32(0.0))
    var used = List[Bool](length=len(cand_j), fill=False)
    var sum_w = Float32(0.0)
    for slot in range(4):
        var best_i = -1
        var best_val = Float32(-1.0)
        for c in range(len(cand_j)):
            if not used[c] and cand_w[c] > best_val:
                best_val = cand_w[c]
                best_i = c
        if best_i < 0:
            break
        used[best_i] = True
        top_j[slot] = cand_j[best_i]
        top_w[slot] = best_val
        sum_w += best_val
    var inv = Float32(1.0) / sum_w if sum_w > Float32(1.0e-6) else Float32(0.0)
    for k in range(4):
        joints[dst * 4 + k] = top_j[k]
        weights[dst * 4 + k] = top_w[k] * inv if sum_w > Float32(1.0e-6) else (Float32(1.0) if k == 0 else Float32(0.0))


def _recompute_smooth_normals(mut mesh: NativeMesh):
    var vc = len(mesh.positions) // 3
    var fc = len(mesh.indices) // 3
    mesh.normals = List[Float32](length=vc * 3, fill=Float32(0.0))
    for f in range(fc):
        var i0 = mesh.indices[f * 3]
        var i1 = mesh.indices[f * 3 + 1]
        var i2 = mesh.indices[f * 3 + 2]
        var p0 = _pos_of(mesh, i0)
        var p1 = _pos_of(mesh, i1)
        var p2 = _pos_of(mesh, i2)
        var fn_vec = (p1 - p0).cross(p2 - p0)
        for k in range(3):
            var vi = i0 if k == 0 else (i1 if k == 1 else i2)
            mesh.normals[vi * 3] += fn_vec.x
            mesh.normals[vi * 3 + 1] += fn_vec.y
            mesh.normals[vi * 3 + 2] += fn_vec.z
    for v in range(vc):
        var n = Vec3(mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2])
        var l = n.length()
        if l > Float32(1.0e-6):
            mesh.normals[v * 3] = n.x / l
            mesh.normals[v * 3 + 1] = n.y / l
            mesh.normals[v * 3 + 2] = n.z / l
        else:
            mesh.normals[v * 3 + 1] = Float32(1.0)


def _collapse_target(
    q: Quadric4, positions: List[Vec3], fixed: List[Bool], retain_endpoints: Bool,
    mut u: Int, mut v: Int,
) -> Tuple[Vec3, Float64]:
    # The compact mesh maps its surviving slot u back to the authored vertex.
    if retain_endpoints or fixed[u] or fixed[v]:
        if fixed[v] or (not fixed[u] and q.eval(positions[v]) < q.eval(positions[u])):
            var swap = u
            u = v
            v = swap
        return (positions[u], q.eval(positions[u]))
    return q.optimal_point(positions[u], positions[v])


def retopo_mesh(src: NativeMesh, cfg: RetopoConfig) -> RetopoResult:
    """Skin-aware Garland-Heckbert QEM edge-collapse decimation on `NativeMesh`."""
    var res = RetopoResult()
    var vc = len(src.positions) // 3
    var fc = len(src.indices) // 3
    res.input_faces = fc
    if vc == 0 or fc == 0:
        for i in range(vc):
            res.source_vertices.append(i)
        res.mesh = src.copy()
        res.stats = inspect_mesh_topology(res.mesh)
        return res^

    var target = cfg.target_faces
    if target <= 0:
        target = max(4, Int(Float32(fc) * max(Float32(0.02), min(Float32(1.0), cfg.ratio))))
    if target >= fc:
        for i in range(vc):
            res.source_vertices.append(i)
        res.mesh = src.copy()
        res.output_faces = fc
        res.stats = inspect_mesh_topology(res.mesh)
        return res^

    # Working copies of vertex attributes
    var pos = List[Vec3](capacity=vc)
    for v in range(vc):
        pos.append(_pos_of(src, v))
    var has_uv = len(src.texcoords) >= vc * 2
    var uvs = List[Vec2](capacity=vc)
    for v in range(vc):
        uvs.append(_uv_of(src, v))
    var has_col = len(src.colors) >= vc * 4
    var cols = src.colors.copy() if has_col else List[UInt8]()
    var has_skin = cfg.preserve_skin and len(src.joints) >= vc * 4 and len(src.weights) >= vc * 4
    var joints = src.joints.copy() if has_skin else List[UInt16]()
    var weights = src.weights.copy() if has_skin else List[Float32]()

    var tris = src.indices.copy()
    var tri_alive = List[Bool](length=fc, fill=True)
    var fixed = List[Bool](length=vc, fill=False)
    for index in cfg.fixed_vertices:
        if index >= 0 and index < vc:
            fixed[index] = True
    var vert_alive = List[Bool](length=vc, fill=True)
    var active_faces = fc

    # 1. Detect boundary edges & accumulate initial vertex quadrics
    var edge_keys = List[UInt64](capacity=fc * 3)
    var quads = List[Quadric4](length=vc, fill=Quadric4())
    for f in range(fc):
        var i0 = tris[f * 3]
        var i1 = tris[f * 3 + 1]
        var i2 = tris[f * 3 + 2]
        if i0 == i1 or i1 == i2 or i2 == i0:
            tri_alive[f] = False
            active_faces -= 1
            continue
        edge_keys.append(_edge_key(i0, i1))
        edge_keys.append(_edge_key(i1, i2))
        edge_keys.append(_edge_key(i2, i0))
        var p0 = pos[i0]
        var p1 = pos[i1]
        var p2 = pos[i2]
        var n = (p1 - p0).cross(p2 - p0)
        var area2 = n.length()
        if area2 > Float32(1.0e-9):
            var nn = n * (Float32(1.0) / area2)
            var d = -Float64(nn.dot(p0))
            var q = Quadric4.from_plane(Float64(nn.x), Float64(nn.y), Float64(nn.z), d)
            var w_area = Float64(area2) * 0.5
            quads[i0].add_inplace(q, w_area)
            quads[i1].add_inplace(q, w_area)
            quads[i2].add_inplace(q, w_area)

    _sort_u64(edge_keys)
    var is_boundary_vert = List[Bool](length=vc, fill=False)
    var ek_i = 0
    while ek_i < len(edge_keys):
        var k = edge_keys[ek_i]
        var cnt = 1
        while ek_i + cnt < len(edge_keys) and edge_keys[ek_i + cnt] == k:
            cnt += 1
        if cnt == 1:
            var va = Int(k >> UInt64(32))
            var vb = Int(k & UInt64(0xFFFFFFFF))
            is_boundary_vert[va] = True
            is_boundary_vert[vb] = True
        ek_i += cnt

    # Build vertex -> incident triangle lists for fast local updates
    var v_tris = List[List[Int]](capacity=vc)
    for _ in range(vc):
        v_tris.append(List[Int]())
    for f in range(fc):
        if not tri_alive[f]:
            continue
        v_tris[tris[f * 3]].append(f)
        v_tris[tris[f * 3 + 1]].append(f)
        v_tris[tris[f * 3 + 2]].append(f)

    # Detect UV seam vertices (vertices sharing quantized 3D position with distinct UVs or large UV jumps)
    var is_uv_seam_vert = List[Bool](length=vc, fill=False)
    if has_uv and cfg.uv_seam_weight > Float32(0.0):
        var pos_to_uv = Dict[String, Int]()
        for vi in range(vc):
            var p = pos[vi]
            var qk = (
                String(Int(floor(Float64(p.x) * 10000.0 + 0.5)))
                + ","
                + String(Int(floor(Float64(p.y) * 10000.0 + 0.5)))
                + ","
                + String(Int(floor(Float64(p.z) * 10000.0 + 0.5)))
            )
            var prev = pos_to_uv.get(qk)
            if prev:
                var pv = prev.value()
                if (uvs[vi] - uvs[pv]).length_squared() > Float32(1.0e-4):
                    is_uv_seam_vert[vi] = True
                    is_uv_seam_vert[pv] = True
            else:
                pos_to_uv[qk] = vi

    # 2. Binary min-heap skin-aware & seam-locked QEM edge collapse (O(F log F))
    var vert_epoch = List[Int](length=vc, fill=0)
    var heap = _QemMinHeap(fc * 3)

    # Helper inline evaluation and push for edge (a, b)
    var seen_edges = Dict[UInt64, Bool]()
    for f in range(fc):
        if not tri_alive[f]:
            continue
        var a = tris[f * 3]
        var b = tris[f * 3 + 1]
        var c = tris[f * 3 + 2]
        for e in range(3):
            var u = a if e == 0 else (b if e == 1 else c)
            var v = b if e == 0 else (c if e == 1 else a)
            if u > v:
                var tmp = u; u = v; v = tmp
            var ek = (UInt64(u) << UInt64(32)) | UInt64(v)
            if ek in seen_edges:
                continue
            seen_edges[ek] = True
            if fixed[u] and fixed[v]:
                continue
            var qsum = quads[u] + quads[v]
            var opt = _collapse_target(qsum, pos, fixed, cfg.retain_endpoints, u, v)
            var cand_p = opt[0]
            var raw_err = opt[1]
            var cost = raw_err + 1.0e-7 * Float64((pos[v] - pos[u]).length_squared())
            if is_boundary_vert[u] or is_boundary_vert[v]:
                cost = (cost + 1.0e-4) * (1.0 + Float64(cfg.boundary_weight))
            if is_uv_seam_vert[u] != is_uv_seam_vert[v]:
                cost = (cost + 1.0e-3) * (1.0 + Float64(cfg.uv_seam_weight) * 4.0)
            elif is_uv_seam_vert[u] and is_uv_seam_vert[v]:
                cost = (cost + 1.0e-4) * (1.0 + Float64(cfg.uv_seam_weight))
            elif has_uv and (uvs[v] - uvs[u]).length_squared() > Float32(0.04):
                cost = (cost + 1.0e-4) * (1.0 + Float64(cfg.uv_seam_weight))
            if has_skin and cfg.joint_protect > Float32(0.0):
                var jf = _joint_transition_factor(joints, weights, u, v)
                if jf > 0.01:
                    cost = (cost + 1.0e-5) * (1.0 + Float64(cfg.joint_protect) * jf)
            heap.push(_QemEdgeCand(cost, raw_err, u, v, 0, 0, cand_p))

    var max_iters = max(1, (fc - target) * 6 + 64)
    var iters_used = 0
    while active_faces > target and not heap.empty() and iters_used < max_iters:
        iters_used += 1
        var top = heap.pop()
        var best_u = top.u
        var best_v = top.v
        if not vert_alive[best_u] or not vert_alive[best_v]:
            continue
        if top.epoch_u != vert_epoch[best_u] or top.epoch_v != vert_epoch[best_v]:
            continue
        if top.raw_err > cfg.max_error:
            break
        var best_pt = top.opt_p
        var best_raw_err = top.raw_err

        # Seam-locking: if one endpoint is a UV seam vertex and the other is interior, snap collapse onto seam
        if cfg.retain_endpoints or fixed[best_u]:
            best_pt = pos[best_u]
        elif is_uv_seam_vert[best_u] and not is_uv_seam_vert[best_v]:
            best_pt = pos[best_u]
        elif is_uv_seam_vert[best_v] and not is_uv_seam_vert[best_u]:
            best_pt = pos[best_v]

        # Reject collapse if it flips any surviving adjacent triangle normal
        var flips = False
        for side in range(2):
            var moving = best_u if side == 0 else best_v
            for ti in range(len(v_tris[moving])):
                var f = v_tris[moving][ti]
                if not tri_alive[f]:
                    continue
                var i0 = tris[f * 3]
                var i1 = tris[f * 3 + 1]
                var i2 = tris[f * 3 + 2]
                if (i0 == best_u or i1 == best_u or i2 == best_u) and (
                    i0 == best_v or i1 == best_v or i2 == best_v
                ):
                    continue
                var old_n = (pos[i1] - pos[i0]).cross(pos[i2] - pos[i0])
                var np0 = best_pt if (i0 == best_u or i0 == best_v) else pos[i0]
                var np1 = best_pt if (i1 == best_u or i1 == best_v) else pos[i1]
                var np2 = best_pt if (i2 == best_u or i2 == best_v) else pos[i2]
                var new_n = (np1 - np0).cross(np2 - np0)
                if old_n.dot(new_n) <= Float32(0.0):
                    flips = True
                    break
            if flips:
                break
        if flips:
            continue

        # Collapse best_v -> best_u
        var edge_v = pos[best_v] - pos[best_u]
        var el2 = edge_v.length_squared()
        var alpha = Float32(0.5)
        if el2 > Float32(1.0e-8):
            alpha = max(Float32(0.0), min(Float32(1.0), (best_pt - pos[best_u]).dot(edge_v) / el2))

        pos[best_u] = best_pt
        quads[best_u] = quads[best_u] + quads[best_v]
        if is_boundary_vert[best_v]:
            is_boundary_vert[best_u] = True
        if is_uv_seam_vert[best_v]:
            is_uv_seam_vert[best_u] = True
        if has_uv:
            if is_uv_seam_vert[best_u] and not is_uv_seam_vert[best_v]:
                pass
            elif is_uv_seam_vert[best_v] and not is_uv_seam_vert[best_u]:
                uvs[best_u] = uvs[best_v]
            else:
                uvs[best_u] = uvs[best_u] * (Float32(1.0) - alpha) + uvs[best_v] * alpha
        if has_col:
            for c in range(4):
                var c0 = Float32(cols[best_u * 4 + c])
                var c1 = Float32(cols[best_v * 4 + c])
                cols[best_u * 4 + c] = UInt8(max(0, min(255, Int(c0 * (Float32(1.0) - alpha) + c1 * alpha + Float32(0.5)))))
        if has_skin:
            _blend_skin_weights(joints, weights, best_u, best_u, best_v, alpha)

        vert_alive[best_v] = False
        vert_epoch[best_u] += 1
        vert_epoch[best_v] += 1

        var new_neighbors = List[Int]()
        for ti in range(len(v_tris[best_v])):
            var f = v_tris[best_v][ti]
            if not tri_alive[f]:
                continue
            for k in range(3):
                if tris[f * 3 + k] == best_v:
                    tris[f * 3 + k] = best_u
            var i0 = tris[f * 3]
            var i1 = tris[f * 3 + 1]
            var i2 = tris[f * 3 + 2]
            if i0 == i1 or i1 == i2 or i2 == i0:
                tri_alive[f] = False
                active_faces -= 1
            else:
                v_tris[best_u].append(f)

        # Re-push incident edges of `best_u` with refreshed epoch
        for ti in range(len(v_tris[best_u])):
            var f = v_tris[best_u][ti]
            if not tri_alive[f]:
                continue
            for k in range(3):
                var nb = tris[f * 3 + k]
                if nb != best_u and vert_alive[nb]:
                    new_neighbors.append(nb)

        for ni in range(len(new_neighbors)):
            var nb = new_neighbors[ni]
            var u = best_u if best_u < nb else nb
            var v = nb if best_u < nb else best_u
            if fixed[u] and fixed[v]:
                continue
            var qsum = quads[u] + quads[v]
            var opt = _collapse_target(qsum, pos, fixed, cfg.retain_endpoints, u, v)
            var cand_p = opt[0]
            var raw_err = opt[1]
            var cost = raw_err + 1.0e-7 * Float64((pos[v] - pos[u]).length_squared())
            if is_boundary_vert[u] or is_boundary_vert[v]:
                cost = (cost + 1.0e-4) * (1.0 + Float64(cfg.boundary_weight))
            if is_uv_seam_vert[u] != is_uv_seam_vert[v]:
                cost = (cost + 1.0e-3) * (1.0 + Float64(cfg.uv_seam_weight) * 4.0)
            elif is_uv_seam_vert[u] and is_uv_seam_vert[v]:
                cost = (cost + 1.0e-4) * (1.0 + Float64(cfg.uv_seam_weight))
            elif has_uv and (uvs[v] - uvs[u]).length_squared() > Float32(0.04):
                cost = (cost + 1.0e-4) * (1.0 + Float64(cfg.uv_seam_weight))
            if has_skin and cfg.joint_protect > Float32(0.0):
                var jf = _joint_transition_factor(joints, weights, u, v)
                if jf > 0.01:
                    cost = (cost + 1.0e-5) * (1.0 + Float64(cfg.joint_protect) * jf)
            heap.push(_QemEdgeCand(cost, raw_err, u, v, vert_epoch[u], vert_epoch[v], cand_p))

        res.collapses_performed += 1
        if best_raw_err > res.max_collapse_error:
            res.max_collapse_error = best_raw_err

    # 3. Compact output NativeMesh
    var out = NativeMesh()
    out.name = src.name
    out.material_name = src.material_name
    out.base_color = src.base_color
    out.roughness = src.roughness
    out.metallic = src.metallic
    out.clearcoat = src.clearcoat
    out.clearcoat_roughness = src.clearcoat_roughness
    out.alpha_mode = src.alpha_mode
    out.alpha_cutoff = src.alpha_cutoff
    out.double_sided = src.double_sided
    out.texture = src.texture
    out.normal_orm_texture = src.normal_orm_texture
    out.orm_texture = src.orm_texture
    out.occlusion_texture = src.occlusion_texture
    out.occlusion_strength = src.occlusion_strength
    out.emissive_texture = src.emissive_texture
    out.emissive_color = src.emissive_color
    out.emissive_strength = src.emissive_strength
    out.base_texcoord = src.base_texcoord
    out.normal_texcoord = src.normal_texcoord
    out.metal_rough_texcoord = src.metal_rough_texcoord
    out.occlusion_texcoord = src.occlusion_texcoord
    out.emissive_texcoord = src.emissive_texcoord
    out.specular_factor = src.specular_factor
    out.iridescence = src.iridescence
    out.iridescence_thickness_nm = src.iridescence_thickness_nm
    out.iridescence_ior = src.iridescence_ior
    out.sheen_color = src.sheen_color
    out.sheen_roughness = src.sheen_roughness
    out.skin = src.skin

    var remap = List[Int](length=vc, fill=-1)
    for f in range(fc):
        if not tri_alive[f]:
            continue
        var i0 = tris[f * 3]
        var i1 = tris[f * 3 + 1]
        var i2 = tris[f * 3 + 2]
        if i0 == i1 or i1 == i2 or i2 == i0:
            continue
        for k in range(3):
            var vi = i0 if k == 0 else (i1 if k == 1 else i2)
            if remap[vi] < 0:
                var new_id = len(out.positions) // 3
                remap[vi] = new_id
                res.source_vertices.append(vi)
                out.positions.append(pos[vi].x)
                out.positions.append(pos[vi].y)
                out.positions.append(pos[vi].z)
                if has_uv:
                    out.texcoords.append(uvs[vi].x)
                    out.texcoords.append(uvs[vi].y)
                if has_col:
                    for c in range(4):
                        out.colors.append(cols[vi * 4 + c])
                if has_skin:
                    for j in range(4):
                        out.joints.append(joints[vi * 4 + j])
                        out.weights.append(weights[vi * 4 + j])
            out.indices.append(remap[vi])

    _recompute_smooth_normals(out)
    res.output_faces = len(out.indices) // 3
    res.stats = inspect_mesh_topology(out)
    res.mesh = out^
    return res^


# ---------------------------------------------------------------------------
# 3. High-to-Low-Poly Ray-Cage Texture Baking (Normal / Base Color / AO)
# ---------------------------------------------------------------------------


struct BakeConfig(Copyable, Movable):
    var size: Int
    var cage_distance: Float32
    var ao_samples: Int
    var ao_radius: Float32
    var pad_px: Int
    var bake_albedo: Bool
    var bake_normal: Bool
    var bake_ao: Bool

    def __init__(
        out self,
        size: Int = 256,
        cage_distance: Float32 = 0.25,
        ao_samples: Int = 16,
        ao_radius: Float32 = 1.0,
        pad_px: Int = 4,
        bake_albedo: Bool = True,
        bake_normal: Bool = True,
        bake_ao: Bool = True,
    ):
        self.size = size
        self.cage_distance = cage_distance
        self.ao_samples = ao_samples
        self.ao_radius = ao_radius
        self.pad_px = pad_px
        self.bake_albedo = bake_albedo
        self.bake_normal = bake_normal
        self.bake_ao = bake_ao


struct BakedMaps(Copyable, Movable):
    var width: Int
    var height: Int
    var albedo_rgba: List[UInt8]
    var normal_rgba: List[UInt8]
    var ao_rgba: List[UInt8]
    var covered_texels: Int
    var hit_texels: Int

    def __init__(out self, width: Int = 0, height: Int = 0):
        self.width = width
        self.height = height
        var n = width * height * 4
        self.albedo_rgba = List[UInt8](length=n, fill=UInt8(0))
        self.normal_rgba = List[UInt8](length=n, fill=UInt8(0))
        self.ao_rgba = List[UInt8](length=n, fill=UInt8(255))
        self.covered_texels = 0
        self.hit_texels = 0

    def hit_rate(self) -> Float32:
        if self.covered_texels <= 0:
            return Float32(0.0)
        return Float32(self.hit_texels) / Float32(self.covered_texels)

    def to_json(self) -> String:
        return (
            "{\"size\":"
            + String(self.width)
            + ",\"covered_texels\":"
            + String(self.covered_texels)
            + ",\"hit_texels\":"
            + String(self.hit_texels)
            + ",\"hit_rate\":"
            + String(self.hit_rate())
            + "}"
        )


def _ray_tri_hit(
    orig: Vec3, dir: Vec3, p0: Vec3, p1: Vec3, p2: Vec3, t_max: Float32
) -> Tuple[Bool, Float32, Float32, Float32]:
    """Möller-Trumbore ray-triangle intersection returning (hit, t, u, v)."""
    var e1 = p1 - p0
    var e2 = p2 - p0
    var h = dir.cross(e2)
    var a = e1.dot(h)
    if abs(a) < Float32(1.0e-7):
        return (False, t_max, Float32(0.0), Float32(0.0))
    var f = Float32(1.0) / a
    var s = orig - p0
    var u = f * s.dot(h)
    if u < Float32(0.0) or u > Float32(1.0):
        return (False, t_max, Float32(0.0), Float32(0.0))
    var q = s.cross(e1)
    var v = f * dir.dot(q)
    if v < Float32(0.0) or u + v > Float32(1.0):
        return (False, t_max, Float32(0.0), Float32(0.0))
    var t = f * e2.dot(q)
    if t > Float32(1.0e-5) and t <= t_max:
        return (True, t, u, v)
    return (False, t_max, Float32(0.0), Float32(0.0))


def _clamp_u8(v: Float32) -> UInt8:
    var iv = Int(v + Float32(0.5))
    return UInt8(0 if iv < 0 else (255 if iv > 255 else iv))


def _dilate_rgba(mut img: List[UInt8], mask: List[UInt8], w: Int, h: Int, pad_px: Int):
    """Iterative 4/8-neighbor UV border dilation eliminating dark mipmap seams."""
    if pad_px <= 0:
        return
    var cur_mask = mask.copy()
    for _ in range(pad_px):
        var next_mask = cur_mask.copy()
        var next_img = img.copy()
        var changed = False
        for y in range(h):
            for x in range(w):
                var idx = y * w + x
                if cur_mask[idx] != UInt8(0):
                    continue
                var sr = 0
                var sg = 0
                var sb = 0
                var sa = 0
                var cnt = 0
                for dy in range(-1, 2):
                    var ny = y + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in range(-1, 2):
                        var nx = x + dx
                        if nx < 0 or nx >= w:
                            continue
                        var nidx = ny * w + nx
                        if cur_mask[nidx] != UInt8(0):
                            sr += Int(img[nidx * 4])
                            sg += Int(img[nidx * 4 + 1])
                            sb += Int(img[nidx * 4 + 2])
                            sa += Int(img[nidx * 4 + 3])
                            cnt += 1
                if cnt > 0:
                    next_img[idx * 4] = UInt8(sr // cnt)
                    next_img[idx * 4 + 1] = UInt8(sg // cnt)
                    next_img[idx * 4 + 2] = UInt8(sb // cnt)
                    next_img[idx * 4 + 3] = UInt8(sa // cnt)
                    next_mask[idx] = UInt8(1)
                    changed = True
        img = next_img^
        cur_mask = next_mask^
        if not changed:
            break


def _hemi_basis(n: Vec3) -> Tuple[Vec3, Vec3]:
    var up = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.95) else Vec3(1.0, 0.0, 0.0)
    var t = up.cross(n).normalized()
    var b = n.cross(t).normalized()
    return (t, b)


comptime BAKE_GRID_DIM: Int = 16


def _grid_coord(v: Float32, origin: Float32, inv_size: Float32, dim: Int) -> Int:
    var c = Int(floor((v - origin) * inv_size))
    if c < 0:
        return 0
    if c >= dim:
        return dim - 1
    return c


struct _TriGrid(Copyable, Movable):
    """Uniform 3D spatial grid (CSR buckets) over high-poly triangle AABBs."""

    var dim: Int
    var gmin: Vec3
    var gmax: Vec3
    var cell_size: Vec3
    var inv_cell: Vec3
    var cell_offsets: List[Int]
    var cell_tris: List[Int]

    def __init__(out self, hbmin: List[Vec3], hbmax: List[Vec3], dim: Int = BAKE_GRID_DIM):
        self.dim = max(1, dim)
        var n_tris = len(hbmin)
        var n_cells = self.dim * self.dim * self.dim
        self.cell_offsets = List[Int](length=n_cells + 1, fill=0)
        self.cell_tris = List[Int]()
        if n_tris == 0:
            self.gmin = Vec3()
            self.gmax = Vec3(1.0, 1.0, 1.0)
            self.cell_size = Vec3(1.0, 1.0, 1.0)
            self.inv_cell = Vec3(1.0, 1.0, 1.0)
            return

        var bmin = hbmin[0]
        var bmax = hbmax[0]
        for i in range(1, n_tris):
            var lo = hbmin[i]
            var hi = hbmax[i]
            bmin = Vec3(min(bmin.x, lo.x), min(bmin.y, lo.y), min(bmin.z, lo.z))
            bmax = Vec3(max(bmax.x, hi.x), max(bmax.y, hi.y), max(bmax.z, hi.z))

        var ext_x = max(Float32(1.0e-4), bmax.x - bmin.x)
        var ext_y = max(Float32(1.0e-4), bmax.y - bmin.y)
        var ext_z = max(Float32(1.0e-4), bmax.z - bmin.z)
        var pad_x = ext_x * Float32(1.0e-3) + Float32(1.0e-4)
        var pad_y = ext_y * Float32(1.0e-3) + Float32(1.0e-4)
        var pad_z = ext_z * Float32(1.0e-3) + Float32(1.0e-4)
        self.gmin = Vec3(bmin.x - pad_x, bmin.y - pad_y, bmin.z - pad_z)
        self.gmax = Vec3(bmax.x + pad_x, bmax.y + pad_y, bmax.z + pad_z)

        var fdim = Float32(self.dim)
        self.cell_size = Vec3(
            (self.gmax.x - self.gmin.x) / fdim,
            (self.gmax.y - self.gmin.y) / fdim,
            (self.gmax.z - self.gmin.z) / fdim,
        )
        self.inv_cell = Vec3(
            Float32(1.0) / self.cell_size.x,
            Float32(1.0) / self.cell_size.y,
            Float32(1.0) / self.cell_size.z,
        )

        # Tiny per-axis inflation when binning triangles so boundary-grazing rays never miss.
        var eps_x = self.cell_size.x * Float32(1.0e-3) + Float32(1.0e-5)
        var eps_y = self.cell_size.y * Float32(1.0e-3) + Float32(1.0e-5)
        var eps_z = self.cell_size.z * Float32(1.0e-3) + Float32(1.0e-5)

        var counts = List[Int](length=n_cells, fill=0)
        for i in range(n_tris):
            var lo = hbmin[i]
            var hi = hbmax[i]
            var cx0 = _grid_coord(lo.x - eps_x, self.gmin.x, self.inv_cell.x, self.dim)
            var cx1 = _grid_coord(hi.x + eps_x, self.gmin.x, self.inv_cell.x, self.dim)
            var cy0 = _grid_coord(lo.y - eps_y, self.gmin.y, self.inv_cell.y, self.dim)
            var cy1 = _grid_coord(hi.y + eps_y, self.gmin.y, self.inv_cell.y, self.dim)
            var cz0 = _grid_coord(lo.z - eps_z, self.gmin.z, self.inv_cell.z, self.dim)
            var cz1 = _grid_coord(hi.z + eps_z, self.gmin.z, self.inv_cell.z, self.dim)
            for cz in range(cz0, cz1 + 1):
                var z_base = cz * self.dim
                for cy in range(cy0, cy1 + 1):
                    var zy_base = (z_base + cy) * self.dim
                    for cx in range(cx0, cx1 + 1):
                        counts[zy_base + cx] += 1

        var total = 0
        for c in range(n_cells):
            self.cell_offsets[c] = total
            total += counts[c]
        self.cell_offsets[n_cells] = total

        self.cell_tris = List[Int](length=total, fill=0)
        var cursor = self.cell_offsets.copy()
        for i in range(n_tris):
            var lo = hbmin[i]
            var hi = hbmax[i]
            var cx0 = _grid_coord(lo.x - eps_x, self.gmin.x, self.inv_cell.x, self.dim)
            var cx1 = _grid_coord(hi.x + eps_x, self.gmin.x, self.inv_cell.x, self.dim)
            var cy0 = _grid_coord(lo.y - eps_y, self.gmin.y, self.inv_cell.y, self.dim)
            var cy1 = _grid_coord(hi.y + eps_y, self.gmin.y, self.inv_cell.y, self.dim)
            var cz0 = _grid_coord(lo.z - eps_z, self.gmin.z, self.inv_cell.z, self.dim)
            var cz1 = _grid_coord(hi.z + eps_z, self.gmin.z, self.inv_cell.z, self.dim)
            for cz in range(cz0, cz1 + 1):
                var z_base = cz * self.dim
                for cy in range(cy0, cy1 + 1):
                    var zy_base = (z_base + cy) * self.dim
                    for cx in range(cx0, cx1 + 1):
                        var cid = zy_base + cx
                        var pos_idx = cursor[cid]
                        self.cell_tris[pos_idx] = i
                        cursor[cid] = pos_idx + 1

    def _ray_slab_clip(
        self, orig: Vec3, dir: Vec3, t_max: Float32
    ) -> Tuple[Bool, Float32, Float32]:
        if t_max <= Float32(1.0e-5):
            return (False, Float32(0.0), Float32(0.0))
        var t_near = Float32(0.0)
        var t_far = t_max
        if abs(dir.x) < Float32(1.0e-8):
            if orig.x < self.gmin.x or orig.x > self.gmax.x:
                return (False, Float32(0.0), Float32(0.0))
        else:
            var inv_dx = Float32(1.0) / dir.x
            var tx0 = (self.gmin.x - orig.x) * inv_dx
            var tx1 = (self.gmax.x - orig.x) * inv_dx
            if tx0 > tx1:
                var tmp = tx0
                tx0 = tx1
                tx1 = tmp
            if tx0 > t_near:
                t_near = tx0
            if tx1 < t_far:
                t_far = tx1
            if t_near > t_far:
                return (False, Float32(0.0), Float32(0.0))
        if abs(dir.y) < Float32(1.0e-8):
            if orig.y < self.gmin.y or orig.y > self.gmax.y:
                return (False, Float32(0.0), Float32(0.0))
        else:
            var inv_dy = Float32(1.0) / dir.y
            var ty0 = (self.gmin.y - orig.y) * inv_dy
            var ty1 = (self.gmax.y - orig.y) * inv_dy
            if ty0 > ty1:
                var tmp = ty0
                ty0 = ty1
                ty1 = tmp
            if ty0 > t_near:
                t_near = ty0
            if ty1 < t_far:
                t_far = ty1
            if t_near > t_far:
                return (False, Float32(0.0), Float32(0.0))
        if abs(dir.z) < Float32(1.0e-8):
            if orig.z < self.gmin.z or orig.z > self.gmax.z:
                return (False, Float32(0.0), Float32(0.0))
        else:
            var inv_dz = Float32(1.0) / dir.z
            var tz0 = (self.gmin.z - orig.z) * inv_dz
            var tz1 = (self.gmax.z - orig.z) * inv_dz
            if tz0 > tz1:
                var tmp = tz0
                tz0 = tz1
                tz1 = tmp
            if tz0 > t_near:
                t_near = tz0
            if tz1 < t_far:
                t_far = tz1
            if t_near > t_far:
                return (False, Float32(0.0), Float32(0.0))
        return (True, t_near, t_far)

    def find_closest_to_cage(
        self,
        orig: Vec3,
        dir: Vec3,
        cage: Float32,
        hp0: List[Vec3],
        hp1: List[Vec3],
        hp2: List[Vec3],
        hbmin: List[Vec3],
        hbmax: List[Vec3],
        mut tri_stamp: List[Int],
        mut stamp: Int,
    ) -> Tuple[Int, Float32, Float32, Float32]:
        """3D DDA grid raycast returning (best_f, best_t, best_u, best_v) nearest to `cage`."""
        var t_max = cage * Float32(2.0)
        var best_t = t_max + Float32(1.0e-3)
        var best_f = -1
        var best_u = Float32(0.0)
        var best_v = Float32(0.0)
        var clip = self._ray_slab_clip(orig, dir, t_max)
        if not clip[0]:
            return (best_f, best_t, best_u, best_v)

        var t_cur = clip[1]
        var t_end = clip[2]
        var p_start = orig + dir * t_cur
        var p_end = orig + dir * t_end
        var eps = Float32(1.0e-5)
        var rmin_x = min(p_start.x, p_end.x) - eps
        var rmax_x = max(p_start.x, p_end.x) + eps
        var rmin_y = min(p_start.y, p_end.y) - eps
        var rmax_y = max(p_start.y, p_end.y) + eps
        var rmin_z = min(p_start.z, p_end.z) - eps
        var rmax_z = max(p_start.z, p_end.z) + eps

        var cx = _grid_coord(p_start.x, self.gmin.x, self.inv_cell.x, self.dim)
        var cy = _grid_coord(p_start.y, self.gmin.y, self.inv_cell.y, self.dim)
        var cz = _grid_coord(p_start.z, self.gmin.z, self.inv_cell.z, self.dim)

        var step_x = 0
        var t_max_x = Float32(1.0e30)
        var t_delta_x = Float32(1.0e30)
        if dir.x > Float32(1.0e-8):
            step_x = 1
            t_max_x = (self.gmin.x + Float32(cx + 1) * self.cell_size.x - orig.x) / dir.x
            t_delta_x = self.cell_size.x / dir.x
        elif dir.x < Float32(-1.0e-8):
            step_x = -1
            t_max_x = (self.gmin.x + Float32(cx) * self.cell_size.x - orig.x) / dir.x
            t_delta_x = -self.cell_size.x / dir.x

        var step_y = 0
        var t_max_y = Float32(1.0e30)
        var t_delta_y = Float32(1.0e30)
        if dir.y > Float32(1.0e-8):
            step_y = 1
            t_max_y = (self.gmin.y + Float32(cy + 1) * self.cell_size.y - orig.y) / dir.y
            t_delta_y = self.cell_size.y / dir.y
        elif dir.y < Float32(-1.0e-8):
            step_y = -1
            t_max_y = (self.gmin.y + Float32(cy) * self.cell_size.y - orig.y) / dir.y
            t_delta_y = -self.cell_size.y / dir.y

        var step_z = 0
        var t_max_z = Float32(1.0e30)
        var t_delta_z = Float32(1.0e30)
        if dir.z > Float32(1.0e-8):
            step_z = 1
            t_max_z = (self.gmin.z + Float32(cz + 1) * self.cell_size.z - orig.z) / dir.z
            t_delta_z = self.cell_size.z / dir.z
        elif dir.z < Float32(-1.0e-8):
            step_z = -1
            t_max_z = (self.gmin.z + Float32(cz) * self.cell_size.z - orig.z) / dir.z
            t_delta_z = -self.cell_size.z / dir.z

        stamp += 1
        if stamp <= 0:
            for k in range(len(tri_stamp)):
                tri_stamp[k] = 0
            stamp = 1

        var best_dist_to_low = cage * Float32(3.0)
        var max_steps = self.dim * 3 + 3
        for _ in range(max_steps):
            if cx < 0 or cx >= self.dim or cy < 0 or cy >= self.dim or cz < 0 or cz >= self.dim:
                break
            var cid = (cz * self.dim + cy) * self.dim + cx
            var s_idx = self.cell_offsets[cid]
            var e_idx = self.cell_offsets[cid + 1]
            for idx in range(s_idx, e_idx):
                var hf = self.cell_tris[idx]
                if tri_stamp[hf] == stamp:
                    continue
                tri_stamp[hf] = stamp
                if (
                    hbmax[hf].x < rmin_x or hbmin[hf].x > rmax_x
                    or hbmax[hf].y < rmin_y or hbmin[hf].y > rmax_y
                    or hbmax[hf].z < rmin_z or hbmin[hf].z > rmax_z
                ):
                    continue
                var hit = _ray_tri_hit(orig, dir, hp0[hf], hp1[hf], hp2[hf], t_max)
                if hit[0]:
                    var d_low = abs(hit[1] - cage)
                    if d_low < best_dist_to_low:
                        best_dist_to_low = d_low
                        best_t = hit[1]
                        best_f = hf
                        best_u = hit[2]
                        best_v = hit[3]

            if t_max_x <= t_max_y and t_max_x <= t_max_z:
                t_cur = t_max_x
                cx += step_x
                t_max_x += t_delta_x
            elif t_max_y <= t_max_z:
                t_cur = t_max_y
                cy += step_y
                t_max_y += t_delta_y
            else:
                t_cur = t_max_z
                cz += step_z
                t_max_z += t_delta_z
            if t_cur > t_end + Float32(1.0e-5):
                break
            if best_f >= 0 and t_cur > cage + best_dist_to_low + Float32(1.0e-4):
                break

        return (best_f, best_t, best_u, best_v)

    def ray_occluded(
        self,
        orig: Vec3,
        dir: Vec3,
        t_max: Float32,
        hp0: List[Vec3],
        hp1: List[Vec3],
        hp2: List[Vec3],
        hbmin: List[Vec3],
        hbmax: List[Vec3],
        mut tri_stamp: List[Int],
        mut stamp: Int,
    ) -> Bool:
        """3D DDA grid shadow/AO ray test returning True on first hit within `(1e-5, t_max]`."""
        var clip = self._ray_slab_clip(orig, dir, t_max)
        if not clip[0]:
            return False

        var t_cur = clip[1]
        var t_end = clip[2]
        var p_start = orig + dir * t_cur
        var p_end = orig + dir * t_end
        var eps = Float32(1.0e-5)
        var rmin_x = min(p_start.x, p_end.x) - eps
        var rmax_x = max(p_start.x, p_end.x) + eps
        var rmin_y = min(p_start.y, p_end.y) - eps
        var rmax_y = max(p_start.y, p_end.y) + eps
        var rmin_z = min(p_start.z, p_end.z) - eps
        var rmax_z = max(p_start.z, p_end.z) + eps

        var cx = _grid_coord(p_start.x, self.gmin.x, self.inv_cell.x, self.dim)
        var cy = _grid_coord(p_start.y, self.gmin.y, self.inv_cell.y, self.dim)
        var cz = _grid_coord(p_start.z, self.gmin.z, self.inv_cell.z, self.dim)

        var step_x = 0
        var t_max_x = Float32(1.0e30)
        var t_delta_x = Float32(1.0e30)
        if dir.x > Float32(1.0e-8):
            step_x = 1
            t_max_x = (self.gmin.x + Float32(cx + 1) * self.cell_size.x - orig.x) / dir.x
            t_delta_x = self.cell_size.x / dir.x
        elif dir.x < Float32(-1.0e-8):
            step_x = -1
            t_max_x = (self.gmin.x + Float32(cx) * self.cell_size.x - orig.x) / dir.x
            t_delta_x = -self.cell_size.x / dir.x

        var step_y = 0
        var t_max_y = Float32(1.0e30)
        var t_delta_y = Float32(1.0e30)
        if dir.y > Float32(1.0e-8):
            step_y = 1
            t_max_y = (self.gmin.y + Float32(cy + 1) * self.cell_size.y - orig.y) / dir.y
            t_delta_y = self.cell_size.y / dir.y
        elif dir.y < Float32(-1.0e-8):
            step_y = -1
            t_max_y = (self.gmin.y + Float32(cy) * self.cell_size.y - orig.y) / dir.y
            t_delta_y = -self.cell_size.y / dir.y

        var step_z = 0
        var t_max_z = Float32(1.0e30)
        var t_delta_z = Float32(1.0e30)
        if dir.z > Float32(1.0e-8):
            step_z = 1
            t_max_z = (self.gmin.z + Float32(cz + 1) * self.cell_size.z - orig.z) / dir.z
            t_delta_z = self.cell_size.z / dir.z
        elif dir.z < Float32(-1.0e-8):
            step_z = -1
            t_max_z = (self.gmin.z + Float32(cz) * self.cell_size.z - orig.z) / dir.z
            t_delta_z = -self.cell_size.z / dir.z

        stamp += 1
        if stamp <= 0:
            for k in range(len(tri_stamp)):
                tri_stamp[k] = 0
            stamp = 1

        var max_steps = self.dim * 3 + 3
        for _ in range(max_steps):
            if cx < 0 or cx >= self.dim or cy < 0 or cy >= self.dim or cz < 0 or cz >= self.dim:
                break
            var cid = (cz * self.dim + cy) * self.dim + cx
            var s_idx = self.cell_offsets[cid]
            var e_idx = self.cell_offsets[cid + 1]
            for idx in range(s_idx, e_idx):
                var hf = self.cell_tris[idx]
                if tri_stamp[hf] == stamp:
                    continue
                tri_stamp[hf] = stamp
                if (
                    hbmax[hf].x < rmin_x or hbmin[hf].x > rmax_x
                    or hbmax[hf].y < rmin_y or hbmin[hf].y > rmax_y
                    or hbmax[hf].z < rmin_z or hbmin[hf].z > rmax_z
                ):
                    continue
                var h_ao = _ray_tri_hit(orig, dir, hp0[hf], hp1[hf], hp2[hf], t_max)
                if h_ao[0]:
                    return True

            if t_max_x <= t_max_y and t_max_x <= t_max_z:
                t_cur = t_max_x
                cx += step_x
                t_max_x += t_delta_x
            elif t_max_y <= t_max_z:
                t_cur = t_max_y
                cy += step_y
                t_max_y += t_delta_y
            else:
                t_cur = t_max_z
                cz += step_z
                t_max_z += t_delta_z
            if t_cur > t_end + Float32(1.0e-5):
                break

        return False


def bake_maps(high: NativeMesh, low: NativeMesh, cfg: BakeConfig) -> BakedMaps:
    """Bakes tangent-space Normal, Base Color, and raycast AO from `high` onto `low`'s UVs."""
    var sz = max(8, cfg.size)
    var out = BakedMaps(sz, sz)
    # Initialize default flat tangent-space normal (128, 128, 255, 255)
    for i in range(sz * sz):
        out.normal_rgba[i * 4] = UInt8(128)
        out.normal_rgba[i * 4 + 1] = UInt8(128)
        out.normal_rgba[i * 4 + 2] = UInt8(255)
        out.normal_rgba[i * 4 + 3] = UInt8(255)
        out.albedo_rgba[i * 4] = UInt8(200)
        out.albedo_rgba[i * 4 + 1] = UInt8(200)
        out.albedo_rgba[i * 4 + 2] = UInt8(200)
        out.albedo_rgba[i * 4 + 3] = UInt8(255)

    var low_fc = len(low.indices) // 3
    var high_fc = len(high.indices) // 3
    if low_fc == 0 or high_fc == 0 or len(low.texcoords) < (len(low.positions) // 3) * 2:
        return out^

    # Precompute high-poly triangle data & AABBs for fast ray rejection
    var hp0 = List[Vec3](capacity=high_fc)
    var hp1 = List[Vec3](capacity=high_fc)
    var hp2 = List[Vec3](capacity=high_fc)
    var hn0 = List[Vec3](capacity=high_fc)
    var hn1 = List[Vec3](capacity=high_fc)
    var hn2 = List[Vec3](capacity=high_fc)
    var hbmin = List[Vec3](capacity=high_fc)
    var hbmax = List[Vec3](capacity=high_fc)
    var high_has_n = len(high.normals) >= len(high.positions)
    var high_has_c = len(high.colors) >= (len(high.positions) // 3) * 4

    for f in range(high_fc):
        var i0 = high.indices[f * 3]
        var i1 = high.indices[f * 3 + 1]
        var i2 = high.indices[f * 3 + 2]
        var a = _pos_of(high, i0)
        var b = _pos_of(high, i1)
        var c = _pos_of(high, i2)
        hp0.append(a)
        hp1.append(b)
        hp2.append(c)
        var fn_vec = (b - a).cross(c - a).normalized()
        if high_has_n:
            hn0.append(Vec3(high.normals[i0 * 3], high.normals[i0 * 3 + 1], high.normals[i0 * 3 + 2]).normalized())
            hn1.append(Vec3(high.normals[i1 * 3], high.normals[i1 * 3 + 1], high.normals[i1 * 3 + 2]).normalized())
            hn2.append(Vec3(high.normals[i2 * 3], high.normals[i2 * 3 + 1], high.normals[i2 * 3 + 2]).normalized())
        else:
            hn0.append(fn_vec)
            hn1.append(fn_vec)
            hn2.append(fn_vec)
        hbmin.append(Vec3(min(a.x, min(b.x, c.x)), min(a.y, min(b.y, c.y)), min(a.z, min(b.z, c.z))))
        hbmax.append(Vec3(max(a.x, max(b.x, c.x)), max(a.y, max(b.y, c.y)), max(a.z, max(b.z, c.z))))

    # Build 16x16x16 uniform spatial grid over high-poly triangle AABBs
    var grid = _TriGrid(hbmin, hbmax, BAKE_GRID_DIM)
    var tri_stamp = List[Int](length=high_fc, fill=0)
    var stamp = 0

    # Precompute Fibonacci-hemisphere AO sample directions in tangent space
    var ao_dirs = List[Vec3](capacity=max(1, cfg.ao_samples))
    comptime GOLDEN_ANGLE = Float32(2.3999632)
    var n_ao = max(1, cfg.ao_samples)
    for s in range(n_ao):
        var z_val = (Float32(s) + Float32(0.5)) / Float32(n_ao)
        var r = sqrt(max(Float32(0.0), Float32(1.0) - z_val * z_val))
        var phi = Float32(s) * GOLDEN_ANGLE
        ao_dirs.append(Vec3(cos(phi) * r, sin(phi) * r, z_val).normalized())

    var mask = List[UInt8](length=sz * sz, fill=UInt8(0))
    var low_has_n = len(low.normals) >= len(low.positions)
    var cage = max(Float32(0.01), cfg.cage_distance)

    # Rasterize every low-poly UV triangle into texel space
    for f in range(low_fc):
        var i0 = low.indices[f * 3]
        var i1 = low.indices[f * 3 + 1]
        var i2 = low.indices[f * 3 + 2]
        var uv0 = _uv_of(low, i0)
        var uv1 = _uv_of(low, i1)
        var uv2 = _uv_of(low, i2)
        var p0 = _pos_of(low, i0)
        var p1 = _pos_of(low, i1)
        var p2 = _pos_of(low, i2)
        var fn_low = (p1 - p0).cross(p2 - p0).normalized()
        var n0 = Vec3(low.normals[i0 * 3], low.normals[i0 * 3 + 1], low.normals[i0 * 3 + 2]).normalized() if low_has_n else fn_low
        var n1 = Vec3(low.normals[i1 * 3], low.normals[i1 * 3 + 1], low.normals[i1 * 3 + 2]).normalized() if low_has_n else fn_low
        var n2 = Vec3(low.normals[i2 * 3], low.normals[i2 * 3 + 1], low.normals[i2 * 3 + 2]).normalized() if low_has_n else fn_low

        # Per-triangle tangent & bitangent basis from UV derivatives
        var dp1 = p1 - p0
        var dp2 = p2 - p0
        var duv1 = uv1 - uv0
        var duv2 = uv2 - uv0
        var det_uv = duv1.x * duv2.y - duv2.x * duv1.y
        var tri_t: Vec3
        if abs(det_uv) > Float32(1.0e-7):
            var inv_d = Float32(1.0) / det_uv
            tri_t = ((dp1 * duv2.y - dp2 * duv1.y) * inv_d).normalized()
        else:
            tri_t = _hemi_basis(fn_low)[0]

        var x0 = uv0.x * Float32(sz)
        var y0 = uv0.y * Float32(sz)
        var x1 = uv1.x * Float32(sz)
        var y1 = uv1.y * Float32(sz)
        var x2 = uv2.x * Float32(sz)
        var y2 = uv2.y * Float32(sz)
        var denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < Float32(1.0e-6):
            continue
        var inv_den = Float32(1.0) / denom

        var min_x = max(0, Int(floor(min(x0, min(x1, x2)))))
        var max_x = min(sz - 1, Int(floor(max(x0, max(x1, x2)))))
        var min_y = max(0, Int(floor(min(y0, min(y1, y2)))))
        var max_y = min(sz - 1, Int(floor(max(y0, max(y1, y2)))))

        for ty in range(min_y, max_y + 1):
            var py = Float32(ty) + Float32(0.5)
            for tx in range(min_x, max_x + 1):
                var px = Float32(tx) + Float32(0.5)
                var w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) * inv_den
                var w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) * inv_den
                var w2 = Float32(1.0) - w0 - w1
                if w0 < Float32(-0.002) or w1 < Float32(-0.002) or w2 < Float32(-0.002):
                    continue

                var tidx = ty * sz + tx
                mask[tidx] = UInt8(1)
                out.covered_texels += 1

                var lp = p0 * w0 + p1 * w1 + p2 * w2
                var ln = (n0 * w0 + n1 * w1 + n2 * w2).normalized()
                # Gram-Schmidt orthonormal tangent frame at texel
                var t_vec = (tri_t - ln * ln.dot(tri_t)).normalized()
                if t_vec.length_squared() < Float32(0.1):
                    t_vec = _hemi_basis(ln)[0]
                var b_vec = ln.cross(t_vec).normalized()

                # Ray-cage probe from lp + ln*cage inward along -ln via 3D grid
                var ray_orig = lp + ln * cage
                var ray_dir = -ln
                var probe = grid.find_closest_to_cage(
                    ray_orig, ray_dir, cage, hp0, hp1, hp2, hbmin, hbmax, tri_stamp, stamp
                )
                var best_f = probe[0]
                var best_t = probe[1]
                var best_u = probe[2]
                var best_v = probe[3]

                var surf_p = lp
                var surf_n = ln
                if best_f >= 0:
                    out.hit_texels += 1
                    var bw = Float32(1.0) - best_u - best_v
                    surf_p = ray_orig + ray_dir * best_t
                    surf_n = (hn0[best_f] * bw + hn1[best_f] * best_u + hn2[best_f] * best_v).normalized()

                    if cfg.bake_normal:
                        var nx = surf_n.dot(t_vec)
                        var ny = surf_n.dot(b_vec)
                        var nz = surf_n.dot(ln)
                        var ts = Vec3(nx, ny, nz).normalized()
                        out.normal_rgba[tidx * 4] = _clamp_u8((ts.x * Float32(0.5) + Float32(0.5)) * Float32(255.0))
                        out.normal_rgba[tidx * 4 + 1] = _clamp_u8((ts.y * Float32(0.5) + Float32(0.5)) * Float32(255.0))
                        out.normal_rgba[tidx * 4 + 2] = _clamp_u8((ts.z * Float32(0.5) + Float32(0.5)) * Float32(255.0))
                        out.normal_rgba[tidx * 4 + 3] = UInt8(255)

                    if cfg.bake_albedo:
                        if high_has_c:
                            var hi0 = high.indices[best_f * 3]
                            var hi1 = high.indices[best_f * 3 + 1]
                            var hi2 = high.indices[best_f * 3 + 2]
                            for c in range(4):
                                var col_f = (
                                    Float32(high.colors[hi0 * 4 + c]) * bw
                                    + Float32(high.colors[hi1 * 4 + c]) * best_u
                                    + Float32(high.colors[hi2 * 4 + c]) * best_v
                                )
                                out.albedo_rgba[tidx * 4 + c] = _clamp_u8(col_f)
                        else:
                            out.albedo_rgba[tidx * 4] = UInt8((high.base_color >> UInt32(16)) & UInt32(0xFF))
                            out.albedo_rgba[tidx * 4 + 1] = UInt8((high.base_color >> UInt32(8)) & UInt32(0xFF))
                            out.albedo_rgba[tidx * 4 + 2] = UInt8(high.base_color & UInt32(0xFF))
                            out.albedo_rgba[tidx * 4 + 3] = UInt8(255)

                if cfg.bake_ao:
                    var hb = _hemi_basis(surf_n)
                    var ao_orig = surf_p + surf_n * Float32(0.002)
                    var occ = 0
                    for s in range(n_ao):
                        var d_ts = ao_dirs[s]
                        var d_ws = (hb[0] * d_ts.x + hb[1] * d_ts.y + surf_n * d_ts.z).normalized()
                        if grid.ray_occluded(
                            ao_orig, d_ws, cfg.ao_radius, hp0, hp1, hp2, hbmin, hbmax, tri_stamp, stamp
                        ):
                            occ += 1
                    var vis = Float32(1.0) - Float32(occ) / Float32(n_ao)
                    var ao_u8 = _clamp_u8(vis * Float32(255.0))
                    out.ao_rgba[tidx * 4] = ao_u8
                    out.ao_rgba[tidx * 4 + 1] = ao_u8
                    out.ao_rgba[tidx * 4 + 2] = ao_u8
                    out.ao_rgba[tidx * 4 + 3] = UInt8(255)

    if cfg.pad_px > 0:
        if cfg.bake_albedo:
            _dilate_rgba(out.albedo_rgba, mask, sz, sz, cfg.pad_px)
        if cfg.bake_normal:
            _dilate_rgba(out.normal_rgba, mask, sz, sz, cfg.pad_px)
        if cfg.bake_ao:
            _dilate_rgba(out.ao_rgba, mask, sz, sz, cfg.pad_px)

    return out^


# ---------------------------------------------------------------------------
# 4. BVH-Accelerated Curvature, Thickness & Packed ORM Baking
# ---------------------------------------------------------------------------


struct _BakeBvhNode(Copyable, ImplicitlyCopyable, Movable):
    var bmin: Vec3
    var bmax: Vec3
    var left: Int
    var right: Int
    var first: Int
    var count: Int

    def __init__(out self):
        self.bmin = Vec3()
        self.bmax = Vec3()
        self.left = -1
        self.right = -1
        self.first = 0
        self.count = 0


struct _BakeBvh(Movable):
    var nodes: List[_BakeBvhNode]
    var order: List[Int]

    def __init__(out self):
        self.nodes = List[_BakeBvhNode]()
        self.order = List[Int]()

    def build(mut self, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3]):
        var n = len(p0)
        self.nodes = List[_BakeBvhNode](capacity=max(1, n * 2))
        self.order = List[Int](capacity=n)
        for i in range(n):
            self.order.append(i)
        if n > 0:
            _ = self._build(0, n, p0, p1, p2, 0)

    def _build(mut self, s: Int, e: Int, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3], depth: Int) -> Int:
        var idx = len(self.nodes)
        var nd = _BakeBvhNode()
        var ti0 = self.order[s]
        var bmin = p0[ti0]; var bmax = p0[ti0]
        var cmin = (p0[ti0] + p1[ti0] + p2[ti0]) * Float32(0.33333334)
        var cmax = cmin
        for k in range(s, e):
            var ti = self.order[k]
            var a = p0[ti]; var b = p1[ti]; var c = p2[ti]
            bmin = Vec3(min(bmin.x, min(a.x, min(b.x, c.x))), min(bmin.y, min(a.y, min(b.y, c.y))), min(bmin.z, min(a.z, min(b.z, c.z))))
            bmax = Vec3(max(bmax.x, max(a.x, max(b.x, c.x))), max(bmax.y, max(a.y, max(b.y, c.y))), max(bmax.z, max(a.z, max(b.z, c.z))))
            var cc = (a + b + c) * Float32(0.33333334)
            cmin = Vec3(min(cmin.x, cc.x), min(cmin.y, cc.y), min(cmin.z, cc.z))
            cmax = Vec3(max(cmax.x, cc.x), max(cmax.y, cc.y), max(cmax.z, cc.z))
        nd.bmin = bmin; nd.bmax = bmax
        var cnt = e - s
        if cnt <= 4 or depth >= 24:
            nd.first = s; nd.count = cnt
            self.nodes.append(nd)
            return idx
        var ext = cmax - cmin
        var axis = 0
        if ext.y >= ext.x and ext.y >= ext.z:
            axis = 1
        elif ext.z >= ext.x and ext.z >= ext.y:
            axis = 2
        var split = (cmin.x + cmax.x) * Float32(0.5) if axis == 0 else ((cmin.y + cmax.y) * Float32(0.5) if axis == 1 else (cmin.z + cmax.z) * Float32(0.5))
        var mid = s
        for k in range(s, e):
            var ti = self.order[k]
            var cc = (p0[ti] + p1[ti] + p2[ti]) * Float32(0.33333334)
            var v = cc.x if axis == 0 else (cc.y if axis == 1 else cc.z)
            if v < split:
                var tmp = self.order[mid]; self.order[mid] = ti; self.order[k] = tmp
                mid += 1
        if mid == s or mid == e:
            mid = s + cnt // 2
        self.nodes.append(nd)
        var l = self._build(s, mid, p0, p1, p2, depth + 1)
        var r = self._build(mid, e, p0, p1, p2, depth + 1)
        self.nodes[idx].left = l
        self.nodes[idx].right = r
        return idx

    def trace_closest(self, orig: Vec3, dir: Vec3, max_t: Float32, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3]) -> Float32:
        """Returns closest ray-hit distance in `(0, max_t]`, or `max_t` on miss."""
        if len(self.nodes) == 0:
            return max_t
        var inv = Vec3(
            Float32(1.0) / dir.x if abs(dir.x) > Float32(1.0e-8) else Float32(1.0e18),
            Float32(1.0) / dir.y if abs(dir.y) > Float32(1.0e-8) else Float32(1.0e18),
            Float32(1.0) / dir.z if abs(dir.z) > Float32(1.0e-8) else Float32(1.0e18),
        )
        var best_t = max_t
        var stack = List[Int](capacity=64)
        stack.append(0)
        while len(stack) > 0:
            var ni = stack.pop()
            var nd = self.nodes[ni]
            var t0x = (nd.bmin.x - orig.x) * inv.x; var t1x = (nd.bmax.x - orig.x) * inv.x
            var tmin = min(t0x, t1x); var tmax = max(t0x, t1x)
            var t0y = (nd.bmin.y - orig.y) * inv.y; var t1y = (nd.bmax.y - orig.y) * inv.y
            tmin = max(tmin, min(t0y, t1y)); tmax = min(tmax, max(t0y, t1y))
            var t0z = (nd.bmin.z - orig.z) * inv.z; var t1z = (nd.bmax.z - orig.z) * inv.z
            tmin = max(tmin, min(t0z, t1z)); tmax = min(tmax, max(t0z, t1z))
            if tmax < max(Float32(0.0), tmin) or tmin > best_t:
                continue
            if nd.count > 0:
                for k in range(nd.first, nd.first + nd.count):
                    var ti = self.order[k]
                    var e1 = p1[ti] - p0[ti]
                    var e2 = p2[ti] - p0[ti]
                    var h = dir.cross(e2)
                    var a = e1.dot(h)
                    if abs(a) < Float32(1.0e-7):
                        continue
                    var f = Float32(1.0) / a
                    var s = orig - p0[ti]
                    var u = f * s.dot(h)
                    if u < Float32(0.0) or u > Float32(1.0):
                        continue
                    var q = s.cross(e1)
                    var v = f * dir.dot(q)
                    if v < Float32(0.0) or u + v > Float32(1.0):
                        continue
                    var t = f * e2.dot(q)
                    if t > Float32(1.0e-3) and t < best_t:
                        best_t = t
            else:
                if nd.left >= 0:
                    stack.append(nd.left)
                if nd.right >= 0:
                    stack.append(nd.right)
        return best_t


struct BakedPbrExtras(Copyable, Movable):
    """BVH-baked curvature, subsurface thickness, and packed ORM (R=AO, G=Roughness, B=Metallic)."""

    var resolution: Int
    var curvature_rgba: List[UInt8]
    var thickness_rgba: List[UInt8]
    var orm_rgba: List[UInt8]
    var texels_baked: Int

    def __init__(out self, resolution: Int = 64):
        self.resolution = resolution
        var n = resolution * resolution * 4
        self.curvature_rgba = List[UInt8](length=n, fill=UInt8(128))
        self.thickness_rgba = List[UInt8](length=n, fill=UInt8(255))
        self.orm_rgba = List[UInt8](length=n, fill=UInt8(255))
        self.texels_baked = 0


def bake_curvature_orm_thickness_bvh(
    mesh: NativeMesh,
    resolution: Int = 64,
    max_ray_dist: Float32 = Float32(1.0),
) -> BakedPbrExtras:
    """BVH-accelerated curvature, interior raycast thickness, and packed ORM baking."""
    var sz = max(8, resolution)
    var out = BakedPbrExtras(sz)
    var vc = mesh.vertex_count()
    var fc = len(mesh.indices) // 3
    if vc < 3 or fc == 0 or len(mesh.texcoords) < vc * 2:
        return out^

    var p0 = List[Vec3](capacity=fc)
    var p1 = List[Vec3](capacity=fc)
    var p2 = List[Vec3](capacity=fc)
    var f_norms = List[Vec3](capacity=fc)
    var v_norms = List[Vec3](length=vc, fill=Vec3(0.0, 0.0, 0.0))

    for f in range(fc):
        var i0 = mesh.indices[f * 3]; var i1 = mesh.indices[f * 3 + 1]; var i2 = mesh.indices[f * 3 + 2]
        var a = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var b = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var c = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        p0.append(a); p1.append(b); p2.append(c)
        var cr = (b - a).cross(c - a)
        var fn_v = cr.normalized() if cr.length_squared() > Float32(1.0e-12) else Vec3(0.0, 1.0, 0.0)
        f_norms.append(fn_v)
        v_norms[i0] = v_norms[i0] + cr
        v_norms[i1] = v_norms[i1] + cr
        v_norms[i2] = v_norms[i2] + cr

    for v in range(vc):
        v_norms[v] = v_norms[v].normalized() if v_norms[v].length_squared() > Float32(1.0e-12) else Vec3(0.0, 1.0, 0.0)

    # Compute per-vertex mean curvature proxy from normal divergence against adjacent faces
    var v_curv = List[Float32](length=vc, fill=Float32(0.0))
    var v_deg = List[Int](length=vc, fill=0)
    for f in range(fc):
        var fn_v = f_norms[f]
        var fc_c = (p0[f] + p1[f] + p2[f]) * Float32(0.33333334)
        for k in range(3):
            var vi = mesh.indices[f * 3 + k]
            var vp = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
            var sign_c = Float32(1.0) if (vp - fc_c).dot(v_norms[vi]) >= Float32(0.0) else Float32(-1.0)
            var ang = max(Float32(0.0), Float32(1.0) - v_norms[vi].dot(fn_v))
            v_curv[vi] += sign_c * sqrt(ang)
            v_deg[vi] += 1
    for v in range(vc):
        if v_deg[v] > 0:
            v_curv[v] /= Float32(v_deg[v])

    var bvh = _BakeBvh()
    bvh.build(p0, p1, p2)
    var r_base = max(Float32(0.05), min(Float32(1.0), mesh.roughness))
    var m_base = max(Float32(0.0), min(Float32(1.0), mesh.metallic))

    for f in range(fc):
        var i0 = mesh.indices[f * 3]; var i1 = mesh.indices[f * 3 + 1]; var i2 = mesh.indices[f * 3 + 2]
        var u0 = Vec2(mesh.texcoords[i0 * 2] * Float32(sz), mesh.texcoords[i0 * 2 + 1] * Float32(sz))
        var u1 = Vec2(mesh.texcoords[i1 * 2] * Float32(sz), mesh.texcoords[i1 * 2 + 1] * Float32(sz))
        var u2 = Vec2(mesh.texcoords[i2 * 2] * Float32(sz), mesh.texcoords[i2 * 2 + 1] * Float32(sz))
        var min_x = max(0, Int(floor(min(u0.x, min(u1.x, u2.x)))))
        var max_x = min(sz - 1, Int(floor(max(u0.x, max(u1.x, u2.x)))) + 1)
        var min_y = max(0, Int(floor(min(u0.y, min(u1.y, u2.y)))))
        var max_y = min(sz - 1, Int(floor(max(u0.y, max(u1.y, u2.y)))) + 1)
        var denom = (u1.y - u2.y) * (u0.x - u2.x) + (u2.x - u1.x) * (u0.y - u2.y)
        if abs(denom) < Float32(1.0e-6):
            continue
        var inv_d = Float32(1.0) / denom
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                var px = Float32(x) + Float32(0.5)
                var py = Float32(y) + Float32(0.5)
                var w0 = ((u1.y - u2.y) * (px - u2.x) + (u2.x - u1.x) * (py - u2.y)) * inv_d
                var w1 = ((u2.y - u0.y) * (px - u2.x) + (u0.x - u2.x) * (py - u2.y)) * inv_d
                var w2 = Float32(1.0) - w0 - w1
                if w0 < Float32(-1.0e-3) or w1 < Float32(-1.0e-3) or w2 < Float32(-1.0e-3):
                    continue
                var pos_w = p0[f] * w0 + p1[f] * w1 + p2[f] * w2
                var nrm_w = (v_norms[i0] * w0 + v_norms[i1] * w1 + v_norms[i2] * w2).normalized()
                var curv = v_curv[i0] * w0 + v_curv[i1] * w1 + v_curv[i2] * w2
                var curv_u8 = _clamp_u8((curv * Float32(0.5) + Float32(0.5)) * Float32(255.0))
                # Trace inverted normal ray through BVH for local thickness
                var thick_d = bvh.trace_closest(pos_w - nrm_w * Float32(2.0e-3), -nrm_w, max_ray_dist, p0, p1, p2)
                var thick_norm = min(Float32(1.0), thick_d / max(Float32(1.0e-4), max_ray_dist))
                var thick_u8 = _clamp_u8(thick_norm * Float32(255.0))
                # Trace outward normal ray for simple cavity AO
                var ao_d = bvh.trace_closest(pos_w + nrm_w * Float32(2.0e-3), nrm_w, max_ray_dist * Float32(0.5), p0, p1, p2)
                var ao_norm = min(Float32(1.0), ao_d / max(Float32(1.0e-4), max_ray_dist * Float32(0.5)))
                var tidx = (y * sz + x) * 4
                out.curvature_rgba[tidx] = curv_u8
                out.curvature_rgba[tidx + 1] = curv_u8
                out.curvature_rgba[tidx + 2] = curv_u8
                out.curvature_rgba[tidx + 3] = UInt8(255)
                out.thickness_rgba[tidx] = thick_u8
                out.thickness_rgba[tidx + 1] = thick_u8
                out.thickness_rgba[tidx + 2] = thick_u8
                out.thickness_rgba[tidx + 3] = UInt8(255)
                out.orm_rgba[tidx] = _clamp_u8(ao_norm * Float32(255.0))
                out.orm_rgba[tidx + 1] = _clamp_u8(r_base * Float32(255.0))
                out.orm_rgba[tidx + 2] = _clamp_u8(m_base * Float32(255.0))
                out.orm_rgba[tidx + 3] = UInt8(255)
                out.texels_baked += 1
    return out^
