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
from flint.assets.model import NativeMesh, NativeTexture
from flint.core.detsort import MinHeap, f64_to_sortable_u64
from flint.core.jobs import JobPool, default_worker_count, run_parallel_ctx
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
    var crease_angle_deg: Float32

    def __init__(
        out self,
        target_faces: Int = 0,
        ratio: Float32 = 0.5,
        joint_protect: Float32 = 4.0,
        boundary_weight: Float32 = 8.0,
        uv_seam_weight: Float32 = 2.0,
        preserve_skin: Bool = True,
        max_error: Float64 = 1.0e9,
        crease_angle_deg: Float32 = Float32(45.0),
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
        self.crease_angle_deg = crease_angle_deg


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


def _recompute_crease_normals(mut mesh: NativeMesh, crease_angle_deg: Float32):
    """Recomputes area-weighted vertex normals while splitting hard crease edges beyond `crease_angle_deg`,
    preserving `texcoords`, `texcoords1`, `tangents`, `colors`, `ao`, `joints`, and `weights`."""
    var vc = len(mesh.positions) // 3
    var fc = len(mesh.indices) // 3
    if vc == 0 or fc == 0:
        return
    if crease_angle_deg >= Float32(179.9):
        _recompute_smooth_normals(mesh)
        return

    var cos_thresh = cos(max(Float32(0.0), min(Float32(180.0), crease_angle_deg)) * Float32(0.01745329252))
    var face_n = List[Vec3](capacity=fc)
    var face_w = List[Vec3](capacity=fc)
    var v_faces = List[List[Int]](capacity=vc)
    for _ in range(vc):
        v_faces.append(List[Int]())
    for f in range(fc):
        var i0 = mesh.indices[f * 3]
        var i1 = mesh.indices[f * 3 + 1]
        var i2 = mesh.indices[f * 3 + 2]
        var cr = (_pos_of(mesh, i1) - _pos_of(mesh, i0)).cross(_pos_of(mesh, i2) - _pos_of(mesh, i0))
        face_w.append(cr)
        var l = cr.length()
        face_n.append(cr * (Float32(1.0) / l) if l > Float32(1.0e-9) else Vec3(0.0, 1.0, 0.0))
        v_faces[i0].append(f)
        v_faces[i1].append(f)
        v_faces[i2].append(f)

    # Check if any vertex actually has a hard crease; if not, keep vertex count unchanged.
    var any_crease = False
    for v in range(vc):
        ref vf = v_faces[v]
        if len(vf) <= 1:
            continue
        var n0 = face_n[vf[0]]
        for k in range(1, len(vf)):
            if n0.dot(face_n[vf[k]]) < cos_thresh:
                any_crease = True
                break
        if any_crease:
            break
    if not any_crease:
        _recompute_smooth_normals(mesh)
        return

    var has_uv0 = len(mesh.texcoords) >= vc * 2
    var has_uv1 = len(mesh.texcoords1) >= vc * 2
    var has_tan = len(mesh.tangents) >= vc * 4
    var has_col = len(mesh.colors) >= vc * 4
    var has_ao = len(mesh.ao) >= vc
    var has_skin = len(mesh.joints) >= vc * 4 and len(mesh.weights) >= vc * 4

    var new_pos = List[Float32](capacity=vc * 3)
    var new_nrm = List[Float32](capacity=vc * 3)
    var new_tan = List[Float32](capacity=vc * 4 if has_tan else 0)
    var new_uv0 = List[Float32](capacity=vc * 2 if has_uv0 else 0)
    var new_uv1 = List[Float32](capacity=vc * 2 if has_uv1 else 0)
    var new_col = List[UInt8](capacity=vc * 4 if has_col else 0)
    var new_ao = List[UInt8](capacity=vc if has_ao else 0)
    var new_jnt = List[UInt16](capacity=vc * 4 if has_skin else 0)
    var new_wgt = List[Float32](capacity=vc * 4 if has_skin else 0)
    var new_idx = mesh.indices.copy()

    # For each original vertex, group incident faces into smooth fans separated by creases
    for v in range(vc):
        ref vf = v_faces[v]
        var nf = len(vf)
        if nf == 0:
            continue
        var assigned = List[Int](length=nf, fill=-1)
        var n_groups = 0
        var group_norms = List[Vec3]()
        for seed in range(nf):
            if assigned[seed] >= 0:
                continue
            var gid = n_groups
            n_groups += 1
            assigned[seed] = gid
            var acc = face_w[vf[seed]]
            var seed_n = face_n[vf[seed]]
            for other in range(seed + 1, nf):
                if assigned[other] < 0 and seed_n.dot(face_n[vf[other]]) >= cos_thresh:
                    assigned[other] = gid
                    acc = acc + face_w[vf[other]]
            var al = acc.length()
            group_norms.append(acc * (Float32(1.0) / al) if al > Float32(1.0e-9) else seed_n)

        var group_vid = List[Int](capacity=n_groups)
        for gid in range(n_groups):
            var nid = len(new_pos) // 3
            group_vid.append(nid)
            var gn = group_norms[gid]
            new_pos.append(mesh.positions[v * 3]); new_pos.append(mesh.positions[v * 3 + 1]); new_pos.append(mesh.positions[v * 3 + 2])
            new_nrm.append(gn.x); new_nrm.append(gn.y); new_nrm.append(gn.z)
            if has_tan:
                var t_raw = Vec3(mesh.tangents[v * 4], mesh.tangents[v * 4 + 1], mesh.tangents[v * 4 + 2])
                var t_orth = t_raw - gn * gn.dot(t_raw)
                var tl = t_orth.length()
                var t_fin = t_orth * (Float32(1.0) / tl) if tl > Float32(1.0e-6) else _hemi_basis(gn)[0]
                new_tan.append(t_fin.x); new_tan.append(t_fin.y); new_tan.append(t_fin.z); new_tan.append(mesh.tangents[v * 4 + 3])
            if has_uv0:
                new_uv0.append(mesh.texcoords[v * 2]); new_uv0.append(mesh.texcoords[v * 2 + 1])
            if has_uv1:
                new_uv1.append(mesh.texcoords1[v * 2]); new_uv1.append(mesh.texcoords1[v * 2 + 1])
            if has_col:
                for c in range(4):
                    new_col.append(mesh.colors[v * 4 + c])
            if has_ao:
                new_ao.append(mesh.ao[v])
            if has_skin:
                for j in range(4):
                    new_jnt.append(mesh.joints[v * 4 + j])
                    new_wgt.append(mesh.weights[v * 4 + j])

        for fi in range(nf):
            var f = vf[fi]
            var nid = group_vid[assigned[fi]]
            for k in range(3):
                if mesh.indices[f * 3 + k] == v:
                    new_idx[f * 3 + k] = nid

    mesh.positions = new_pos^
    mesh.normals = new_nrm^
    if has_tan:
        mesh.tangents = new_tan^
    if has_uv0:
        mesh.texcoords = new_uv0^
    if has_uv1:
        mesh.texcoords1 = new_uv1^
    if has_col:
        mesh.colors = new_col^
    if has_ao:
        mesh.ao = new_ao^
    if has_skin:
        mesh.joints = new_jnt^
        mesh.weights = new_wgt^
    mesh.indices = new_idx^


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
    var has_uv1 = len(src.texcoords1) >= vc * 2
    var uv1s = List[Vec2](capacity=vc if has_uv1 else 0)
    if has_uv1:
        for v in range(vc):
            uv1s.append(Vec2(src.texcoords1[v * 2], src.texcoords1[v * 2 + 1]))
    var has_tan = len(src.tangents) >= vc * 4
    var tangs = src.tangents.copy() if has_tan else List[Float32]()
    var has_ao = len(src.ao) >= vc
    var aos = src.ao.copy() if has_ao else List[UInt8]()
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
    var heap = MinHeap[UInt64, _QemEdgeCand](fc * 3)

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
            heap.push(f64_to_sortable_u64(cost), _QemEdgeCand(cost, raw_err, u, v, 0, 0, cand_p))

    var max_iters = max(1, (fc - target) * 6 + 64)
    var iters_used = 0
    while active_faces > target and len(heap) > 0 and iters_used < max_iters:
        iters_used += 1
        var top = heap.pop().value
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
        if has_uv1:
            uv1s[best_u] = uv1s[best_u] * (Float32(1.0) - alpha) + uv1s[best_v] * alpha
        if has_tan:
            var tx = tangs[best_u * 4] * (Float32(1.0) - alpha) + tangs[best_v * 4] * alpha
            var ty = tangs[best_u * 4 + 1] * (Float32(1.0) - alpha) + tangs[best_v * 4 + 1] * alpha
            var tz = tangs[best_u * 4 + 2] * (Float32(1.0) - alpha) + tangs[best_v * 4 + 2] * alpha
            var tl = sqrt(tx * tx + ty * ty + tz * tz)
            if tl > Float32(1.0e-6):
                tangs[best_u * 4] = tx / tl
                tangs[best_u * 4 + 1] = ty / tl
                tangs[best_u * 4 + 2] = tz / tl
        if has_ao:
            var a0 = Float32(aos[best_u])
            var a1 = Float32(aos[best_v])
            aos[best_u] = UInt8(max(0, min(255, Int(a0 * (Float32(1.0) - alpha) + a1 * alpha + Float32(0.5)))))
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
            heap.push(
                f64_to_sortable_u64(cost),
                _QemEdgeCand(cost, raw_err, u, v, vert_epoch[u], vert_epoch[v], cand_p),
            )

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
    out.transmission_factor = src.transmission_factor
    out.ior = src.ior
    out.volume_thickness = src.volume_thickness
    out.volume_attenuation_distance = src.volume_attenuation_distance
    out.volume_attenuation_color = src.volume_attenuation_color
    out.unlit = src.unlit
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
                if has_uv1:
                    out.texcoords1.append(uv1s[vi].x)
                    out.texcoords1.append(uv1s[vi].y)
                if has_tan:
                    for tq in range(4):
                        out.tangents.append(tangs[vi * 4 + tq])
                if has_ao:
                    out.ao.append(aos[vi])
                if has_col:
                    for c in range(4):
                        out.colors.append(cols[vi * 4 + c])
                if has_skin:
                    for j in range(4):
                        out.joints.append(joints[vi * 4 + j])
                        out.weights.append(weights[vi * 4 + j])
            out.indices.append(remap[vi])

    _recompute_crease_normals(out, cfg.crease_angle_deg)
    # Automatically compute/recompute MikkT-style per-vertex tangents (`[tx, ty, tz, handedness]`)
    # after retopology & crease normal generation (`#069`).
    compute_mikkt_tangents(out)
    res.output_faces = len(out.indices) // 3
    res.stats = inspect_mesh_topology(out)
    res.mesh = out^
    return res^


def compute_mikkt_tangents(mut mesh: NativeMesh):
    """Computes MikkT-style per-vertex tangent vectors (`4 * vc` floats: `[tx, ty, tz, w]`, `w in {-1, +1}`)
    using area/angle-weighted UV derivative accumulation, Gram-Schmidt orthonormalization against
    each vertex normal, and exact bitangent handedness (`#069`)."""
    var vc = mesh.vertex_count()
    var nt = len(mesh.indices) // 3
    if vc <= 0 or len(mesh.normals) < vc * 3:
        return
    var has_uv = len(mesh.texcoords) >= vc * 2
    var tan_acc = List[Vec3](length=vc, fill=Vec3(0.0, 0.0, 0.0))
    var bitan_acc = List[Vec3](length=vc, fill=Vec3(0.0, 0.0, 0.0))
    if has_uv and nt > 0:
        for t in range(nt):
            var i0 = mesh.indices[t * 3]
            var i1 = mesh.indices[t * 3 + 1]
            var i2 = mesh.indices[t * 3 + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
                continue
            var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
            var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
            var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
            var e1 = p1 - p0
            var e2 = p2 - p0
            var u0 = mesh.texcoords[i0 * 2]
            var v0 = mesh.texcoords[i0 * 2 + 1]
            var du1 = mesh.texcoords[i1 * 2] - u0
            var dv1 = mesh.texcoords[i1 * 2 + 1] - v0
            var du2 = mesh.texcoords[i2 * 2] - u0
            var dv2 = mesh.texcoords[i2 * 2 + 1] - v0
            var det = du1 * dv2 - du2 * dv1
            if abs(det) <= Float32(1.0e-12):
                continue
            var inv_det = Float32(1.0) / det
            var sdir = (e1 * dv2 - e2 * dv1) * inv_det
            var tdir = (e2 * du1 - e1 * du2) * inv_det
            var tri_w = e1.cross(e2).length()
            if tri_w <= Float32(1.0e-12):
                continue
            var sw = sdir * tri_w
            var tw = tdir * tri_w
            tan_acc[i0] = tan_acc[i0] + sw
            tan_acc[i1] = tan_acc[i1] + sw
            tan_acc[i2] = tan_acc[i2] + sw
            bitan_acc[i0] = bitan_acc[i0] + tw
            bitan_acc[i1] = bitan_acc[i1] + tw
            bitan_acc[i2] = bitan_acc[i2] + tw

    mesh.tangents = List[Float32](capacity=vc * 4)
    for vi in range(vc):
        var gn = Vec3(mesh.normals[vi * 3], mesh.normals[vi * 3 + 1], mesh.normals[vi * 3 + 2])
        var gn_len = gn.length()
        if gn_len > Float32(1.0e-6):
            gn = gn * (Float32(1.0) / gn_len)
        else:
            gn = Vec3(0.0, 1.0, 0.0)
        var t_raw = tan_acc[vi]
        var t_ortho = t_raw - gn * gn.dot(t_raw)
        var tl = t_ortho.length()
        var tf: Vec3
        var handed: Float32 = Float32(1.0)
        if tl > Float32(1.0e-6):
            tf = t_ortho * (Float32(1.0) / tl)
            var b_raw = bitan_acc[vi]
            if gn.cross(tf).dot(b_raw) < Float32(0.0):
                handed = Float32(-1.0)
        else:
            tf = _hemi_basis(gn)[0]
        mesh.tangents.append(tf.x)
        mesh.tangents.append(tf.y)
        mesh.tangents.append(tf.z)
        mesh.tangents.append(handed)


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
    """Iterative ping-pong buffered 8-neighbor UV gutter dilation eliminating dark mipmap seams
    and directional smear with zero per-pass heap reallocations (#069)."""
    if pad_px <= 0 or w <= 0 or h <= 0:
        return
    var n_px = w * h
    if len(mask) < n_px or len(img) < n_px * 4:
        return
    var src_img = img.copy()
    var dst_img = img.copy()
    var src_mask = mask.copy()
    var dst_mask = mask.copy()
    var prev_filled = List[Int]()
    var cur_filled = List[Int]()

    for _ in range(pad_px):
        # Synchronize pixels filled on the prior pass into `dst_*` so both ping-pong buffers match.
        for fi in range(len(prev_filled)):
            var idx = prev_filled[fi]
            var b4 = idx * 4
            dst_img[b4] = src_img[b4]
            dst_img[b4 + 1] = src_img[b4 + 1]
            dst_img[b4 + 2] = src_img[b4 + 2]
            dst_img[b4 + 3] = src_img[b4 + 3]
            dst_mask[idx] = src_mask[idx]
        cur_filled.clear()

        for y in range(h):
            for x in range(w):
                var idx = y * w + x
                if src_mask[idx] != UInt8(0):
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
                        if src_mask[nidx] != UInt8(0):
                            var nb4 = nidx * 4
                            sr += Int(src_img[nb4])
                            sg += Int(src_img[nb4 + 1])
                            sb += Int(src_img[nb4 + 2])
                            sa += Int(src_img[nb4 + 3])
                            cnt += 1
                if cnt > 0:
                    var b4 = idx * 4
                    dst_img[b4] = UInt8(sr // cnt)
                    dst_img[b4 + 1] = UInt8(sg // cnt)
                    dst_img[b4 + 2] = UInt8(sb // cnt)
                    dst_img[b4 + 3] = UInt8(sa // cnt)
                    dst_mask[idx] = UInt8(1)
                    cur_filled.append(idx)

        if len(cur_filled) == 0:
            break
        swap(src_img, dst_img)
        swap(src_mask, dst_mask)
        swap(prev_filled, cur_filled)

    img = src_img^


def _hemi_basis(n: Vec3) -> Tuple[Vec3, Vec3]:
    var up = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.95) else Vec3(1.0, 0.0, 0.0)
    var t = up.cross(n).normalized()
    var b = n.cross(t).normalized()
    return (t, b)


def _sample_native_texture_bilinear(
    tex: NativeTexture, u: Float32, v: Float32
) -> Tuple[UInt8, UInt8, UInt8, UInt8]:
    """Bilinearly samples an ARGB `NativeTexture` (`0xAARRGGBB`) at wrapped UV `(u, v)`."""
    if tex.width <= 0 or tex.height <= 0 or len(tex.pixels) < tex.width * tex.height:
        return (UInt8(255), UInt8(255), UInt8(255), UInt8(255))
    var uu = u - floor(u)
    var vv = v - floor(v)
    var fx = uu * Float32(tex.width) - Float32(0.5)
    var fy = vv * Float32(tex.height) - Float32(0.5)
    var x0 = Int(floor(fx))
    var y0 = Int(floor(fy))
    var tx = fx - Float32(x0)
    var ty = fy - Float32(y0)
    var ix0 = ((x0 % tex.width) + tex.width) % tex.width
    var iy0 = ((y0 % tex.height) + tex.height) % tex.height
    var ix1 = (ix0 + 1) % tex.width
    var iy1 = (iy0 + 1) % tex.height
    var p00 = tex.pixels[iy0 * tex.width + ix0]
    var p10 = tex.pixels[iy0 * tex.width + ix1]
    var p01 = tex.pixels[iy1 * tex.width + ix0]
    var p11 = tex.pixels[iy1 * tex.width + ix1]
    var w00 = (Float32(1.0) - tx) * (Float32(1.0) - ty)
    var w10 = tx * (Float32(1.0) - ty)
    var w01 = (Float32(1.0) - tx) * ty
    var w11 = tx * ty
    var r = (
        Float32((p00 >> 16) & 0xFF) * w00
        + Float32((p10 >> 16) & 0xFF) * w10
        + Float32((p01 >> 16) & 0xFF) * w01
        + Float32((p11 >> 16) & 0xFF) * w11
    )
    var g = (
        Float32((p00 >> 8) & 0xFF) * w00
        + Float32((p10 >> 8) & 0xFF) * w10
        + Float32((p01 >> 8) & 0xFF) * w01
        + Float32((p11 >> 8) & 0xFF) * w11
    )
    var b = (
        Float32(p00 & 0xFF) * w00
        + Float32(p10 & 0xFF) * w10
        + Float32(p01 & 0xFF) * w01
        + Float32(p11 & 0xFF) * w11
    )
    var a = (
        Float32((p00 >> 24) & 0xFF) * w00
        + Float32((p10 >> 24) & 0xFF) * w10
        + Float32((p01 >> 24) & 0xFF) * w01
        + Float32((p11 >> 24) & 0xFF) * w11
    )
    return (_clamp_u8(r), _clamp_u8(g), _clamp_u8(b), _clamp_u8(a))


@fieldwise_init
struct _BakeMapsStripCtx(Copyable, ImplicitlyCopyable, Movable):
    var high_ptr: Int
    var low_ptr: Int
    var cfg_ptr: Int
    var high_tex_ptr: Int
    var bvh_ptr: Int
    var hp0_ptr: Int
    var hp1_ptr: Int
    var hp2_ptr: Int
    var hn0_ptr: Int
    var hn1_ptr: Int
    var hn2_ptr: Int
    var ao_dirs_ptr: Int
    var strip_tris_ptr: Int
    var mask_ptr: Int
    var out_ptr: Int
    var strip_covered_ptr: Int
    var strip_hits_ptr: Int
    var sz: Int
    var strip_h: Int
    var cage: Float32
    var n_ao: Int
    var low_has_n: Bool
    var low_has_tan: Bool
    var high_has_c: Bool
    var has_high_tex: Bool


def _bake_maps_strip_worker(ctx_addr: Int, strip_idx: Int):
    """Parallel scanline-strip worker for `bake_maps` sharing one immutable `_BakeBvh` (#069)."""
    ref c = Pointer[_BakeMapsStripCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var y0_strip = strip_idx * c.strip_h
    var y1_strip = min(c.sz, y0_strip + c.strip_h)
    if y0_strip >= y1_strip:
        return
    ref high = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=c.high_ptr)[unsafe_offset=0]
    ref low = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=c.low_ptr)[unsafe_offset=0]
    ref high_albedo_tex = Pointer[NativeTexture, ImmutAnyOrigin](unsafe_from_address=c.high_tex_ptr)[unsafe_offset=0]
    ref bvh = Pointer[_BakeBvh, ImmutAnyOrigin](unsafe_from_address=c.bvh_ptr)[unsafe_offset=0]
    ref hp0 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.hp0_ptr)[unsafe_offset=0]
    ref hp1 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.hp1_ptr)[unsafe_offset=0]
    ref hp2 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.hp2_ptr)[unsafe_offset=0]
    ref hn0 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.hn0_ptr)[unsafe_offset=0]
    ref hn1 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.hn1_ptr)[unsafe_offset=0]
    ref hn2 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.hn2_ptr)[unsafe_offset=0]
    ref ao_dirs = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.ao_dirs_ptr)[unsafe_offset=0]
    ref strip_tris = Pointer[List[List[Int]], ImmutAnyOrigin](unsafe_from_address=c.strip_tris_ptr)[unsafe_offset=0][strip_idx]
    var mask_p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=c.mask_ptr)
    ref out = Pointer[BakedMaps, MutAnyOrigin](unsafe_from_address=c.out_ptr)[unsafe_offset=0]
    var normal_p = out.normal_rgba.unsafe_ptr()
    var albedo_p = out.albedo_rgba.unsafe_ptr()
    var ao_p = out.ao_rgba.unsafe_ptr()

    var local_covered = 0
    var local_hits = 0
    var sz = c.sz
    ref cfg = Pointer[BakeConfig, ImmutAnyOrigin](unsafe_from_address=c.cfg_ptr)[unsafe_offset=0]
    var cage = c.cage
    var n_ao = c.n_ao

    for ti in range(len(strip_tris)):
        var f = strip_tris[ti]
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
        var n0 = Vec3(low.normals[i0 * 3], low.normals[i0 * 3 + 1], low.normals[i0 * 3 + 2]).normalized() if c.low_has_n else fn_low
        var n1 = Vec3(low.normals[i1 * 3], low.normals[i1 * 3 + 1], low.normals[i1 * 3 + 2]).normalized() if c.low_has_n else fn_low
        var n2 = Vec3(low.normals[i2 * 3], low.normals[i2 * 3 + 1], low.normals[i2 * 3 + 2]).normalized() if c.low_has_n else fn_low

        var dp1 = p1 - p0
        var dp2 = p2 - p0
        var duv1 = uv1 - uv0
        var duv2 = uv2 - uv0
        var det_uv = duv1.x * duv2.y - duv2.x * duv1.y
        var tri_t: Vec3
        var tri_w = Float32(-1.0) if det_uv < Float32(0.0) else Float32(1.0)
        if abs(det_uv) > Float32(1.0e-7):
            var inv_d = Float32(1.0) / det_uv
            tri_t = ((dp1 * duv2.y - dp2 * duv1.y) * inv_d).normalized()
        else:
            tri_t = _hemi_basis(fn_low)[0]
        var tv0 = Vec3(low.tangents[i0 * 4], low.tangents[i0 * 4 + 1], low.tangents[i0 * 4 + 2]) if c.low_has_tan else tri_t
        var tv1 = Vec3(low.tangents[i1 * 4], low.tangents[i1 * 4 + 1], low.tangents[i1 * 4 + 2]) if c.low_has_tan else tri_t
        var tv2 = Vec3(low.tangents[i2 * 4], low.tangents[i2 * 4 + 1], low.tangents[i2 * 4 + 2]) if c.low_has_tan else tri_t
        var tw0 = low.tangents[i0 * 4 + 3] if c.low_has_tan else tri_w
        var tw1 = low.tangents[i1 * 4 + 3] if c.low_has_tan else tri_w
        var tw2 = low.tangents[i2 * 4 + 3] if c.low_has_tan else tri_w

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
        var min_y = max(y0_strip, Int(floor(min(y0, min(y1, y2)))))
        var max_y = min(y1_strip - 1, Int(floor(max(y0, max(y1, y2)))))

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
                mask_p[unsafe_offset=tidx] = UInt8(1)
                local_covered += 1

                var lp = p0 * w0 + p1 * w1 + p2 * w2
                var ln = (n0 * w0 + n1 * w1 + n2 * w2).normalized()
                var t_interp = (tv0 * w0 + tv1 * w1 + tv2 * w2) if c.low_has_tan else tri_t
                var t_vec = (t_interp - ln * ln.dot(t_interp)).normalized()
                if t_vec.length_squared() < Float32(0.1):
                    t_vec = (tri_t - ln * ln.dot(tri_t)).normalized()
                if t_vec.length_squared() < Float32(0.1):
                    t_vec = _hemi_basis(ln)[0]
                var sign_w = Float32(-1.0) if (tw0 * w0 + tw1 * w1 + tw2 * w2) < Float32(0.0) else Float32(1.0)
                var b_vec = (ln.cross(t_vec) * sign_w).normalized()

                var ray_orig = lp + ln * cage
                var ray_dir = -ln
                var probe = bvh.find_closest_to_cage(ray_orig, ray_dir, cage, hp0, hp1, hp2)
                var best_f = probe[0]
                var best_t = probe[1]
                var best_u = probe[2]
                var best_v = probe[3]

                var surf_p = lp
                var surf_n = ln
                if best_f >= 0:
                    local_hits += 1
                    var bw = Float32(1.0) - best_u - best_v
                    surf_p = ray_orig + ray_dir * best_t
                    surf_n = (hn0[best_f] * bw + hn1[best_f] * best_u + hn2[best_f] * best_v).normalized()

                    if cfg.bake_normal:
                        var nx = surf_n.dot(t_vec)
                        var ny = surf_n.dot(b_vec)
                        var nz = surf_n.dot(ln)
                        var ts = Vec3(nx, ny, nz).normalized()
                        normal_p[unsafe_offset=tidx * 4] = _clamp_u8((ts.x * Float32(0.5) + Float32(0.5)) * Float32(255.0))
                        normal_p[unsafe_offset=tidx * 4 + 1] = _clamp_u8((ts.y * Float32(0.5) + Float32(0.5)) * Float32(255.0))
                        normal_p[unsafe_offset=tidx * 4 + 2] = _clamp_u8((ts.z * Float32(0.5) + Float32(0.5)) * Float32(255.0))
                        normal_p[unsafe_offset=tidx * 4 + 3] = UInt8(255)

                    if cfg.bake_albedo:
                        var hi0 = high.indices[best_f * 3]
                        var hi1 = high.indices[best_f * 3 + 1]
                        var hi2 = high.indices[best_f * 3 + 2]
                        if c.has_high_tex:
                            var hu = (
                                high.texcoords[hi0 * 2] * bw
                                + high.texcoords[hi1 * 2] * best_u
                                + high.texcoords[hi2 * 2] * best_v
                            )
                            var hv = (
                                high.texcoords[hi0 * 2 + 1] * bw
                                + high.texcoords[hi1 * 2 + 1] * best_u
                                + high.texcoords[hi2 * 2 + 1] * best_v
                            )
                            var tex_rgba = _sample_native_texture_bilinear(high_albedo_tex, hu, hv)
                            if c.high_has_c:
                                var vc0 = Float32(high.colors[hi0 * 4]) * bw + Float32(high.colors[hi1 * 4]) * best_u + Float32(high.colors[hi2 * 4]) * best_v
                                var vc1 = Float32(high.colors[hi0 * 4 + 1]) * bw + Float32(high.colors[hi1 * 4 + 1]) * best_u + Float32(high.colors[hi2 * 4 + 1]) * best_v
                                var vc2 = Float32(high.colors[hi0 * 4 + 2]) * bw + Float32(high.colors[hi1 * 4 + 2]) * best_u + Float32(high.colors[hi2 * 4 + 2]) * best_v
                                var vc3 = Float32(high.colors[hi0 * 4 + 3]) * bw + Float32(high.colors[hi1 * 4 + 3]) * best_u + Float32(high.colors[hi2 * 4 + 3]) * best_v
                                albedo_p[unsafe_offset=tidx * 4] = _clamp_u8(Float32(tex_rgba[0]) * vc0 / Float32(255.0))
                                albedo_p[unsafe_offset=tidx * 4 + 1] = _clamp_u8(Float32(tex_rgba[1]) * vc1 / Float32(255.0))
                                albedo_p[unsafe_offset=tidx * 4 + 2] = _clamp_u8(Float32(tex_rgba[2]) * vc2 / Float32(255.0))
                                albedo_p[unsafe_offset=tidx * 4 + 3] = _clamp_u8(Float32(tex_rgba[3]) * vc3 / Float32(255.0))
                            else:
                                albedo_p[unsafe_offset=tidx * 4] = tex_rgba[0]
                                albedo_p[unsafe_offset=tidx * 4 + 1] = tex_rgba[1]
                                albedo_p[unsafe_offset=tidx * 4 + 2] = tex_rgba[2]
                                albedo_p[unsafe_offset=tidx * 4 + 3] = tex_rgba[3]
                        elif c.high_has_c:
                            for ch in range(4):
                                var col_f = (
                                    Float32(high.colors[hi0 * 4 + ch]) * bw
                                    + Float32(high.colors[hi1 * 4 + ch]) * best_u
                                    + Float32(high.colors[hi2 * 4 + ch]) * best_v
                                )
                                albedo_p[unsafe_offset=tidx * 4 + ch] = _clamp_u8(col_f)
                        else:
                            albedo_p[unsafe_offset=tidx * 4] = UInt8((high.base_color >> UInt32(16)) & UInt32(0xFF))
                            albedo_p[unsafe_offset=tidx * 4 + 1] = UInt8((high.base_color >> UInt32(8)) & UInt32(0xFF))
                            albedo_p[unsafe_offset=tidx * 4 + 2] = UInt8(high.base_color & UInt32(0xFF))
                            albedo_p[unsafe_offset=tidx * 4 + 3] = UInt8(255)

                if cfg.bake_ao:
                    var hb = _hemi_basis(surf_n)
                    var ao_orig = surf_p + surf_n * Float32(0.002)
                    var occ = 0
                    for s in range(n_ao):
                        var d_ts = ao_dirs[s]
                        var d_ws = (hb[0] * d_ts.x + hb[1] * d_ts.y + surf_n * d_ts.z).normalized()
                        if bvh.ray_occluded(ao_orig, d_ws, cfg.ao_radius, hp0, hp1, hp2):
                            occ += 1
                    var vis = Float32(1.0) - Float32(occ) / Float32(n_ao)
                    var ao_u8 = _clamp_u8(vis * Float32(255.0))
                    ao_p[unsafe_offset=tidx * 4] = ao_u8
                    ao_p[unsafe_offset=tidx * 4 + 1] = ao_u8
                    ao_p[unsafe_offset=tidx * 4 + 2] = ao_u8
                    ao_p[unsafe_offset=tidx * 4 + 3] = UInt8(255)

    Pointer[Int, MutAnyOrigin](unsafe_from_address=c.strip_covered_ptr)[unsafe_offset=strip_idx] = local_covered
    Pointer[Int, MutAnyOrigin](unsafe_from_address=c.strip_hits_ptr)[unsafe_offset=strip_idx] = local_hits


def bake_maps(high: NativeMesh, low: NativeMesh, cfg: BakeConfig) -> BakedMaps:
    """Bakes tangent-space Normal, Base Color, and raycast AO from `high` onto `low`'s UVs via parallel `_BakeBvh`."""
    var empty_tex = NativeTexture()
    return bake_maps(high, low, cfg, empty_tex)


def bake_maps(
    high: NativeMesh, low: NativeMesh, cfg: BakeConfig, high_albedo_tex: NativeTexture
) -> BakedMaps:
    """Bakes tangent-space Normal, Base Color, and raycast AO over scanline strips via `JobPool`."""
    var sz = max(8, cfg.size)
    var pool = JobPool()
    var started = False
    if sz >= 64 and len(low.indices) // 3 >= 8:
        var n_w = min(8, max(2, default_worker_count()))
        if pool.allocate() and pool.start(n_w):
            started = True
    var res = bake_maps_with_pool(high, low, cfg, high_albedo_tex, pool)
    if started:
        pool.stop()
    return res^


def bake_maps_with_pool(
    high: NativeMesh,
    low: NativeMesh,
    cfg: BakeConfig,
    high_albedo_tex: NativeTexture,
    mut pool: JobPool,
) -> BakedMaps:
    """Parallel scanline-strip ray-cage baker sharing a single immutable `_BakeBvh` across `pool` workers (#069)."""
    var sz = max(8, cfg.size)
    var out = BakedMaps(sz, sz)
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

    var hp0 = List[Vec3](capacity=high_fc)
    var hp1 = List[Vec3](capacity=high_fc)
    var hp2 = List[Vec3](capacity=high_fc)
    var hn0 = List[Vec3](capacity=high_fc)
    var hn1 = List[Vec3](capacity=high_fc)
    var hn2 = List[Vec3](capacity=high_fc)
    var high_vc = len(high.positions) // 3
    var high_has_n = len(high.normals) >= len(high.positions)
    var high_has_c = len(high.colors) >= high_vc * 4
    var high_has_uv = len(high.texcoords) >= high_vc * 2
    var has_high_tex = (
        high_albedo_tex.width > 0
        and high_albedo_tex.height > 0
        and len(high_albedo_tex.pixels) >= high_albedo_tex.width * high_albedo_tex.height
        and high_has_uv
    )

    for f in range(high_fc):
        var i0 = high.indices[f * 3]
        var i1 = high.indices[f * 3 + 1]
        var i2 = high.indices[f * 3 + 2]
        var a = _pos_of(high, i0)
        var b = _pos_of(high, i1)
        var c = _pos_of(high, i2)
        hp0.append(a); hp1.append(b); hp2.append(c)
        var fn_vec = (b - a).cross(c - a).normalized()
        if high_has_n:
            hn0.append(Vec3(high.normals[i0 * 3], high.normals[i0 * 3 + 1], high.normals[i0 * 3 + 2]).normalized())
            hn1.append(Vec3(high.normals[i1 * 3], high.normals[i1 * 3 + 1], high.normals[i1 * 3 + 2]).normalized())
            hn2.append(Vec3(high.normals[i2 * 3], high.normals[i2 * 3 + 1], high.normals[i2 * 3 + 2]).normalized())
        else:
            hn0.append(fn_vec); hn1.append(fn_vec); hn2.append(fn_vec)

    # Single immutable BVH shared read-only across all parallel scanline strips
    var bvh = _BakeBvh()
    bvh.build(hp0, hp1, hp2)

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
    var low_has_tan = len(low.tangents) >= low.vertex_count() * 4
    var cage = max(Float32(0.01), cfg.cage_distance)

    # Partition rows into disjoint horizontal scanline strips and bin overlapping triangles
    var n_strips = min(16, max(1, (sz + 7) // 8))
    var strip_h = (sz + n_strips - 1) // n_strips
    var actual_strips = (sz + strip_h - 1) // strip_h
    var strip_tris = List[List[Int]](capacity=actual_strips)
    for _ in range(actual_strips):
        strip_tris.append(List[Int]())
    for f in range(low_fc):
        var y0 = _uv_of(low, low.indices[f * 3]).y * Float32(sz)
        var y1 = _uv_of(low, low.indices[f * 3 + 1]).y * Float32(sz)
        var y2 = _uv_of(low, low.indices[f * 3 + 2]).y * Float32(sz)
        var min_y = max(0, Int(floor(min(y0, min(y1, y2)))))
        var max_y = min(sz - 1, Int(floor(max(y0, max(y1, y2)))))
        if min_y <= max_y:
            var s0 = min_y // strip_h
            var s1 = min(actual_strips - 1, max_y // strip_h)
            for si in range(s0, s1 + 1):
                strip_tris[si].append(f)

    var strip_covered = List[Int](length=actual_strips, fill=0)
    var strip_hits = List[Int](length=actual_strips, fill=0)
    var ctx = _BakeMapsStripCtx(
        Int(Pointer(to=high)),
        Int(Pointer(to=low)),
        Int(Pointer(to=cfg)),
        Int(Pointer(to=high_albedo_tex)),
        Int(Pointer(to=bvh)),
        Int(Pointer(to=hp0)),
        Int(Pointer(to=hp1)),
        Int(Pointer(to=hp2)),
        Int(Pointer(to=hn0)),
        Int(Pointer(to=hn1)),
        Int(Pointer(to=hn2)),
        Int(Pointer(to=ao_dirs)),
        Int(Pointer(to=strip_tris)),
        Int(mask.unsafe_ptr()),
        Int(Pointer(to=out)),
        Int(strip_covered.unsafe_ptr()),
        Int(strip_hits.unsafe_ptr()),
        sz,
        strip_h,
        cage,
        n_ao,
        low_has_n,
        low_has_tan,
        high_has_c,
        has_high_tex,
    )
    run_parallel_ctx(pool, actual_strips, ctx, _bake_maps_strip_worker)

    # ASAP destructor safety: keep immutable BVH & all source/output buffers alive past parallel barrier
    bvh.keep_alive()
    var _ka0 = len(hp0) + len(hp1) + len(hp2) + len(hn0) + len(hn1) + len(hn2) + len(ao_dirs) + len(strip_tris)
    var _ka1 = Int(mask.unsafe_ptr()) + Int(strip_covered.unsafe_ptr()) + Int(strip_hits.unsafe_ptr())
    _ = _ka0
    _ = _ka1

    for si in range(actual_strips):
        out.covered_texels += strip_covered[si]
        out.hit_texels += strip_hits[si]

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

    @always_inline
    def keep_alive(self):
        var a = Int(self.nodes.unsafe_ptr()) + Int(self.order.unsafe_ptr())
        _ = a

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

    def find_closest_to_cage(
        self,
        orig: Vec3,
        dir: Vec3,
        cage: Float32,
        p0: List[Vec3],
        p1: List[Vec3],
        p2: List[Vec3],
    ) -> Tuple[Int, Float32, Float32, Float32]:
        """Finds the triangle hit in `[0, 2*cage]` minimizing `|t - cage|` via `_BakeBvh`."""
        var max_t = cage * Float32(2.0)
        if len(self.nodes) == 0:
            return (-1, Float32(0.0), Float32(0.0), Float32(0.0))
        var inv = Vec3(
            Float32(1.0) / dir.x if abs(dir.x) > Float32(1.0e-8) else Float32(1.0e18),
            Float32(1.0) / dir.y if abs(dir.y) > Float32(1.0e-8) else Float32(1.0e18),
            Float32(1.0) / dir.z if abs(dir.z) > Float32(1.0e-8) else Float32(1.0e18),
        )
        var best_f = -1
        var best_t = Float32(0.0)
        var best_u = Float32(0.0)
        var best_v = Float32(0.0)
        var best_dist = Float32(1.0e30)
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
            if tmax < Float32(0.0) or tmin > max_t or tmax < tmin:
                continue
            if nd.count > 0:
                for k in range(nd.first, nd.first + nd.count):
                    var ti = self.order[k]
                    var hit = _ray_tri_hit(orig, dir, p0[ti], p1[ti], p2[ti], max_t)
                    if hit[0]:
                        var dist_to_low = abs(hit[1] - cage)
                        if dist_to_low < best_dist:
                            best_dist = dist_to_low
                            best_f = ti
                            best_t = hit[1]
                            best_u = hit[2]
                            best_v = hit[3]
            else:
                if nd.left >= 0:
                    stack.append(nd.left)
                if nd.right >= 0:
                    stack.append(nd.right)
        return (best_f, best_t, best_u, best_v)

    def ray_occluded(
        self,
        orig: Vec3,
        dir: Vec3,
        max_t: Float32,
        p0: List[Vec3],
        p1: List[Vec3],
        p2: List[Vec3],
    ) -> Bool:
        """Any-hit shadow/AO occlusion query through `_BakeBvh`."""
        if len(self.nodes) == 0:
            return False
        var inv = Vec3(
            Float32(1.0) / dir.x if abs(dir.x) > Float32(1.0e-8) else Float32(1.0e18),
            Float32(1.0) / dir.y if abs(dir.y) > Float32(1.0e-8) else Float32(1.0e18),
            Float32(1.0) / dir.z if abs(dir.z) > Float32(1.0e-8) else Float32(1.0e18),
        )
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
            if tmax < max(Float32(0.0), tmin) or tmin > max_t:
                continue
            if nd.count > 0:
                for k in range(nd.first, nd.first + nd.count):
                    var ti = self.order[k]
                    var hit = _ray_tri_hit(orig, dir, p0[ti], p1[ti], p2[ti], max_t)
                    if hit[0]:
                        return True
            else:
                if nd.left >= 0:
                    stack.append(nd.left)
                if nd.right >= 0:
                    stack.append(nd.right)
        return False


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


@fieldwise_init
struct _BakeExtrasStripCtx(Copyable, ImplicitlyCopyable, Movable):
    var mesh_ptr: Int
    var bvh_ptr: Int
    var p0_ptr: Int
    var p1_ptr: Int
    var p2_ptr: Int
    var v_norms_ptr: Int
    var v_curv_ptr: Int
    var strip_tris_ptr: Int
    var mask_ptr: Int
    var out_ptr: Int
    var strip_baked_ptr: Int
    var sz: Int
    var strip_h: Int
    var max_ray_dist: Float32
    var r_base: Float32
    var m_base: Float32


def _bake_extras_strip_worker(ctx_addr: Int, strip_idx: Int):
    """Parallel scanline-strip worker for `bake_curvature_orm_thickness_bvh` sharing one immutable `_BakeBvh`."""
    ref c = Pointer[_BakeExtrasStripCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var y0_strip = strip_idx * c.strip_h
    var y1_strip = min(c.sz, y0_strip + c.strip_h)
    if y0_strip >= y1_strip:
        return
    ref mesh = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=c.mesh_ptr)[unsafe_offset=0]
    ref bvh = Pointer[_BakeBvh, ImmutAnyOrigin](unsafe_from_address=c.bvh_ptr)[unsafe_offset=0]
    ref p0 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.p0_ptr)[unsafe_offset=0]
    ref p1 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.p1_ptr)[unsafe_offset=0]
    ref p2 = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.p2_ptr)[unsafe_offset=0]
    ref v_norms = Pointer[List[Vec3], ImmutAnyOrigin](unsafe_from_address=c.v_norms_ptr)[unsafe_offset=0]
    ref v_curv = Pointer[List[Float32], ImmutAnyOrigin](unsafe_from_address=c.v_curv_ptr)[unsafe_offset=0]
    ref strip_tris = Pointer[List[List[Int]], ImmutAnyOrigin](unsafe_from_address=c.strip_tris_ptr)[unsafe_offset=0][strip_idx]
    var mask_p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=c.mask_ptr)
    ref out = Pointer[BakedPbrExtras, MutAnyOrigin](unsafe_from_address=c.out_ptr)[unsafe_offset=0]
    var curv_p = out.curvature_rgba.unsafe_ptr()
    var thick_p = out.thickness_rgba.unsafe_ptr()
    var orm_p = out.orm_rgba.unsafe_ptr()

    var sz = c.sz
    var max_ray_dist = c.max_ray_dist
    var r_u8 = _clamp_u8(c.r_base * Float32(255.0))
    var m_u8 = _clamp_u8(c.m_base * Float32(255.0))
    var local_baked = 0

    for ti in range(len(strip_tris)):
        var f = strip_tris[ti]
        var i0 = mesh.indices[f * 3]; var i1 = mesh.indices[f * 3 + 1]; var i2 = mesh.indices[f * 3 + 2]
        var u0 = Vec2(mesh.texcoords[i0 * 2] * Float32(sz), mesh.texcoords[i0 * 2 + 1] * Float32(sz))
        var u1 = Vec2(mesh.texcoords[i1 * 2] * Float32(sz), mesh.texcoords[i1 * 2 + 1] * Float32(sz))
        var u2 = Vec2(mesh.texcoords[i2 * 2] * Float32(sz), mesh.texcoords[i2 * 2 + 1] * Float32(sz))
        var min_x = max(0, Int(floor(min(u0.x, min(u1.x, u2.x)))))
        var max_x = min(sz - 1, Int(floor(max(u0.x, max(u1.x, u2.x)))) + 1)
        var min_y = max(y0_strip, Int(floor(min(u0.y, min(u1.y, u2.y)))))
        var max_y = min(y1_strip - 1, Int(floor(max(u0.y, max(u1.y, u2.y)))) + 1)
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
                var thick_d = bvh.trace_closest(pos_w - nrm_w * Float32(2.0e-3), -nrm_w, max_ray_dist, p0, p1, p2)
                var thick_norm = min(Float32(1.0), thick_d / max(Float32(1.0e-4), max_ray_dist))
                var thick_u8 = _clamp_u8(thick_norm * Float32(255.0))
                var ao_d = bvh.trace_closest(pos_w + nrm_w * Float32(2.0e-3), nrm_w, max_ray_dist * Float32(0.5), p0, p1, p2)
                var ao_norm = min(Float32(1.0), ao_d / max(Float32(1.0e-4), max_ray_dist * Float32(0.5)))
                var pix = y * sz + x
                mask_p[unsafe_offset=pix] = UInt8(1)
                var tidx = pix * 4
                curv_p[unsafe_offset=tidx] = curv_u8
                curv_p[unsafe_offset=tidx + 1] = curv_u8
                curv_p[unsafe_offset=tidx + 2] = curv_u8
                curv_p[unsafe_offset=tidx + 3] = UInt8(255)
                thick_p[unsafe_offset=tidx] = thick_u8
                thick_p[unsafe_offset=tidx + 1] = thick_u8
                thick_p[unsafe_offset=tidx + 2] = thick_u8
                thick_p[unsafe_offset=tidx + 3] = UInt8(255)
                orm_p[unsafe_offset=tidx] = _clamp_u8(ao_norm * Float32(255.0))
                orm_p[unsafe_offset=tidx + 1] = r_u8
                orm_p[unsafe_offset=tidx + 2] = m_u8
                orm_p[unsafe_offset=tidx + 3] = UInt8(255)
                local_baked += 1
    Pointer[Int, MutAnyOrigin](unsafe_from_address=c.strip_baked_ptr)[unsafe_offset=strip_idx] = local_baked


def bake_curvature_orm_thickness_bvh(
    mesh: NativeMesh,
    resolution: Int = 64,
    max_ray_dist: Float32 = Float32(1.0),
    pad_px: Int = 4,
) -> BakedPbrExtras:
    """BVH-accelerated parallel curvature, interior raycast thickness, and packed ORM baking (#069)."""
    var sz = max(8, resolution)
    var pool = JobPool()
    var started = False
    if sz >= 64 and len(mesh.indices) // 3 >= 8:
        var n_w = min(8, max(2, default_worker_count()))
        if pool.allocate() and pool.start(n_w):
            started = True
    var res = bake_curvature_orm_thickness_bvh_with_pool(mesh, pool, resolution, max_ray_dist, pad_px)
    if started:
        pool.stop()
    return res^


def bake_curvature_orm_thickness_bvh_with_pool(
    mesh: NativeMesh,
    mut pool: JobPool,
    resolution: Int = 64,
    max_ray_dist: Float32 = Float32(1.0),
    pad_px: Int = 4,
) -> BakedPbrExtras:
    """Parallel scanline-strip curvature, thickness, and ORM baker sharing a single immutable `_BakeBvh` (#069)."""
    var sz = max(8, resolution)
    var out = BakedPbrExtras(sz)
    var vc = mesh.vertex_count()
    var fc = len(mesh.indices) // 3
    if vc < 3 or fc == 0 or len(mesh.texcoords) < vc * 2:
        return out^

    var mask = List[UInt8](length=sz * sz, fill=UInt8(0))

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

    var n_strips = min(16, max(1, (sz + 7) // 8))
    var strip_h = (sz + n_strips - 1) // n_strips
    var actual_strips = (sz + strip_h - 1) // strip_h
    var strip_tris = List[List[Int]](capacity=actual_strips)
    for _ in range(actual_strips):
        strip_tris.append(List[Int]())
    for f in range(fc):
        var i0 = mesh.indices[f * 3]; var i1 = mesh.indices[f * 3 + 1]; var i2 = mesh.indices[f * 3 + 2]
        var y0 = mesh.texcoords[i0 * 2 + 1] * Float32(sz)
        var y1 = mesh.texcoords[i1 * 2 + 1] * Float32(sz)
        var y2 = mesh.texcoords[i2 * 2 + 1] * Float32(sz)
        var min_y = max(0, Int(floor(min(y0, min(y1, y2)))))
        var max_y = min(sz - 1, Int(floor(max(y0, max(y1, y2)))) + 1)
        if min_y <= max_y:
            var s0 = min_y // strip_h
            var s1 = min(actual_strips - 1, max_y // strip_h)
            for si in range(s0, s1 + 1):
                strip_tris[si].append(f)

    var strip_baked = List[Int](length=actual_strips, fill=0)
    var ctx = _BakeExtrasStripCtx(
        Int(Pointer(to=mesh)),
        Int(Pointer(to=bvh)),
        Int(Pointer(to=p0)),
        Int(Pointer(to=p1)),
        Int(Pointer(to=p2)),
        Int(Pointer(to=v_norms)),
        Int(Pointer(to=v_curv)),
        Int(Pointer(to=strip_tris)),
        Int(mask.unsafe_ptr()),
        Int(Pointer(to=out)),
        Int(strip_baked.unsafe_ptr()),
        sz,
        strip_h,
        max_ray_dist,
        r_base,
        m_base,
    )
    run_parallel_ctx(pool, actual_strips, ctx, _bake_extras_strip_worker)

    bvh.keep_alive()
    var _ka0 = len(p0) + len(p1) + len(p2) + len(v_norms) + len(v_curv) + len(strip_tris)
    var _ka1 = Int(mask.unsafe_ptr()) + Int(strip_baked.unsafe_ptr())
    _ = _ka0
    _ = _ka1

    for si in range(actual_strips):
        out.texels_baked += strip_baked[si]
    if pad_px > 0:
        _dilate_rgba(out.curvature_rgba, mask, sz, sz, pad_px)
        _dilate_rgba(out.thickness_rgba, mask, sz, sz, pad_px)
        _dilate_rgba(out.orm_rgba, mask, sz, sz, pad_px)
    return out^
