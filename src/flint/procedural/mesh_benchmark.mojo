"""3D Shape & Appearance Reference Benchmark Scorer (`flint.procedural.mesh_benchmark`).

Implements a Pure-Mojo `blip3d-test200`-style quantitative 3D evaluation suite:
  - Area-weighted uniform triangle surface point sampling (`positions` + `normals`)
  - Canonical `[-0.5, 0.5]^3` isotropic normalization & `zup` <-> `yup` frame adapter
  - Optional 4-way 90-deg yaw alignment for unposed 3D generators
  - Exact symmetric Chamfer Distance (`CD` L1 & L2), `F@0.01`, `F@0.05`
    (precision, recall, F1), Normal Consistency (`NC`), AABB IoU, and RGB PSNR.
"""
from std.collections import List
from std.math import abs, max, min, sqrt
from flint.assets.bc_compress import compute_argb_psnr_db
from flint.assets.model import NativeMesh
from flint.core.math import Vec3


comptime FRAME_YUP: Int = 0
comptime FRAME_ZUP: Int = 1


struct SurfacePointCloud(Copyable, Movable):
    var positions: List[Vec3]
    var normals: List[Vec3]

    def __init__(out self):
        self.positions = List[Vec3]()
        self.normals = List[Vec3]()


@fieldwise_init
struct MeshBenchmarkReport(Copyable, Movable):
    var n_points: Int
    var chamfer_l1: Float32
    var chamfer_l2: Float32
    var f_score_01: Float32
    var precision_01: Float32
    var recall_01: Float32
    var f_score_05: Float32
    var precision_05: Float32
    var recall_05: Float32
    var normal_consistency: Float32
    var aabb_iou: Float32
    var best_yaw_deg: Int
    var passed: Bool


@always_inline
def _xorshift64(mut state: UInt64) -> UInt64:
    var x = state
    if x == 0:
        x = UInt64(0x9E3779B97F4A7C15)
    x ^= x >> 12
    x ^= x << 25
    x ^= x >> 27
    state = x
    return x * UInt64(0x2545F4914F6CDD1D)


@always_inline
def _rand01(mut state: UInt64) -> Float32:
    return Float32(_xorshift64(state) & UInt64(0x00FFFFFF)) / Float32(16777215.0)


@always_inline
def _convert_frame(p: Vec3, frame: Int) -> Vec3:
    if frame == FRAME_ZUP:
        # Z-up (TRELLIS.2 decoder native) -> Y-up (glTF/Flint): (x, y, z)_zup -> (x, z, -y)_yup
        return Vec3(p.x, p.z, -p.y)
    return p


@always_inline
def _rot_y_90(v: Vec3, step: Int) -> Vec3:
    var s = step % 4
    if s == 1:
        return Vec3(v.z, v.y, -v.x)
    if s == 2:
        return Vec3(-v.x, v.y, -v.z)
    if s == 3:
        return Vec3(-v.z, v.y, v.x)
    return v


def _vert_pos(mesh: NativeMesh, idx: Int) -> Vec3:
    var b = idx * 3
    return Vec3(mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2])


def sample_mesh_surface(
    mesh: NativeMesh,
    n_points: Int = 1024,
    seed: UInt64 = 1337,
    frame: Int = FRAME_YUP,
) -> SurfacePointCloud:
    """Deterministically samples `n_points` uniformly by triangle surface area."""
    var pc = SurfacePointCloud()
    var n_verts = len(mesh.positions) // 3
    var n_tris = len(mesh.indices) // 3
    if n_verts == 0 or n_tris == 0 or n_points <= 0:
        return pc^

    var cdf = List[Float64](capacity=n_tris)
    var tri_normals = List[Vec3](capacity=n_tris)
    var total_area = Float64(0.0)

    for ti in range(n_tris):
        var i0 = mesh.indices[ti * 3]
        var i1 = mesh.indices[ti * 3 + 1]
        var i2 = mesh.indices[ti * 3 + 2]
        if i0 < 0 or i0 >= n_verts or i1 < 0 or i1 >= n_verts or i2 < 0 or i2 >= n_verts:
            cdf.append(total_area)
            tri_normals.append(Vec3(0.0, 1.0, 0.0))
            continue
        var p0 = _convert_frame(_vert_pos(mesh, i0), frame)
        var p1 = _convert_frame(_vert_pos(mesh, i1), frame)
        var p2 = _convert_frame(_vert_pos(mesh, i2), frame)
        var e1 = p1 - p0
        var e2 = p2 - p0
        var cx = Float64(e1.y * e2.z - e1.z * e2.y)
        var cy = Float64(e1.z * e2.x - e1.x * e2.z)
        var cz = Float64(e1.x * e2.y - e1.y * e2.x)
        var clen = sqrt(cx * cx + cy * cy + cz * cz)
        total_area += 0.5 * clen
        cdf.append(total_area)
        if clen > 1e-12:
            tri_normals.append(Vec3(Float32(cx / clen), Float32(cy / clen), Float32(cz / clen)))
        else:
            tri_normals.append(Vec3(0.0, 1.0, 0.0))

    if total_area <= 1e-12:
        return pc^

    var rng = seed
    pc.positions = List[Vec3](capacity=n_points)
    pc.normals = List[Vec3](capacity=n_points)

    for _ in range(n_points):
        var target = Float64(_rand01(rng)) * total_area
        var lo = 0
        var hi = n_tris - 1
        while lo < hi:
            var mid = (lo + hi) // 2
            if cdf[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        var ti = lo
        var i0 = mesh.indices[ti * 3]
        var i1 = mesh.indices[ti * 3 + 1]
        var i2 = mesh.indices[ti * 3 + 2]
        var p0 = _convert_frame(_vert_pos(mesh, i0), frame)
        var p1 = _convert_frame(_vert_pos(mesh, i1), frame)
        var p2 = _convert_frame(_vert_pos(mesh, i2), frame)
        var r1 = sqrt(_rand01(rng))
        var r2 = _rand01(rng)
        var b0 = Float32(1.0) - r1
        var b1 = r1 * (Float32(1.0) - r2)
        var b2 = r1 * r2
        var pt = p0 * b0 + p1 * b1 + p2 * b2
        pc.positions.append(pt)
        pc.normals.append(tri_normals[ti])
    return pc^


def normalize_point_cloud(pc: SurfacePointCloud) -> SurfacePointCloud:
    """Centers and isotropically normalizes a point cloud into canonical unit extent `[-0.5, 0.5]^3`."""
    var out = SurfacePointCloud()
    var n = len(pc.positions)
    if n == 0:
        return out^

    var mn = pc.positions[0]
    var mx = mn
    for i in range(1, n):
        var p = pc.positions[i]
        if p.x < mn.x:
            mn.x = p.x
        if p.y < mn.y:
            mn.y = p.y
        if p.z < mn.z:
            mn.z = p.z
        if p.x > mx.x:
            mx.x = p.x
        if p.y > mx.y:
            mx.y = p.y
        if p.z > mx.z:
            mx.z = p.z

    var center = Vec3(
        Float32(0.5) * (mn.x + mx.x),
        Float32(0.5) * (mn.y + mx.y),
        Float32(0.5) * (mn.z + mx.z),
    )
    var ext = max(mx.x - mn.x, max(mx.y - mn.y, mx.z - mn.z))
    var inv_ext = Float32(1.0) / max(Float32(1e-6), ext)

    out.positions = List[Vec3](capacity=n)
    out.normals = List[Vec3](capacity=n)
    for i in range(n):
        out.positions.append((pc.positions[i] - center) * inv_ext)
        out.normals.append(pc.normals[i])
    return out^


def _rotate_cloud_yaw(pc: SurfacePointCloud, step: Int) -> SurfacePointCloud:
    var out = SurfacePointCloud()
    var n = len(pc.positions)
    out.positions = List[Vec3](capacity=n)
    out.normals = List[Vec3](capacity=n)
    for i in range(n):
        out.positions.append(_rot_y_90(pc.positions[i], step))
        out.normals.append(_rot_y_90(pc.normals[i], step))
    return out^


def _aabb_iou(a: SurfacePointCloud, b: SurfacePointCloud) -> Float32:
    if len(a.positions) == 0 or len(b.positions) == 0:
        return Float32(0.0)
    var amn = a.positions[0]; var amx = amn
    for i in range(1, len(a.positions)):
        var p = a.positions[i]
        amn = Vec3(min(amn.x, p.x), min(amn.y, p.y), min(amn.z, p.z))
        amx = Vec3(max(amx.x, p.x), max(amx.y, p.y), max(amx.z, p.z))
    var bmn = b.positions[0]; var bmx = bmn
    for i in range(1, len(b.positions)):
        var p = b.positions[i]
        bmn = Vec3(min(bmn.x, p.x), min(bmn.y, p.y), min(bmn.z, p.z))
        bmx = Vec3(max(bmx.x, p.x), max(bmx.y, p.y), max(bmx.z, p.z))

    var ix = max(Float32(0.0), min(amx.x, bmx.x) - max(amn.x, bmn.x))
    var iy = max(Float32(0.0), min(amx.y, bmx.y) - max(amn.y, bmn.y))
    var iz = max(Float32(0.0), min(amx.z, bmx.z) - max(amn.z, bmn.z))
    var inter = ix * iy * iz
    var va = max(Float32(1e-9), (amx.x - amn.x) * (amx.y - amn.y) * (amx.z - amn.z))
    var vb = max(Float32(1e-9), (bmx.x - bmn.x) * (bmx.y - bmn.y) * (bmx.z - bmn.z))
    var uni = va + vb - inter
    return inter / max(Float32(1e-9), uni)


struct _PointGrid3D(Movable):
    """Uniform 3D spatial-hash grid over normalized `[-0.5, 0.5]^3` point clouds for O(N) exact NN."""

    var res: Int
    var cell_size: Float32
    var bmin: Vec3
    var cells: List[List[Int]]

    def __init__(out self, pts: List[Vec3], res: Int = 20):
        self.res = max(4, min(48, res))
        var n = len(pts)
        var lo = pts[0] if n > 0 else Vec3(-0.5, -0.5, -0.5)
        var hi = lo
        for i in range(1, n):
            var p = pts[i]
            lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        self.bmin = lo - Vec3(Float32(1.0e-4), Float32(1.0e-4), Float32(1.0e-4))
        var span = max(Float32(1.0e-4), max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z)) + Float32(2.0e-4))
        self.cell_size = span / Float32(self.res)
        var total = self.res * self.res * self.res
        self.cells = List[List[Int]](capacity=total)
        for _ in range(total):
            self.cells.append(List[Int]())
        var inv_cs = Float32(1.0) / self.cell_size
        for i in range(n):
            var p = pts[i]
            var ix = max(0, min(self.res - 1, Int((p.x - self.bmin.x) * inv_cs)))
            var iy = max(0, min(self.res - 1, Int((p.y - self.bmin.y) * inv_cs)))
            var iz = max(0, min(self.res - 1, Int((p.z - self.bmin.z) * inv_cs)))
            self.cells[(iz * self.res + iy) * self.res + ix].append(i)

    def nearest(self, query: Vec3, pts: List[Vec3]) -> Tuple[Int, Float32]:
        """Exact nearest neighbor via expanding 3D voxel rings with lower-bound early exit."""
        var inv_cs = Float32(1.0) / self.cell_size
        var qx = max(0, min(self.res - 1, Int((query.x - self.bmin.x) * inv_cs)))
        var qy = max(0, min(self.res - 1, Int((query.y - self.bmin.y) * inv_cs)))
        var qz = max(0, min(self.res - 1, Int((query.z - self.bmin.z) * inv_cs)))
        var best_d2 = Float32(1.0e30)
        var best_i = 0

        for r in range(self.res):
            if r > 0:
                var min_ring_d = Float32(max(0, r - 1)) * self.cell_size
                if min_ring_d * min_ring_d >= best_d2:
                    break
            var x0 = max(0, qx - r); var x1 = min(self.res - 1, qx + r)
            var y0 = max(0, qy - r); var y1 = min(self.res - 1, qy + r)
            var z0 = max(0, qz - r); var z1 = min(self.res - 1, qz + r)
            for iz in range(z0, z1 + 1):
                for iy in range(y0, y1 + 1):
                    for ix in range(x0, x1 + 1):
                        if r > 0 and ix > qx - r and ix < qx + r and iy > qy - r and iy < qy + r and iz > qz - r and iz < qz + r:
                            continue
                        ref bucket = self.cells[(iz * self.res + iy) * self.res + ix]
                        for bi in range(len(bucket)):
                            var idx = bucket[bi]
                            var d = query - pts[idx]
                            var d2 = d.x * d.x + d.y * d.y + d.z * d.z
                            if d2 < best_d2:
                                best_d2 = d2
                                best_i = idx
        return (best_i, best_d2)


def _score_clouds(pred: SurfacePointCloud, gt: SurfacePointCloud, yaw_deg: Int) -> MeshBenchmarkReport:
    var np = len(pred.positions)
    var ng = len(gt.positions)
    if np == 0 or ng == 0:
        return MeshBenchmarkReport(0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, yaw_deg, False)

    var grid_res = 24 if max(np, ng) >= 2048 else 16
    var gt_grid = _PointGrid3D(gt.positions, grid_res)
    var pred_grid = _PointGrid3D(pred.positions, grid_res)

    var p2g_l1 = Float64(0.0)
    var p2g_l2 = Float64(0.0)
    var p2g_nc = Float64(0.0)
    var hit_p_01 = 0
    var hit_p_05 = 0

    for i in range(np):
        var pp = pred.positions[i]
        var pn = pred.normals[i]
        var nn = gt_grid.nearest(pp, gt.positions)
        var best_j = nn[0]
        var best_d2 = nn[1]
        var dist = sqrt(best_d2)
        p2g_l1 += Float64(dist)
        p2g_l2 += Float64(best_d2)
        if dist <= Float32(0.01):
            hit_p_01 += 1
        if dist <= Float32(0.05):
            hit_p_05 += 1
        var gn = gt.normals[best_j]
        p2g_nc += Float64(abs(pn.x * gn.x + pn.y * gn.y + pn.z * gn.z))

    var g2p_l1 = Float64(0.0)
    var g2p_l2 = Float64(0.0)
    var g2p_nc = Float64(0.0)
    var hit_g_01 = 0
    var hit_g_05 = 0

    for j in range(ng):
        var gp = gt.positions[j]
        var gn = gt.normals[j]
        var nn = pred_grid.nearest(gp, pred.positions)
        var best_i = nn[0]
        var best_d2 = nn[1]
        var dist = sqrt(best_d2)
        g2p_l1 += Float64(dist)
        g2p_l2 += Float64(best_d2)
        if dist <= Float32(0.01):
            hit_g_01 += 1
        if dist <= Float32(0.05):
            hit_g_05 += 1
        var pn = pred.normals[best_i]
        g2p_nc += Float64(abs(gn.x * pn.x + gn.y * pn.y + gn.z * pn.z))

    var inv_p = Float64(1.0) / Float64(np)
    var inv_g = Float64(1.0) / Float64(ng)
    var cd_l1 = Float32(0.5 * (p2g_l1 * inv_p + g2p_l1 * inv_g))
    var cd_l2 = Float32(0.5 * (p2g_l2 * inv_p + g2p_l2 * inv_g))
    var nc = Float32(0.5 * (p2g_nc * inv_p + g2p_nc * inv_g))

    var prec_01 = Float32(hit_p_01) / Float32(np)
    var rec_01 = Float32(hit_g_01) / Float32(ng)
    var f_01 = (Float32(2.0) * prec_01 * rec_01) / max(Float32(1e-8), prec_01 + rec_01)

    var prec_05 = Float32(hit_p_05) / Float32(np)
    var rec_05 = Float32(hit_g_05) / Float32(ng)
    var f_05 = (Float32(2.0) * prec_05 * rec_05) / max(Float32(1e-8), prec_05 + rec_05)

    var iou = _aabb_iou(pred, gt)
    var passed = cd_l1 <= Float32(0.06) and f_05 >= Float32(0.85)
    return MeshBenchmarkReport(
        np, cd_l1, cd_l2, f_01, prec_01, rec_01, f_05, prec_05, rec_05, nc, iou, yaw_deg, passed
    )


def score_mesh_pair(
    pred: NativeMesh,
    gt: NativeMesh,
    n_points: Int = 1024,
    pred_frame: Int = FRAME_YUP,
    gt_frame: Int = FRAME_YUP,
    align_yaw: Bool = False,
    seed: UInt64 = 1337,
) -> MeshBenchmarkReport:
    """Scores a predicted mesh against a ground-truth mesh on CD, F@0.01, F@0.05 & NC."""
    var pc_p = normalize_point_cloud(sample_mesh_surface(pred, n_points, seed, pred_frame))
    var pc_g = normalize_point_cloud(sample_mesh_surface(gt, n_points, seed + 7919, gt_frame))
    if not align_yaw:
        return _score_clouds(pc_p, pc_g, 0)

    var best = _score_clouds(pc_p, pc_g, 0)
    for step in range(1, 4):
        var rot = _rotate_cloud_yaw(pc_p, step)
        var cand = _score_clouds(rot, pc_g, step * 90)
        if cand.chamfer_l1 < best.chamfer_l1:
            best = cand.copy()
    return best^


def compute_appearance_psnr_db(ref_argb: List[UInt32], cmp_argb: List[UInt32]) -> Float32:
    """Computes paired RGB PSNR (dB) between two rendered ARGB views."""
    return compute_argb_psnr_db(ref_argb, cmp_argb)
