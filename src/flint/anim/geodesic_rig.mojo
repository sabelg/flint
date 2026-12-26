"""Geodesic Voxel Auto-Binding, Closed-Loop Rig Constraints & Zero-GPU Contact-Sheet Renderer (`flint.anim.geodesic_rig`).

100% Pure Mojo 1.2 (MIT-clean algorithms, zero C/C++/Rust dependencies):
  - `bind_mesh_geodesic_voxel(mesh, bones, ...)`: Voxelizes any arbitrary unrigged `NativeMesh`,
    floods interior voxels from each bone segment via 26-neighbor Geodesic Dijkstra strictly
    inside the solid volume (eliminating weight bleed across separated limbs/fingers), assigns
    top-4 normalized `joints` & `weights`, and integrates with Flint's Le & Hodgins CoR skinning.
  - `RigConstraint` & `solve_rig_constraints`: XPBD closed-loop constraint projector supporting
    distance linkages/pistons/two-hand grips, coupled gear ratios, and mechanical hinge limits.
  - `render_animation_contact_sheet`: Zero-GPU software-rasterized 8-frame (or NxM) animation
    contact-sheet PNG renderer with shaded mesh, bone wireframe overlay, ground grid, and
    frame telemetry strip encoded via `flint.assets.image.encode_png`.
"""
from std.collections import Dict, List
from std.math import abs, cos, floor, max, min, sin, sqrt
from flint.anim.skinning import compute_cor, compute_cor_n
from flint.assets.image import encode_png
from flint.assets.model import NativeMesh
from flint.core.detmath import PI, det_atan2, det_exp, det_pow
from flint.core.detsort import MinHeap, f32_to_sortable_u32, sortable_u32_to_f32
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool
from flint.core.math import Vec3


comptime CONSTRAINT_DISTANCE: Int = 0
comptime CONSTRAINT_GEAR_RATIO: Int = 1
comptime CONSTRAINT_HINGE_LIMIT: Int = 2


# ---------------------------------------------------------------------------
# 1. Skeleton Bone Segment & Geodesic Voxel Auto-Binding
# ---------------------------------------------------------------------------


struct RigBoneSegment(Copyable, Movable):
    """Rest-pose bone segment from `head` to `tail` for geodesic voxel binding."""

    var name: String
    var parent: Int
    var head: Vec3
    var tail: Vec3
    var radius: Float32

    def __init__(
        out self,
        name: String,
        parent: Int,
        head: Vec3,
        tail: Vec3,
        radius: Float32 = Float32(0.08),
    ):
        self.name = name
        self.parent = parent
        self.head = head
        self.tail = tail
        self.radius = max(Float32(0.01), radius)


struct GeodesicBindResult(Copyable, Movable):
    """Bound `NativeMesh` with populated top-4 `joints`/`weights`, CoR pivots, and voxel diagnostics."""

    var mesh: NativeMesh
    var occupied_voxels: Int
    var bound_vertices: Int
    var fallback_vertices: Int
    var voxel_size: Float32
    var sparse_mode: Bool
    var grid_resolution_used: Int
    var cor_computed: Bool
    var winding_fallback_rows: Int
    var used_parallel_dijkstra: Bool
    var used_parallel_winding: Bool
    var used_parallel_laplacian: Bool
    var vert_dists: List[Float32]

    def __init__(out self):
        self.mesh = NativeMesh()
        self.occupied_voxels = 0
        self.bound_vertices = 0
        self.fallback_vertices = 0
        self.voxel_size = Float32(0.05)
        self.sparse_mode = False
        self.grid_resolution_used = 28
        self.cor_computed = False
        self.winding_fallback_rows = 0
        self.used_parallel_dijkstra = False
        self.used_parallel_winding = False
        self.used_parallel_laplacian = False
        self.vert_dists = List[Float32]()


@always_inline
def _pack_voxel_key(vx: Int, vy: Int, vz: Int) -> UInt64:
    return (UInt64(vx & 0xFFFF) << UInt64(32)) | (UInt64(vy & 0xFFFF) << UInt64(16)) | UInt64(vz & 0xFFFF)


@always_inline
def _pack_row_key(vy: Int, vz: Int) -> UInt64:
    return (UInt64(vy & 0xFFFF) << UInt64(16)) | UInt64(vz & 0xFFFF)


@fieldwise_init
struct _WindingBvhNode(Copyable, ImplicitlyCopyable, Movable):
    var bmin: Vec3
    var bmax: Vec3
    var centroid: Vec3
    var area_normal: Vec3   # sum of 0.5 * (e1 x e2) across subtree (Barill 2018 dipole)
    var radius: Float32     # bounding sphere radius around centroid
    var left: Int32         # >= 0 internal child; < 0 leaf
    var right: Int32        # >= 0 internal child; < 0 leaf
    var tri_start: Int32
    var tri_count: Int32


struct WindingBvh(Copyable, Movable):
    """Pure-Mojo hierarchical Barnes-Hut / Barill (2018) dipole-accelerated BVH for
    O(log T) generalized 3D solid-angle winding numbers on non-watertight meshes."""
    var nodes: List[_WindingBvhNode]
    var tri_order: List[Int]
    var positions: List[Float32]
    var indices: List[Int]
    var beta: Float32

    def __init__(out self, beta: Float32 = Float32(2.0)):
        self.nodes = List[_WindingBvhNode]()
        self.tri_order = List[Int]()
        self.positions = List[Float32]()
        self.indices = List[Int]()
        self.beta = max(Float32(1.25), beta)

    @staticmethod
    def build(positions: List[Float32], indices: List[Int], beta: Float32 = Float32(2.0)) -> Self:
        var bvh = Self(beta)
        bvh.positions = positions.copy()
        bvh.indices = indices.copy()
        var tc = len(indices) // 3
        var vc = len(positions) // 3
        if tc == 0 or vc == 0:
            return bvh^
        bvh.tri_order = List[Int](capacity=tc)
        for t in range(tc):
            var i0 = indices[t * 3]
            var i1 = indices[t * 3 + 1]
            var i2 = indices[t * 3 + 2]
            if i0 >= 0 and i1 >= 0 and i2 >= 0 and i0 < vc and i1 < vc and i2 < vc:
                bvh.tri_order.append(t)
        if len(bvh.tri_order) > 0:
            _ = bvh._build_node(0, len(bvh.tri_order))
        return bvh^

    def _build_node(mut self, start: Int, end: Int) -> Int:
        var ni = len(self.nodes)
        var bmin = Vec3(1.0e30, 1.0e30, 1.0e30)
        var bmax = Vec3(-1.0e30, -1.0e30, -1.0e30)
        var area_n_sum = Vec3()
        var area_sum = Float32(0.0)
        var weighted_c = Vec3()
        for k in range(start, end):
            var t = self.tri_order[k]
            var i0 = self.indices[t * 3]; var i1 = self.indices[t * 3 + 1]; var i2 = self.indices[t * 3 + 2]
            var p0 = Vec3(self.positions[i0 * 3], self.positions[i0 * 3 + 1], self.positions[i0 * 3 + 2])
            var p1 = Vec3(self.positions[i1 * 3], self.positions[i1 * 3 + 1], self.positions[i1 * 3 + 2])
            var p2 = Vec3(self.positions[i2 * 3], self.positions[i2 * 3 + 1], self.positions[i2 * 3 + 2])
            bmin = Vec3(min(bmin.x, min(p0.x, min(p1.x, p2.x))), min(bmin.y, min(p0.y, min(p1.y, p2.y))), min(bmin.z, min(p0.z, min(p1.z, p2.z))))
            bmax = Vec3(max(bmax.x, max(p0.x, max(p1.x, p2.x))), max(bmax.y, max(p0.y, max(p1.y, p2.y))), max(bmax.z, max(p0.z, max(p1.z, p2.z))))
            var an = (p1 - p0).cross(p2 - p0) * Float32(0.5)
            var a = an.length()
            var tc_v = (p0 + p1 + p2) * Float32(1.0 / 3.0)
            area_n_sum = area_n_sum + an
            area_sum += a
            weighted_c = weighted_c + tc_v * a
        var c = (weighted_c * (Float32(1.0) / area_sum)) if area_sum > Float32(1.0e-10) else ((bmin + bmax) * Float32(0.5))
        var max_r2 = Float32(0.0)
        for k in range(start, end):
            var t = self.tri_order[k]
            var i0 = self.indices[t * 3]; var i1 = self.indices[t * 3 + 1]; var i2 = self.indices[t * 3 + 2]
            var p0 = Vec3(self.positions[i0 * 3], self.positions[i0 * 3 + 1], self.positions[i0 * 3 + 2])
            var p1 = Vec3(self.positions[i1 * 3], self.positions[i1 * 3 + 1], self.positions[i1 * 3 + 2])
            var p2 = Vec3(self.positions[i2 * 3], self.positions[i2 * 3 + 1], self.positions[i2 * 3 + 2])
            max_r2 = max(max_r2, max((p0 - c).length_squared(), max((p1 - c).length_squared(), (p2 - c).length_squared())))
        var rad = sqrt(max_r2)
        var count = end - start
        self.nodes.append(_WindingBvhNode(bmin, bmax, c, area_n_sum, rad, Int32(-1), Int32(-1), Int32(start), Int32(count)))
        if count <= 8:
            return ni
        var ext = bmax - bmin
        var axis = 0
        if ext.y > ext.x and ext.y >= ext.z:
            axis = 1
        elif ext.z > ext.x and ext.z > ext.y:
            axis = 2
        var split_v = (bmin.x + bmax.x) * Float32(0.5) if axis == 0 else ((bmin.y + bmax.y) * Float32(0.5) if axis == 1 else (bmin.z + bmax.z) * Float32(0.5))
        var il = start
        var ir = end - 1
        while il <= ir:
            var t = self.tri_order[il]
            var i0 = self.indices[t * 3]; var i1 = self.indices[t * 3 + 1]; var i2 = self.indices[t * 3 + 2]
            var cv = (self.positions[i0 * 3 + axis] + self.positions[i1 * 3 + axis] + self.positions[i2 * 3 + axis]) * Float32(1.0 / 3.0)
            if cv <= split_v:
                il += 1
            else:
                var tmp = self.tri_order[il]
                self.tri_order[il] = self.tri_order[ir]
                self.tri_order[ir] = tmp
                ir -= 1
        var mid = il
        if mid <= start or mid >= end:
            mid = (start + end) // 2
        var lc = self._build_node(start, mid)
        var rc = self._build_node(mid, end)
        self.nodes[ni].left = Int32(lc)
        self.nodes[ni].right = Int32(rc)
        return ni

    def eval_winding(self, p: Vec3) -> Float32:
        """Evaluates generalized 3D solid-angle winding number at `p` in O(log T) time."""
        if len(self.nodes) == 0:
            return Float32(0.0)
        var stack = Array[Int32, 96](fill=Int32(0))
        var sp = 1
        stack[0] = Int32(0)
        var omega_sum = Float32(0.0)
        var inv_4pi = Float32(1.0) / (Float32(4.0) * PI)
        while sp > 0:
            sp -= 1
            ref nd = self.nodes[Int(stack[sp])]
            var d = nd.centroid - p
            var dist2 = d.length_squared()
            var thresh = self.beta * nd.radius
            if nd.left >= 0 and dist2 > thresh * thresh and dist2 > Float32(1.0e-8):
                # Far-field dipole approximation: Omega ~= (n_area . (c - p)) / |c - p|^3
                var dist = sqrt(dist2)
                omega_sum += nd.area_normal.dot(d) / (dist2 * dist)
            elif nd.left >= 0:
                if sp + 2 <= 96:
                    stack[sp] = nd.left
                    stack[sp + 1] = nd.right
                    sp += 2
            else:
                var s0 = Int(nd.tri_start)
                var s1 = s0 + Int(nd.tri_count)
                for k in range(s0, s1):
                    var t = self.tri_order[k]
                    var i0 = self.indices[t * 3]; var i1 = self.indices[t * 3 + 1]; var i2 = self.indices[t * 3 + 2]
                    var a = Vec3(self.positions[i0 * 3], self.positions[i0 * 3 + 1], self.positions[i0 * 3 + 2]) - p
                    var b = Vec3(self.positions[i1 * 3], self.positions[i1 * 3 + 1], self.positions[i1 * 3 + 2]) - p
                    var c = Vec3(self.positions[i2 * 3], self.positions[i2 * 3 + 1], self.positions[i2 * 3 + 2]) - p
                    var la = a.length(); var lb = b.length(); var lc = c.length()
                    if la < Float32(1.0e-6) or lb < Float32(1.0e-6) or lc < Float32(1.0e-6):
                        return Float32(0.5)
                    var num = a.dot(b.cross(c))
                    var den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb
                    omega_sum += Float32(2.0) * det_atan2(num, den)
        return omega_sum * inv_4pi


def solid_angle_winding_number(
    p: Vec3,
    positions: List[Float32],
    indices: List[Int],
) -> Float32:
    """Generalized 3D winding number via van Oosterom & Strackee (1983) solid-angle sum.

    Returns ~+1.0 (or -1.0 for inward winding) strictly inside closed/open shells and
    ~0.0 outside, preventing exterior air-leakage on non-watertight meshes.
    """
    var vc = len(positions) // 3
    var ic = len(indices)
    var omega_sum = Float32(0.0)
    for t in range(0, ic - 2, 3):
        var i0 = indices[t]
        var i1 = indices[t + 1]
        var i2 = indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var a = Vec3(positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2]) - p
        var b = Vec3(positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2]) - p
        var c = Vec3(positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2]) - p
        var la = a.length()
        var lb = b.length()
        var lc = c.length()
        if la < Float32(1.0e-6) or lb < Float32(1.0e-6) or lc < Float32(1.0e-6):
            return Float32(0.5)
        var num = a.dot(b.cross(c))
        var den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb
        omega_sum += Float32(2.0) * det_atan2(num, den)
    return omega_sum / (Float32(4.0) * PI)


def _ray_tri_x_hit(
    wy: Float32,
    wz: Float32,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
) -> Tuple[Bool, Float32, Int]:
    """Tests an X-axis scanline `(y=wy, z=wz)` against triangle `(p0, p1, p2)`.

    Returns `(hit, x_coord, signed_crossing)` where `signed_crossing` is `+1` when
    entering a front-facing `-X` face and `-1` when exiting a `+X` face.
    """
    var y0 = p0.y - wy
    var z0 = p0.z - wz
    var y1 = p1.y - wy
    var z1 = p1.z - wz
    var y2 = p2.y - wy
    var z2 = p2.z - wz
    var det = (y1 - y0) * (z2 - z0) - (z1 - z0) * (y2 - y0)
    if abs(det) < Float32(1.0e-12):
        return (False, Float32(0.0), 0)
    var inv_det = Float32(1.0) / det
    var u = (y1 * z2 - z1 * y2) * inv_det
    if u < Float32(0.0) or u > Float32(1.0):
        return (False, Float32(0.0), 0)
    var v = (y2 * z0 - z2 * y0) * inv_det
    if v < Float32(0.0) or u + v > Float32(1.0):
        return (False, Float32(0.0), 0)
    var w = Float32(1.0) - u - v
    var hx = u * p0.x + v * p1.x + w * p2.x
    # Normal X component = (e1 x e2).x = (p1.y - p0.y)*(p2.z - p0.z) - (p1.z - p0.z)*(p2.y - p0.y) == det
    var sign = -1 if det > Float32(0.0) else 1
    return (True, hx, sign)


@fieldwise_init
struct _LaplacianSmoothCtx(Copyable, Movable):
    var vc: Int
    var nb: Int
    var chunk_size: Int
    var alpha: Float32
    var off_addr: Int
    var adj_addr: Int
    var adj_w_addr: Int
    var src_addr: Int
    var dst_addr: Int


def _laplacian_smooth_chunk_worker(ctx_addr: Int, chunk_idx: Int):
    """Bit-deterministic per-vertex-chunk stencil worker for `_laplacian_smooth_weights` (#052)."""
    ref ctx = Pointer[_LaplacianSmoothCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var off = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=ctx.off_addr)
    var adj = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=ctx.adj_addr)
    var adj_w = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx.adj_w_addr)
    var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx.src_addr)
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.dst_addr)
    var nb = ctx.nb
    var alpha = ctx.alpha
    var v_start = chunk_idx * ctx.chunk_size
    var v_end = min(ctx.vc, v_start + ctx.chunk_size)
    for v in range(v_start, v_end):
        var s = off[unsafe_offset=v]
        var e = off[unsafe_offset=v + 1]
        var base_v = v * nb
        var w_tot = Float32(0.0)
        for ei in range(s, e):
            w_tot += adj_w[unsafe_offset=ei]
        if w_tot <= Float32(1.0e-5):
            for bi in range(nb):
                dst[unsafe_offset=base_v + bi] = src[unsafe_offset=base_v + bi]
            continue
        var eff_alpha = alpha * min(Float32(1.0), w_tot)
        var inv_wt = Float32(1.0) / w_tot
        for bi in range(nb):
            var avg = Float32(0.0)
            for ei in range(s, e):
                avg += src[unsafe_offset=adj[unsafe_offset=ei] * nb + bi] * adj_w[unsafe_offset=ei]
            avg *= inv_wt
            dst[unsafe_offset=base_v + bi] = (
                src[unsafe_offset=base_v + bi] * (Float32(1.0) - eff_alpha) + avg * eff_alpha
            )


def _laplacian_smooth_weights(
    vc: Int,
    nb: Int,
    positions: List[Float32],
    indices: List[Int],
    mut full_weights: List[Float32],
    iterations: Int,
    lam: Float32,
    voxel_size: Float32,
    pool_address: Int = 0,
) -> Bool:
    """Distance-weighted mesh-graph Laplacian weight smoothing across adjacent vertices.

    Weights each graph edge `(v, u)` by `exp(-|p_u - p_v|^2 / (2 * sigma^2))` with
    `sigma = 3 * voxel_size` so fine joint creases smooth cleanly while coarse long edges
    cannot teleport weights across whole limbs. Dispatches via `JobPool` + `run_parallel_ctx`
    when `pool_address != 0` and `vc >= 256` with 100% bit-deterministic output (#052).
    """
    if iterations <= 0 or lam <= Float32(0.0) or vc == 0 or nb == 0:
        return False
    var alpha = max(Float32(0.0), min(Float32(0.95), lam))
    var sigma = max(Float32(1.0e-3), voxel_size * Float32(3.0))
    var inv_2sig2 = Float32(0.5) / (sigma * sigma)
    var deg = List[Int](length=vc, fill=0)
    var ic = len(indices)
    for t in range(0, ic - 2, 3):
        var i0 = indices[t]
        var i1 = indices[t + 1]
        var i2 = indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        deg[i0] += 2
        deg[i1] += 2
        deg[i2] += 2
    var off = List[Int](length=vc + 1, fill=0)
    for i in range(vc):
        off[i + 1] = off[i] + deg[i]
    var adj = List[Int](length=off[vc], fill=0)
    var adj_w = List[Float32](length=off[vc], fill=Float32(0.0))
    var cur = off.copy()
    for t in range(0, ic - 2, 3):
        var i0 = indices[t]
        var i1 = indices[t + 1]
        var i2 = indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var p0 = Vec3(positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2])
        var p1 = Vec3(positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2])
        var p2 = Vec3(positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2])
        var w01 = det_exp(-(p1 - p0).length_squared() * inv_2sig2)
        var w02 = det_exp(-(p2 - p0).length_squared() * inv_2sig2)
        var w12 = det_exp(-(p2 - p1).length_squared() * inv_2sig2)
        adj[cur[i0]] = i1; adj_w[cur[i0]] = w01; cur[i0] += 1
        adj[cur[i0]] = i2; adj_w[cur[i0]] = w02; cur[i0] += 1
        adj[cur[i1]] = i0; adj_w[cur[i1]] = w01; cur[i1] += 1
        adj[cur[i1]] = i2; adj_w[cur[i1]] = w12; cur[i1] += 1
        adj[cur[i2]] = i0; adj_w[cur[i2]] = w02; cur[i2] += 1
        adj[cur[i2]] = i1; adj_w[cur[i2]] = w12; cur[i2] += 1

    var scratch = List[Float32](length=vc * nb, fill=Float32(0.0))
    var run_par = False
    var n_chunks = 1
    var chunk_size = vc
    if pool_address != 0 and vc >= 256:
        ref lpool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
        if lpool.ready():
            run_par = True
            var target_chunks = max(2, min(lpool.workers * 4, (vc + 63) // 64))
            chunk_size = (vc + target_chunks - 1) // target_chunks
            n_chunks = (vc + chunk_size - 1) // chunk_size

    if run_par:
        ref lpool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
        var addr_a = Int(full_weights.unsafe_ptr())
        var addr_b = Int(scratch.unsafe_ptr())
        for it in range(iterations):
            var src_a = addr_a if (it & 1) == 0 else addr_b
            var dst_a = addr_b if (it & 1) == 0 else addr_a
            var lctx = _LaplacianSmoothCtx(
                vc,
                nb,
                chunk_size,
                alpha,
                Int(off.unsafe_ptr()),
                Int(adj.unsafe_ptr()),
                Int(adj_w.unsafe_ptr()),
                src_a,
                dst_a,
            )
            run_parallel_ctx(lpool, n_chunks, lctx, _laplacian_smooth_chunk_worker)
        if (iterations & 1) == 1:
            for k in range(vc * nb):
                full_weights[k] = scratch[k]
        _ = len(off) + len(adj) + len(adj_w) + len(full_weights) + len(scratch)
        return True

    for _ in range(iterations):
        for v in range(vc):
            var s = off[v]
            var e = off[v + 1]
            var base_v = v * nb
            var w_tot = Float32(0.0)
            for ei in range(s, e):
                w_tot += adj_w[ei]
            if w_tot <= Float32(1.0e-5):
                for bi in range(nb):
                    scratch[base_v + bi] = full_weights[base_v + bi]
                continue
            var eff_alpha = alpha * min(Float32(1.0), w_tot)
            var inv_wt = Float32(1.0) / w_tot
            for bi in range(nb):
                var avg = Float32(0.0)
                for ei in range(s, e):
                    avg += full_weights[adj[ei] * nb + bi] * adj_w[ei]
                avg *= inv_wt
                scratch[base_v + bi] = full_weights[base_v + bi] * (Float32(1.0) - eff_alpha) + avg * eff_alpha
        for k in range(vc * nb):
            full_weights[k] = scratch[k]
    return False


@always_inline
def _point_segment_dist(p: Vec3, a: Vec3, b: Vec3) -> Float32:
    var ab = b - a
    var len2 = ab.length_squared()
    if len2 < Float32(1.0e-8):
        return (p - a).length()
    var t = max(Float32(0.0), min(Float32(1.0), (p - a).dot(ab) / len2))
    return (p - (a + ab * t)).length()


@always_inline
def _point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Float32:
    # Fast exact closest point on triangle (Ericson, Real-Time Collision Detection)
    var ab = b - a
    var ac = c - a
    var ap = p - a
    var d1 = ab.dot(ap)
    var d2 = ac.dot(ap)
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return ap.length_squared()
    var bp = p - b
    var d3 = ab.dot(bp)
    var d4 = ac.dot(bp)
    if d3 >= Float32(0.0) and d4 <= d3:
        return bp.length_squared()
    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        var v = d1 / max(Float32(1.0e-8), d1 - d3)
        return (p - (a + ab * v)).length_squared()
    var cp = p - c
    var d5 = ab.dot(cp)
    var d6 = ac.dot(cp)
    if d6 >= Float32(0.0) and d5 <= d6:
        return cp.length_squared()
    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        var w = d2 / max(Float32(1.0e-8), d2 - d6)
        return (p - (a + ac * w)).length_squared()
    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        var w = (d4 - d3) / max(Float32(1.0e-8), (d4 - d3) + (d5 - d6))
        return (p - (b + (c - b) * w)).length_squared()
    var denom = Float32(1.0) / max(Float32(1.0e-8), va + vb + vc)
    var v = vb * denom
    var w = vc * denom
    return (p - (a + ab * v + ac * w)).length_squared()


@fieldwise_init
struct _GeodesicBoneDijkstraCtx(Copyable, Movable):
    var bones_addr: Int
    var vox_x_addr: Int
    var vox_y_addr: Int
    var vox_z_addr: Int
    var csr_off_addr: Int
    var csr_nbr_addr: Int
    var csr_cost_addr: Int
    var vert_vox_addr: Int
    var vert_dists_addr: Int
    var origin_x: Float32
    var origin_y: Float32
    var origin_z: Float32
    var vs: Float32
    var n_occ: Int
    var vc: Int
    var nb: Int
    var inf_d: Float32


def _geodesic_dijkstra_bone_worker(ctx_addr: Int, bi: Int):
    """Per-bone CSR 26-neighbor binary-heap Dijkstra with thread-local `dist` + `MinHeap` scratch (#052)."""
    ref c = Pointer[_GeodesicBoneDijkstraCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref bones = Pointer[List[RigBoneSegment], ImmutAnyOrigin](unsafe_from_address=c.bones_addr)[unsafe_offset=0]
    ref vox_x = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c.vox_x_addr)[unsafe_offset=0]
    ref vox_y = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c.vox_y_addr)[unsafe_offset=0]
    ref vox_z = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c.vox_z_addr)[unsafe_offset=0]
    ref csr_off = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c.csr_off_addr)[unsafe_offset=0]
    ref csr_nbr = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c.csr_nbr_addr)[unsafe_offset=0]
    ref csr_cost = Pointer[List[Float32], ImmutAnyOrigin](unsafe_from_address=c.csr_cost_addr)[unsafe_offset=0]
    ref vert_vox = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c.vert_vox_addr)[unsafe_offset=0]
    var vert_dists_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=c.vert_dists_addr)

    var n_occ = c.n_occ
    var vs = c.vs
    var inf_d = c.inf_d
    var dist = List[Float32](length=n_occ, fill=inf_d)
    var heap = MinHeap[UInt32, Int]()
    ref bn = bones[bi]

    var seed_r = max(bn.radius, vs * Float32(0.85))
    var b_min_x = min(bn.head.x, bn.tail.x) - seed_r
    var b_max_x = max(bn.head.x, bn.tail.x) + seed_r
    var b_min_y = min(bn.head.y, bn.tail.y) - seed_r
    var b_max_y = max(bn.head.y, bn.tail.y) + seed_r
    var b_min_z = min(bn.head.z, bn.tail.z) - seed_r
    var b_max_z = max(bn.head.z, bn.tail.z) + seed_r
    var seeded = False

    for u in range(n_occ):
        var wx = c.origin_x + (Float32(vox_x[u]) + Float32(0.5)) * vs
        if wx < b_min_x or wx > b_max_x:
            continue
        var wy = c.origin_y + (Float32(vox_y[u]) + Float32(0.5)) * vs
        if wy < b_min_y or wy > b_max_y:
            continue
        var wz = c.origin_z + (Float32(vox_z[u]) + Float32(0.5)) * vs
        if wz < b_min_z or wz > b_max_z:
            continue
        var sd = _point_segment_dist(Vec3(wx, wy, wz), bn.head, bn.tail)
        if sd <= seed_r:
            dist[u] = sd
            heap.push(f32_to_sortable_u32(sd), u)
            seeded = True

    if not seeded:
        var best_u = -1
        var best_sd = inf_d
        for u in range(n_occ):
            var wx = c.origin_x + (Float32(vox_x[u]) + Float32(0.5)) * vs
            var wy = c.origin_y + (Float32(vox_y[u]) + Float32(0.5)) * vs
            var wz = c.origin_z + (Float32(vox_z[u]) + Float32(0.5)) * vs
            var sd = _point_segment_dist(Vec3(wx, wy, wz), bn.head, bn.tail)
            if sd < best_sd:
                best_sd = sd
                best_u = u
        if best_u >= 0:
            dist[best_u] = best_sd
            heap.push(f32_to_sortable_u32(best_sd), best_u)

    while len(heap) > 0:
        var item = heap.pop()
        var cd = sortable_u32_to_f32(item.key)
        var u = item.value
        if cd > dist[u] + Float32(1.0e-5):
            continue
        var es = csr_off[u]
        var ee = csr_off[u + 1]
        for ei in range(es, ee):
            var v = csr_nbr[ei]
            var nd = cd + csr_cost[ei]
            if nd + Float32(1.0e-5) < dist[v]:
                dist[v] = nd
                heap.push(f32_to_sortable_u32(nd), v)

    for i in range(c.vc):
        var vv = vert_vox[i]
        if vv >= 0:
            vert_dists_ptr.unsafe_offset(i * c.nb + bi).unsafe_store(dist[vv])


@fieldwise_init
struct _WindingOpenFillCtx(Copyable, Movable):
    var bvh_addr: Int
    var cand_vx_addr: Int
    var cand_vy_addr: Int
    var cand_vz_addr: Int
    var inside_addr: Int
    var origin_x: Float32
    var origin_y: Float32
    var origin_z: Float32
    var vs: Float32
    var n_cand: Int
    var chunk_size: Int


def _winding_open_fill_worker(ctx_addr: Int, chunk_idx: Int):
    """Parallel open-mesh solid-angle winding evaluation chunk worker (#052).
    Evaluates `WindingBvh.eval_winding` on disjoint candidate voxels with bit-identical results."""
    ref ctx = Pointer[_WindingOpenFillCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var start = chunk_idx * ctx.chunk_size
    if start >= ctx.n_cand:
        return
    var end = min(ctx.n_cand, start + ctx.chunk_size)
    ref bvh = Pointer[WindingBvh, ImmutAnyOrigin](unsafe_from_address=ctx.bvh_addr)[unsafe_offset=0]
    var vx_ptr = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=ctx.cand_vx_addr)
    var vy_ptr = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=ctx.cand_vy_addr)
    var vz_ptr = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=ctx.cand_vz_addr)
    var inside_ptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=ctx.inside_addr)
    var vs = ctx.vs
    for k in range(start, end):
        var wx = ctx.origin_x + (Float32(vx_ptr[unsafe_offset=k]) + Float32(0.5)) * vs
        var wy = ctx.origin_y + (Float32(vy_ptr[unsafe_offset=k]) + Float32(0.5)) * vs
        var wz = ctx.origin_z + (Float32(vz_ptr[unsafe_offset=k]) + Float32(0.5)) * vs
        var wn = bvh.eval_winding(Vec3(wx, wy, wz))
        inside_ptr[unsafe_offset=k] = UInt8(1) if abs(wn) >= Float32(0.45) else UInt8(0)


def bind_mesh_geodesic_voxel(
    src: NativeMesh,
    bones: List[RigBoneSegment],
    grid_resolution: Int = 28,
    falloff_power: Float32 = Float32(3.5),
    smooth_iterations: Int = 2,
    smooth_lambda: Float32 = Float32(0.35),
    compute_cor_pivots: Bool = True,
    use_sparse: Bool = False,
    pool_address: Int = 0,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
) -> GeodesicBindResult:
    """Auto-skins any unrigged `NativeMesh` to `bones` via 26-neighbor interior Geodesic Dijkstra.

    Supports resolutions up to `256^3` via sparse-hash voxel indexing (`grid_resolution > 48` or
    `use_sparse=True`), winding-number-aware solid classification (preventing exterior leaks on
    open/non-watertight meshes, parallelized via `JobPool` + `run_parallel_ctx`), binary-heap
    Dijkstra, continuous `det_pow` falloff, mesh-graph Laplacian weight smoothing, and
    Le & Hodgins (2016) CoR pivot export (`res.mesh.centers`).
    """
    var eff_pool_addr = Int(pool_opt.value()) if pool_opt else pool_address
    var res = GeodesicBindResult()
    res.mesh = src.copy()
    var vc = res.mesh.vertex_count()
    var nb = len(bones)
    if vc == 0 or nb == 0:
        return res^

    # 1. Compute tight bounds across mesh (do not bloat voxel resolution for distant bones)
    var lo = Vec3(res.mesh.positions[0], res.mesh.positions[1], res.mesh.positions[2])
    var hi = lo
    for i in range(1, vc):
        var p = Vec3(res.mesh.positions[i * 3], res.mesh.positions[i * 3 + 1], res.mesh.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))

    var ext = hi - lo
    var max_ext = max(Float32(1.0e-3), max(ext.x, max(ext.y, ext.z)))
    var target_res = max(10, min(256, grid_resolution))
    var sparse_mode = use_sparse or target_res > 48
    res.sparse_mode = sparse_mode
    res.grid_resolution_used = target_res
    var vs = max_ext / Float32(target_res)
    res.voxel_size = vs
    var pad = vs * Float32(1.5)
    var origin = lo - Vec3(pad, pad, pad)
    var nx = max(4, Int(floor((hi.x + pad - origin.x) / vs)) + 2)
    var ny = max(4, Int(floor((hi.y + pad - origin.y) / vs)) + 2)
    var nz = max(4, Int(floor((hi.z + pad - origin.z) / vs)) + 2)

    var voxel_map = Dict[UInt64, Int]()
    var dense_idx = List[Int]()
    if not sparse_mode:
        dense_idx = List[Int](length=nx * ny * nz, fill=-1)
    var vox_x = List[Int]()
    var vox_y = List[Int]()
    var vox_z = List[Int]()

    # Per-(vy, vz) scanline hit tables for winding-number-aware interior fill
    var row_index = Dict[UInt64, Int]()
    var row_vy = List[Int]()
    var row_vz = List[Int]()
    var row_hit_x = List[List[Float32]]()
    var row_hit_sign = List[List[Int]]()
    var row_min_vx = List[Int]()
    var row_max_vx = List[Int]()

    # 2. Mark surface voxels & record scanline X-ray crossings from all mesh triangles
    var ic = len(res.mesh.indices)
    var surf_thresh_sq = (vs * Float32(0.82)) * (vs * Float32(0.82))
    var jitter_y = vs * Float32(1.37e-4)
    var jitter_z = vs * Float32(2.71e-4)

    for t in range(0, ic - 2, 3):
        var i0 = res.mesh.indices[t]
        var i1 = res.mesh.indices[t + 1]
        var i2 = res.mesh.indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var p0 = Vec3(res.mesh.positions[i0 * 3], res.mesh.positions[i0 * 3 + 1], res.mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(res.mesh.positions[i1 * 3], res.mesh.positions[i1 * 3 + 1], res.mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(res.mesh.positions[i2 * 3], res.mesh.positions[i2 * 3 + 1], res.mesh.positions[i2 * 3 + 2])
        var tlo = Vec3(min(p0.x, min(p1.x, p2.x)), min(p0.y, min(p1.y, p2.y)), min(p0.z, min(p1.z, p2.z)))
        var thi = Vec3(max(p0.x, max(p1.x, p2.x)), max(p0.y, max(p1.y, p2.y)), max(p0.z, max(p1.z, p2.z)))
        var x0 = max(1, Int(floor((tlo.x - origin.x) / vs)) - 1)
        var x1 = min(nx - 2, Int(floor((thi.x - origin.x) / vs)) + 1)
        var y0 = max(1, Int(floor((tlo.y - origin.y) / vs)) - 1)
        var y1 = min(ny - 2, Int(floor((thi.y - origin.y) / vs)) + 1)
        var z0 = max(1, Int(floor((tlo.z - origin.z) / vs)) - 1)
        var z1 = min(nz - 2, Int(floor((thi.z - origin.z) / vs)) + 1)

        for vy in range(y0, y1 + 1):
            var wy = origin.y + (Float32(vy) + Float32(0.5)) * vs
            for vz in range(z0, z1 + 1):
                var wz = origin.z + (Float32(vz) + Float32(0.5)) * vs

                # Surface voxelization
                for vx in range(x0, x1 + 1):
                    var wx = origin.x + (Float32(vx) + Float32(0.5)) * vs
                    var already: Bool
                    if sparse_mode:
                        already = _pack_voxel_key(vx, vy, vz) in voxel_map
                    else:
                        already = dense_idx[(vy * nz + vz) * nx + vx] >= 0
                    if (not already) and _point_tri_dist_sq(Vec3(wx, wy, wz), p0, p1, p2) <= surf_thresh_sq:
                        var uid = len(vox_x)
                        vox_x.append(vx)
                        vox_y.append(vy)
                        vox_z.append(vz)
                        if sparse_mode:
                            voxel_map[_pack_voxel_key(vx, vy, vz)] = uid
                        else:
                            dense_idx[(vy * nz + vz) * nx + vx] = uid
                        var rkey = _pack_row_key(vy, vz)
                        var ri = row_index.get(rkey, -1)
                        if ri >= 0:
                            if vx < row_min_vx[ri]:
                                row_min_vx[ri] = vx
                            if vx > row_max_vx[ri]:
                                row_max_vx[ri] = vx
                        else:
                            ri = len(row_vy)
                            row_index[rkey] = ri
                            row_vy.append(vy)
                            row_vz.append(vz)
                            row_hit_x.append(List[Float32]())
                            row_hit_sign.append(List[Int]())
                            row_min_vx.append(vx)
                            row_max_vx.append(vx)

                # Exact X-ray winding crossing for this (vy, vz) scanline
                var hit = _ray_tri_x_hit(wy + jitter_y, wz + jitter_z, p0, p1, p2)
                if hit[0]:
                    var rkey = _pack_row_key(vy, vz)
                    var ri = row_index.get(rkey, -1)
                    if ri < 0:
                        ri = len(row_vy)
                        row_index[rkey] = ri
                        row_vy.append(vy)
                        row_vz.append(vz)
                        row_hit_x.append(List[Float32]())
                        row_hit_sign.append(List[Int]())
                        var hvx = max(1, min(nx - 2, Int(floor((hit[1] - origin.x) / vs))))
                        row_min_vx.append(hvx)
                        row_max_vx.append(hvx)
                    row_hit_x[ri].append(hit[1])
                    row_hit_sign[ri].append(hit[2])

    # 2b. Winding-number-aware interior solid fill along active (vy, vz) scanlines
    #     Closed rows (`net_w == 0`) fill directly; non-watertight open rows (`net_w != 0`)
    #     collect candidate voxels and evaluate `WindingBvh.eval_winding` in parallel via
    #     `run_parallel_ctx` when a ready `JobPool` is supplied (bit-identical vs serial, #052).
    var open_cand_vx = List[Int]()
    var open_cand_vy = List[Int]()
    var open_cand_vz = List[Int]()
    for ri in range(len(row_vy)):
        var vy = row_vy[ri]
        var vz = row_vz[ri]
        var n_hits = len(row_hit_x[ri])
        var lo_x = max(1, row_min_vx[ri])
        var hi_x = min(nx - 2, row_max_vx[ri])
        if hi_x < lo_x:
            continue

        # Sort hits by X (tiny insertion sort, typically 2..8 hits)
        var net_w = 0
        for a in range(n_hits):
            net_w += row_hit_sign[ri][a]
            var kx = row_hit_x[ri][a]
            var ks = row_hit_sign[ri][a]
            var b = a - 1
            while b >= 0 and row_hit_x[ri][b] > kx:
                row_hit_x[ri][b + 1] = row_hit_x[ri][b]
                row_hit_sign[ri][b + 1] = row_hit_sign[ri][b]
                b -= 1
            row_hit_x[ri][b + 1] = kx
            row_hit_sign[ri][b + 1] = ks

        if n_hits >= 2 and net_w == 0:
            # Closed scanline: walk signed winding crossings from left to right
            var hi_ptr = 0
            var w_acc = 0
            for vx in range(lo_x, hi_x + 1):
                var wx = origin.x + (Float32(vx) + Float32(0.5)) * vs
                while hi_ptr < n_hits and row_hit_x[ri][hi_ptr] < wx:
                    w_acc += row_hit_sign[ri][hi_ptr]
                    hi_ptr += 1
                if w_acc != 0:
                    var already: Bool
                    if sparse_mode:
                        already = _pack_voxel_key(vx, vy, vz) in voxel_map
                    else:
                        already = dense_idx[(vy * nz + vz) * nx + vx] >= 0
                    if not already:
                        var uid = len(vox_x)
                        vox_x.append(vx)
                        vox_y.append(vy)
                        vox_z.append(vz)
                        if sparse_mode:
                            voxel_map[_pack_voxel_key(vx, vy, vz)] = uid
                        else:
                            dense_idx[(vy * nz + vz) * nx + vx] = uid
        elif net_w != 0:
            # Non-watertight/open mesh row: scan full X span `[1, nx - 2]` because a missing wall
            # leaves `row_min_vx..row_max_vx` one-sided; O(log T) WindingBvh rejects exterior air (#052).
            res.winding_fallback_rows += 1
            for vx in range(1, nx - 1):
                var already: Bool
                if sparse_mode:
                    already = _pack_voxel_key(vx, vy, vz) in voxel_map
                else:
                    already = dense_idx[(vy * nz + vz) * nx + vx] >= 0
                if not already:
                    open_cand_vx.append(vx)
                    open_cand_vy.append(vy)
                    open_cand_vz.append(vz)

    var n_open_cand = len(open_cand_vx)
    if n_open_cand > 0:
        var winding_bvh = WindingBvh.build(res.mesh.positions, res.mesh.indices)
        var open_cand_inside = List[UInt8](length=n_open_cand, fill=UInt8(0))
        var run_par_winding = False
        if eff_pool_addr != 0 and n_open_cand >= 2:
            ref wpool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=eff_pool_addr)[unsafe_offset=0]
            if wpool.ready():
                run_par_winding = True
        if run_par_winding:
            ref wpool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=eff_pool_addr)[unsafe_offset=0]
            var n_chunks = min(n_open_cand, max(2, (wpool.workers + 1) * 4))
            var chunk_size = (n_open_cand + n_chunks - 1) // n_chunks
            var actual_chunks = (n_open_cand + chunk_size - 1) // chunk_size
            var wctx = _WindingOpenFillCtx(
                Int(Pointer(to=winding_bvh)),
                Int(open_cand_vx.unsafe_ptr()),
                Int(open_cand_vy.unsafe_ptr()),
                Int(open_cand_vz.unsafe_ptr()),
                Int(open_cand_inside.unsafe_ptr()),
                origin.x,
                origin.y,
                origin.z,
                vs,
                n_open_cand,
                chunk_size,
            )
            run_parallel_ctx(wpool, actual_chunks, wctx, _winding_open_fill_worker)
            _ = len(winding_bvh.nodes) + len(open_cand_vx) + len(open_cand_vy) + len(open_cand_vz) + len(open_cand_inside)
            res.used_parallel_winding = True
        else:
            for k in range(n_open_cand):
                var wx = origin.x + (Float32(open_cand_vx[k]) + Float32(0.5)) * vs
                var wy = origin.y + (Float32(open_cand_vy[k]) + Float32(0.5)) * vs
                var wz = origin.z + (Float32(open_cand_vz[k]) + Float32(0.5)) * vs
                var wn = winding_bvh.eval_winding(Vec3(wx, wy, wz))
                if abs(wn) >= Float32(0.45):
                    open_cand_inside[k] = UInt8(1)
        for k in range(n_open_cand):
            if open_cand_inside[k] != 0:
                var vx = open_cand_vx[k]
                var vy = open_cand_vy[k]
                var vz = open_cand_vz[k]
                var uid = len(vox_x)
                vox_x.append(vx)
                vox_y.append(vy)
                vox_z.append(vz)
                if sparse_mode:
                    voxel_map[_pack_voxel_key(vx, vy, vz)] = uid
                else:
                    dense_idx[(vy * nz + vz) * nx + vx] = uid

    var n_occ = len(vox_x)
    res.occupied_voxels = n_occ
    if n_occ == 0:
        res.mesh.joints = List[UInt16](length=vc * 4, fill=UInt16(0))
        res.mesh.weights = List[Float32](length=vc * 4, fill=Float32(0.0))
        for i in range(vc):
            res.mesh.weights[i * 4] = Float32(1.0)
            res.fallback_vertices += 1
        return res^

    # 3. Pre-map each vertex to its nearest occupied active voxel index
    var vert_vox = List[Int](length=vc, fill=-1)
    for i in range(vc):
        var vx = max(0, min(nx - 1, Int(floor((res.mesh.positions[i * 3] - origin.x) / vs))))
        var vy = max(0, min(ny - 1, Int(floor((res.mesh.positions[i * 3 + 1] - origin.y) / vs))))
        var vz = max(0, min(nz - 1, Int(floor((res.mesh.positions[i * 3 + 2] - origin.z) / vs))))
        var found: Int
        if sparse_mode:
            found = voxel_map.get(_pack_voxel_key(vx, vy, vz), -1)
        else:
            found = dense_idx[(vy * nz + vz) * nx + vx]
        if found < 0:
            for r in range(1, 3):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        for dx in range(-r, r + 1):
                            var tx = vx + dx
                            var ty = vy + dy
                            var tz = vz + dz
                            if tx >= 0 and tx < nx and ty >= 0 and ty < ny and tz >= 0 and tz < nz:
                                var cand: Int
                                if sparse_mode:
                                    cand = voxel_map.get(_pack_voxel_key(tx, ty, tz), -1)
                                else:
                                    cand = dense_idx[(ty * nz + tz) * nx + tx]
                                if cand >= 0:
                                    found = cand
                                    break
                        if found >= 0:
                            break
                    if found >= 0:
                        break
                if found >= 0:
                    break
        vert_vox[i] = found

    # 4. Build CSR 26-neighbor adjacency graph over active occupied voxels ONCE
    var nb_dx = List[Int](capacity=26)
    var nb_dy = List[Int](capacity=26)
    var nb_dz = List[Int](capacity=26)
    var nb_len = List[Float32](capacity=26)
    for dy in range(-1, 2):
        for dz in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                nb_dx.append(dx)
                nb_dy.append(dy)
                nb_dz.append(dz)
                nb_len.append(sqrt(Float32(dx * dx + dy * dy + dz * dz)) * vs)

    var csr_off = List[Int](length=n_occ + 1, fill=0)
    var csr_nbr = List[Int](capacity=n_occ * 12)
    var csr_cost = List[Float32](capacity=n_occ * 12)
    for u in range(n_occ):
        var cx = vox_x[u]
        var cy = vox_y[u]
        var cz = vox_z[u]
        for k in range(26):
            var tx = cx + nb_dx[k]
            var ty = cy + nb_dy[k]
            var tz = cz + nb_dz[k]
            if tx < 0 or tx >= nx or ty < 0 or ty >= ny or tz < 0 or tz >= nz:
                continue
            var nid: Int
            if sparse_mode:
                nid = voxel_map.get(_pack_voxel_key(tx, ty, tz), -1)
            else:
                nid = dense_idx[(ty * nz + tz) * nx + tx]
            if nid >= 0:
                csr_nbr.append(nid)
                csr_cost.append(nb_len[k])
        csr_off[u + 1] = len(csr_nbr)

    # 5. Deterministic Binary-Heap Geodesic Dijkstra per bone strictly inside active voxels
    #    Parallelizes across CPU cores via `JobPool` + `run_parallel_ctx` when `pool_address != 0` (#052).
    var inf_d = Float32(1.0e12)
    var vert_dists = List[Float32](length=vc * nb, fill=inf_d)

    if eff_pool_addr != 0 and nb >= 2:
        ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=eff_pool_addr)[unsafe_offset=0]
        var d_ctx = _GeodesicBoneDijkstraCtx(
            Int(Pointer(to=bones)),
            Int(Pointer(to=vox_x)),
            Int(Pointer(to=vox_y)),
            Int(Pointer(to=vox_z)),
            Int(Pointer(to=csr_off)),
            Int(Pointer(to=csr_nbr)),
            Int(Pointer(to=csr_cost)),
            Int(Pointer(to=vert_vox)),
            Int(vert_dists.unsafe_ptr()),
            origin.x,
            origin.y,
            origin.z,
            vs,
            n_occ,
            vc,
            nb,
            inf_d,
        )
        run_parallel_ctx(pool, nb, d_ctx, _geodesic_dijkstra_bone_worker)
        # Keep read-only CSR/voxel lists alive across parallel worker execution
        _ = len(vox_x) + len(vox_y) + len(vox_z) + len(csr_off) + len(csr_nbr) + len(csr_cost) + len(vert_vox)
        res.used_parallel_dijkstra = True
    else:
        var dist = List[Float32](length=n_occ, fill=inf_d)
        var heap = MinHeap[UInt32, Int]()
        for bi in range(nb):
            ref bn = bones[bi]
            for u in range(n_occ):
                dist[u] = inf_d
            heap.clear()
            var seed_r = max(bn.radius, vs * Float32(0.85))
            var b_min_x = min(bn.head.x, bn.tail.x) - seed_r
            var b_max_x = max(bn.head.x, bn.tail.x) + seed_r
            var b_min_y = min(bn.head.y, bn.tail.y) - seed_r
            var b_max_y = max(bn.head.y, bn.tail.y) + seed_r
            var b_min_z = min(bn.head.z, bn.tail.z) - seed_r
            var b_max_z = max(bn.head.z, bn.tail.z) + seed_r
            var seeded = False

            for u in range(n_occ):
                var wx = origin.x + (Float32(vox_x[u]) + Float32(0.5)) * vs
                if wx < b_min_x or wx > b_max_x:
                    continue
                var wy = origin.y + (Float32(vox_y[u]) + Float32(0.5)) * vs
                if wy < b_min_y or wy > b_max_y:
                    continue
                var wz = origin.z + (Float32(vox_z[u]) + Float32(0.5)) * vs
                if wz < b_min_z or wz > b_max_z:
                    continue
                var sd = _point_segment_dist(Vec3(wx, wy, wz), bn.head, bn.tail)
                if sd <= seed_r:
                    dist[u] = sd
                    heap.push(f32_to_sortable_u32(sd), u)
                    seeded = True

            # Preserve the gap to the surface when a bone misses the occupied volume.
            if not seeded:
                var best_u = -1
                var best_sd = inf_d
                for u in range(n_occ):
                    var wx = origin.x + (Float32(vox_x[u]) + Float32(0.5)) * vs
                    var wy = origin.y + (Float32(vox_y[u]) + Float32(0.5)) * vs
                    var wz = origin.z + (Float32(vox_z[u]) + Float32(0.5)) * vs
                    var sd = _point_segment_dist(Vec3(wx, wy, wz), bn.head, bn.tail)
                    if sd < best_sd:
                        best_sd = sd
                        best_u = u
                if best_u >= 0:
                    dist[best_u] = best_sd
                    heap.push(f32_to_sortable_u32(best_sd), best_u)

            # Binary-heap Dijkstra propagation
            while len(heap) > 0:
                var item = heap.pop()
                var cd = sortable_u32_to_f32(item.key)
                var u = item.value
                if cd > dist[u] + Float32(1.0e-5):
                    continue
                var es = csr_off[u]
                var ee = csr_off[u + 1]
                for ei in range(es, ee):
                    var v = csr_nbr[ei]
                    var nd = cd + csr_cost[ei]
                    if nd + Float32(1.0e-5) < dist[v]:
                        dist[v] = nd
                        heap.push(f32_to_sortable_u32(nd), v)

            for i in range(vc):
                var vv = vert_vox[i]
                if vv >= 0:
                    vert_dists[i * nb + bi] = dist[vv]

    # 6. Save per-vertex geodesic distances & continuous inverse-geodesic weighting (det_pow) + Laplacian smoothing
    res.vert_dists = vert_dists.copy()
    var eps_d = max(vs * Float32(0.5), Float32(1.0e-3))
    var pwr = max(Float32(0.5), min(Float32(12.0), falloff_power))
    var full_w = List[Float32](length=vc * nb, fill=Float32(0.0))

    for i in range(vc):
        var p = Vec3(res.mesh.positions[i * 3], res.mesh.positions[i * 3 + 1], res.mesh.positions[i * 3 + 2])
        var any_geo = False
        var row_sum = Float32(0.0)
        for bi in range(nb):
            var d = vert_dists[i * nb + bi]
            if d < inf_d * Float32(0.5):
                any_geo = True
                var base = d + eps_d
                var w = det_pow(base, -pwr)
                full_w[i * nb + bi] = w
                row_sum += w
        if any_geo and row_sum > Float32(1.0e-12):
            res.bound_vertices += 1
            var inv_s = Float32(1.0) / row_sum
            for bi in range(nb):
                full_w[i * nb + bi] *= inv_s
        else:
            res.fallback_vertices += 1
            var best_b = 0
            var best_sd = inf_d
            for bi in range(nb):
                var sd = _point_segment_dist(p, bones[bi].head, bones[bi].tail)
                if sd < best_sd:
                    best_sd = sd
                    best_b = bi
            full_w[i * nb + best_b] = Float32(1.0)

    if smooth_iterations > 0 and smooth_lambda > Float32(0.0):
        res.used_parallel_laplacian = _laplacian_smooth_weights(
            vc,
            nb,
            res.mesh.positions,
            res.mesh.indices,
            full_w,
            smooth_iterations,
            smooth_lambda,
            vs,
            pool_address=eff_pool_addr,
        )

    # 7. Extract top-8 (top-4 primary + optional top-4 extra) normalized skin weights per vertex
    var use_8 = nb > 4
    res.mesh.joints = List[UInt16](length=vc * 4, fill=UInt16(0))
    res.mesh.weights = List[Float32](length=vc * 4, fill=Float32(0.0))
    if use_8:
        res.mesh.joints_extra = List[UInt16](length=vc * 4, fill=UInt16(0))
        res.mesh.weights_extra = List[Float32](length=vc * 4, fill=Float32(0.0))
    else:
        res.mesh.joints_extra.clear()
        res.mesh.weights_extra.clear()
    var top_k = 8 if use_8 else 4
    for i in range(vc):
        var top_b = List[Int](length=8, fill=0)
        var top_w = List[Float32](length=8, fill=Float32(0.0))
        for bi in range(nb):
            var w = full_w[i * nb + bi]
            if w <= Float32(0.0):
                continue
            for slot in range(top_k):
                if w > top_w[slot]:
                    for sh in range(top_k - 1, slot, -1):
                        top_w[sh] = top_w[sh - 1]
                        top_b[sh] = top_b[sh - 1]
                    top_w[slot] = w
                    top_b[slot] = bi
                    break

        var wsum = Float32(0.0)
        for slot in range(top_k):
            wsum += top_w[slot]
        if wsum < Float32(1.0e-8):
            top_w[0] = Float32(1.0)
            wsum = Float32(1.0)
        var inv_sum = Float32(1.0) / wsum
        for slot in range(4):
            res.mesh.joints[i * 4 + slot] = UInt16(top_b[slot])
            res.mesh.weights[i * 4 + slot] = top_w[slot] * inv_sum
        if use_8:
            for slot in range(4):
                res.mesh.joints_extra[i * 4 + slot] = UInt16(top_b[4 + slot])
                res.mesh.weights_extra[i * 4 + slot] = top_w[4 + slot] * inv_sum

    # 8. Optional Le & Hodgins (2016) Center-of-Rotation pivot export (full 8-influence when available)
    if compute_cor_pivots and nb >= 2 and len(res.mesh.indices) >= 3:
        if use_8:
            var j8 = List[UInt16](length=vc * 8, fill=UInt16(0))
            var w8 = List[Float32](length=vc * 8, fill=Float32(0.0))
            for i in range(vc):
                for k in range(4):
                    j8[i * 8 + k] = res.mesh.joints[i * 4 + k]
                    w8[i * 8 + k] = res.mesh.weights[i * 4 + k]
                    j8[i * 8 + 4 + k] = res.mesh.joints_extra[i * 4 + k]
                    w8[i * 8 + 4 + k] = res.mesh.weights_extra[i * 4 + k]
            res.mesh.centers = compute_cor_n(
                res.mesh.positions, res.mesh.indices, j8, w8, 8, pool_address=eff_pool_addr
            )
        else:
            res.mesh.centers = compute_cor(
                res.mesh.positions, res.mesh.indices, res.mesh.joints, res.mesh.weights, pool_address=eff_pool_addr
            )
        res.cor_computed = len(res.mesh.centers) == vc * 3
    else:
        res.mesh.centers.clear()
        res.cor_computed = False

    return res^


def bind_mesh_geodesic_voxel_parallel(
    mut pool: JobPool,
    src: NativeMesh,
    bones: List[RigBoneSegment],
    grid_resolution: Int = 28,
    falloff_power: Float32 = Float32(3.5),
    smooth_iterations: Int = 2,
    smooth_lambda: Float32 = Float32(0.35),
    compute_cor_pivots: Bool = True,
    use_sparse: Bool = False,
) -> GeodesicBindResult:
    """Convenience wrapper dispatching `bind_mesh_geodesic_voxel` open-mesh winding & per-bone CSR Dijkstra on `pool` (#052)."""
    var out = bind_mesh_geodesic_voxel(
        src,
        bones,
        grid_resolution=grid_resolution,
        falloff_power=falloff_power,
        smooth_iterations=smooth_iterations,
        smooth_lambda=smooth_lambda,
        compute_cor_pivots=compute_cor_pivots,
        use_sparse=use_sparse,
        pool_address=Int(Pointer(to=pool)),
    )
    _ = pool.workers
    return out^


struct _InteriorPointGrid(Copyable, Movable):
    """Uniform spatial hash grid over mesh vertices for O(k) radius & exact nearest-vertex queries
    in `_fit_interior_point` (replacing the O(vc) per-endpoint linear scan, #052)."""

    var lo: Vec3
    var cell: Float32
    var inv_cell: Float32
    var dx: Int
    var dy: Int
    var dz: Int
    var start: List[Int]
    var items: List[Int]

    def __init__(out self):
        self.lo = Vec3()
        self.cell = Float32(1.0)
        self.inv_cell = Float32(1.0)
        self.dx = 1
        self.dy = 1
        self.dz = 1
        self.start = List[Int]()
        self.items = List[Int]()

    @staticmethod
    def build(positions: List[Float32], vc: Int, lo: Vec3, hi: Vec3) -> Self:
        var g = Self()
        g.lo = lo
        if vc <= 0:
            return g^
        var ext = max(max(hi.x - lo.x, hi.y - lo.y), hi.z - lo.z)
        if ext <= Float32(1.0e-5):
            ext = Float32(1.0)
        var cells_per_axis = max(1, min(64, Int((Float64(vc) / Float64(8.0)) ** (1.0 / 3.0)) + 1))
        g.cell = (ext / Float32(cells_per_axis)) * Float32(1.0001)
        g.inv_cell = Float32(1.0) / max(Float32(1.0e-6), g.cell)
        g.dx = max(1, min(64, Int((hi.x - lo.x) * g.inv_cell) + 1))
        g.dy = max(1, min(64, Int((hi.y - lo.y) * g.inv_cell) + 1))
        g.dz = max(1, min(64, Int((hi.z - lo.z) * g.inv_cell) + 1))
        var total = g.dx * g.dy * g.dz
        var count = List[Int](length=total + 1, fill=0)
        var cid = List[Int](length=vc, fill=0)
        for i in range(vc):
            var px = positions[i * 3]
            var py = positions[i * 3 + 1]
            var pz = positions[i * 3 + 2]
            var ix = max(0, min(g.dx - 1, Int((px - lo.x) * g.inv_cell)))
            var iy = max(0, min(g.dy - 1, Int((py - lo.y) * g.inv_cell)))
            var iz = max(0, min(g.dz - 1, Int((pz - lo.z) * g.inv_cell)))
            var k = (iz * g.dy + iy) * g.dx + ix
            cid[i] = k
            count[k + 1] += 1
        for k in range(total):
            count[k + 1] += count[k]
        g.start = count.copy()
        g.items = List[Int](length=vc, fill=0)
        var fillp = count^
        for i in range(vc):
            var k = cid[i]
            g.items[fillp[k]] = i
            fillp[k] += 1
        return g^

    @always_inline
    def axis_x(self, x: Float32) -> Int:
        return max(0, min(self.dx - 1, Int((x - self.lo.x) * self.inv_cell)))

    @always_inline
    def axis_y(self, y: Float32) -> Int:
        return max(0, min(self.dy - 1, Int((y - self.lo.y) * self.inv_cell)))

    @always_inline
    def axis_z(self, z: Float32) -> Int:
        return max(0, min(self.dz - 1, Int((z - self.lo.z) * self.inv_cell)))

    @always_inline
    def bucket(self, ix: Int, iy: Int, iz: Int) -> Int:
        return (iz * self.dy + iy) * self.dx + ix


def _fit_interior_point(
    pt: Vec3,
    search_r: Float32,
    vc: Int,
    positions: List[Float32],
    lo: Vec3,
    hi: Vec3,
    wbvh: WindingBvh,
    grid: _InteriorPointGrid,
) -> Tuple[Vec3, Bool]:
    var wn = abs(wbvh.eval_winding(pt))
    # Query only spatial-grid buckets intersecting `[pt - search_r, pt + search_r]`
    var r2 = search_r * search_r
    var sum_p = Vec3(0.0, 0.0, 0.0)
    var w_sum = Float32(0.0)
    var nearest = pt
    var best_d2 = Float32(1.0e30)
    var ix0 = grid.axis_x(pt.x - search_r)
    var ix1 = grid.axis_x(pt.x + search_r)
    var iy0 = grid.axis_y(pt.y - search_r)
    var iy1 = grid.axis_y(pt.y + search_r)
    var iz0 = grid.axis_z(pt.z - search_r)
    var iz1 = grid.axis_z(pt.z + search_r)
    for iz in range(iz0, iz1 + 1):
        for iy in range(iy0, iy1 + 1):
            for ix in range(ix0, ix1 + 1):
                var b = grid.bucket(ix, iy, iz)
                var s = grid.start[b]
                var e = grid.start[b + 1]
                for k in range(s, e):
                    var vi = grid.items[k]
                    var vp = Vec3(positions[vi * 3], positions[vi * 3 + 1], positions[vi * 3 + 2])
                    var d2 = (vp - pt).length_squared()
                    if d2 < best_d2:
                        best_d2 = d2
                        nearest = vp
                    if d2 <= r2:
                        var w = Float32(1.0) / (sqrt(d2) + search_r * Float32(0.25))
                        sum_p = sum_p + vp * w
                        w_sum += w
    if w_sum > Float32(1.0e-6):
        var cand = sum_p * (Float32(1.0) / w_sum)
        var wn_c = abs(wbvh.eval_winding(cand))
        if wn_c >= Float32(0.35):
            # Blend toward local medial centroid (stronger pull when initial point was outside)
            var alpha = Float32(0.85) if wn < Float32(0.35) else Float32(0.35)
            var fitted = pt * (Float32(1.0) - alpha) + cand * alpha
            if abs(wbvh.eval_winding(fitted)) >= Float32(0.35):
                return (fitted, True)
            return (cand, True)
    if wn < Float32(0.35):
        # If no vertex fell within the initial radius AABB (far exterior point), expand
        # shell-by-shell in the uniform grid until exact nearest-vertex convergence.
        if best_d2 > Float32(1.0e28) and len(grid.items) > 0:
            var cx = grid.axis_x(pt.x)
            var cy = grid.axis_y(pt.y)
            var cz = grid.axis_z(pt.z)
            var max_ring = max(grid.dx, max(grid.dy, grid.dz))
            for ring in range(0, max_ring):
                if best_d2 < Float32(1.0e28):
                    var min_outer = Float32(1.0e30)
                    if cx - ring >= 0:
                        var d = max(Float32(0.0), pt.x - (grid.lo.x + Float32(cx - ring + 1) * grid.cell))
                        min_outer = min(min_outer, d * d)
                    if cx + ring < grid.dx:
                        var d = max(Float32(0.0), (grid.lo.x + Float32(cx + ring) * grid.cell) - pt.x)
                        min_outer = min(min_outer, d * d)
                    if cy - ring >= 0:
                        var d = max(Float32(0.0), pt.y - (grid.lo.y + Float32(cy - ring + 1) * grid.cell))
                        min_outer = min(min_outer, d * d)
                    if cy + ring < grid.dy:
                        var d = max(Float32(0.0), (grid.lo.y + Float32(cy + ring) * grid.cell) - pt.y)
                        min_outer = min(min_outer, d * d)
                    if cz - ring >= 0:
                        var d = max(Float32(0.0), pt.z - (grid.lo.z + Float32(cz - ring + 1) * grid.cell))
                        min_outer = min(min_outer, d * d)
                    if cz + ring < grid.dz:
                        var d = max(Float32(0.0), (grid.lo.z + Float32(cz + ring) * grid.cell) - pt.z)
                        min_outer = min(min_outer, d * d)
                    if min_outer >= best_d2:
                        break
                var rx0 = max(0, cx - ring)
                var rx1 = min(grid.dx - 1, cx + ring)
                var ry0 = max(0, cy - ring)
                var ry1 = min(grid.dy - 1, cy + ring)
                var rz0 = max(0, cz - ring)
                var rz1 = min(grid.dz - 1, cz + ring)
                for iz in range(rz0, rz1 + 1):
                    var on_z = (iz == cz - ring) or (iz == cz + ring)
                    for iy in range(ry0, ry1 + 1):
                        var on_yz = on_z or (iy == cy - ring) or (iy == cy + ring)
                        for ix in range(rx0, rx1 + 1):
                            if ring > 0 and not on_yz and ix != cx - ring and ix != cx + ring:
                                continue
                            var b = grid.bucket(ix, iy, iz)
                            var s = grid.start[b]
                            var e = grid.start[b + 1]
                            for k in range(s, e):
                                var vi = grid.items[k]
                                var vp = Vec3(positions[vi * 3], positions[vi * 3 + 1], positions[vi * 3 + 2])
                                var d2 = (vp - pt).length_squared()
                                if d2 < best_d2:
                                    best_d2 = d2
                                    nearest = vp
        # Pull exterior joint inward along line toward mesh centroid / nearest surface
        var mesh_mid = (lo + hi) * Float32(0.5)
        var base = nearest * Float32(0.75) + mesh_mid * Float32(0.25)
        for s in range(1, 6):
            var t = Float32(s) * Float32(0.2)
            var cand = nearest * (Float32(1.0) - t) + mesh_mid * t
            if abs(wbvh.eval_winding(cand)) >= Float32(0.35):
                return (cand, True)
        return (base, True)
    return (pt, False)


@fieldwise_init
struct _FitInteriorCtx(Copyable, Movable):
    var positions_addr: Int
    var wbvh_addr: Int
    var grid_addr: Int
    var in_pts_addr: Int
    var in_sr_addr: Int
    var out_pts_addr: Int
    var out_changed_addr: Int
    var lo: Vec3
    var hi: Vec3
    var vc: Int


def _fit_interior_endpoint_worker(ctx_addr: Int, ep_idx: Int):
    """Per-endpoint interior winding & centroid query worker for `fit_skeleton_to_mesh_interior` (#052)."""
    ref ctx = Pointer[_FitInteriorCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref positions = Pointer[List[Float32], ImmutAnyOrigin](unsafe_from_address=ctx.positions_addr)[unsafe_offset=0]
    ref wbvh = Pointer[WindingBvh, ImmutAnyOrigin](unsafe_from_address=ctx.wbvh_addr)[unsafe_offset=0]
    ref grid = Pointer[_InteriorPointGrid, ImmutAnyOrigin](unsafe_from_address=ctx.grid_addr)[unsafe_offset=0]
    var in_pts = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=ctx.in_pts_addr)
    var in_sr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx.in_sr_addr)
    var out_pts = Pointer[Vec3, MutAnyOrigin](unsafe_from_address=ctx.out_pts_addr)
    var out_changed = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=ctx.out_changed_addr)
    var res = _fit_interior_point(
        in_pts[unsafe_offset=ep_idx],
        in_sr[unsafe_offset=ep_idx],
        ctx.vc,
        positions,
        ctx.lo,
        ctx.hi,
        wbvh,
        grid,
    )
    out_pts[unsafe_offset=ep_idx] = res[0]
    out_changed[unsafe_offset=ep_idx] = UInt8(1) if res[1] else UInt8(0)


def fit_skeleton_to_mesh_interior(
    src: NativeMesh,
    mut bones: List[RigBoneSegment],
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
) -> Int:
    """Fits skeleton bone heads/tails to the mesh's actual interior geometry using `WindingBvh`,
    a uniform spatial hash grid (`_InteriorPointGrid`), and local cross-sectional vertex centroids
    rather than uniform AABB scaling (#052).
    Parallelizes endpoint queries across `pool_opt` via `run_parallel_ctx` (bit-identical vs serial).
    Returns the number of bone endpoints snapped/refined to the mesh interior."""
    var vc = src.vertex_count()
    var nb = len(bones)
    if vc < 3 or nb == 0 or len(src.indices) < 3:
        return 0

    var lo = Vec3(src.positions[0], src.positions[1], src.positions[2])
    var hi = lo
    for i in range(1, vc):
        var p = Vec3(src.positions[i * 3], src.positions[i * 3 + 1], src.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var ext = hi - lo
    var diag = max(Float32(1.0e-3), ext.length())
    var wbvh = WindingBvh.build(src.positions, src.indices)
    var grid = _InteriorPointGrid.build(src.positions, vc, lo, hi)

    var n_ep = nb * 2
    var in_pts = List[Vec3](capacity=n_ep)
    var in_sr = List[Float32](capacity=n_ep)
    for bi in range(nb):
        var sr = max(bones[bi].radius * Float32(2.2), diag * Float32(0.10))
        in_pts.append(bones[bi].head)
        in_sr.append(sr)
        in_pts.append(bones[bi].tail)
        in_sr.append(sr)
    var out_pts = List[Vec3](length=n_ep, fill=Vec3())
    var out_changed = List[UInt8](length=n_ep, fill=UInt8(0))

    var run_par = False
    if n_ep >= 2 and pool_opt:
        if pool_opt.value()[].ready():
            run_par = True
    if run_par:
        var fctx = _FitInteriorCtx(
            Int(Pointer(to=src.positions)),
            Int(Pointer(to=wbvh)),
            Int(Pointer(to=grid)),
            Int(in_pts.unsafe_ptr()),
            Int(in_sr.unsafe_ptr()),
            Int(out_pts.unsafe_ptr()),
            Int(out_changed.unsafe_ptr()),
            lo,
            hi,
            vc,
        )
        run_parallel_ctx(pool_opt.value()[], n_ep, fctx, _fit_interior_endpoint_worker)
        _ = len(wbvh.nodes) + len(grid.items) + len(grid.start) + len(in_pts) + len(in_sr) + len(out_pts) + len(out_changed) + len(src.positions)
    else:
        for ep in range(n_ep):
            var r = _fit_interior_point(in_pts[ep], in_sr[ep], vc, src.positions, lo, hi, wbvh, grid)
            out_pts[ep] = r[0]
            out_changed[ep] = UInt8(1) if r[1] else UInt8(0)

    var refined = 0
    for bi in range(nb):
        bones[bi].head = out_pts[bi * 2]
        if out_changed[bi * 2] != 0:
            refined += 1
        bones[bi].tail = out_pts[bi * 2 + 1]
        if out_changed[bi * 2 + 1] != 0:
            refined += 1
        # Keep non-degenerate bone length
        if (bones[bi].tail - bones[bi].head).length() < diag * Float32(0.01):
            bones[bi].tail = bones[bi].head + Vec3(0.0, diag * Float32(0.03), 0.0)
    # Re-weld child heads to parent tails/heads along kinematic chain to preserve connected hierarchy
    for bi in range(1, nb):
        var p = bones[bi].parent
        if p >= 0 and p < bi:
            var dist_pt = (bones[bi].head - bones[p].tail).length()
            if dist_pt < diag * Float32(0.08):
                bones[bi].head = bones[p].tail
    return refined


@always_inline
def _reeb_axis_val(p: Vec3, axis: Int) -> Float32:
    return p.x if axis == 0 else (p.y if axis == 1 else p.z)


@always_inline
def _reeb_set_axis_val(p: Vec3, axis: Int, v: Float32) -> Vec3:
    if axis == 0:
        return Vec3(v, p.y, p.z)
    if axis == 1:
        return Vec3(p.x, v, p.z)
    return Vec3(p.x, p.y, v)


def _reeb_uf_find(mut parent: List[Int], x0: Int) -> Int:
    var x = x0
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _reeb_uf_union(mut parent: List[Int], a: Int, b: Int):
    var ra = _reeb_uf_find(parent, a)
    var rb = _reeb_uf_find(parent, b)
    if ra != rb:
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb


struct _ReebSlabNode(Copyable, Movable):
    var slab: Int
    var center: Vec3
    var radius: Float32
    var tris: List[Int]
    var verts: List[Int]

    def __init__(out self, slab: Int, center: Vec3, radius: Float32):
        self.slab = slab
        self.center = center
        self.radius = radius
        self.tris = List[Int]()
        self.verts = List[Int]()

    def __init__(out self, *, copy: Self):
        self.slab = copy.slab
        self.center = copy.center
        self.radius = copy.radius
        self.tris = copy.tris.copy()
        self.verts = copy.verts.copy()


def _reeb_edge_plane_sample(
    p0: Vec3, p1: Vec3, axis: Int, target: Float32, mut pts: List[Vec3]
):
    var c0 = _reeb_axis_val(p0, axis) - target
    var c1 = _reeb_axis_val(p1, axis) - target
    if (c0 <= Float32(0.0) and c1 >= Float32(0.0)) or (c0 >= Float32(0.0) and c1 <= Float32(0.0)):
        var denom = c1 - c0
        if abs(denom) > Float32(1.0e-7):
            var t = max(Float32(0.0), min(Float32(1.0), -c0 / denom))
            pts.append(p0 + (p1 - p0) * t)


def _reeb_add_unique_int(mut arr: List[Int], v: Int):
    for i in range(len(arr)):
        if arr[i] == v:
            return
    arr.append(v)


def _reeb_cluster_triangles(
    positions: List[Float32],
    indices: List[Int],
    vc: Int,
    tri_list: List[Int],
) -> List[List[Int]]:
    """Partitions `tri_list` into mesh-topology connected components (triangles sharing >= 1 vertex)."""
    var n_t = len(tri_list)
    var comps = List[List[Int]]()
    if n_t == 0:
        return comps^
    var uf = List[Int](capacity=n_t)
    for i in range(n_t):
        uf.append(i)
    var vert_owner = List[Int](length=vc, fill=-1)
    for k in range(n_t):
        var t = tri_list[k]
        var i0 = indices[t * 3]
        var i1 = indices[t * 3 + 1]
        var i2 = indices[t * 3 + 2]
        if i0 >= 0 and i0 < vc:
            if vert_owner[i0] >= 0:
                _reeb_uf_union(uf, vert_owner[i0], k)
            else:
                vert_owner[i0] = k
        if i1 >= 0 and i1 < vc:
            if vert_owner[i1] >= 0:
                _reeb_uf_union(uf, vert_owner[i1], k)
            else:
                vert_owner[i1] = k
        if i2 >= 0 and i2 < vc:
            if vert_owner[i2] >= 0:
                _reeb_uf_union(uf, vert_owner[i2], k)
            else:
                vert_owner[i2] = k
    var root_to_cid = List[Int](length=n_t, fill=-1)
    for k in range(n_t):
        var r = _reeb_uf_find(uf, k)
        var cid = root_to_cid[r]
        if cid < 0:
            cid = len(comps)
            root_to_cid[r] = cid
            comps.append(List[Int]())
        comps[cid].append(tri_list[k])
    _ = len(positions)
    return comps^


def extract_medial_skeleton_from_mesh(
    src: NativeMesh,
    num_segments: Int = 6,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
) -> List[RigBoneSegment]:
    """Extracts a data-driven branching medial-axis bone hierarchy directly from `src` via
    mesh-topology connected-component slab clustering, Reeb-graph fork detection, and
    perpendicular lateral protrusion limb extraction (#052)."""
    var bones = List[RigBoneSegment]()
    var vc = src.vertex_count()
    if vc < 3:
        return bones^
    var lo = Vec3(src.positions[0], src.positions[1], src.positions[2])
    var hi = lo
    for i in range(1, vc):
        var p = Vec3(src.positions[i * 3], src.positions[i * 3 + 1], src.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var ext = hi - lo
    var diag = max(Float32(1.0e-3), ext.length())
    var n_seg = max(2, min(14, num_segments))

    # Choose primary axis (0=X, 1=Y, 2=Z)
    var axis = 1
    if ext.x > ext.y and ext.x >= ext.z:
        axis = 0
    elif ext.z > ext.y and ext.z > ext.x:
        axis = 2
    var ax_lo = _reeb_axis_val(lo, axis)
    var ax_hi = _reeb_axis_val(hi, axis)
    var span = max(Float32(1.0e-3), ax_hi - ax_lo)

    # Fallback for point-cloud meshes without triangle topology
    var tc = len(src.indices) // 3
    if tc == 0:
        var centers = List[Vec3](capacity=n_seg + 1)
        var radii = List[Float32](capacity=n_seg + 1)
        var half_slab_pc = span / Float32(n_seg) * Float32(0.75)
        for si in range(n_seg + 1):
            var target = ax_lo + span * (Float32(si) / Float32(n_seg))
            var sum_p = Vec3(0.0, 0.0, 0.0)
            var cnt = 0
            for vi in range(vc):
                var vp = Vec3(src.positions[vi * 3], src.positions[vi * 3 + 1], src.positions[vi * 3 + 2])
                if abs(_reeb_axis_val(vp, axis) - target) <= half_slab_pc:
                    sum_p = sum_p + vp
                    cnt += 1
            var c_pt = _reeb_set_axis_val(
                sum_p * (Float32(1.0) / Float32(cnt)) if cnt > 0 else (lo + hi) * Float32(0.5),
                axis,
                target,
            )
            var r_acc = Float32(0.0)
            if cnt > 0:
                for vi in range(vc):
                    var vp = Vec3(src.positions[vi * 3], src.positions[vi * 3 + 1], src.positions[vi * 3 + 2])
                    if abs(_reeb_axis_val(vp, axis) - target) <= half_slab_pc:
                        r_acc += (vp - c_pt).length()
                r_acc /= Float32(cnt)
            centers.append(c_pt)
            radii.append(max(Float32(0.02), r_acc * Float32(0.6)))
        for si in range(n_seg):
            var bname = "medial_root" if si == 0 else ("medial_" + String(si))
            bones.append(RigBoneSegment(bname, si - 1, centers[si], centers[si + 1], radii[si]))
        return bones^

    # Precompute valid triangle axis intervals [tri_min, tri_max]
    var tri_min = List[Float32](length=tc, fill=Float32(1.0e30))
    var tri_max = List[Float32](length=tc, fill=Float32(-1.0e30))
    var tri_valid = List[Bool](length=tc, fill=False)
    for t in range(tc):
        var i0 = src.indices[t * 3]
        var i1 = src.indices[t * 3 + 1]
        var i2 = src.indices[t * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var c0 = _reeb_axis_val(Vec3(src.positions[i0 * 3], src.positions[i0 * 3 + 1], src.positions[i0 * 3 + 2]), axis)
        var c1 = _reeb_axis_val(Vec3(src.positions[i1 * 3], src.positions[i1 * 3 + 1], src.positions[i1 * 3 + 2]), axis)
        var c2 = _reeb_axis_val(Vec3(src.positions[i2 * 3], src.positions[i2 * 3 + 1], src.positions[i2 * 3 + 2]), axis)
        tri_min[t] = min(c0, min(c1, c2))
        tri_max[t] = max(c0, max(c1, c2))
        tri_valid[t] = True

    # 1. Mesh-topology connected-component slab clustering along primary axis
    var n_slabs = n_seg + 1
    var slab_step = span / Float32(n_seg)
    var half_slab = slab_step * Float32(0.55)
    var nodes = List[_ReebSlabNode]()
    var slab_nodes = List[List[Int]](capacity=n_slabs)
    for _ in range(n_slabs):
        slab_nodes.append(List[Int]())

    for si in range(n_slabs):
        var target = ax_lo + span * (Float32(si) / Float32(n_seg))
        var band_lo = target - half_slab
        var band_hi = target + half_slab
        var slab_tris = List[Int]()
        for t in range(tc):
            if tri_valid[t] and tri_max[t] >= band_lo and tri_min[t] <= band_hi:
                slab_tris.append(t)
        if len(slab_tris) == 0:
            continue

        var comps = _reeb_cluster_triangles(src.positions, src.indices, vc, slab_tris)
        # Keep significant components (always keep largest component in any non-empty slab)
        var max_ct = 0
        for ci in range(len(comps)):
            if len(comps[ci]) > max_ct:
                max_ct = len(comps[ci])
        var min_ct = max(1, min(2, max_ct))

        for ci in range(len(comps)):
            ref ctris = comps[ci]
            if len(ctris) < min_ct and len(ctris) < max_ct:
                continue
            var sample_pts = List[Vec3]()
            var v_seen = List[Int]()
            for ti in range(len(ctris)):
                var t = ctris[ti]
                var i0 = src.indices[t * 3]
                var i1 = src.indices[t * 3 + 1]
                var i2 = src.indices[t * 3 + 2]
                var p0 = Vec3(src.positions[i0 * 3], src.positions[i0 * 3 + 1], src.positions[i0 * 3 + 2])
                var p1 = Vec3(src.positions[i1 * 3], src.positions[i1 * 3 + 1], src.positions[i1 * 3 + 2])
                var p2 = Vec3(src.positions[i2 * 3], src.positions[i2 * 3 + 1], src.positions[i2 * 3 + 2])
                _reeb_add_unique_int(v_seen, i0)
                _reeb_add_unique_int(v_seen, i1)
                _reeb_add_unique_int(v_seen, i2)
                if abs(_reeb_axis_val(p0, axis) - target) <= half_slab:
                    sample_pts.append(p0)
                if abs(_reeb_axis_val(p1, axis) - target) <= half_slab:
                    sample_pts.append(p1)
                if abs(_reeb_axis_val(p2, axis) - target) <= half_slab:
                    sample_pts.append(p2)
                _reeb_edge_plane_sample(p0, p1, axis, target, sample_pts)
                _reeb_edge_plane_sample(p1, p2, axis, target, sample_pts)
                _reeb_edge_plane_sample(p2, p0, axis, target, sample_pts)

            if len(sample_pts) == 0:
                for vi_k in range(len(v_seen)):
                    var vi = v_seen[vi_k]
                    sample_pts.append(Vec3(src.positions[vi * 3], src.positions[vi * 3 + 1], src.positions[vi * 3 + 2]))

            var sum_p = Vec3(0.0, 0.0, 0.0)
            for pi in range(len(sample_pts)):
                sum_p = sum_p + sample_pts[pi]
            var c_pt = _reeb_set_axis_val(
                sum_p * (Float32(1.0) / Float32(max(1, len(sample_pts)))), axis, target
            )
            var r_acc = Float32(0.0)
            for pi in range(len(sample_pts)):
                var dp = sample_pts[pi] - c_pt
                # Perpendicular cross-section radius
                dp = _reeb_set_axis_val(dp, axis, Float32(0.0))
                r_acc += dp.length()
            var rad = max(Float32(0.02), (r_acc / Float32(max(1, len(sample_pts)))) * Float32(0.75))

            var nid = len(nodes)
            var nd = _ReebSlabNode(si, c_pt, rad)
            nd.tris = ctris.copy()
            nd.verts = v_seen^
            nodes.append(nd^)
            slab_nodes[si].append(nid)

    var n_nodes = len(nodes)
    if n_nodes < 2:
        var mid_a = _reeb_set_axis_val((lo + hi) * Float32(0.5), axis, ax_lo)
        var mid_b = _reeb_set_axis_val((lo + hi) * Float32(0.5), axis, ax_hi)
        bones.append(RigBoneSegment("medial_root", -1, mid_a, mid_b, max(Float32(0.03), diag * Float32(0.08))))
        return bones^

    # 2. Build Reeb-graph adjacency between consecutive slabs via shared mesh vertices/triangles
    var reeb_adj = List[List[Int]](capacity=n_nodes)
    for _ in range(n_nodes):
        reeb_adj.append(List[Int]())

    var vert_in_prev = List[Int](length=vc, fill=-1)
    for si in range(n_slabs - 1):
        ref cur_list = slab_nodes[si]
        ref nxt_list = slab_nodes[si + 1]
        if len(cur_list) == 0 or len(nxt_list) == 0:
            continue
        # Mark every vertex touched by each node in slab `si` (use per-node pass so shared verts connect all matching pairs)
        for ci in range(len(cur_list)):
            var u = cur_list[ci]
            for vk in range(len(nodes[u].verts)):
                vert_in_prev[nodes[u].verts[vk]] = u
            for ni in range(len(nxt_list)):
                var v = nxt_list[ni]
                var connected = False
                for vk in range(len(nodes[v].verts)):
                    if vert_in_prev[nodes[v].verts[vk]] == u:
                        connected = True
                        break
                if connected:
                    _reeb_add_unique_int(reeb_adj[u], v)
                    _reeb_add_unique_int(reeb_adj[v], u)
            for vk in range(len(nodes[u].verts)):
                vert_in_prev[nodes[u].verts[vk]] = -1

    # Fallback bridge for any isolated slab node lacking an adjacent-slab edge (coarse gap)
    for si in range(n_slabs - 1):
        ref cur_list = slab_nodes[si]
        ref nxt_list = slab_nodes[si + 1]
        if len(cur_list) == 0 or len(nxt_list) == 0:
            continue
        for ci in range(len(cur_list)):
            var u = cur_list[ci]
            var has_up = False
            for k in range(len(reeb_adj[u])):
                if nodes[reeb_adj[u][k]].slab == si + 1:
                    has_up = True
                    break
            if not has_up and len(reeb_adj[u]) == 0:
                var best_v = nxt_list[0]
                var best_d2 = (nodes[best_v].center - nodes[u].center).length_squared()
                for ni in range(1, len(nxt_list)):
                    var v = nxt_list[ni]
                    var d2 = (nodes[v].center - nodes[u].center).length_squared()
                    if d2 < best_d2:
                        best_d2 = d2
                        best_v = v
                if best_d2 <= (slab_step * Float32(2.5)) * (slab_step * Float32(2.5)):
                    _reeb_add_unique_int(reeb_adj[u], best_v)
                    _reeb_add_unique_int(reeb_adj[best_v], u)

    # 3. Reeb-graph fork detection & root selection
    var mesh_mid = (lo + hi) * Float32(0.5)
    var root_node = 0
    var has_fork = False
    var best_fork_score = Float32(-1.0e30)
    for ni in range(n_nodes):
        var deg = len(reeb_adj[ni])
        if deg >= 3:
            has_fork = True
            # Prefer highest-degree fork node closest to mesh centroid (pelvis/torso hub)
            var d_mid = (nodes[ni].center - mesh_mid).length() / diag
            var score = Float32(deg) * Float32(2.0) - d_mid
            if score > best_fork_score:
                best_fork_score = score
                root_node = ni

    # 4. Deterministic BFS spanning tree emission with guaranteed `parent < child_idx`
    var visited = List[Bool](length=n_nodes, fill=False)
    var node_to_bone = List[Int](length=n_nodes, fill=-1)
    var queue = List[Int](capacity=n_nodes)
    visited[root_node] = True
    queue.append(root_node)

    # Sort root's first neighbor: prefer trunk neighbor along +axis (or largest slab span) so `medial_root` is the trunk bone
    var q_head = 0
    var branch_counter = 0
    while q_head < len(queue):
        var u = queue[q_head]
        q_head += 1
        var nbrs = reeb_adj[u].copy()
        # Deterministic ordering of neighbors: trunk-aligned (+axis) first for root, then ascending slab & spatial coord
        if u == root_node and len(nbrs) > 1:
            var best_idx = 0
            var best_s = Float32(-1.0e30)
            for k in range(len(nbrs)):
                var v = nbrs[k]
                var s_up = _reeb_axis_val(nodes[v].center - nodes[u].center, axis)
                var deg_v = Float32(len(reeb_adj[v]))
                var sc = s_up + deg_v * slab_step * Float32(0.25)
                if sc > best_s:
                    best_s = sc
                    best_idx = k
            if best_idx > 0:
                var tmp = nbrs[0]
                nbrs[0] = nbrs[best_idx]
                nbrs[best_idx] = tmp

        for k in range(len(nbrs)):
            var v = nbrs[k]
            if visited[v]:
                continue
            visited[v] = True
            queue.append(v)
            var parent_bone = node_to_bone[u]
            var b_idx = len(bones)
            var bname: String
            if b_idx == 0:
                bname = "medial_root"
                node_to_bone[u] = 0
                parent_bone = -1
            elif len(reeb_adj[u]) >= 3 and k > 0:
                bname = "reeb_branch_" + String(branch_counter)
                branch_counter += 1
            else:
                bname = "medial_" + String(b_idx)
            var seg_r = max(Float32(0.02), Float32(0.5) * (nodes[u].radius + nodes[v].radius))
            bones.append(RigBoneSegment(bname, parent_bone, nodes[u].center, nodes[v].center, seg_r))
            node_to_bone[v] = b_idx

    # Attach any disconnected mesh components to nearest visited Reeb node (preserves single rooted tree)
    for ni in range(n_nodes):
        if visited[ni]:
            continue
        var best_u = root_node
        var best_d2 = Float32(1.0e30)
        for uj in range(n_nodes):
            if visited[uj]:
                var d2 = (nodes[uj].center - nodes[ni].center).length_squared()
                if d2 < best_d2:
                    best_d2 = d2
                    best_u = uj
        visited[ni] = True
        var p_bone = max(0, node_to_bone[best_u])
        var b_idx = len(bones)
        bones.append(
            RigBoneSegment(
                "reeb_branch_" + String(branch_counter),
                p_bone,
                nodes[best_u].center,
                nodes[ni].center,
                max(Float32(0.02), nodes[ni].radius),
            )
        )
        branch_counter += 1
        node_to_bone[ni] = b_idx

    # 5. Perpendicular lateral-protrusion detection (handles T-pose horizontal arms & quadruped legs
    #    extending perpendicular to the primary spine axis without duplicating primary Reeb branches)
    var sorted_r = List[Float32](capacity=n_nodes)
    for ni in range(n_nodes):
        sorted_r.append(nodes[ni].radius)
    # Insertion sort for deterministic median trunk radius
    for a in range(1, len(sorted_r)):
        var kv = sorted_r[a]
        var b = a - 1
        while b >= 0 and sorted_r[b] > kv:
            sorted_r[b + 1] = sorted_r[b]
            b -= 1
        sorted_r[b + 1] = kv
    var trunk_r = max(Float32(0.03), sorted_r[len(sorted_r) // 2])
    var p_ax0 = (axis + 1) % 3
    var p_ax1 = (axis + 2) % 3
    var emitted_tips = List[Vec3](capacity=n_nodes + 16)
    for ni in range(n_nodes):
        emitted_tips.append(nodes[ni].center)

    var prot_thresh = max(trunk_r * Float32(1.45), span * Float32(0.16))
    var core_cut = max(trunk_r * Float32(0.70), span * Float32(0.06))
    var min_limb_len = max(trunk_r * Float32(0.65), span * Float32(0.10))
    var dedup_r = max(trunk_r * Float32(1.50), span * Float32(0.14))
    var dedup_r2 = dedup_r * dedup_r

    for ni in range(n_nodes):
        if len(nodes[ni].tris) < 2:
            continue
        var c_nd = nodes[ni].center
        var attach_bone = node_to_bone[ni]
        if attach_bone < 0:
            attach_bone = 0
        for p_idx in range(2):
            var pax = p_ax0 if p_idx == 0 else p_ax1
            var c_p = _reeb_axis_val(c_nd, pax)
            var min_off = Float32(0.0)
            var max_off = Float32(0.0)
            for vk in range(len(nodes[ni].verts)):
                var vi = nodes[ni].verts[vk]
                var vp = Vec3(src.positions[vi * 3], src.positions[vi * 3 + 1], src.positions[vi * 3 + 2])
                var off = _reeb_axis_val(vp, pax) - c_p
                if off < min_off:
                    min_off = off
                if off > max_off:
                    max_off = off
            for sgn_i in range(2):
                var sgn = Float32(1.0) if sgn_i == 0 else Float32(-1.0)
                var ext_dir = max_off if sgn > Float32(0.0) else (-min_off)
                if ext_dir < prot_thresh:
                    continue
                # Gather protrusion triangles strictly outside the trunk core along `sgn * pax`
                var prot_tris = List[Int]()
                for tk in range(len(nodes[ni].tris)):
                    var t = nodes[ni].tris[tk]
                    var i0 = src.indices[t * 3]
                    var i1 = src.indices[t * 3 + 1]
                    var i2 = src.indices[t * 3 + 2]
                    var p0 = Vec3(src.positions[i0 * 3], src.positions[i0 * 3 + 1], src.positions[i0 * 3 + 2])
                    var p1 = Vec3(src.positions[i1 * 3], src.positions[i1 * 3 + 1], src.positions[i1 * 3 + 2])
                    var p2 = Vec3(src.positions[i2 * 3], src.positions[i2 * 3 + 1], src.positions[i2 * 3 + 2])
                    var tc_p = (_reeb_axis_val(p0, pax) + _reeb_axis_val(p1, pax) + _reeb_axis_val(p2, pax)) * Float32(1.0 / 3.0)
                    if (tc_p - c_p) * sgn > core_cut:
                        prot_tris.append(t)
                if len(prot_tris) == 0:
                    continue
                var p_comps = _reeb_cluster_triangles(src.positions, src.indices, vc, prot_tris)
                for pci in range(len(p_comps)):
                    ref pctris = p_comps[pci]
                    if len(pctris) == 0:
                        continue
                    var near_o = Float32(1.0e30)
                    var far_o = Float32(-1.0e30)
                    var sum_near = Vec3(0.0, 0.0, 0.0)
                    var cnt_near = 0
                    var sum_mid = Vec3(0.0, 0.0, 0.0)
                    var cnt_mid = 0
                    var sum_far = Vec3(0.0, 0.0, 0.0)
                    var cnt_far = 0
                    var pverts = List[Int]()
                    for tk in range(len(pctris)):
                        var t = pctris[tk]
                        _reeb_add_unique_int(pverts, src.indices[t * 3])
                        _reeb_add_unique_int(pverts, src.indices[t * 3 + 1])
                        _reeb_add_unique_int(pverts, src.indices[t * 3 + 2])
                    for vk in range(len(pverts)):
                        var vi = pverts[vk]
                        var vp = Vec3(src.positions[vi * 3], src.positions[vi * 3 + 1], src.positions[vi * 3 + 2])
                        var o = (_reeb_axis_val(vp, pax) - c_p) * sgn
                        if o < near_o:
                            near_o = o
                        if o > far_o:
                            far_o = o
                    var plen = far_o - max(core_cut * Float32(0.5), near_o)
                    if plen < min_limb_len:
                        continue
                    var mid_o = near_o + (far_o - near_o) * Float32(0.5)
                    var band_p = max(Float32(0.02), (far_o - near_o) * Float32(0.28))
                    for vk in range(len(pverts)):
                        var vi = pverts[vk]
                        var vp = Vec3(src.positions[vi * 3], src.positions[vi * 3 + 1], src.positions[vi * 3 + 2])
                        var o = (_reeb_axis_val(vp, pax) - c_p) * sgn
                        if o <= near_o + band_p:
                            sum_near = sum_near + vp
                            cnt_near += 1
                        if abs(o - mid_o) <= band_p:
                            sum_mid = sum_mid + vp
                            cnt_mid += 1
                        if o >= far_o - band_p:
                            sum_far = sum_far + vp
                            cnt_far += 1
                    if cnt_far == 0:
                        continue
                    var tip_pt = sum_far * (Float32(1.0) / Float32(cnt_far))
                    # Deduplicate against already-emitted primary Reeb nodes / branches
                    var already_covered = False
                    for ek in range(len(emitted_tips)):
                        if (emitted_tips[ek] - tip_pt).length_squared() < dedup_r2:
                            already_covered = True
                            break
                    if already_covered:
                        continue
                    var base_pt = (
                        sum_near * (Float32(1.0) / Float32(cnt_near))
                        if cnt_near > 0
                        else c_nd
                    )
                    var mid_pt = (
                        sum_mid * (Float32(1.0) / Float32(cnt_mid))
                        if cnt_mid > 0
                        else (base_pt + tip_pt) * Float32(0.5)
                    )
                    var limb_r = max(Float32(0.02), min(trunk_r * Float32(0.75), plen * Float32(0.25)))
                    var b0 = len(bones)
                    bones.append(
                        RigBoneSegment(
                            "reeb_limb_" + String(branch_counter) + "_0",
                            attach_bone,
                            c_nd,
                            mid_pt,
                            limb_r,
                        )
                    )
                    bones.append(
                        RigBoneSegment(
                            "reeb_limb_" + String(branch_counter) + "_1",
                            b0,
                            mid_pt,
                            tip_pt,
                            max(Float32(0.02), limb_r * Float32(0.85)),
                        )
                    )
                    branch_counter += 1
                    emitted_tips.append(mid_pt)
                    emitted_tips.append(tip_pt)

    _ = has_fork
    _ = fit_skeleton_to_mesh_interior(src, bones, pool_opt=pool_opt)
    return bones^


# ---------------------------------------------------------------------------
# 2. Closed-Loop Mechanical & Two-Hand Rig Constraint Solver
# ---------------------------------------------------------------------------


struct RigConstraint(Copyable, ImplicitlyCopyable, Movable):
    """Closed-loop distance linkage, coupled gear ratio, or hinge angle limit."""

    var kind: Int
    var node_a: Int
    var node_b: Int
    var target_value: Float32
    var min_limit: Float32
    var max_limit: Float32
    var stiffness: Float32

    def __init__(
        out self,
        kind: Int,
        node_a: Int,
        node_b: Int,
        target_value: Float32 = Float32(1.0),
        min_limit: Float32 = Float32(-3.14159),
        max_limit: Float32 = Float32(3.14159),
        stiffness: Float32 = Float32(1.0),
    ):
        self.kind = kind
        self.node_a = node_a
        self.node_b = node_b
        self.target_value = target_value
        self.min_limit = min_limit
        self.max_limit = max_limit
        self.stiffness = max(Float32(0.0), min(Float32(1.0), stiffness))


def solve_rig_constraints(
    mut positions: List[Vec3],
    mut angles: List[Float32],
    pinned: List[Bool],
    constraints: List[RigConstraint],
    iterations: Int = 12,
) -> Float32:
    """XPBD-style closed-loop constraint solver returning final max residual error."""
    var max_err = Float32(0.0)
    var np = len(positions)
    var na = len(angles)
    for _ in range(max(1, iterations)):
        max_err = Float32(0.0)
        for ci in range(len(constraints)):
            ref c = constraints[ci]
            if c.kind == CONSTRAINT_DISTANCE:
                if c.node_a < 0 or c.node_b < 0 or c.node_a >= np or c.node_b >= np:
                    continue
                var pa = positions[c.node_a]
                var pb = positions[c.node_b]
                var delta = pb - pa
                var dist = delta.length()
                var err = dist - c.target_value
                max_err = max(max_err, abs(err))
                if dist < Float32(1.0e-6):
                    continue
                var pin_a = c.node_a < len(pinned) and pinned[c.node_a]
                var pin_b = c.node_b < len(pinned) and pinned[c.node_b]
                var dir = delta * (Float32(1.0) / dist)
                var corr = err * c.stiffness
                if pin_a and not pin_b:
                    positions[c.node_b] = pb - dir * corr
                elif pin_b and not pin_a:
                    positions[c.node_a] = pa + dir * corr
                elif (not pin_a) and (not pin_b):
                    positions[c.node_a] = pa + dir * (corr * Float32(0.5))
                    positions[c.node_b] = pb - dir * (corr * Float32(0.5))
            elif c.kind == CONSTRAINT_GEAR_RATIO:
                # angle[b] = target_value * angle[a]
                if c.node_a < 0 or c.node_b < 0 or c.node_a >= na or c.node_b >= na:
                    continue
                var desired_b = angles[c.node_a] * c.target_value
                var err = desired_b - angles[c.node_b]
                max_err = max(max_err, abs(err))
                angles[c.node_b] += err * c.stiffness
            elif c.kind == CONSTRAINT_HINGE_LIMIT:
                if c.node_a < 0 or c.node_a >= na:
                    continue
                var ang = angles[c.node_a]
                var clamped = max(c.min_limit, min(c.max_limit, ang))
                var err = clamped - ang
                max_err = max(max_err, abs(err))
                angles[c.node_a] = ang + err * c.stiffness
    return max_err


# ---------------------------------------------------------------------------
# 3. Zero-GPU Multi-Frame Animation Contact-Sheet PNG Renderer
# ---------------------------------------------------------------------------


struct ContactSheetResult(Copyable, Movable):
    """Rendered multi-frame animation contact sheet (RGBA pixels + encoded PNG)."""

    var width: Int
    var height: Int
    var cols: Int
    var rows: Int
    var frame_count: Int
    var pixels: List[UInt32]
    var png_bytes: List[UInt8]
    var total_covered_pixels: Int

    def __init__(out self, width: Int, height: Int, cols: Int, rows: Int, frame_count: Int):
        self.width = max(1, width)
        self.height = max(1, height)
        self.cols = max(1, cols)
        self.rows = max(1, rows)
        self.frame_count = frame_count
        self.pixels = List[UInt32](length=self.width * self.height, fill=UInt32(0xFF141820))
        self.png_bytes = List[UInt8]()
        self.total_covered_pixels = 0


def _draw_line_panel(
    mut pixels: List[UInt32],
    img_w: Int,
    ox: Int,
    oy: Int,
    pw: Int,
    ph: Int,
    x0: Int,
    y0: Int,
    x1: Int,
    y1: Int,
    color: UInt32,
):
    var dx = abs(x1 - x0)
    var dy = -abs(y1 - y0)
    var sx = 1 if x0 < x1 else -1
    var sy = 1 if y0 < y1 else -1
    var err = dx + dy
    var cx = x0
    var cy = y0
    var max_steps = pw + ph + 4
    for _ in range(max_steps):
        if cx >= 0 and cx < pw and cy >= 0 and cy < ph:
            pixels[(oy + cy) * img_w + (ox + cx)] = color
        if cx == x1 and cy == y1:
            break
        var e2 = 2 * err
        if e2 >= dy:
            err += dy
            cx += sx
        if e2 <= dx:
            err += dx
            cy += sy


def render_animation_contact_sheet(
    frames: List[NativeMesh],
    bones_per_frame: List[List[RigBoneSegment]] = List[List[RigBoneSegment]](),
    panel_w: Int = 160,
    panel_h: Int = 160,
    cols: Int = 4,
    yaw_rad: Float32 = Float32(0.55),
    pitch_rad: Float32 = Float32(0.22),
) -> ContactSheetResult:
    """Zero-GPU 8-frame (or NxM) animation contact-sheet PNG renderer with skeleton overlay."""
    var n_frames = len(frames)
    var c = max(1, min(cols, max(1, n_frames)))
    var r = max(1, (n_frames + c - 1) // c)
    var pw = max(32, panel_w)
    var ph = max(32, panel_h)
    var img_w = c * pw
    var img_h = r * ph
    var res = ContactSheetResult(img_w, img_h, c, r, n_frames)
    if n_frames == 0:
        return res^

    # Unified world bounds across all frames so camera scale is consistent across the clip
    var has_any = False
    var lo = Vec3(0, 0, 0)
    var hi = Vec3(0, 0, 0)
    for fi in range(n_frames):
        ref m = frames[fi]
        var vc = m.vertex_count()
        for i in range(vc):
            var p = Vec3(m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2])
            if not has_any:
                lo = p; hi = p; has_any = True
            else:
                lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
                hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var center = (lo + hi) * Float32(0.5)
    var radius = max(Float32(0.05), (hi - lo).length() * Float32(0.58))

    var cy = cos(yaw_rad)
    var sy = sin(yaw_rad)
    var cp = cos(pitch_rad)
    var sp = sin(pitch_rad)
    var cam_fwd = Vec3(sy * cp, sp, cy * cp).normalized()
    var cam_right = Vec3(cy, Float32(0.0), -sy).normalized()
    var cam_up = cam_fwd.cross(cam_right).normalized()
    var light_dir = Vec3(0.45, 0.78, 0.43).normalized()
    var half_w = Float32(pw) * Float32(0.5)
    var half_h = Float32(ph) * Float32(0.5)
    var scale = min(half_w, half_h) * Float32(0.84) / radius

    for fi in range(n_frames):
        var col_i = fi % c
        var row_i = fi // c
        var ox = col_i * pw
        var oy = row_i * ph

        # Panel subtle vertical gradient + 1px border
        for py in range(ph):
            var bg = UInt32(0xFF1A202C) if py < ph - 8 else UInt32(0xFF10141D)
            for px in range(pw):
                var is_edge = (px == 0 or py == 0 or px == pw - 1 or py == ph - 1)
                res.pixels[(oy + py) * img_w + (ox + px)] = UInt32(0xFF334155) if is_edge else bg

        # Telemetry progress bar at bottom of panel
        var prog_w = max(2, Int(Float32(pw - 8) * Float32(fi + 1) / Float32(max(1, n_frames))))
        for py in range(ph - 5, ph - 2):
            for px in range(4, min(pw - 4, 4 + prog_w)):
                res.pixels[(oy + py) * img_w + (ox + px)] = UInt32(0xFF38BDF8)

        # Software z-buffer rasterize frame mesh
        var zbuf = List[Float32](length=pw * ph, fill=Float32(-1.0e9))
        ref mesh = frames[fi]
        var vc = mesh.vertex_count()
        var ic = len(mesh.indices)
        for t in range(0, ic - 2, 3):
            var i0 = mesh.indices[t]
            var i1 = mesh.indices[t + 1]
            var i2 = mesh.indices[t + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
                continue
            var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2]) - center
            var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2]) - center
            var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2]) - center
            var n0 = Vec3(mesh.normals[i0 * 3], mesh.normals[i0 * 3 + 1], mesh.normals[i0 * 3 + 2]) if i0 * 3 + 2 < len(mesh.normals) else Vec3(0, 1, 0)
            var n1 = Vec3(mesh.normals[i1 * 3], mesh.normals[i1 * 3 + 1], mesh.normals[i1 * 3 + 2]) if i1 * 3 + 2 < len(mesh.normals) else Vec3(0, 1, 0)
            var n2 = Vec3(mesh.normals[i2 * 3], mesh.normals[i2 * 3 + 1], mesh.normals[i2 * 3 + 2]) if i2 * 3 + 2 < len(mesh.normals) else Vec3(0, 1, 0)

            var sx0 = half_w + p0.dot(cam_right) * scale
            var sy0 = half_h - p0.dot(cam_up) * scale
            var sz0 = p0.dot(cam_fwd)
            var sx1 = half_w + p1.dot(cam_right) * scale
            var sy1 = half_h - p1.dot(cam_up) * scale
            var sz1 = p1.dot(cam_fwd)
            var sx2 = half_w + p2.dot(cam_right) * scale
            var sy2 = half_h - p2.dot(cam_up) * scale
            var sz2 = p2.dot(cam_fwd)

            var area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
            if abs(area) < Float32(1.0e-4):
                continue
            var inv_area = Float32(1.0) / area
            var min_px = max(1, Int(floor(min(sx0, min(sx1, sx2)))))
            var max_px = min(pw - 2, Int(floor(max(sx0, max(sx1, sx2)))) + 1)
            var min_py = max(1, Int(floor(min(sy0, min(sy1, sy2)))))
            var max_py = min(ph - 8, Int(floor(max(sy0, max(sy1, sy2)))) + 1)

            for py in range(min_py, max_py + 1):
                var fy = Float32(py) + Float32(0.5)
                for px in range(min_px, max_px + 1):
                    var fx = Float32(px) + Float32(0.5)
                    var w0 = ((sx1 - fx) * (sy2 - fy) - (sy1 - fy) * (sx2 - fx)) * inv_area
                    var w1 = ((sx2 - fx) * (sy0 - fy) - (sy2 - fy) * (sx0 - fx)) * inv_area
                    var w2 = Float32(1.0) - w0 - w1
                    if w0 < Float32(-1.0e-4) or w1 < Float32(-1.0e-4) or w2 < Float32(-1.0e-4):
                        continue
                    var z = w0 * sz0 + w1 * sz1 + w2 * sz2
                    var zidx = py * pw + px
                    if z > zbuf[zidx]:
                        if zbuf[zidx] < Float32(-1.0e8):
                            res.total_covered_pixels += 1
                        zbuf[zidx] = z
                        var n_i = (n0 * w0 + n1 * w1 + n2 * w2).normalized()
                        var diff = max(Float32(0.0), n_i.dot(light_dir))
                        var rim = Float32(1.0) - max(Float32(0.0), abs(n_i.dot(cam_fwd)))
                        var lit = min(Float32(1.0), Float32(0.22) + diff * Float32(0.68) + rim * rim * Float32(0.25))
                        var r_u = UInt32(max(0, min(255, Int(lit * Float32(215.0)))))
                        var g_u = UInt32(max(0, min(255, Int(lit * Float32(224.0)))))
                        var b_u = UInt32(max(0, min(255, Int(lit * Float32(238.0)))))
                        res.pixels[(oy + py) * img_w + (ox + px)] = UInt32(0xFF000000) | (r_u << UInt32(16)) | (g_u << UInt32(8)) | b_u

        # Optional bone wireframe overlay for this frame
        if fi < len(bones_per_frame):
            ref fbones = bones_per_frame[fi]
            for bi in range(len(fbones)):
                var ha = fbones[bi].head - center
                var tb = fbones[bi].tail - center
                var x0 = Int(half_w + ha.dot(cam_right) * scale)
                var y0 = Int(half_h - ha.dot(cam_up) * scale)
                var x1 = Int(half_w + tb.dot(cam_right) * scale)
                var y1 = Int(half_h - tb.dot(cam_up) * scale)
                _draw_line_panel(res.pixels, img_w, ox, oy, pw, ph - 7, x0, y0, x1, y1, UInt32(0xFFF59E0B))

    var pix_copy = res.pixels.copy()
    res.png_bytes = encode_png(pix_copy, res.width, res.height, "Flint ContactSheet", False)
    return res^
