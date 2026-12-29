"""Native MAX GPU (`max.gpu`) backend for Google GNM (`flint.ml.gnm_gpu`).

Resident model weights (template vertices, identity/expression/corrective bases, skinning
weights, triangle indices, landmark barycentrics) upload once to GPU device memory on a
persistent `DeviceContext`. Forward passes and reverse-mode adjoint projections run in
parallel across batches `(B, V)` directly on CUDA/HIP GPUs (e.g. NVIDIA GB10):

  - `_gnm_blendshape_kernel`: Fused batched `template + id @ B_id + expr @ B_expr + corr @ B_corr`
  - `_gnm_lbs_kernel`: Fused batched Linear Blend Skinning over `D` deformation joints
  - `_gnm_normals_accum_kernel` / `_gnm_normals_norm_kernel`: Atomic area-weighted unit normals
  - `_gnm_landmarks_project_kernel`: Batched barycentric 3D landmarks + pinhole 2D projection
  - `_gnm_basis_adjoint_kernel`: Reverse-mode `dL/d_basis_coeff = grad_v @ B^T` for GPU fitting
"""

from std.atomic import Atomic
from std.collections import List
from std.math import sqrt
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.ml.gnm_math import Mat4
from flint.ml.gpu import try_create_max_context

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]
comptime GNM_GPU_BLK: Int = 256


@always_inline
def _dptr_f32(buf: DeviceBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _dptr_i32(buf: DeviceBuffer[DType.int32]) -> IP:
    return IP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _hptr_f32(buf: HostBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _hptr_i32(buf: HostBuffer[DType.int32]) -> IP:
    return IP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _gnm_atomic_add_f32(dst: FP, val: Float32):
    _ = Pointer[Atomic[Float32], MutAnyOrigin](
        unsafe_from_address=Int(dst)
    )[unsafe_offset=0].fetch_add(val)


def _gnm_zero_f32_kernel(buf: FP, n: Int32):
    var idx = Int(global_idx.x)
    if idx < Int(n):
        buf.unsafe_offset(idx).unsafe_store(Float32(0.0))


def _gnm_blendshape_kernel(
    template_v: FP,
    id_basis: FP,
    expr_basis: FP,
    corr_basis: FP,
    id_coeffs: FP,
    expr_coeffs: FP,
    corr_coeffs: FP,
    out_v: FP,
    batch_i: Int32,
    v3_i: Int32,
    id_dim_i: Int32,
    expr_dim_i: Int32,
    corr_dim_i: Int32,
):
    """Fused batched bind-pose synthesis over `(B, V*3)` scalar coordinates.

    `id_basis`:   `[I, V*3]`
    `expr_basis`: `[E, V*3]`
    `corr_basis`: `[C, V*3]` (unused if `corr_dim_i == 0`)
    """
    var tid = Int(global_idx.x)
    var v3 = Int(v3_i)
    var total = Int(batch_i) * v3
    if tid >= total:
        return
    var b = tid // v3
    var c = tid - b * v3
    var acc = template_v.unsafe_offset(c).unsafe_load()

    var id_dim = Int(id_dim_i)
    if id_dim > 0:
        var id_row = b * id_dim
        for i in range(id_dim):
            var w = id_coeffs.unsafe_offset(id_row + i).unsafe_load()
            if w != 0.0:
                acc += w * id_basis.unsafe_offset(i * v3 + c).unsafe_load()

    var expr_dim = Int(expr_dim_i)
    if expr_dim > 0:
        var ex_row = b * expr_dim
        for e in range(expr_dim):
            var w = expr_coeffs.unsafe_offset(ex_row + e).unsafe_load()
            if w != 0.0:
                acc += w * expr_basis.unsafe_offset(e * v3 + c).unsafe_load()

    var corr_dim = Int(corr_dim_i)
    if corr_dim > 0:
        var cr_row = b * corr_dim
        for p in range(corr_dim):
            var w = corr_coeffs.unsafe_offset(cr_row + p).unsafe_load()
            if w != 0.0:
                acc += w * corr_basis.unsafe_offset(p * v3 + c).unsafe_load()

    out_v.unsafe_offset(tid).unsafe_store(acc)


def _gnm_lbs_kernel(
    bind_v: FP,
    skin_mats: FP,
    skin_weights: FP,
    out_v: FP,
    batch_i: Int32,
    num_v_i: Int32,
    num_d_i: Int32,
):
    """Fused batched Linear Blend Skinning over `(B, V)` vertices.

    `skin_mats`: `[B, D, 12]` row-major 3x4 matrices `M_{b,d} = T_world[b,d] @ Translate(-J[b,d])`.
    `skin_weights`: `[D, V]`.
    """
    var tid = Int(global_idx.x)
    var num_v = Int(num_v_i)
    var total = Int(batch_i) * num_v
    if tid >= total:
        return
    var b = tid // num_v
    var v = tid - b * num_v
    var v_base = tid * 3
    var vx = bind_v.unsafe_offset(v_base + 0).unsafe_load()
    var vy = bind_v.unsafe_offset(v_base + 1).unsafe_load()
    var vz = bind_v.unsafe_offset(v_base + 2).unsafe_load()

    var num_d = Int(num_d_i)
    var mat_batch = b * num_d * 12
    var ox: Float32 = 0.0
    var oy: Float32 = 0.0
    var oz: Float32 = 0.0
    for d in range(num_d):
        var w = skin_weights.unsafe_offset(d * num_v + v).unsafe_load()
        if w != 0.0:
            var mb = mat_batch + d * 12
            var m00 = skin_mats.unsafe_offset(mb + 0).unsafe_load()
            var m01 = skin_mats.unsafe_offset(mb + 1).unsafe_load()
            var m02 = skin_mats.unsafe_offset(mb + 2).unsafe_load()
            var m03 = skin_mats.unsafe_offset(mb + 3).unsafe_load()
            var m10 = skin_mats.unsafe_offset(mb + 4).unsafe_load()
            var m11 = skin_mats.unsafe_offset(mb + 5).unsafe_load()
            var m12 = skin_mats.unsafe_offset(mb + 6).unsafe_load()
            var m13 = skin_mats.unsafe_offset(mb + 7).unsafe_load()
            var m20 = skin_mats.unsafe_offset(mb + 8).unsafe_load()
            var m21 = skin_mats.unsafe_offset(mb + 9).unsafe_load()
            var m22 = skin_mats.unsafe_offset(mb + 10).unsafe_load()
            var m23 = skin_mats.unsafe_offset(mb + 11).unsafe_load()
            ox += w * (m00 * vx + m01 * vy + m02 * vz + m03)
            oy += w * (m10 * vx + m11 * vy + m12 * vz + m13)
            oz += w * (m20 * vx + m21 * vy + m22 * vz + m23)

    out_v.unsafe_offset(v_base + 0).unsafe_store(ox)
    out_v.unsafe_offset(v_base + 1).unsafe_store(oy)
    out_v.unsafe_offset(v_base + 2).unsafe_store(oz)


def _gnm_normals_accum_kernel(
    vertices: FP,
    triangles: IP,
    normals: FP,
    batch_i: Int32,
    num_v_i: Int32,
    num_t_i: Int32,
):
    """Accumulate area-weighted triangle face normals into vertex normal slots atomically."""
    var tid = Int(global_idx.x)
    var num_t = Int(num_t_i)
    var total = Int(batch_i) * num_t
    if tid >= total:
        return
    var b = tid // num_t
    var t = tid - b * num_t
    var v_off = b * Int(num_v_i) * 3
    var i0 = Int(triangles.unsafe_offset(t * 3 + 0).unsafe_load())
    var i1 = Int(triangles.unsafe_offset(t * 3 + 1).unsafe_load())
    var i2 = Int(triangles.unsafe_offset(t * 3 + 2).unsafe_load())

    var p0 = v_off + i0 * 3
    var p1 = v_off + i1 * 3
    var p2 = v_off + i2 * 3
    var x0 = vertices.unsafe_offset(p0 + 0).unsafe_load()
    var y0 = vertices.unsafe_offset(p0 + 1).unsafe_load()
    var z0 = vertices.unsafe_offset(p0 + 2).unsafe_load()
    var e1x = vertices.unsafe_offset(p1 + 0).unsafe_load() - x0
    var e1y = vertices.unsafe_offset(p1 + 1).unsafe_load() - y0
    var e1z = vertices.unsafe_offset(p1 + 2).unsafe_load() - z0
    var e2x = vertices.unsafe_offset(p2 + 0).unsafe_load() - x0
    var e2y = vertices.unsafe_offset(p2 + 1).unsafe_load() - y0
    var e2z = vertices.unsafe_offset(p2 + 2).unsafe_load() - z0

    var nx = e1y * e2z - e1z * e2y
    var ny = e1z * e2x - e1x * e2z
    var nz = e1x * e2y - e1y * e2x

    _gnm_atomic_add_f32(normals.unsafe_offset(p0 + 0), nx)
    _gnm_atomic_add_f32(normals.unsafe_offset(p0 + 1), ny)
    _gnm_atomic_add_f32(normals.unsafe_offset(p0 + 2), nz)
    _gnm_atomic_add_f32(normals.unsafe_offset(p1 + 0), nx)
    _gnm_atomic_add_f32(normals.unsafe_offset(p1 + 1), ny)
    _gnm_atomic_add_f32(normals.unsafe_offset(p1 + 2), nz)
    _gnm_atomic_add_f32(normals.unsafe_offset(p2 + 0), nx)
    _gnm_atomic_add_f32(normals.unsafe_offset(p2 + 1), ny)
    _gnm_atomic_add_f32(normals.unsafe_offset(p2 + 2), nz)


def _gnm_normals_norm_kernel(normals: FP, total_v_i: Int32):
    var idx = Int(global_idx.x)
    if idx >= Int(total_v_i):
        return
    var base = idx * 3
    var nx = normals.unsafe_offset(base + 0).unsafe_load()
    var ny = normals.unsafe_offset(base + 1).unsafe_load()
    var nz = normals.unsafe_offset(base + 2).unsafe_load()
    var ln = sqrt(nx * nx + ny * ny + nz * nz)
    if ln > 1e-12:
        var inv = Float32(1.0) / ln
        normals.unsafe_offset(base + 0).unsafe_store(nx * inv)
        normals.unsafe_offset(base + 1).unsafe_store(ny * inv)
        normals.unsafe_offset(base + 2).unsafe_store(nz * inv)


def _gnm_landmarks_project_kernel(
    vertices: FP,
    lm_indices: IP,
    lm_weights: FP,
    cam_params: FP,
    out_lm3d: FP,
    out_lm2d: FP,
    batch_i: Int32,
    num_v_i: Int32,
    num_l_i: Int32,
):
    """Extract batched 3D barycentric landmarks & project via per-batch pinhole camera.

    `cam_params`: `[B, 16]` where `[0..8]` = R_w2c (row-major 3x3), `[9..11]` = cam_pos (3),
    `[12..13]` = (fx, fy), `[14..15]` = (cx, cy).
    """
    var tid = Int(global_idx.x)
    var num_l = Int(num_l_i)
    var total = Int(batch_i) * num_l
    if tid >= total:
        return
    var b = tid // num_l
    var l = tid - b * num_l
    var v_off = b * Int(num_v_i) * 3

    var i0 = Int(lm_indices.unsafe_offset(l * 3 + 0).unsafe_load())
    var i1 = Int(lm_indices.unsafe_offset(l * 3 + 1).unsafe_load())
    var i2 = Int(lm_indices.unsafe_offset(l * 3 + 2).unsafe_load())
    var w0 = lm_weights.unsafe_offset(l * 3 + 0).unsafe_load()
    var w1 = lm_weights.unsafe_offset(l * 3 + 1).unsafe_load()
    var w2 = lm_weights.unsafe_offset(l * 3 + 2).unsafe_load()

    var lx = (
        w0 * vertices.unsafe_offset(v_off + i0 * 3 + 0).unsafe_load()
        + w1 * vertices.unsafe_offset(v_off + i1 * 3 + 0).unsafe_load()
        + w2 * vertices.unsafe_offset(v_off + i2 * 3 + 0).unsafe_load()
    )
    var ly = (
        w0 * vertices.unsafe_offset(v_off + i0 * 3 + 1).unsafe_load()
        + w1 * vertices.unsafe_offset(v_off + i1 * 3 + 1).unsafe_load()
        + w2 * vertices.unsafe_offset(v_off + i2 * 3 + 1).unsafe_load()
    )
    var lz = (
        w0 * vertices.unsafe_offset(v_off + i0 * 3 + 2).unsafe_load()
        + w1 * vertices.unsafe_offset(v_off + i1 * 3 + 2).unsafe_load()
        + w2 * vertices.unsafe_offset(v_off + i2 * 3 + 2).unsafe_load()
    )
    out_lm3d.unsafe_offset(tid * 3 + 0).unsafe_store(lx)
    out_lm3d.unsafe_offset(tid * 3 + 1).unsafe_store(ly)
    out_lm3d.unsafe_offset(tid * 3 + 2).unsafe_store(lz)

    var cb = b * 16
    var dx = lx - cam_params.unsafe_offset(cb + 9).unsafe_load()
    var dy = ly - cam_params.unsafe_offset(cb + 10).unsafe_load()
    var dz = lz - cam_params.unsafe_offset(cb + 11).unsafe_load()
    var xc = (
        cam_params.unsafe_offset(cb + 0).unsafe_load() * dx
        + cam_params.unsafe_offset(cb + 1).unsafe_load() * dy
        + cam_params.unsafe_offset(cb + 2).unsafe_load() * dz
    )
    var yc = (
        cam_params.unsafe_offset(cb + 3).unsafe_load() * dx
        + cam_params.unsafe_offset(cb + 4).unsafe_load() * dy
        + cam_params.unsafe_offset(cb + 5).unsafe_load() * dz
    )
    var zc = (
        cam_params.unsafe_offset(cb + 6).unsafe_load() * dx
        + cam_params.unsafe_offset(cb + 7).unsafe_load() * dy
        + cam_params.unsafe_offset(cb + 8).unsafe_load() * dz
    )
    var safe_z = zc if zc > 1e-4 else Float32(1e-4)
    var inv_z = Float32(1.0) / safe_z
    var fx = cam_params.unsafe_offset(cb + 12).unsafe_load()
    var fy = cam_params.unsafe_offset(cb + 13).unsafe_load()
    var cx = cam_params.unsafe_offset(cb + 14).unsafe_load()
    var cy = cam_params.unsafe_offset(cb + 15).unsafe_load()
    out_lm2d.unsafe_offset(tid * 2 + 0).unsafe_store(fx * xc * inv_z + cx)
    out_lm2d.unsafe_offset(tid * 2 + 1).unsafe_store(fy * yc * inv_z + cy)


def _gnm_basis_adjoint_kernel(
    grad_v: FP,
    basis: FP,
    out_grad_k: FP,
    batch_i: Int32,
    k_dim_i: Int32,
    v3_i: Int32,
):
    """Reverse-mode adjoint `out_grad_k[b, k] = sum_{c=0..V*3-1} grad_v[b, c] * basis[k, c]`."""
    var tid = Int(global_idx.x)
    var k_dim = Int(k_dim_i)
    var total = Int(batch_i) * k_dim
    if tid >= total:
        return
    var b = tid // k_dim
    var k = tid - b * k_dim
    var v3 = Int(v3_i)
    var g_off = b * v3
    var b_off = k * v3
    var acc: Float32 = 0.0
    for c in range(v3):
        acc += (
            grad_v.unsafe_offset(g_off + c).unsafe_load()
            * basis.unsafe_offset(b_off + c).unsafe_load()
        )
    out_grad_k.unsafe_offset(tid).unsafe_store(acc)


def _upload_f32(
    ctx: DeviceContext[], src: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    var n = len(src)
    var alloc_n = n if n > 0 else 1
    var h = ctx.enqueue_create_host_buffer[DType.float32](alloc_n)
    var hp = _hptr_f32(h)
    if n == 0:
        hp.unsafe_offset(0).unsafe_store(Float32(0.0))
    else:
        for i in range(n):
            hp.unsafe_offset(i).unsafe_store(src[i])
    var d = ctx.enqueue_create_buffer[DType.float32](alloc_n)
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    return d^


def _upload_i32(
    ctx: DeviceContext[], src: List[Int32]
) raises -> DeviceBuffer[DType.int32]:
    var n = len(src)
    var alloc_n = n if n > 0 else 1
    var h = ctx.enqueue_create_host_buffer[DType.int32](alloc_n)
    var hp = _hptr_i32(h)
    if n == 0:
        hp.unsafe_offset(0).unsafe_store(Int32(0))
    else:
        for i in range(n):
            hp.unsafe_offset(i).unsafe_store(src[i])
    var d = ctx.enqueue_create_buffer[DType.int32](alloc_n)
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    return d^


struct GnmGpuBackend(Movable):
    """Persistent MAX GPU executor with resident GNM model buffers & batched workspaces."""

    var ctx: DeviceContext[]
    var num_vertices: Int
    var id_dim: Int
    var expr_dim: Int
    var corr_dim: Int
    var num_def_joints: Int
    var num_triangles: Int
    var num_landmarks: Int

    # Resident model buffers on GPU
    var dev_template: DeviceBuffer[DType.float32]
    var dev_id_basis: DeviceBuffer[DType.float32]
    var dev_expr_basis: DeviceBuffer[DType.float32]
    var dev_corr_basis: DeviceBuffer[DType.float32]
    var dev_skin_weights: DeviceBuffer[DType.float32]
    var dev_triangles: DeviceBuffer[DType.int32]
    var dev_lm_indices: DeviceBuffer[DType.int32]
    var dev_lm_weights: DeviceBuffer[DType.float32]

    # Reusable batched scratch buffers
    var max_batch: Int
    var dev_id_in: DeviceBuffer[DType.float32]
    var dev_expr_in: DeviceBuffer[DType.float32]
    var dev_corr_in: DeviceBuffer[DType.float32]
    var dev_skin_mats: DeviceBuffer[DType.float32]
    var dev_bind_v: DeviceBuffer[DType.float32]
    var dev_world_v: DeviceBuffer[DType.float32]
    var dev_normals: DeviceBuffer[DType.float32]
    var dev_cam: DeviceBuffer[DType.float32]
    var dev_lm3d: DeviceBuffer[DType.float32]
    var dev_lm2d: DeviceBuffer[DType.float32]
    var dev_grad_v: DeviceBuffer[DType.float32]
    var dev_grad_k: DeviceBuffer[DType.float32]
    var gpu_dispatches: Int

    def __init__(
        out self,
        ctx: DeviceContext[],
        num_vertices: Int,
        id_dim: Int,
        expr_dim: Int,
        corr_dim: Int,
        num_def_joints: Int,
        template_v: List[Float32],
        id_basis: List[Float32],
        expr_basis: List[Float32],
        corr_basis: List[Float32],
        skin_weights: List[Float32],
        triangles: List[Int32],
        lm_indices: List[Int32],
        lm_weights: List[Float32],
        max_batch: Int = 64,
    ) raises:
        self.ctx = ctx
        self.num_vertices = num_vertices
        self.id_dim = id_dim
        self.expr_dim = expr_dim
        self.corr_dim = corr_dim
        self.num_def_joints = num_def_joints
        self.num_triangles = len(triangles) // 3
        self.num_landmarks = len(lm_indices) // 3
        self.max_batch = max_batch if max_batch > 0 else 1

        self.dev_template = _upload_f32(self.ctx, template_v)
        self.dev_id_basis = _upload_f32(self.ctx, id_basis)
        self.dev_expr_basis = _upload_f32(self.ctx, expr_basis)
        self.dev_corr_basis = _upload_f32(self.ctx, corr_basis)
        self.dev_skin_weights = _upload_f32(self.ctx, skin_weights)
        self.dev_triangles = _upload_i32(self.ctx, triangles)
        self.dev_lm_indices = _upload_i32(self.ctx, lm_indices)
        self.dev_lm_weights = _upload_f32(self.ctx, lm_weights)

        var mb = self.max_batch
        var v3 = num_vertices * 3
        var max_k = id_dim if id_dim > expr_dim else expr_dim
        self.dev_id_in = self.ctx.enqueue_create_buffer[DType.float32](
            mb * (id_dim if id_dim > 0 else 1)
        )
        self.dev_expr_in = self.ctx.enqueue_create_buffer[DType.float32](
            mb * (expr_dim if expr_dim > 0 else 1)
        )
        self.dev_corr_in = self.ctx.enqueue_create_buffer[DType.float32](
            mb * (corr_dim if corr_dim > 0 else 1)
        )
        self.dev_skin_mats = self.ctx.enqueue_create_buffer[DType.float32](
            mb * (num_def_joints if num_def_joints > 0 else 1) * 12
        )
        self.dev_bind_v = self.ctx.enqueue_create_buffer[DType.float32](mb * v3)
        self.dev_world_v = self.ctx.enqueue_create_buffer[DType.float32](mb * v3)
        self.dev_normals = self.ctx.enqueue_create_buffer[DType.float32](mb * v3)
        self.dev_cam = self.ctx.enqueue_create_buffer[DType.float32](mb * 16)
        var lm_n = self.num_landmarks if self.num_landmarks > 0 else 1
        self.dev_lm3d = self.ctx.enqueue_create_buffer[DType.float32](mb * lm_n * 3)
        self.dev_lm2d = self.ctx.enqueue_create_buffer[DType.float32](mb * lm_n * 2)
        self.dev_grad_v = self.ctx.enqueue_create_buffer[DType.float32](mb * v3)
        self.dev_grad_k = self.ctx.enqueue_create_buffer[DType.float32](
            mb * (max_k if max_k > 0 else 1)
        )
        self.gpu_dispatches = 0

    def _ensure_batch(mut self, batch: Int) raises:
        if batch <= self.max_batch:
            return
        self.max_batch = batch
        var v3 = self.num_vertices * 3
        var max_k = self.id_dim if self.id_dim > self.expr_dim else self.expr_dim
        var lm_n = self.num_landmarks if self.num_landmarks > 0 else 1
        self.dev_id_in = self.ctx.enqueue_create_buffer[DType.float32](
            batch * (self.id_dim if self.id_dim > 0 else 1)
        )
        self.dev_expr_in = self.ctx.enqueue_create_buffer[DType.float32](
            batch * (self.expr_dim if self.expr_dim > 0 else 1)
        )
        self.dev_corr_in = self.ctx.enqueue_create_buffer[DType.float32](
            batch * (self.corr_dim if self.corr_dim > 0 else 1)
        )
        self.dev_skin_mats = self.ctx.enqueue_create_buffer[DType.float32](
            batch * (self.num_def_joints if self.num_def_joints > 0 else 1) * 12
        )
        self.dev_bind_v = self.ctx.enqueue_create_buffer[DType.float32](batch * v3)
        self.dev_world_v = self.ctx.enqueue_create_buffer[DType.float32](batch * v3)
        self.dev_normals = self.ctx.enqueue_create_buffer[DType.float32](batch * v3)
        self.dev_cam = self.ctx.enqueue_create_buffer[DType.float32](batch * 16)
        self.dev_lm3d = self.ctx.enqueue_create_buffer[DType.float32](batch * lm_n * 3)
        self.dev_lm2d = self.ctx.enqueue_create_buffer[DType.float32](batch * lm_n * 2)
        self.dev_grad_v = self.ctx.enqueue_create_buffer[DType.float32](batch * v3)
        self.dev_grad_k = self.ctx.enqueue_create_buffer[DType.float32](
            batch * (max_k if max_k > 0 else 1)
        )

    def _copy_to_dev(
        self, dst: DeviceBuffer[DType.float32], src: List[Float32]
    ) raises:
        var n = len(src)
        if n == 0:
            return
        var h = self.ctx.enqueue_create_host_buffer[DType.float32](n)
        var hp = _hptr_f32(h)
        for i in range(n):
            hp.unsafe_offset(i).unsafe_store(src[i])
        var sub = dst.create_sub_buffer[DType.float32](0, n)
        self.ctx.enqueue_copy(sub, h)

    def _copy_from_dev(
        self, src: DeviceBuffer[DType.float32], n: Int
    ) raises -> List[Float32]:
        var h = self.ctx.enqueue_create_host_buffer[DType.float32](n)
        var sub = src.create_sub_buffer[DType.float32](0, n)
        self.ctx.enqueue_copy(h, sub)
        self.ctx.synchronize()
        var hp = _hptr_f32(h)
        var out = List[Float32](capacity=n)
        for i in range(n):
            out.append(hp.unsafe_offset(i).unsafe_load())
        return out^

    def eval_batch_world(
        mut self,
        batch: Int,
        id_coeffs: List[Float32],
        expr_coeffs: List[Float32],
        corr_coeffs: List[Float32],
        skin_mats_12: List[Float32],
    ) raises -> List[Float32]:
        """Run fused Blendshape + LBS kernels on MAX GPU for `batch` heads -> `[B * V * 3]`."""
        self._ensure_batch(batch)
        if self.id_dim > 0 and len(id_coeffs) > 0:
            self._copy_to_dev(self.dev_id_in, id_coeffs)
        if self.expr_dim > 0 and len(expr_coeffs) > 0:
            self._copy_to_dev(self.dev_expr_in, expr_coeffs)
        var active_corr = self.corr_dim if len(corr_coeffs) > 0 else 0
        if active_corr > 0:
            self._copy_to_dev(self.dev_corr_in, corr_coeffs)
        self._copy_to_dev(self.dev_skin_mats, skin_mats_12)

        var v3 = self.num_vertices * 3
        var total_v3 = batch * v3
        self.ctx.enqueue_function[_gnm_blendshape_kernel](
            _dptr_f32(self.dev_template),
            _dptr_f32(self.dev_id_basis),
            _dptr_f32(self.dev_expr_basis),
            _dptr_f32(self.dev_corr_basis),
            _dptr_f32(self.dev_id_in),
            _dptr_f32(self.dev_expr_in),
            _dptr_f32(self.dev_corr_in),
            _dptr_f32(self.dev_bind_v),
            Int32(batch),
            Int32(v3),
            Int32(self.id_dim if len(id_coeffs) > 0 else 0),
            Int32(self.expr_dim if len(expr_coeffs) > 0 else 0),
            Int32(active_corr),
            grid_dim=(total_v3 + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
            block_dim=GNM_GPU_BLK,
        )

        var total_v = batch * self.num_vertices
        self.ctx.enqueue_function[_gnm_lbs_kernel](
            _dptr_f32(self.dev_bind_v),
            _dptr_f32(self.dev_skin_mats),
            _dptr_f32(self.dev_skin_weights),
            _dptr_f32(self.dev_world_v),
            Int32(batch),
            Int32(self.num_vertices),
            Int32(self.num_def_joints),
            grid_dim=(total_v + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
            block_dim=GNM_GPU_BLK,
        )
        self.gpu_dispatches += 2
        return self._copy_from_dev(self.dev_world_v, total_v3)

    def eval_batch_world_device_only(
        mut self,
        batch: Int,
        id_coeffs: List[Float32],
        expr_coeffs: List[Float32],
        corr_coeffs: List[Float32],
        skin_mats_12: List[Float32],
    ) raises:
        """Execute Blendshape + LBS kernels keeping results resident on GPU (zero readback)."""
        self._ensure_batch(batch)
        if self.id_dim > 0 and len(id_coeffs) > 0:
            self._copy_to_dev(self.dev_id_in, id_coeffs)
        if self.expr_dim > 0 and len(expr_coeffs) > 0:
            self._copy_to_dev(self.dev_expr_in, expr_coeffs)
        var active_corr = self.corr_dim if len(corr_coeffs) > 0 else 0
        if active_corr > 0:
            self._copy_to_dev(self.dev_corr_in, corr_coeffs)
        self._copy_to_dev(self.dev_skin_mats, skin_mats_12)

        var v3 = self.num_vertices * 3
        var total_v3 = batch * v3
        self.ctx.enqueue_function[_gnm_blendshape_kernel](
            _dptr_f32(self.dev_template),
            _dptr_f32(self.dev_id_basis),
            _dptr_f32(self.dev_expr_basis),
            _dptr_f32(self.dev_corr_basis),
            _dptr_f32(self.dev_id_in),
            _dptr_f32(self.dev_expr_in),
            _dptr_f32(self.dev_corr_in),
            _dptr_f32(self.dev_bind_v),
            Int32(batch),
            Int32(v3),
            Int32(self.id_dim if len(id_coeffs) > 0 else 0),
            Int32(self.expr_dim if len(expr_coeffs) > 0 else 0),
            Int32(active_corr),
            grid_dim=(total_v3 + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
            block_dim=GNM_GPU_BLK,
        )
        var total_v = batch * self.num_vertices
        self.ctx.enqueue_function[_gnm_lbs_kernel](
            _dptr_f32(self.dev_bind_v),
            _dptr_f32(self.dev_skin_mats),
            _dptr_f32(self.dev_skin_weights),
            _dptr_f32(self.dev_world_v),
            Int32(batch),
            Int32(self.num_vertices),
            Int32(self.num_def_joints),
            grid_dim=(total_v + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
            block_dim=GNM_GPU_BLK,
        )
        self.gpu_dispatches += 2

    def compute_normals_from_world(mut self, batch: Int) raises -> List[Float32]:
        """Compute area-weighted unit normals on GPU from resident `dev_world_v`."""
        var total_v3 = batch * self.num_vertices * 3
        self.ctx.enqueue_function[_gnm_zero_f32_kernel](
            _dptr_f32(self.dev_normals),
            Int32(total_v3),
            grid_dim=(total_v3 + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
            block_dim=GNM_GPU_BLK,
        )
        var total_t = batch * self.num_triangles
        if total_t > 0:
            self.ctx.enqueue_function[_gnm_normals_accum_kernel](
                _dptr_f32(self.dev_world_v),
                _dptr_i32(self.dev_triangles),
                _dptr_f32(self.dev_normals),
                Int32(batch),
                Int32(self.num_vertices),
                Int32(self.num_triangles),
                grid_dim=(total_t + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
                block_dim=GNM_GPU_BLK,
            )
        var total_v = batch * self.num_vertices
        self.ctx.enqueue_function[_gnm_normals_norm_kernel](
            _dptr_f32(self.dev_normals),
            Int32(total_v),
            grid_dim=(total_v + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
            block_dim=GNM_GPU_BLK,
        )
        self.gpu_dispatches += 3
        return self._copy_from_dev(self.dev_normals, total_v3)

    def project_landmarks_from_world(
        mut self, batch: Int, cam_params_16: List[Float32]
    ) raises -> Tuple[List[Float32], List[Float32]]:
        """Extract 3D landmarks & pinhole-projected 2D landmarks on GPU from resident `dev_world_v`."""
        self._copy_to_dev(self.dev_cam, cam_params_16)
        var total_l = batch * self.num_landmarks
        self.ctx.enqueue_function[_gnm_landmarks_project_kernel](
            _dptr_f32(self.dev_world_v),
            _dptr_i32(self.dev_lm_indices),
            _dptr_f32(self.dev_lm_weights),
            _dptr_f32(self.dev_cam),
            _dptr_f32(self.dev_lm3d),
            _dptr_f32(self.dev_lm2d),
            Int32(batch),
            Int32(self.num_vertices),
            Int32(self.num_landmarks),
            grid_dim=(total_l + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
            block_dim=GNM_GPU_BLK,
        )
        self.gpu_dispatches += 1
        var lm3 = self._copy_from_dev(self.dev_lm3d, total_l * 3)
        var lm2 = self._copy_from_dev(self.dev_lm2d, total_l * 2)
        return (lm3^, lm2^)

    def project_basis_adjoint(
        mut self,
        batch: Int,
        grad_bind_v: List[Float32],
        use_expression_basis: Bool,
    ) raises -> List[Float32]:
        """Compute reverse-mode `dL/d_coeff = grad_bind_v @ B^T` on GPU for fitting."""
        self._ensure_batch(batch)
        self._copy_to_dev(self.dev_grad_v, grad_bind_v)
        var k_dim = self.expr_dim if use_expression_basis else self.id_dim
        var total_k = batch * k_dim
        var basis_ptr = (
            _dptr_f32(self.dev_expr_basis)
            if use_expression_basis
            else _dptr_f32(self.dev_id_basis)
        )
        self.ctx.enqueue_function[_gnm_basis_adjoint_kernel](
            _dptr_f32(self.dev_grad_v),
            basis_ptr,
            _dptr_f32(self.dev_grad_k),
            Int32(batch),
            Int32(k_dim),
            Int32(self.num_vertices * 3),
            grid_dim=(total_k + GNM_GPU_BLK - 1) // GNM_GPU_BLK,
            block_dim=GNM_GPU_BLK,
        )
        self.gpu_dispatches += 1
        return self._copy_from_dev(self.dev_grad_k, total_k)

    def synchronize(self) raises:
        self.ctx.synchronize()


def pack_skin_matrices_12(
    joint_transforms: List[Mat4],
    joint_positions: List[Float32],
) -> List[Float32]:
    """Pack `[D]` skinning matrices `M_d = T_world[d] @ Translate(-J[d])` into `[D * 12]` floats."""
    var d_cnt = len(joint_transforms)
    var out = List[Float32](capacity=d_cnt * 12)
    for d in range(d_cnt):
        var tf = joint_transforms[d].copy()
        var rj = tf.r.mul_vec(
            joint_positions[d * 3 + 0],
            joint_positions[d * 3 + 1],
            joint_positions[d * 3 + 2],
        )
        out.append(tf.r.m00)
        out.append(tf.r.m01)
        out.append(tf.r.m02)
        out.append(tf.tx - rj[0])
        out.append(tf.r.m10)
        out.append(tf.r.m11)
        out.append(tf.r.m12)
        out.append(tf.ty - rj[1])
        out.append(tf.r.m20)
        out.append(tf.r.m21)
        out.append(tf.r.m22)
        out.append(tf.tz - rj[2])
    return out^


def max_gpu_available() -> Bool:
    """Return True if a MAX GPU `DeviceContext` can be initialized on this machine."""
    var opt = try_create_max_context()
    return Bool(opt)
