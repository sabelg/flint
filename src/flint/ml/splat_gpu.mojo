"""MAX GPU Differentiable 2DGS Surfel Projection, Radix Sort & Relightable PBR Fitting (`flint.ml.splat_gpu`).

Pure-Mojo 1.2 + MAX GPU kernels operating directly over zero-copy `SharedGpuBuffer` (`OPAQUE_FD`
shared with `FlintAaaVulkanRenderer`) with ZERO `1x1` serial GPU kernels and ZERO C/C++ FFI:
  1. `project_and_sort_surfels_gpu`: projects 2DGS surfels to camera view depth and runs a
     deterministic, stable 4-pass 4-bit multi-block GPU Radix Sort (`_splat_radix_hist_gpu_kernel`,
     `_splat_radix_scan_gpu_kernel`, `_splat_radix_scatter_gpu_kernel`) directly on VRAM,
     writing sorted `SurfelGpu` records into a zero-copy `SharedGpuBuffer`.
  2. `fit_2dgs_surfels_gpu`: differentiable 2DGS ray-plane ellipse rasterizer + exact analytic
     reverse-mode adjoint w.r.t. `(albedo_rgb, opacity, scale_u, scale_v, roughness)` with
     per-surfel 128-thread shared-memory gradient reduction + GPU-resident Adam directly
     updating `SharedGpuBuffer` VRAM.
"""

from std.collections import List
from std.math import abs, cos, exp, isfinite, max, min, sin, sqrt
from std.memory import stack_allocation
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.memory import AddressSpace
from flint.core.math import Vec3
from flint.ml.gpu import FP, _dptr
from flint.ml.vk_interop import SharedGpuBuffer
from flint.render.aaa_2dgs import SURFEL_GPU_WORDS, SurfelGpu, pack_surfels_flat

comptime _UP = Pointer[UInt32, MutAnyOrigin]
comptime _RADIX_BLK: Int = 64
comptime _RADIX_BKT: Int = 16
comptime _DIFF_BLK: Int = 128
comptime _SPLAT_GRAD_DIM: Int = 7  # albedo_r, albedo_g, albedo_b, opacity, scale_u, scale_v, roughness


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _uptr(buf: DeviceBuffer[DType.uint32]) -> _UP:
    return Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _quat_basis_dev(
    qx: Float32, qy: Float32, qz: Float32, qw: Float32
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    var inv_q = Float32(1.0) / sqrt(max(Float32(1.0e-8), qx * qx + qy * qy + qz * qz + qw * qw))
    var x = qx * inv_q
    var y = qy * inv_q
    var z = qz * inv_q
    var w = qw * inv_q
    var xx = x * x
    var yy = y * y
    var zz = z * z
    var xy = x * y
    var xz = x * z
    var yz = y * z
    var wx = w * x
    var wy = w * y
    var wz = w * z
    return (
        Float32(1.0) - Float32(2.0) * (yy + zz),
        Float32(2.0) * (xy + wz),
        Float32(2.0) * (xz - wy),
        Float32(2.0) * (xy - wz),
        Float32(1.0) - Float32(2.0) * (xx + zz),
        Float32(2.0) * (yz + wx),
        Float32(2.0) * (xz + wy),
        Float32(2.0) * (yz - wx),
        Float32(1.0) - Float32(2.0) * (xx + yy),
    )


# ---------------------------------------------------------------------------
# 1. Parallel MAX GPU 2DGS Projection & Stable 4-Bit Multi-Block Radix Sort
# ---------------------------------------------------------------------------

def _splat_project_depth_gpu_kernel(
    surfels: FP,
    keys_out: _UP,
    vals_out: _UP,
    n_surfels: Int32,
    cam_x: Float32,
    cam_y: Float32,
    cam_z: Float32,
    fwd_x: Float32,
    fwd_y: Float32,
    fwd_z: Float32,
):
    """Project `N` surfels to sortable 16-bit front-to-back camera depth keys."""
    var i = Int(global_idx.x)
    if i >= Int(n_surfels):
        return
    var base = i * SURFEL_GPU_WORDS
    var px = surfels.unsafe_offset(base + 0).unsafe_load()
    var py = surfels.unsafe_offset(base + 1).unsafe_load()
    var pz = surfels.unsafe_offset(base + 2).unsafe_load()
    var op = surfels.unsafe_offset(base + 3).unsafe_load()
    var z = (px - cam_x) * fwd_x + (py - cam_y) * fwd_y + (pz - cam_z) * fwd_z
    var key: UInt32 = 65535
    if op > Float32(0.01) and z > Float32(0.05):
        var zq = _clamp(z * Float32(64.0), Float32(0.0), Float32(65534.0))
        key = UInt32(Int(zq))
    keys_out.unsafe_offset(i).unsafe_store(key)
    vals_out.unsafe_offset(i).unsafe_store(UInt32(i))


def _splat_radix_hist_gpu_kernel(
    keys_in: _UP,
    block_hist: _UP,
    n_items: Int32,
    bit_shift: Int32,
):
    """Pass 1 of stable 2-level 4-bit GPU Radix Sort: per-block 16-bucket histogram."""
    var wg = Int(block_idx.x)
    var lid = Int(thread_idx.x)
    var gid = wg * _RADIX_BLK + lid
    var sh_digits = stack_allocation[_RADIX_BLK, UInt32, address_space=AddressSpace.SHARED]()

    var dig: UInt32 = 255
    if gid < Int(n_items):
        dig = (keys_in.unsafe_offset(gid).unsafe_load() >> UInt32(bit_shift)) & UInt32(0xF)
    sh_digits[unsafe_offset=lid] = dig
    barrier()

    if lid < _RADIX_BKT:
        var cnt: UInt32 = 0
        var target = UInt32(lid)
        for j in range(_RADIX_BLK):
            if sh_digits[unsafe_offset=j] == target:
                cnt += 1
        block_hist.unsafe_offset(wg * _RADIX_BKT + lid).unsafe_store(cnt)


def _splat_radix_scan_gpu_kernel(
    block_hist: _UP,
    block_off: _UP,
    n_blocks: Int32,
):
    """Pass 2 of stable 4-bit GPU Radix Sort (`block_dim=16`): parallel 16-digit bucket-major scan."""
    var d = Int(thread_idx.x)
    if d >= _RADIX_BKT:
        return
    var sh_tot = stack_allocation[_RADIX_BKT, UInt32, address_space=AddressSpace.SHARED]()
    var sh_pref = stack_allocation[_RADIX_BKT, UInt32, address_space=AddressSpace.SHARED]()

    var run: UInt32 = 0
    for wg in range(Int(n_blocks)):
        var idx = wg * _RADIX_BKT + d
        var c = block_hist.unsafe_offset(idx).unsafe_load()
        block_off.unsafe_offset(idx).unsafe_store(run)
        run += c
    sh_tot[unsafe_offset=d] = run
    barrier()

    var base: UInt32 = 0
    for j in range(d):
        base += sh_tot[unsafe_offset=j]
    sh_pref[unsafe_offset=d] = base
    barrier()

    var dbase = sh_pref[unsafe_offset=d]
    for wg in range(Int(n_blocks)):
        var idx = wg * _RADIX_BKT + d
        var loc = block_off.unsafe_offset(idx).unsafe_load()
        block_off.unsafe_offset(idx).unsafe_store(dbase + loc)


def _splat_radix_scatter_gpu_kernel(
    keys_in: _UP,
    vals_in: _UP,
    keys_out: _UP,
    vals_out: _UP,
    block_off: _UP,
    n_items: Int32,
    bit_shift: Int32,
):
    """Pass 3 of stable 4-bit GPU Radix Sort: deterministic shared-memory rank + atomic-free scatter."""
    var wg = Int(block_idx.x)
    var lid = Int(thread_idx.x)
    var gid = wg * _RADIX_BLK + lid
    var sh_digits = stack_allocation[_RADIX_BLK, UInt32, address_space=AddressSpace.SHARED]()

    var active = gid < Int(n_items)
    var key: UInt32 = 0
    var val: UInt32 = 0
    var dig: UInt32 = 255
    if active:
        key = keys_in.unsafe_offset(gid).unsafe_load()
        val = vals_in.unsafe_offset(gid).unsafe_load()
        dig = (key >> UInt32(bit_shift)) & UInt32(0xF)
    sh_digits[unsafe_offset=lid] = dig
    barrier()

    if active:
        var rank: UInt32 = 0
        for j in range(lid):
            if sh_digits[unsafe_offset=j] == dig:
                rank += 1
        var dst = Int(block_off.unsafe_offset(wg * _RADIX_BKT + Int(dig)).unsafe_load() + rank)
        keys_out.unsafe_offset(dst).unsafe_store(key)
        vals_out.unsafe_offset(dst).unsafe_store(val)


def _splat_gather_sorted_gpu_kernel(
    src_surfels: FP,
    vals_sorted: _UP,
    dst_surfels: FP,
    n_surfels: Int32,
):
    """Gather `SurfelGpu` records in sorted order directly into zero-copy `SharedGpuBuffer`."""
    var i = Int(global_idx.x)
    if i >= Int(n_surfels):
        return
    var src_idx = Int(vals_sorted.unsafe_offset(i).unsafe_load())
    var sb = src_idx * SURFEL_GPU_WORDS
    var db = i * SURFEL_GPU_WORDS
    for w in range(SURFEL_GPU_WORDS):
        dst_surfels.unsafe_offset(db + w).unsafe_store(src_surfels.unsafe_offset(sb + w).unsafe_load())


# ---------------------------------------------------------------------------
# 2. Differentiable 2DGS Forward + Analytic Backward + GPU Adam Kernels
# ---------------------------------------------------------------------------

def _splat_diff_fwd_gpu_kernel(
    surfels: FP,       # [n_surfels * 16] (sorted front-to-back)
    target_rgb: FP,    # [w * h * 3]
    pred_rgb: FP,      # [w * h * 3]
    pix_loss: FP,      # [w * h]
    n_surfels: Int32,
    w: Int32,
    h: Int32,
    cam_x: Float32, cam_y: Float32, cam_z: Float32,
    fwd_x: Float32, fwd_y: Float32, fwd_z: Float32,
    rgt_x: Float32, rgt_y: Float32, rgt_z: Float32,
    up_x: Float32, up_y: Float32, up_z: Float32,
    tan_hx: Float32, tan_hy: Float32,
    sun_x: Float32, sun_y: Float32, sun_z: Float32,
    sun_r: Float32, sun_g: Float32, sun_b: Float32,
):
    """Parallel per-pixel differentiable 2DGS forward rasterizer on MAX GPU."""
    var pix = Int(global_idx.x)
    var npix = Int(w) * Int(h)
    if pix >= npix:
        return
    var px = pix % Int(w)
    var py = pix // Int(w)
    var sx = Float32(2.0) * (Float32(px) + Float32(0.5)) / Float32(w) - Float32(1.0)
    var sy = Float32(1.0) - Float32(2.0) * (Float32(py) + Float32(0.5)) / Float32(h)
    var rdx = fwd_x + rgt_x * (sx * tan_hx) + up_x * (sy * tan_hy)
    var rdy = fwd_y + rgt_y * (sx * tan_hx) + up_y * (sy * tan_hy)
    var rdz = fwd_z + rgt_z * (sx * tan_hx) + up_z * (sy * tan_hy)
    var inv_rl = Float32(1.0) / sqrt(max(Float32(1.0e-8), rdx * rdx + rdy * rdy + rdz * rdz))
    rdx *= inv_rl
    rdy *= inv_rl
    rdz *= inv_rl

    var T: Float32 = 1.0
    var cr: Float32 = 0.0
    var cg: Float32 = 0.0
    var cb: Float32 = 0.0

    for si in range(Int(n_surfels)):
        if T < Float32(0.01):
            break
        var sb = si * SURFEL_GPU_WORDS
        var spx = surfels.unsafe_offset(sb + 0).unsafe_load()
        var spy = surfels.unsafe_offset(sb + 1).unsafe_load()
        var spz = surfels.unsafe_offset(sb + 2).unsafe_load()
        var op = _clamp(surfels.unsafe_offset(sb + 3).unsafe_load(), Float32(0.02), Float32(0.99))
        var qx = surfels.unsafe_offset(sb + 4).unsafe_load()
        var qy = surfels.unsafe_offset(sb + 5).unsafe_load()
        var qz = surfels.unsafe_offset(sb + 6).unsafe_load()
        var qw = surfels.unsafe_offset(sb + 7).unsafe_load()
        var su = max(Float32(0.02), surfels.unsafe_offset(sb + 8).unsafe_load())
        var sv = max(Float32(0.02), surfels.unsafe_offset(sb + 9).unsafe_load())
        var rough = _clamp(surfels.unsafe_offset(sb + 10).unsafe_load(), Float32(0.06), Float32(1.0))
        var ar = _clamp(surfels.unsafe_offset(sb + 12).unsafe_load(), Float32(0.0), Float32(1.0))
        var ag = _clamp(surfels.unsafe_offset(sb + 13).unsafe_load(), Float32(0.0), Float32(1.0))
        var ab = _clamp(surfels.unsafe_offset(sb + 14).unsafe_load(), Float32(0.0), Float32(1.0))

        var b = _quat_basis_dev(qx, qy, qz, qw)
        var denom = rdx * b[6] + rdy * b[7] + rdz * b[8]
        if abs(denom) < Float32(1.0e-5):
            continue
        var t_hit = ((spx - cam_x) * b[6] + (spy - cam_y) * b[7] + (spz - cam_z) * b[8]) / denom
        if t_hit <= Float32(0.05):
            continue
        var dpx = cam_x + rdx * t_hit - spx
        var dpy = cam_y + rdy * t_hit - spy
        var dpz = cam_z + rdz * t_hit - spz
        var lu = (dpx * b[0] + dpy * b[1] + dpz * b[2]) / su
        var lv = (dpx * b[3] + dpy * b[4] + dpz * b[5]) / sv
        var r2 = lu * lu + lv * lv
        if r2 >= Float32(6.25):
            continue
        var gauss = exp(Float32(-0.5) * r2)
        var alpha = _clamp(op * gauss, Float32(0.0), Float32(0.99))
        if alpha <= Float32(1.0e-4):
            continue

        var nx = -b[6] if denom > Float32(0.0) else b[6]
        var ny = -b[7] if denom > Float32(0.0) else b[7]
        var nz = -b[8] if denom > Float32(0.0) else b[8]
        var ndotl = max(Float32(0.0), nx * sun_x + ny * sun_y + nz * sun_z)
        var hx = sun_x - rdx
        var hy = sun_y - rdy
        var hz = sun_z - rdz
        var inv_h = Float32(1.0) / sqrt(max(Float32(1.0e-8), hx * hx + hy * hy + hz * hz))
        var ndoth = max(Float32(0.0), (nx * hx + ny * hy + nz * hz) * inv_h)
        var spec = Float32(0.18) * (Float32(1.05) - rough) * ndoth * ndoth * ndoth * ndoth * ndotl
        var lr = ar * (sun_r * ndotl * Float32(0.31830989) + Float32(0.14)) + sun_r * spec
        var lg = ag * (sun_g * ndotl * Float32(0.31830989) + Float32(0.14)) + sun_g * spec
        var lb = ab * (sun_b * ndotl * Float32(0.31830989) + Float32(0.14)) + sun_b * spec

        var wt = T * alpha
        cr += wt * lr
        cg += wt * lg
        cb += wt * lb
        T *= Float32(1.0) - alpha

    pred_rgb.unsafe_offset(pix * 3 + 0).unsafe_store(cr)
    pred_rgb.unsafe_offset(pix * 3 + 1).unsafe_store(cg)
    pred_rgb.unsafe_offset(pix * 3 + 2).unsafe_store(cb)

    var dr = cr - target_rgb.unsafe_offset(pix * 3 + 0).unsafe_load()
    var dg = cg - target_rgb.unsafe_offset(pix * 3 + 1).unsafe_load()
    var db = cb - target_rgb.unsafe_offset(pix * 3 + 2).unsafe_load()
    pix_loss.unsafe_offset(pix).unsafe_store((dr * dr + dg * dg + db * db) * Float32(0.33333334))


def _splat_diff_bwd_surfel_gpu_kernel(
    surfels: FP,      # [n_surfels * 16]
    target_rgb: FP,   # [w * h * 3]
    pred_rgb: FP,     # [w * h * 3]
    out_grad: FP,     # [n_surfels * 7]
    n_surfels: Int32,
    w: Int32,
    h: Int32,
    cam_x: Float32, cam_y: Float32, cam_z: Float32,
    fwd_x: Float32, fwd_y: Float32, fwd_z: Float32,
    rgt_x: Float32, rgt_y: Float32, rgt_z: Float32,
    up_x: Float32, up_y: Float32, up_z: Float32,
    tan_hx: Float32, tan_hy: Float32,
    sun_x: Float32, sun_y: Float32, sun_z: Float32,
    sun_r: Float32, sun_g: Float32, sun_b: Float32,
):
    """Per-surfel parallel reverse-mode 2DGS adjoint (`grid_dim=n_surfels`, `block_dim=128`).

    Each block owns 1 surfel `si = block_idx.x`, strides all `w * h` pixels across 128 threads,
    computes exact analytic gradients w.r.t. `(albedo_rgb, opacity, scale_u, scale_v, roughness)`,
    and reduces in shared memory with zero global atomics.
    """
    var si = Int(block_idx.x)
    if si >= Int(n_surfels):
        return
    var tid = Int(thread_idx.x)
    var npix = Int(w) * Int(h)
    var inv_npix = Float32(1.0) / Float32(max(1, npix))

    var sb = si * SURFEL_GPU_WORDS
    var spx = surfels.unsafe_offset(sb + 0).unsafe_load()
    var spy = surfels.unsafe_offset(sb + 1).unsafe_load()
    var spz = surfels.unsafe_offset(sb + 2).unsafe_load()
    var op = _clamp(surfels.unsafe_offset(sb + 3).unsafe_load(), Float32(0.02), Float32(0.99))
    var qx = surfels.unsafe_offset(sb + 4).unsafe_load()
    var qy = surfels.unsafe_offset(sb + 5).unsafe_load()
    var qz = surfels.unsafe_offset(sb + 6).unsafe_load()
    var qw = surfels.unsafe_offset(sb + 7).unsafe_load()
    var su = max(Float32(0.02), surfels.unsafe_offset(sb + 8).unsafe_load())
    var sv = max(Float32(0.02), surfels.unsafe_offset(sb + 9).unsafe_load())
    var rough = _clamp(surfels.unsafe_offset(sb + 10).unsafe_load(), Float32(0.06), Float32(1.0))
    var ar = _clamp(surfels.unsafe_offset(sb + 12).unsafe_load(), Float32(0.0), Float32(1.0))
    var ag = _clamp(surfels.unsafe_offset(sb + 13).unsafe_load(), Float32(0.0), Float32(1.0))
    var ab = _clamp(surfels.unsafe_offset(sb + 14).unsafe_load(), Float32(0.0), Float32(1.0))
    var b = _quat_basis_dev(qx, qy, qz, qw)

    var g = StaticTuple[Float32, _SPLAT_GRAD_DIM](fill=Float32(0.0))

    var pix = tid
    while pix < npix:
        var px = pix % Int(w)
        var py = pix // Int(w)
        var sx = Float32(2.0) * (Float32(px) + Float32(0.5)) / Float32(w) - Float32(1.0)
        var sy = Float32(1.0) - Float32(2.0) * (Float32(py) + Float32(0.5)) / Float32(h)
        var rdx = fwd_x + rgt_x * (sx * tan_hx) + up_x * (sy * tan_hy)
        var rdy = fwd_y + rgt_y * (sx * tan_hx) + up_y * (sy * tan_hy)
        var rdz = fwd_z + rgt_z * (sx * tan_hx) + up_z * (sy * tan_hy)
        var inv_rl = Float32(1.0) / sqrt(max(Float32(1.0e-8), rdx * rdx + rdy * rdy + rdz * rdz))
        rdx *= inv_rl
        rdy *= inv_rl
        rdz *= inv_rl

        var denom = rdx * b[6] + rdy * b[7] + rdz * b[8]
        if abs(denom) >= Float32(1.0e-5):
            var t_hit = ((spx - cam_x) * b[6] + (spy - cam_y) * b[7] + (spz - cam_z) * b[8]) / denom
            if t_hit > Float32(0.05):
                var dpx = cam_x + rdx * t_hit - spx
                var dpy = cam_y + rdy * t_hit - spy
                var dpz = cam_z + rdz * t_hit - spz
                var lu = (dpx * b[0] + dpy * b[1] + dpz * b[2]) / su
                var lv = (dpx * b[3] + dpy * b[4] + dpz * b[5]) / sv
                var r2 = lu * lu + lv * lv
                if r2 < Float32(6.25):
                    var gauss = exp(Float32(-0.5) * r2)
                    var alpha = _clamp(op * gauss, Float32(0.0), Float32(0.99))
                    if alpha > Float32(1.0e-4):
                        # Compute exact transmittance `T_before` arriving at surfel `si`
                        var T_pre: Float32 = 1.0
                        for k in range(si):
                            if T_pre < Float32(0.01):
                                break
                            var kb = k * SURFEL_GPU_WORDS
                            var kpx = surfels.unsafe_offset(kb + 0).unsafe_load()
                            var kpy = surfels.unsafe_offset(kb + 1).unsafe_load()
                            var kpz = surfels.unsafe_offset(kb + 2).unsafe_load()
                            var kop = _clamp(surfels.unsafe_offset(kb + 3).unsafe_load(), Float32(0.02), Float32(0.99))
                            var kb_f = _quat_basis_dev(
                                surfels.unsafe_offset(kb + 4).unsafe_load(),
                                surfels.unsafe_offset(kb + 5).unsafe_load(),
                                surfels.unsafe_offset(kb + 6).unsafe_load(),
                                surfels.unsafe_offset(kb + 7).unsafe_load(),
                            )
                            var kd = rdx * kb_f[6] + rdy * kb_f[7] + rdz * kb_f[8]
                            if abs(kd) < Float32(1.0e-5):
                                continue
                            var kt = ((kpx - cam_x) * kb_f[6] + (kpy - cam_y) * kb_f[7] + (kpz - cam_z) * kb_f[8]) / kd
                            if kt <= Float32(0.05):
                                continue
                            var kdx = cam_x + rdx * kt - kpx
                            var kdy = cam_y + rdy * kt - kpy
                            var kdz = cam_z + rdz * kt - kpz
                            var ksu = max(Float32(0.02), surfels.unsafe_offset(kb + 8).unsafe_load())
                            var ksv = max(Float32(0.02), surfels.unsafe_offset(kb + 9).unsafe_load())
                            var klu = (kdx * kb_f[0] + kdy * kb_f[1] + kdz * kb_f[2]) / ksu
                            var klv = (kdx * kb_f[3] + kdy * kb_f[4] + kdz * kb_f[5]) / ksv
                            var kr2 = klu * klu + klv * klv
                            if kr2 < Float32(6.25):
                                var ka = _clamp(kop * exp(Float32(-0.5) * kr2), Float32(0.0), Float32(0.99))
                                T_pre *= Float32(1.0) - ka

                        var pr = pred_rgb.unsafe_offset(pix * 3 + 0).unsafe_load()
                        var pg = pred_rgb.unsafe_offset(pix * 3 + 1).unsafe_load()
                        var pb = pred_rgb.unsafe_offset(pix * 3 + 2).unsafe_load()
                        var dL_dr = Float32(0.6666667) * (pr - target_rgb.unsafe_offset(pix * 3 + 0).unsafe_load()) * inv_npix
                        var dL_dg = Float32(0.6666667) * (pg - target_rgb.unsafe_offset(pix * 3 + 1).unsafe_load()) * inv_npix
                        var dL_db = Float32(0.6666667) * (pb - target_rgb.unsafe_offset(pix * 3 + 2).unsafe_load()) * inv_npix

                        var nx = -b[6] if denom > Float32(0.0) else b[6]
                        var ny = -b[7] if denom > Float32(0.0) else b[7]
                        var nz = -b[8] if denom > Float32(0.0) else b[8]
                        var ndotl = max(Float32(0.0), nx * sun_x + ny * sun_y + nz * sun_z)
                        var hx = sun_x - rdx
                        var hy = sun_y - rdy
                        var hz = sun_z - rdz
                        var inv_h = Float32(1.0) / sqrt(max(Float32(1.0e-8), hx * hx + hy * hy + hz * hz))
                        var ndoth = max(Float32(0.0), (nx * hx + ny * hy + nz * hz) * inv_h)
                        var spec_base = Float32(0.18) * ndoth * ndoth * ndoth * ndoth * ndotl
                        var spec = (Float32(1.05) - rough) * spec_base

                        var irr_r = sun_r * ndotl * Float32(0.31830989) + Float32(0.14)
                        var irr_g = sun_g * ndotl * Float32(0.31830989) + Float32(0.14)
                        var irr_b = sun_b * ndotl * Float32(0.31830989) + Float32(0.14)
                        var lr = ar * irr_r + sun_r * spec
                        var lg = ag * irr_g + sun_g * spec
                        var lb = ab * irr_b + sun_b * spec

                        var wt = T_pre * alpha
                        # Exact derivatives w.r.t. albedo_rgb & roughness
                        g[0] += dL_dr * wt * irr_r
                        g[1] += dL_dg * wt * irr_g
                        g[2] += dL_db * wt * irr_b
                        g[6] += -(dL_dr * sun_r + dL_dg * sun_g + dL_db * sun_b) * wt * spec_base

                        # Derivative w.r.t. alpha -> opacity, scale_u, scale_v
                        var dL_dalpha = T_pre * (dL_dr * lr + dL_dg * lg + dL_db * lb)
                        g[3] += dL_dalpha * gauss
                        # d(alpha)/d(su) = alpha * (lu^2 / su), d(alpha)/d(sv) = alpha * (lv^2 / sv)
                        g[4] += dL_dalpha * alpha * (lu * lu / su)
                        g[5] += dL_dalpha * alpha * (lv * lv / sv)
        pix += _DIFF_BLK

    var sh = stack_allocation[_DIFF_BLK * _SPLAT_GRAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    comptime for k in range(_SPLAT_GRAD_DIM):
        sh[unsafe_offset=k * _DIFF_BLK + tid] = g[k]
    barrier()

    var stride = _DIFF_BLK // 2
    while stride > 0:
        if tid < stride:
            comptime for k in range(_SPLAT_GRAD_DIM):
                var off = k * _DIFF_BLK + tid
                sh[unsafe_offset=off] += sh[unsafe_offset=off + stride]
        barrier()
        stride //= 2

    if tid < _SPLAT_GRAD_DIM:
        out_grad.unsafe_offset(si * _SPLAT_GRAD_DIM + tid).unsafe_store(sh[unsafe_offset=tid * _DIFF_BLK])


def _splat_reduce_loss_gpu_kernel(pix_loss: FP, out_loss: FP, npix: Int32):
    """Parallel 128-thread shared-memory tree reduction for scalar frame MSE loss."""
    var tid = Int(thread_idx.x)
    var acc: Float32 = 0.0
    var i = tid
    while i < Int(npix):
        acc += pix_loss.unsafe_offset(i).unsafe_load()
        i += _DIFF_BLK
    var sh = stack_allocation[_DIFF_BLK, Float32, address_space=AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = acc / Float32(max(1, Int(npix)))
    barrier()
    var stride = _DIFF_BLK // 2
    while stride > 0:
        if tid < stride:
            sh[unsafe_offset=tid] += sh[unsafe_offset=tid + stride]
        barrier()
        stride //= 2
    if tid == 0:
        out_loss.unsafe_offset(0).unsafe_store(sh[unsafe_offset=0])


def _splat_adam_gpu_kernel(
    surfels: FP,
    grad: FP,
    m1: FP,
    m2: FP,
    n_surfels: Int32,
    lr_t: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
):
    """Parallel GPU-resident Adam optimizer updating 7 PBR/shape channels per surfel."""
    var tid = Int(global_idx.x)
    var total = Int(n_surfels) * _SPLAT_GRAD_DIM
    if tid >= total:
        return
    var si = tid // _SPLAT_GRAD_DIM
    var k = tid % _SPLAT_GRAD_DIM

    var field_off = 12  # albedo_r
    var lo: Float32 = 0.02
    var hi: Float32 = 0.98
    if k == 1:
        field_off = 13
    elif k == 2:
        field_off = 14
    elif k == 3:
        field_off = 3  # opacity
        lo = 0.05
        hi = 0.99
    elif k == 4:
        field_off = 8  # scale_u
        lo = 0.04
        hi = 1.5
    elif k == 5:
        field_off = 9  # scale_v
        lo = 0.04
        hi = 1.5
    elif k == 6:
        field_off = 10  # roughness
        lo = 0.06
        hi = 0.98

    var gk = _clamp(grad.unsafe_offset(tid).unsafe_load(), Float32(-2.0), Float32(2.0))
    var v_m1 = Float32(0.9) * m1.unsafe_offset(tid).unsafe_load() + Float32(0.1) * gk
    var v_m2 = Float32(0.999) * m2.unsafe_offset(tid).unsafe_load() + Float32(0.001) * gk * gk
    m1.unsafe_offset(tid).unsafe_store(v_m1)
    m2.unsafe_offset(tid).unsafe_store(v_m2)
    var upd = lr_t * (v_m1 * inv_b1) / (sqrt(v_m2 * inv_b2) + Float32(1.0e-7))
    var idx = si * SURFEL_GPU_WORDS + field_off
    var cur = surfels.unsafe_offset(idx).unsafe_load()
    surfels.unsafe_offset(idx).unsafe_store(_clamp(cur - upd, lo, hi))


# ---------------------------------------------------------------------------
# Public High-Level MAX GPU APIs (Zero-Copy `SharedGpuBuffer` Ready)
# ---------------------------------------------------------------------------

struct SplatFitResult(Copyable, Movable):
    """Output of MAX GPU differentiable 2DGS surfel fitting."""

    var surfels: List[SurfelGpu]
    var initial_loss: Float32
    var final_loss: Float32
    var steps: Int
    var used_zero_copy: Bool

    def __init__(out self):
        self.surfels = List[SurfelGpu]()
        self.initial_loss = Float32(0.0)
        self.final_loss = Float32(0.0)
        self.steps = 0
        self.used_zero_copy = False


def project_and_sort_surfels_gpu(
    mut ctx: DeviceContext,
    mut src_shared: SharedGpuBuffer,
    mut dst_shared: SharedGpuBuffer,
    n_surfels: Int,
    cam_pos: Vec3,
    cam_fwd: Vec3,
) raises -> List[UInt32]:
    """Project and stably sort `n_surfels` in zero-copy `SharedGpuBuffer` VRAM using MAX GPU 4-bit Radix Sort.

    Returns the sorted depth keys (host copy for verification) while writing sorted `SurfelGpu`
    directly into `dst_shared` (zero host copy required by Vulkan consumer!).
    """
    var n = max(1, n_surfels)
    var n_blk = (n + _RADIX_BLK - 1) // _RADIX_BLK
    var d_keys_a = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_vals_a = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_keys_b = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_vals_b = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_bhist = ctx.enqueue_create_buffer[DType.uint32](n_blk * _RADIX_BKT)
    var d_boff = ctx.enqueue_create_buffer[DType.uint32](n_blk * _RADIX_BKT)
    var h_keys = ctx.enqueue_create_host_buffer[DType.uint32](n)

    var src_ptr = src_shared.max_device_ptr()
    var dst_ptr = dst_shared.max_device_ptr()
    var cf = cam_fwd.normalized()

    ctx.enqueue_function[_splat_project_depth_gpu_kernel](
        src_ptr,
        _uptr(d_keys_a),
        _uptr(d_vals_a),
        Int32(n),
        cam_pos.x,
        cam_pos.y,
        cam_pos.z,
        cf.x,
        cf.y,
        cf.z,
        grid_dim=(n + 127) // 128,
        block_dim=128,
    )

    # 4-pass 4-bit stable radix sort (16-bit depth keys: passes 0, 4, 8, 12 -> output lands back in A!)
    for p in range(4):
        var shift = Int32(p * 4)
        var k_in = _uptr(d_keys_a) if (p % 2 == 0) else _uptr(d_keys_b)
        var v_in = _uptr(d_vals_a) if (p % 2 == 0) else _uptr(d_vals_b)
        var k_out = _uptr(d_keys_b) if (p % 2 == 0) else _uptr(d_keys_a)
        var v_out = _uptr(d_vals_b) if (p % 2 == 0) else _uptr(d_vals_a)

        ctx.enqueue_function[_splat_radix_hist_gpu_kernel](
            k_in,
            _uptr(d_bhist),
            Int32(n),
            shift,
            grid_dim=n_blk,
            block_dim=_RADIX_BLK,
        )
        ctx.enqueue_function[_splat_radix_scan_gpu_kernel](
            _uptr(d_bhist),
            _uptr(d_boff),
            Int32(n_blk),
            grid_dim=1,
            block_dim=_RADIX_BKT,
        )
        ctx.enqueue_function[_splat_radix_scatter_gpu_kernel](
            k_in,
            v_in,
            k_out,
            v_out,
            _uptr(d_boff),
            Int32(n),
            shift,
            grid_dim=n_blk,
            block_dim=_RADIX_BLK,
        )

    ctx.enqueue_function[_splat_gather_sorted_gpu_kernel](
        src_ptr,
        _uptr(d_vals_a),
        dst_ptr,
        Int32(n),
        grid_dim=(n + 127) // 128,
        block_dim=128,
    )
    ctx.enqueue_copy(h_keys, d_keys_a)
    ctx.synchronize()

    var out_keys = List[UInt32](capacity=n)
    for i in range(n):
        out_keys.append(h_keys[i])
    return out_keys^


def fit_2dgs_surfels_gpu(
    mut ctx: DeviceContext,
    init_surfels: List[SurfelGpu],
    target_rgb: List[Float32],
    w: Int,
    h: Int,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    tan_hx: Float32,
    tan_hy: Float32,
    sun_dir: Vec3,
    sun_rgb: Vec3,
    mut shared_out: Optional[SharedGpuBuffer],
    steps: Int = 45,
    lr: Float32 = 0.045,
) raises -> SplatFitResult:
    """Differentiable MAX GPU 2DGS surfel relightable PBR fitting with optional zero-copy `SharedGpuBuffer`."""
    var res = SplatFitResult()
    var n = len(init_surfels)
    var npix = w * h
    if n <= 0 or npix <= 0 or len(target_rgb) < npix * 3:
        return res^

    var flat = pack_surfels_flat(init_surfels)
    var use_zc = False
    var d_surfels = ctx.enqueue_create_buffer[DType.float32](n * SURFEL_GPU_WORDS)
    var s_ptr = _dptr(d_surfels)

    if shared_out:
        ref sb = shared_out.value()
        if sb.has_gpu_device_memory() and sb.num_floats >= n * SURFEL_GPU_WORDS:
            sb.write_host(flat)
            s_ptr = sb.max_device_ptr()
            use_zc = sb.is_zero_copy()
    if not use_zc:
        var h_s = ctx.enqueue_create_host_buffer[DType.float32](n * SURFEL_GPU_WORDS)
        for i in range(len(flat)):
            h_s[i] = flat[i]
        ctx.enqueue_copy(d_surfels, h_s)

    var d_target = ctx.enqueue_create_buffer[DType.float32](npix * 3)
    var h_target = ctx.enqueue_create_host_buffer[DType.float32](npix * 3)
    for i in range(npix * 3):
        h_target[i] = target_rgb[i]
    ctx.enqueue_copy(d_target, h_target)

    var d_pred = ctx.enqueue_create_buffer[DType.float32](npix * 3)
    var d_pix_loss = ctx.enqueue_create_buffer[DType.float32](npix)
    var d_loss = ctx.enqueue_create_buffer[DType.float32](1)
    var h_loss = ctx.enqueue_create_host_buffer[DType.float32](1)
    var d_grad = ctx.enqueue_create_buffer[DType.float32](n * _SPLAT_GRAD_DIM)
    var d_m1 = ctx.enqueue_create_buffer[DType.float32](n * _SPLAT_GRAD_DIM)
    var d_m2 = ctx.enqueue_create_buffer[DType.float32](n * _SPLAT_GRAD_DIM)
    var h_zeros = ctx.enqueue_create_host_buffer[DType.float32](n * _SPLAT_GRAD_DIM)
    for i in range(n * _SPLAT_GRAD_DIM):
        h_zeros[i] = Float32(0.0)
    ctx.enqueue_copy(d_m1, h_zeros)
    ctx.enqueue_copy(d_m2, h_zeros)
    ctx.synchronize()
    _ = h_target[0]
    _ = h_zeros[0]

    var sd = sun_dir.normalized()
    var pix_grid = (npix + _DIFF_BLK - 1) // _DIFF_BLK
    var adam_grid = (n * _SPLAT_GRAD_DIM + 127) // 128

    # Initial forward loss
    ctx.enqueue_function[_splat_diff_fwd_gpu_kernel](
        s_ptr, _dptr(d_target), _dptr(d_pred), _dptr(d_pix_loss),
        Int32(n), Int32(w), Int32(h),
        cam_pos.x, cam_pos.y, cam_pos.z,
        cam_fwd.x, cam_fwd.y, cam_fwd.z,
        cam_right.x, cam_right.y, cam_right.z,
        cam_up.x, cam_up.y, cam_up.z,
        tan_hx, tan_hy,
        sd.x, sd.y, sd.z,
        sun_rgb.x, sun_rgb.y, sun_rgb.z,
        grid_dim=pix_grid, block_dim=_DIFF_BLK,
    )
    ctx.enqueue_function[_splat_reduce_loss_gpu_kernel](
        _dptr(d_pix_loss), _dptr(d_loss), Int32(npix), grid_dim=1, block_dim=_DIFF_BLK,
    )
    ctx.enqueue_copy(h_loss, d_loss)
    ctx.synchronize()
    res.initial_loss = h_loss[0]

    var b1_t: Float32 = 1.0
    var b2_t: Float32 = 1.0
    for step_idx in range(steps):
        ctx.enqueue_function[_splat_diff_bwd_surfel_gpu_kernel](
            s_ptr, _dptr(d_target), _dptr(d_pred), _dptr(d_grad),
            Int32(n), Int32(w), Int32(h),
            cam_pos.x, cam_pos.y, cam_pos.z,
            cam_fwd.x, cam_fwd.y, cam_fwd.z,
            cam_right.x, cam_right.y, cam_right.z,
            cam_up.x, cam_up.y, cam_up.z,
            tan_hx, tan_hy,
            sd.x, sd.y, sd.z,
            sun_rgb.x, sun_rgb.y, sun_rgb.z,
            grid_dim=n, block_dim=_DIFF_BLK,
        )
        b1_t *= Float32(0.9)
        b2_t *= Float32(0.999)
        var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
        var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)
        var prog = Float32(step_idx) / Float32(max(1, steps))
        var lr_t = lr * (Float32(0.2) + Float32(0.8) * Float32(0.5) * (Float32(1.0) + cos(Float32(3.14159265) * prog)))
        ctx.enqueue_function[_splat_adam_gpu_kernel](
            s_ptr, _dptr(d_grad), _dptr(d_m1), _dptr(d_m2),
            Int32(n), lr_t, inv_b1, inv_b2,
            grid_dim=adam_grid, block_dim=128,
        )
        ctx.enqueue_function[_splat_diff_fwd_gpu_kernel](
            s_ptr, _dptr(d_target), _dptr(d_pred), _dptr(d_pix_loss),
            Int32(n), Int32(w), Int32(h),
            cam_pos.x, cam_pos.y, cam_pos.z,
            cam_fwd.x, cam_fwd.y, cam_fwd.z,
            cam_right.x, cam_right.y, cam_right.z,
            cam_up.x, cam_up.y, cam_up.z,
            tan_hx, tan_hy,
            sd.x, sd.y, sd.z,
            sun_rgb.x, sun_rgb.y, sun_rgb.z,
            grid_dim=pix_grid, block_dim=_DIFF_BLK,
        )

    ctx.enqueue_function[_splat_reduce_loss_gpu_kernel](
        _dptr(d_pix_loss), _dptr(d_loss), Int32(npix), grid_dim=1, block_dim=_DIFF_BLK,
    )
    ctx.enqueue_copy(h_loss, d_loss)
    ctx.synchronize()
    res.final_loss = h_loss[0]
    res.steps = steps
    res.used_zero_copy = use_zc

    var out_flat = List[Float32]()
    if shared_out and use_zc:
        out_flat = shared_out.value().read_host()
    else:
        var h_out = ctx.enqueue_create_host_buffer[DType.float32](n * SURFEL_GPU_WORDS)
        ctx.enqueue_copy(h_out, d_surfels)
        ctx.synchronize()
        for i in range(n * SURFEL_GPU_WORDS):
            out_flat.append(h_out[i])
    for i in range(n):
        res.surfels.append(SurfelGpu.unpack_from(out_flat, i * SURFEL_GPU_WORDS))
    return res^
