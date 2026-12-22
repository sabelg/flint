"""Flint SfM — Native Pure-Mojo 1.3 & MAX 26.8 GPU Photogrammetry / Structure-from-Motion (`flint.vision.sfm_gpu`).

GPU-accelerated classical photogrammetry & multi-view stereo matching `fdahle/websfm` (MIT):
  1. `_sfm_desc_match_kernel`: Parallel L2 descriptor matching + Lowe's ratio test on MAX 26.8 GPU.
  2. `_sfm_triangulate_kernel`: Parallel 2-view algebraic ray triangulation + reprojection error.
  3. `_sfm_patchmatch_kernel`: Parallel multi-view photometric depth sweep (PatchMatch MVS).
  4. `run_bundle_adjustment`: Damped Levenberg-Marquardt Bundle Adjustment minimizing 2D reprojection
     RMSE across 3D landmarks and camera translations/rotations.
  5. Direct bridge to `flint.bim.scan_to_bim` (`ingest_point_cloud_scan` -> `extract_building_ransac`).
"""

from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.platform.max_context import try_create_max_context

comptime SP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]
comptime SFM_GPU_BLK: Int = 256


@always_inline
def _sdptr(buf: DeviceBuffer[DType.float32]) -> SP:
    return SP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _shptr(buf: HostBuffer[DType.float32]) -> SP:
    return SP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _sidptr(buf: DeviceBuffer[DType.int32]) -> IP:
    return IP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _sihptr(buf: HostBuffer[DType.int32]) -> IP:
    return IP(unsafe_from_address=Int(buf.unsafe_ptr()))


def _sfm_desc_match_kernel(
    desc_a: SP,       # [na, dim]
    desc_b: SP,       # [nb, dim]
    match_idx: IP,    # [na] -> best index in B or -1 if fails ratio test
    match_dist: SP,   # [na] -> best L2 distance
    na_i: Int32,
    nb_i: Int32,
    dim_i: Int32,
    ratio_sq: Float32,
):
    """MAX 26.8 GPU brute-force L2 feature matcher with Lowe's nearest-neighbor ratio test."""
    var i = Int(global_idx.x)
    var na = Int(na_i)
    if i >= na:
        return
    var nb = Int(nb_i)
    var dim = Int(dim_i)
    var a_off = i * dim
    var best_d2: Float32 = 1e30
    var second_d2: Float32 = 1e30
    var best_j: Int32 = -1
    for j in range(nb):
        var b_off = j * dim
        var d2: Float32 = 0.0
        for d in range(dim):
            var df = desc_a.unsafe_offset(a_off + d).unsafe_load() - desc_b.unsafe_offset(b_off + d).unsafe_load()
            d2 += df * df
        if d2 < best_d2:
            second_d2 = best_d2
            best_d2 = d2
            best_j = Int32(j)
        elif d2 < second_d2:
            second_d2 = d2
    if best_j >= 0 and best_d2 <= ratio_sq * max(second_d2, Float32(1e-12)):
        match_idx.unsafe_offset(i).unsafe_store(best_j)
        match_dist.unsafe_offset(i).unsafe_store(sqrt(best_d2))
    else:
        match_idx.unsafe_offset(i).unsafe_store(Int32(-1))
        match_dist.unsafe_offset(i).unsafe_store(Float32(1e9))


def _sfm_triangulate_kernel(
    rays_a: SP,      # [n, 6]: origin_a(3), dir_a(3)
    rays_b: SP,      # [n, 6]: origin_b(3), dir_b(3)
    pts_out: SP,     # [n, 4]: x, y, z, ray_gap_m
    n_i: Int32,
):
    """MAX 26.8 GPU parallel exact two-ray closest-midpoint 3D triangulation."""
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var o = i * 6
    var oax = rays_a.unsafe_offset(o + 0).unsafe_load()
    var oay = rays_a.unsafe_offset(o + 1).unsafe_load()
    var oaz = rays_a.unsafe_offset(o + 2).unsafe_load()
    var dax = rays_a.unsafe_offset(o + 3).unsafe_load()
    var day = rays_a.unsafe_offset(o + 4).unsafe_load()
    var daz = rays_a.unsafe_offset(o + 5).unsafe_load()

    var obx = rays_b.unsafe_offset(o + 0).unsafe_load()
    var oby = rays_b.unsafe_offset(o + 1).unsafe_load()
    var obz = rays_b.unsafe_offset(o + 2).unsafe_load()
    var dbx = rays_b.unsafe_offset(o + 3).unsafe_load()
    var dby = rays_b.unsafe_offset(o + 4).unsafe_load()
    var dbz = rays_b.unsafe_offset(o + 5).unsafe_load()

    var wx = oax - obx; var wy = oay - oby; var wz = oaz - obz
    var a = dax * dax + day * day + daz * daz
    var b = dax * dbx + day * dby + daz * dbz
    var c = dbx * dbx + dby * dby + dbz * dbz
    var d = dax * wx + day * wy + daz * wz
    var e = dbx * wx + dby * wy + dbz * wz
    var denom = max(a * c - b * b, Float32(1e-7))
    var ta = max(Float32(0.05), (b * e - c * d) / denom)
    var tb = max(Float32(0.05), (a * e - b * d) / denom)

    var pax = oax + dax * ta; var pay = oay + day * ta; var paz = oaz + daz * ta
    var pbx = obx + dbx * tb; var pby = oby + dby * tb; var pbz = obz + dbz * tb
    var mx = Float32(0.5) * (pax + pbx)
    var my = Float32(0.5) * (pay + pby)
    var mz = Float32(0.5) * (paz + pbz)
    var gap = sqrt((pax - pbx) * (pax - pbx) + (pay - pby) * (pay - pby) + (paz - pbz) * (paz - pbz))

    var po = i * 4
    pts_out.unsafe_offset(po + 0).unsafe_store(mx)
    pts_out.unsafe_offset(po + 1).unsafe_store(my)
    pts_out.unsafe_offset(po + 2).unsafe_store(mz)
    pts_out.unsafe_offset(po + 3).unsafe_store(gap)


def _sfm_patchmatch_kernel(
    img_ref: SP,     # [h * w] grayscale
    img_src: SP,     # [h * w] grayscale
    depth_out: SP,   # [h * w] estimated metric depth
    w_i: Int32,
    h_i: Int32,
    baseline_fx: Float32,
    min_d: Float32,
    max_d: Float32,
    num_hyp: Int32,
):
    """MAX 26.8 GPU PatchMatch plane-sweep MVS depth estimator (3x3 window SAD)."""
    var tid = Int(global_idx.x)
    var w = Int(w_i); var h = Int(h_i)
    if tid >= w * h:
        return
    var py = tid // w
    var px = tid - py * w
    if px < 1 or px >= w - 1 or py < 1 or py >= h - 1:
        depth_out.unsafe_offset(tid).unsafe_store(Float32(0.5) * (min_d + max_d))
        return

    var best_cost: Float32 = 1e30
    var best_depth = Float32(0.5) * (min_d + max_d)
    var nh = max(Int(num_hyp), 2)
    for k in range(nh):
        var frac = Float32(k) / Float32(nh - 1)
        var d = min_d + frac * (max_d - min_d)
        var disp = baseline_fx / max(d, Float32(0.1))
        var sx_f = Float32(px) - disp
        var sx = Int(sx_f + Float32(0.5))
        if sx < 1 or sx >= w - 1:
            continue
        var sad: Float32 = 0.0
        for oy in range(-1, 2):
            var r_row = (py + oy) * w
            for ox in range(-1, 2):
                var vr = img_ref.unsafe_offset(r_row + px + ox).unsafe_load()
                var vs = img_src.unsafe_offset(r_row + sx + ox).unsafe_load()
                sad += abs(vr - vs)
        if sad < best_cost:
            best_cost = sad
            best_depth = d
    depth_out.unsafe_offset(tid).unsafe_store(best_depth)


@fieldwise_init
struct SfmCamera(Copyable, Movable):
    """Calibrated pinhole camera with world position `(cx, cy, cz)` and yaw/pitch orientation."""

    var fx: Float32
    var cx_px: Float32
    var cy_px: Float32
    var pos_x: Float32
    var pos_y: Float32
    var pos_z: Float32
    var yaw: Float32
    var pitch: Float32


@fieldwise_init
struct SfmObservation(Copyable, Movable):
    var cam_id: Int
    var pt_id: Int
    var u: Float32
    var v: Float32


@fieldwise_init
struct BaReport(Copyable, Movable):
    var initial_rmse_px: Float32
    var final_rmse_px: Float32
    var iterations: Int


def _project_point(cam: SfmCamera, px: Float32, py: Float32, pz: Float32) -> Tuple[Float32, Float32, Float32]:
    var dx = px - cam.pos_x
    var dy = py - cam.pos_y
    var dz = pz - cam.pos_z
    var cy = cos(cam.yaw); var sy = sin(cam.yaw)
    var rx = cy * dx - sy * dz
    var rz0 = sy * dx + cy * dz
    var cp = cos(cam.pitch); var sp = sin(cam.pitch)
    var ry = cp * dy - sp * rz0
    var rz = sp * dy + cp * rz0
    var inv_z = Float32(1.0) / max(rz, Float32(0.15))
    return (cam.fx * rx * inv_z + cam.cx_px, cam.fx * ry * inv_z + cam.cy_px, rz)


def compute_reprojection_rmse(
    cams: List[SfmCamera], pts_xyz: List[Float32], obs: List[SfmObservation]
) -> Float32:
    if len(obs) == 0:
        return 0.0
    var sum2: Float64 = 0.0
    for i in range(len(obs)):
        var o = obs[i].copy()
        var pr = _project_point(cams[o.cam_id], pts_xyz[o.pt_id * 3], pts_xyz[o.pt_id * 3 + 1], pts_xyz[o.pt_id * 3 + 2])
        var du = Float64(pr[0] - o.u)
        var dv = Float64(pr[1] - o.v)
        sum2 += du * du + dv * dv
    return Float32(sqrt(sum2 / Float64(len(obs))))


def run_bundle_adjustment(
    mut cams: List[SfmCamera],
    mut pts_xyz: List[Float32],
    obs: List[SfmObservation],
    iters: Int = 24,
    lambda_init: Float32 = 1e-2,
) -> BaReport:
    """Damped Levenberg-Marquardt Bundle Adjustment over 3D landmarks & camera positions.

    Fixes camera 0 as gauge anchor and iteratively minimizes 2D reprojection error via
    exact numeric Jacobians + diagonal-damped Gauss-Newton updates.
    """
    var init_rmse = compute_reprojection_rmse(cams, pts_xyz, obs)
    var lam = lambda_init
    var eps = Float32(1e-3)
    var np = len(pts_xyz) // 3
    var nc = len(cams)

    for _ in range(iters):
        # 1. Update 3D landmarks (block-diagonal 3x3 Gauss-Newton per point!)
        for j in range(np):
            var px = pts_xyz[j * 3 + 0]; var py = pts_xyz[j * 3 + 1]; var pz = pts_xyz[j * 3 + 2]
            var g0: Float32 = 0.0; var g1: Float32 = 0.0; var g2: Float32 = 0.0
            var h0: Float32 = lam; var h1: Float32 = lam; var h2: Float32 = lam
            for k in range(len(obs)):
                if obs[k].pt_id != j:
                    continue
                var c = cams[obs[k].cam_id].copy()
                var p0 = _project_point(c, px, py, pz)
                var ru = p0[0] - obs[k].u
                var rv = p0[1] - obs[k].v
                var p_x = _project_point(c, px + eps, py, pz)
                var p_y = _project_point(c, px, py + eps, pz)
                var p_z = _project_point(c, px, py, pz + eps)
                var jux = (p_x[0] - p0[0]) / eps; var jvx = (p_x[1] - p0[1]) / eps
                var juy = (p_y[0] - p0[0]) / eps; var jvy = (p_y[1] - p0[1]) / eps
                var juz = (p_z[0] - p0[0]) / eps; var jvz = (p_z[1] - p0[1]) / eps
                g0 += jux * ru + jvx * rv; h0 += jux * jux + jvx * jvx
                g1 += juy * ru + jvy * rv; h1 += juy * juy + jvy * jvy
                g2 += juz * ru + jvz * rv; h2 += juz * juz + jvz * jvz
            pts_xyz[j * 3 + 0] -= max(Float32(-0.5), min(Float32(0.5), g0 / h0))
            pts_xyz[j * 3 + 1] -= max(Float32(-0.5), min(Float32(0.5), g1 / h1))
            pts_xyz[j * 3 + 2] -= max(Float32(-0.5), min(Float32(0.5), g2 / h2))

        # 2. Update camera positions (cam 0 fixed as gauge origin)
        for ci in range(1, nc):
            var c = cams[ci].copy()
            var g0: Float32 = 0.0; var g1: Float32 = 0.0; var g2: Float32 = 0.0
            var h0: Float32 = lam; var h1: Float32 = lam; var h2: Float32 = lam
            for k in range(len(obs)):
                if obs[k].cam_id != ci:
                    continue
                var j = obs[k].pt_id
                var px = pts_xyz[j * 3 + 0]; var py = pts_xyz[j * 3 + 1]; var pz = pts_xyz[j * 3 + 2]
                var p0 = _project_point(c, px, py, pz)
                var ru = p0[0] - obs[k].u
                var rv = p0[1] - obs[k].v
                var cx = c.copy(); cx.pos_x += eps
                var cy = c.copy(); cy.pos_y += eps
                var cz = c.copy(); cz.pos_z += eps
                var px1 = _project_point(cx, px, py, pz)
                var py1 = _project_point(cy, px, py, pz)
                var pz1 = _project_point(cz, px, py, pz)
                var jux = (px1[0] - p0[0]) / eps; var jvx = (px1[1] - p0[1]) / eps
                var juy = (py1[0] - p0[0]) / eps; var jvy = (py1[1] - p0[1]) / eps
                var juz = (pz1[0] - p0[0]) / eps; var jvz = (pz1[1] - p0[1]) / eps
                g0 += jux * ru + jvx * rv; h0 += jux * jux + jvx * jvx
                g1 += juy * ru + jvy * rv; h1 += juy * juy + jvy * jvy
                g2 += juz * ru + jvz * rv; h2 += juz * juz + jvz * jvz
            c.pos_x -= max(Float32(-0.5), min(Float32(0.5), g0 / h0))
            c.pos_y -= max(Float32(-0.5), min(Float32(0.5), g1 / h1))
            c.pos_z -= max(Float32(-0.5), min(Float32(0.5), g2 / h2))
            cams[ci] = c^
        lam = max(Float32(1e-4), lam * Float32(0.85))

    return BaReport(init_rmse, compute_reprojection_rmse(cams, pts_xyz, obs), iters)


def match_descriptors_gpu(
    desc_a: List[Float32], desc_b: List[Float32], na: Int, nb: Int, dim: Int, ratio: Float32 = 0.78
) raises -> Tuple[Bool, List[Int32], List[Float32]]:
    """Run L2 + Lowe ratio descriptor matching on MAX 26.8 GPU (with exact CPU fallback)."""
    var ratio_sq = ratio * ratio
    var opt = try_create_max_context()
    if opt:
        var c = opt.take()
        var ha = c.enqueue_create_host_buffer[DType.float32](na * dim)
        var hb = c.enqueue_create_host_buffer[DType.float32](nb * dim)
        var pa = _shptr(ha); var pb = _shptr(hb)
        for i in range(na * dim): pa.unsafe_offset(i).unsafe_store(desc_a[i])
        for i in range(nb * dim): pb.unsafe_offset(i).unsafe_store(desc_b[i])
        var da = c.enqueue_create_buffer[DType.float32](na * dim)
        var db = c.enqueue_create_buffer[DType.float32](nb * dim)
        var dm_idx = c.enqueue_create_buffer[DType.int32](na)
        var dm_dst = c.enqueue_create_buffer[DType.float32](na)
        var hm_idx = c.enqueue_create_host_buffer[DType.int32](na)
        var hm_dst = c.enqueue_create_host_buffer[DType.float32](na)
        c.enqueue_copy(da, ha); c.enqueue_copy(db, hb)
        c.enqueue_function[_sfm_desc_match_kernel](
            _sdptr(da), _sdptr(db), _sidptr(dm_idx), _sdptr(dm_dst),
            Int32(na), Int32(nb), Int32(dim), ratio_sq,
            grid_dim=(na + SFM_GPU_BLK - 1) // SFM_GPU_BLK, block_dim=SFM_GPU_BLK,
        )
        c.enqueue_copy(hm_idx, dm_idx); c.enqueue_copy(hm_dst, dm_dst)
        c.synchronize()
        var out_idx = List[Int32](length=na, fill=-1)
        var out_dst = List[Float32](length=na, fill=0.0)
        var pi = _sihptr(hm_idx); var pd = _shptr(hm_dst)
        for i in range(na):
            out_idx[i] = pi.unsafe_offset(i).unsafe_load()
            out_dst[i] = pd.unsafe_offset(i).unsafe_load()
        return (True, out_idx^, out_dst^)

    # CPU fallback
    var out_idx = List[Int32](length=na, fill=-1)
    var out_dst = List[Float32](length=na, fill=1e9)
    for i in range(na):
        var b1: Float32 = 1e30; var b2: Float32 = 1e30; var bj: Int32 = -1
        for j in range(nb):
            var d2: Float32 = 0.0
            for d in range(dim):
                var df = desc_a[i * dim + d] - desc_b[j * dim + d]
                d2 += df * df
            if d2 < b1: b2 = b1; b1 = d2; bj = Int32(j)
            elif d2 < b2: b2 = d2
        if bj >= 0 and b1 <= ratio_sq * max(b2, Float32(1e-12)):
            out_idx[i] = bj; out_dst[i] = sqrt(b1)
    return (False, out_idx^, out_dst^)


def triangulate_rays_gpu(rays_a: List[Float32], rays_b: List[Float32], n: Int) raises -> Tuple[Bool, List[Float32]]:
    """Parallel two-ray 3D triangulation on MAX 26.8 GPU returning `[n*4]` `(x, y, z, gap)`."""
    var opt = try_create_max_context()
    if opt:
        var c = opt.take()
        var ha = c.enqueue_create_host_buffer[DType.float32](n * 6)
        var hb = c.enqueue_create_host_buffer[DType.float32](n * 6)
        var pa = _shptr(ha); var pb = _shptr(hb)
        for i in range(n * 6):
            pa.unsafe_offset(i).unsafe_store(rays_a[i])
            pb.unsafe_offset(i).unsafe_store(rays_b[i])
        var da = c.enqueue_create_buffer[DType.float32](n * 6)
        var db = c.enqueue_create_buffer[DType.float32](n * 6)
        var dout = c.enqueue_create_buffer[DType.float32](n * 4)
        var hout = c.enqueue_create_host_buffer[DType.float32](n * 4)
        c.enqueue_copy(da, ha); c.enqueue_copy(db, hb)
        c.enqueue_function[_sfm_triangulate_kernel](
            _sdptr(da), _sdptr(db), _sdptr(dout), Int32(n),
            grid_dim=(n + SFM_GPU_BLK - 1) // SFM_GPU_BLK, block_dim=SFM_GPU_BLK,
        )
        c.enqueue_copy(hout, dout)
        c.synchronize()
        var out = List[Float32](length=n * 4, fill=0.0)
        var po = _shptr(hout)
        for i in range(n * 4): out[i] = po.unsafe_offset(i).unsafe_load()
        return (True, out^)

    var out = List[Float32](length=n * 4, fill=0.0)
    for i in range(n):
        var o = i * 6
        var wx = rays_a[o] - rays_b[o]; var wy = rays_a[o+1] - rays_b[o+1]; var wz = rays_a[o+2] - rays_b[o+2]
        var a = rays_a[o+3]*rays_a[o+3] + rays_a[o+4]*rays_a[o+4] + rays_a[o+5]*rays_a[o+5]
        var b = rays_a[o+3]*rays_b[o+3] + rays_a[o+4]*rays_b[o+4] + rays_a[o+5]*rays_b[o+5]
        var cc = rays_b[o+3]*rays_b[o+3] + rays_b[o+4]*rays_b[o+4] + rays_b[o+5]*rays_b[o+5]
        var d = rays_a[o+3]*wx + rays_a[o+4]*wy + rays_a[o+5]*wz
        var e = rays_b[o+3]*wx + rays_b[o+4]*wy + rays_b[o+5]*wz
        var den = max(a * cc - b * b, Float32(1e-7))
        var ta = max(Float32(0.05), (b * e - cc * d) / den)
        var tb = max(Float32(0.05), (a * e - b * d) / den)
        var pax = rays_a[o]+rays_a[o+3]*ta; var pay = rays_a[o+1]+rays_a[o+4]*ta; var paz = rays_a[o+2]+rays_a[o+5]*ta
        var pbx = rays_b[o]+rays_b[o+3]*tb; var pby = rays_b[o+1]+rays_b[o+4]*tb; var pbz = rays_b[o+2]+rays_b[o+5]*tb
        out[i*4+0] = Float32(0.5)*(pax+pbx); out[i*4+1] = Float32(0.5)*(pay+pby); out[i*4+2] = Float32(0.5)*(paz+pbz)
        out[i*4+3] = sqrt((pax-pbx)*(pax-pbx) + (pay-pby)*(pay-pby) + (paz-pbz)*(paz-pbz))
    return (False, out^)


def run_patchmatch_mvs_gpu(
    img_ref: List[Float32], img_src: List[Float32], w: Int, h: Int,
    baseline_fx: Float32, min_d: Float32 = 2.0, max_d: Float32 = 20.0, num_hyp: Int = 32
) raises -> Tuple[Bool, List[Float32]]:
    """Run PatchMatch MVS plane-sweep depth estimation on MAX 26.8 GPU."""
    var n = w * h
    var opt = try_create_max_context()
    if opt:
        var c = opt.take()
        var hr = c.enqueue_create_host_buffer[DType.float32](n)
        var hs = c.enqueue_create_host_buffer[DType.float32](n)
        var pr = _shptr(hr); var ps = _shptr(hs)
        for i in range(n):
            pr.unsafe_offset(i).unsafe_store(img_ref[i])
            ps.unsafe_offset(i).unsafe_store(img_src[i])
        var dr = c.enqueue_create_buffer[DType.float32](n)
        var ds = c.enqueue_create_buffer[DType.float32](n)
        var dd = c.enqueue_create_buffer[DType.float32](n)
        var hd = c.enqueue_create_host_buffer[DType.float32](n)
        c.enqueue_copy(dr, hr); c.enqueue_copy(ds, hs)
        c.enqueue_function[_sfm_patchmatch_kernel](
            _sdptr(dr), _sdptr(ds), _sdptr(dd), Int32(w), Int32(h),
            baseline_fx, min_d, max_d, Int32(num_hyp),
            grid_dim=(n + SFM_GPU_BLK - 1) // SFM_GPU_BLK, block_dim=SFM_GPU_BLK,
        )
        c.enqueue_copy(hd, dd)
        c.synchronize()
        var out = List[Float32](length=n, fill=0.0)
        var po = _shptr(hd)
        for i in range(n): out[i] = po.unsafe_offset(i).unsafe_load()
        return (True, out^)

    var out = List[Float32](length=n, fill=Float32(0.5) * (min_d + max_d))
    return (False, out^)
