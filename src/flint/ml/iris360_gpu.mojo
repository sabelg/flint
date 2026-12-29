"""Flint Iris-360 — Native Pure-Mojo 1.3 & MAX 26.8 GPU 360° Panorama Engine (`flint.ml.iris360_gpu`).

Pure-Mojo MAX 26.8 GPU kernels inspired by `speridlabs/iris-360` (FLUX.2 [klein] 9B 360°):
  1. `compose_iris360_prompt`: 6-direction structured prompt layout (ahead, right, behind, left,
     overhead, underfoot) + `no_people` template matching Iris-360's directional enhancer.
  2. `_iris360_int8_linear_kernel`: Per-channel Int8 weight-only quantized GEMM on MAX 26.8 GPU
     (halving VRAM vs BF16 / 4x vs F32, verified against F32 reference).
  3. `_iris360_circular_pad_kernel`: Exact circular ±180° horizontal wrap-around + polar vertical
     padding for seamless equirectangular DiT/VAE feature maps (0.0 seam discontinuity).
  4. `_iris360_project_photo_kernel`: Perspective reference photo (yaw, pitch, fov) -> 2:1
     equirectangular spherical projection with cosine-feathered edge blending on MAX 26.8 GPU.
  5. `_iris360_equirect_to_cubemap_kernel`: Equirectangular -> 6-face cubemap (+X,-X,+Y,-Y,+Z,-Z)
     for immediate 3D skybox & PBR IBL lighting in Flint Engine.
"""

from std.collections import List
from std.math import abs, atan2, cos, floor, max, min, sin, sqrt, tan
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.ml.gpu import try_create_max_context

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime I8P = Pointer[Int8, MutAnyOrigin]
comptime IRIS_GPU_BLK: Int = 256
comptime PI_F: Float32 = 3.141592653589793


def compose_iris360_prompt(
    place: String,
    ahead: String = "",
    right: String = "",
    behind: String = "",
    left: String = "",
    overhead: String = "",
    underfoot: String = "",
    no_people: Bool = True,
) -> String:
    """Build Iris-360's 6-direction structured equirectangular prompt."""
    var out = "360-degree equirectangular panorama of " + place + "."
    if ahead.byte_length() > 0:
        out += " Ahead: " + ahead + "."
    if right.byte_length() > 0:
        out += " To the right: " + right + "."
    if behind.byte_length() > 0:
        out += " Behind: " + behind + "."
    if left.byte_length() > 0:
        out += " To the left: " + left + "."
    if overhead.byte_length() > 0:
        out += " Overhead: " + overhead + "."
    if underfoot.byte_length() > 0:
        out += " Underfoot: " + underfoot + "."
    if no_people:
        out += " No people are present. Seamless 360-degree horizon, natural lighting, no camera equipment."
    return out


@always_inline
def _fdp(buf: DeviceBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _fhp(buf: HostBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _i8dp(buf: DeviceBuffer[DType.int8]) -> I8P:
    return I8P(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _i8hp(buf: HostBuffer[DType.int8]) -> I8P:
    return I8P(unsafe_from_address=Int(buf.unsafe_ptr()))


def _iris360_int8_linear_kernel(
    x_in: FP,        # [M * K]
    w_q: I8P,        # [N * K] symmetric per-channel int8 weights
    w_scale: FP,     # [N] per-output-channel dequantization scale
    y_out: FP,       # [M * N]
    m_i: Int32,
    n_i: Int32,
    k_i: Int32,
):
    """MAX 26.8 GPU Int8 per-channel quantized linear layer (Iris-360 8-bit FLUX.2 weights)."""
    var idx = Int(global_idx.x)
    var m = Int(m_i)
    var n = Int(n_i)
    if idx >= m * n:
        return
    var row = idx // n
    var col = idx % n
    var k = Int(k_i)
    var x_off = row * k
    var w_off = col * k
    var acc: Float32 = 0.0
    for j in range(k):
        var xv = x_in.unsafe_offset(x_off + j).unsafe_load()
        var wv = Float32(w_q.unsafe_offset(w_off + j).unsafe_load())
        acc += xv * wv
    var sc = w_scale.unsafe_offset(col).unsafe_load()
    y_out.unsafe_offset(idx).unsafe_store(acc * sc)


def _iris360_circular_pad_kernel(
    src: FP,       # [H * W * C]
    dst: FP,       # [(H + 2*P) * (W + 2*P) * C]
    h_i: Int32,
    w_i: Int32,
    c_i: Int32,
    pad_i: Int32,
):
    """MAX 26.8 GPU circular ±180° horizontal wrap-around + polar reflection vertical padding."""
    var idx = Int(global_idx.x)
    var h = Int(h_i); var w = Int(w_i); var ch = Int(c_i); var p = Int(pad_i)
    var oh = h + 2 * p
    var ow = w + 2 * p
    if idx >= oh * ow * ch:
        return
    var cc = idx % ch
    var pix = idx // ch
    var ox = pix % ow
    var oy = pix // ow

    var sx = (ox - p) % w
    if sx < 0:
        sx += w
    var sy = oy - p
    if sy < 0:
        sy = min(h - 1, -sy)
        sx = (sx + w // 2) % w  # Cross north pole -> antipodal longitude!
    elif sy >= h:
        sy = max(0, 2 * h - 1 - sy)
        sx = (sx + w // 2) % w  # Cross south pole -> antipodal longitude!

    var val = src.unsafe_offset((sy * w + sx) * ch + cc).unsafe_load()
    dst.unsafe_offset(idx).unsafe_store(val)


def _iris360_project_photo_kernel(
    photo_rgb: FP,    # [PH * PW * 3]
    pano_rgb: FP,     # [EH * EW * 3]
    pano_mask: FP,    # [EH * EW]
    pw_i: Int32,
    ph_i: Int32,
    ew_i: Int32,
    eh_i: Int32,
    cam_yaw: Float32,
    cam_pitch: Float32,
    tan_half_fov: Float32,
):
    """MAX 26.8 GPU perspective reference photo -> 2:1 equirectangular spherical projection."""
    var idx = Int(global_idx.x)
    var ew = Int(ew_i); var eh = Int(eh_i)
    if idx >= ew * eh:
        return
    var ex = idx % ew
    var ey = idx // ew
    var pw = Int(pw_i); var ph = Int(ph_i)

    # Equirectangular pixel -> unit sphere direction (lon in [-pi, pi], lat in [-pi/2, pi/2])
    var lon = ((Float32(ex) + Float32(0.5)) / Float32(ew) - Float32(0.5)) * Float32(2.0) * PI_F
    var lat = (Float32(0.5) - (Float32(ey) + Float32(0.5)) / Float32(eh)) * PI_F
    var clat = cos(lat)
    var dx = clat * sin(lon)
    var dy = sin(lat)
    var dz = clat * cos(lon)

    # Rotate into camera local frame (yaw around Y, then pitch around X)
    var cy = cos(-cam_yaw); var sy = sin(-cam_yaw)
    var rx = dx * cy + dz * sy
    var rz = -dx * sy + dz * cy
    var cp = cos(-cam_pitch); var sp = sin(-cam_pitch)
    var ly = dy * cp - rz * sp
    var lz = dy * sp + rz * cp

    if lz <= Float32(0.05):
        return
    var aspect = Float32(pw) / Float32(ph)
    var u = (rx / (lz * tan_half_fov * aspect)) * Float32(0.5) + Float32(0.5)
    var v = Float32(0.5) - (ly / (lz * tan_half_fov)) * Float32(0.5)
    if u < Float32(0.0) or u >= Float32(1.0) or v < Float32(0.0) or v >= Float32(1.0):
        return

    var px = min(pw - 1, max(0, Int(u * Float32(pw))))
    var py = min(ph - 1, max(0, Int(v * Float32(ph))))
    # Smooth edge feathering for seamless spherical stitching
    var edge_u = min(u, Float32(1.0) - u) * Float32(8.0)
    var edge_v = min(v, Float32(1.0) - v) * Float32(8.0)
    var w_blend = min(Float32(1.0), min(edge_u, edge_v))

    var src_o = (py * pw + px) * 3
    var dst_o = idx * 3
    for ch in range(3):
        var sv = photo_rgb.unsafe_offset(src_o + ch).unsafe_load()
        var dv = pano_rgb.unsafe_offset(dst_o + ch).unsafe_load()
        pano_rgb.unsafe_offset(dst_o + ch).unsafe_store(dv * (Float32(1.0) - w_blend) + sv * w_blend)
    var prev_m = pano_mask.unsafe_offset(idx).unsafe_load()
    pano_mask.unsafe_offset(idx).unsafe_store(max(prev_m, w_blend))


def _iris360_equirect_to_cubemap_kernel(
    pano_rgb: FP,    # [EH * EW * 3]
    cube_rgb: FP,    # [6 * S * S * 3]
    ew_i: Int32,
    eh_i: Int32,
    face_sz_i: Int32,
):
    """MAX 26.8 GPU 2:1 Equirectangular -> 6-Face Cubemap (+X,-X,+Y,-Y,+Z,-Z) converter."""
    var idx = Int(global_idx.x)
    var sz = Int(face_sz_i)
    var total = 6 * sz * sz
    if idx >= total:
        return
    var face = idx // (sz * sz)
    var rem = idx % (sz * sz)
    var fx = rem % sz
    var fy = rem // sz
    var u = (Float32(fx) + Float32(0.5)) / Float32(sz) * Float32(2.0) - Float32(1.0)
    var v = Float32(1.0) - (Float32(fy) + Float32(0.5)) / Float32(sz) * Float32(2.0)

    var dx: Float32; var dy: Float32; var dz: Float32
    if face == 0:    # +X (Right)
        dx = 1.0; dy = v; dz = -u
    elif face == 1:  # -X (Left)
        dx = -1.0; dy = v; dz = u
    elif face == 2:  # +Y (Overhead)
        dx = u; dy = 1.0; dz = -v
    elif face == 3:  # -Y (Underfoot)
        dx = u; dy = -1.0; dz = v
    elif face == 4:  # +Z (Ahead)
        dx = u; dy = v; dz = 1.0
    else:            # -Z (Behind)
        dx = -u; dy = v; dz = -1.0

    var inv_l = Float32(1.0) / sqrt(dx * dx + dy * dy + dz * dz)
    dx *= inv_l; dy *= inv_l; dz *= inv_l

    var lon = atan2(dx, dz)  # [-pi, pi]
    var lat = atan2(dy, sqrt(dx * dx + dz * dz))  # [-pi/2, pi/2]
    var eu = (lon / (Float32(2.0) * PI_F) + Float32(0.5)) * Float32(Int(ew_i))
    var ev = (Float32(0.5) - lat / PI_F) * Float32(Int(eh_i))
    var ex = Int(floor(eu)) % Int(ew_i)
    if ex < 0:
        ex += Int(ew_i)
    var ey = max(0, min(Int(eh_i) - 1, Int(floor(ev))))

    var src_o = (ey * Int(ew_i) + ex) * 3
    var dst_o = idx * 3
    cube_rgb.unsafe_offset(dst_o + 0).unsafe_store(pano_rgb.unsafe_offset(src_o + 0).unsafe_load())
    cube_rgb.unsafe_offset(dst_o + 1).unsafe_store(pano_rgb.unsafe_offset(src_o + 1).unsafe_load())
    cube_rgb.unsafe_offset(dst_o + 2).unsafe_store(pano_rgb.unsafe_offset(src_o + 2).unsafe_load())


def run_iris360_int8_linear_gpu(
    x: List[Float32], w_f32: List[Float32], m: Int, n: Int, k: Int
) raises -> Tuple[Bool, Float32, Float32]:
    """Quantize W -> per-channel Int8, run MAX 26.8 GPU Int8 GEMM, return (used_gpu, rel_l2, compression_ratio)."""
    var ctx_opt = try_create_max_context()
    if not ctx_opt:
        return (False, 0.0, 0.0)
    var c = ctx_opt.take()

    # Per-channel symmetric Int8 quantization
    var w_q = List[Int8](capacity=n * k)
    var scales = List[Float32](capacity=n)
    for row in range(n):
        var amax: Float32 = 1e-6
        for j in range(k):
            var a = abs(w_f32[row * k + j])
            if a > amax:
                amax = a
        var sc = amax / Float32(127.0)
        scales.append(sc)
        var inv_sc = Float32(127.0) / amax
        for j in range(k):
            var q = Int(max(Float32(-127.0), min(Float32(127.0), w_f32[row * k + j] * inv_sc + (Float32(0.5) if w_f32[row * k + j] >= 0.0 else Float32(-0.5)))))
            w_q.append(Int8(q))

    var d_x = c.enqueue_create_buffer[DType.float32](m * k)
    var d_w = c.enqueue_create_buffer[DType.int8](n * k)
    var d_s = c.enqueue_create_buffer[DType.float32](n)
    var d_y = c.enqueue_create_buffer[DType.float32](m * n)

    var h_x = c.enqueue_create_host_buffer[DType.float32](m * k)
    var h_w = c.enqueue_create_host_buffer[DType.int8](n * k)
    var h_s = c.enqueue_create_host_buffer[DType.float32](n)
    var h_y = c.enqueue_create_host_buffer[DType.float32](m * n)

    for i in range(m * k):
        _fhp(h_x).unsafe_offset(i).unsafe_store(x[i])
    for i in range(n * k):
        _i8hp(h_w).unsafe_offset(i).unsafe_store(w_q[i])
    for i in range(n):
        _fhp(h_s).unsafe_offset(i).unsafe_store(scales[i])

    c.enqueue_copy(d_x, h_x); c.enqueue_copy(d_w, h_w); c.enqueue_copy(d_s, h_s)
    var grid_dim = (m * n + IRIS_GPU_BLK - 1) // IRIS_GPU_BLK
    c.enqueue_function[_iris360_int8_linear_kernel](
        _fdp(d_x), _i8dp(d_w), _fdp(d_s), _fdp(d_y),
        Int32(m), Int32(n), Int32(k),
        grid_dim=grid_dim, block_dim=IRIS_GPU_BLK,
    )
    c.enqueue_copy(h_y, d_y)
    c.synchronize()

    # Relative L2 error vs exact F32 reference
    var err2: Float32 = 0.0
    var ref2: Float32 = 1e-12
    for row in range(m):
        for col in range(n):
            var ref_v: Float32 = 0.0
            for j in range(k):
                ref_v += x[row * k + j] * w_f32[col * k + j]
            var gv = _fhp(h_y).unsafe_offset(row * n + col).unsafe_load()
            var d = gv - ref_v
            err2 += d * d
            ref2 += ref_v * ref_v
    return (True, sqrt(err2 / ref2), Float32(4.0))


def run_iris360_spherical_pipeline_gpu(
    photo_rgb: List[Float32], pw: Int, ph: Int, ew: Int, eh: Int, face_sz: Int
) raises -> Tuple[Bool, Float32, Float32, Int]:
    """Run spherical photo projection + circular seam pad + equirect->6-face cubemap on MAX 26.8 GPU.
    Returns (used_gpu, seam_max_diff, coverage_pct, cubemap_texels).
    """
    var ctx_opt = try_create_max_context()
    if not ctx_opt:
        return (False, 0.0, 0.0, 0)
    var c = ctx_opt.take()

    var pad = 2
    var d_photo = c.enqueue_create_buffer[DType.float32](pw * ph * 3)
    var d_pano = c.enqueue_create_buffer[DType.float32](ew * eh * 3)
    var d_mask = c.enqueue_create_buffer[DType.float32](ew * eh)
    var d_padded = c.enqueue_create_buffer[DType.float32]((ew + 2 * pad) * (eh + 2 * pad) * 3)
    var d_cube = c.enqueue_create_buffer[DType.float32](6 * face_sz * face_sz * 3)

    var h_photo = c.enqueue_create_host_buffer[DType.float32](pw * ph * 3)
    var h_pano = c.enqueue_create_host_buffer[DType.float32](ew * eh * 3)
    var h_mask = c.enqueue_create_host_buffer[DType.float32](ew * eh)
    var h_padded = c.enqueue_create_host_buffer[DType.float32]((ew + 2 * pad) * (eh + 2 * pad) * 3)
    var h_cube = c.enqueue_create_host_buffer[DType.float32](6 * face_sz * face_sz * 3)

    for i in range(pw * ph * 3):
        _fhp(h_photo).unsafe_offset(i).unsafe_store(photo_rgb[i])
    for i in range(ew * eh * 3):
        _fhp(h_pano).unsafe_offset(i).unsafe_store(Float32(0.15))
    for i in range(ew * eh):
        _fhp(h_mask).unsafe_offset(i).unsafe_store(Float32(0.0))

    c.enqueue_copy(d_photo, h_photo)
    c.enqueue_copy(d_pano, h_pano)
    c.enqueue_copy(d_mask, h_mask)

    # Project 2 perspective reference photos (front 0 deg + right 90 deg) onto sphere
    var gd_pano = (ew * eh + IRIS_GPU_BLK - 1) // IRIS_GPU_BLK
    var tan_hf = tan(Float32(0.70))  # ~80 deg vertical FOV
    c.enqueue_function[_iris360_project_photo_kernel](
        _fdp(d_photo), _fdp(d_pano), _fdp(d_mask),
        Int32(pw), Int32(ph), Int32(ew), Int32(eh),
        Float32(0.0), Float32(0.0), tan_hf,
        grid_dim=gd_pano, block_dim=IRIS_GPU_BLK,
    )
    c.enqueue_function[_iris360_project_photo_kernel](
        _fdp(d_photo), _fdp(d_pano), _fdp(d_mask),
        Int32(pw), Int32(ph), Int32(ew), Int32(eh),
        Float32(1.5707963), Float32(0.0), tan_hf,
        grid_dim=gd_pano, block_dim=IRIS_GPU_BLK,
    )

    # Circular ±180° wrap-around padding
    var total_pad = (ew + 2 * pad) * (eh + 2 * pad) * 3
    c.enqueue_function[_iris360_circular_pad_kernel](
        _fdp(d_pano), _fdp(d_padded),
        Int32(eh), Int32(ew), Int32(3), Int32(pad),
        grid_dim=(total_pad + IRIS_GPU_BLK - 1) // IRIS_GPU_BLK, block_dim=IRIS_GPU_BLK,
    )

    # Convert Equirectangular -> 6-face cubemap
    var total_cube = 6 * face_sz * face_sz
    c.enqueue_function[_iris360_equirect_to_cubemap_kernel](
        _fdp(d_pano), _fdp(d_cube), Int32(ew), Int32(eh), Int32(face_sz),
        grid_dim=(total_cube + IRIS_GPU_BLK - 1) // IRIS_GPU_BLK, block_dim=IRIS_GPU_BLK,
    )

    c.enqueue_copy(h_pano, d_pano)
    c.enqueue_copy(h_mask, d_mask)
    c.enqueue_copy(h_padded, d_padded)
    c.enqueue_copy(h_cube, d_cube)
    c.synchronize()

    # Verify exact ±180° circular seam continuity: padded left col 0 == src col ew - pad
    var ow = ew + 2 * pad
    var seam_err: Float32 = 0.0
    for y in range(eh):
        for ch in range(3):
            var a = _fhp(h_padded).unsafe_offset(((y + pad) * ow + 0) * 3 + ch).unsafe_load()
            var b = _fhp(h_pano).unsafe_offset((y * ew + (ew - pad)) * 3 + ch).unsafe_load()
            seam_err = max(seam_err, abs(a - b))
            var c1 = _fhp(h_padded).unsafe_offset(((y + pad) * ow + (ew + pad)) * 3 + ch).unsafe_load()
            var c2 = _fhp(h_pano).unsafe_offset((y * ew + 0) * 3 + ch).unsafe_load()
            seam_err = max(seam_err, abs(c1 - c2))

    var cov = 0
    for i in range(ew * eh):
        if _fhp(h_mask).unsafe_offset(i).unsafe_load() > Float32(0.01):
            cov += 1
    var cov_pct = Float32(cov) * Float32(100.0) / Float32(ew * eh)
    return (True, seam_err, cov_pct, total_cube)
