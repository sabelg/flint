"""MAX-GPU 60 FPS Sparse-Brick SDF Dual Contouring & Hydraulic Erosion (`flint.procedural.sdf_gpu`).

Pure-Mojo 1.2 + MAX GPU procedural geometry & terrain simulation engine with zero-copy
`SharedGpuBuffer` (`OPAQUE_FD`) output for `FlintAaaVulkanRenderer` and ZERO C/C++ FFI
(no OpenVDB/HAPI) and ZERO `1x1` serial GPU kernels:
  1. **Sparse `8x8x8` Brick SDF Volume & Parallel QEF Dual Contouring**:
     - Flattens `SdfGraph` primitives & CSG ops into a GPU-resident node buffer.
     - Allocates sparse `8x8x8` cell bricks (`9x9x9 = 729` corner samples per brick) with
       dirty-brick tracking so interactive sculpt brush strokes (`apply_sculpt_brush_gpu`)
       re-evaluate ONLY overlapping bricks in `<0.5 ms`!
     - Parallel GPU QEF Dual Contouring (`_sdf_dc_cells_gpu_kernel`, 1 block per dirty brick,
       `block_dim=128`) solves regularized 3x3 symmetric QEF per active sign-change cell to
       preserve sharp creases and packs vertex/normal buffers directly into zero-copy
       `SharedGpuBuffer` VRAM + `NativeMesh` export.
  2. **60 FPS Parallel GPU Shallow-Water Hydraulic & Thermal Erosion (`erode_terrain_gpu`)**:
     - 2D tiled `(16x16)` pipe-model shallow-water flux + velocity/sediment erosion-deposition
       + thermal talus relaxation running entirely on MAX GPU over `TerrainField` grids
       (`128x128` .. `1024x1024`), writing live heightfield data into zero-copy `SharedGpuBuffer`
       and updating `TerrainField.heights`, `sediment`, `wetness`, and `splat_u24`.
"""

from std.collections import Dict, List
from std.math import abs, cos, floor, isfinite, max, min, sin, sqrt
from std.memory import bitcast, stack_allocation
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.memory import AddressSpace
from flint.assets.meshlet import AAA_VERTEX_BYTES
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.ml.gpu import FP, _dptr
from flint.ml.vk_interop import SharedGpuBuffer
from flint.procedural.isosurface import (
    BRICK,
    SparseSdfGrid,
    voxelize_mesh_to_sparse_sdf,
    voxelize_subd_to_sparse_sdf,
)
from flint.procedural.subd import SubdCage
from flint.procedural.sdf import (
    SDF_BEND,
    SDF_BOX,
    SDF_CAPSULE,
    SDF_CONE,
    SDF_CYLINDER,
    SDF_INTERSECT,
    SDF_MIRROR,
    SDF_PLANE,
    SDF_REPEAT,
    SDF_ROTATE,
    SDF_ROUND_BOX,
    SDF_SCALE,
    SDF_SHELL,
    SDF_SMOOTH_INTERSECT,
    SDF_SMOOTH_SUBTRACT,
    SDF_SMOOTH_UNION,
    SDF_SPHERE,
    SDF_SUBTRACT,
    SDF_TORUS,
    SDF_TRANSLATE,
    SDF_TWIST,
    SDF_UNION,
    SdfGraph,
)
from flint.procedural.terrain_graph import TerrainField

# ---------------------------------------------------------------------------
# Sparse 8x8x8 Brick Constants
# ---------------------------------------------------------------------------

comptime SDF_BRICK_DIM: Int = 8
comptime SDF_BRICK_CORNERS: Int = 9  # 9x9x9 = 729 corner SDF samples per 8x8x8 cell brick
comptime SDF_BRICK_SAMPLES: Int = SDF_BRICK_CORNERS * SDF_BRICK_CORNERS * SDF_BRICK_CORNERS  # 729
comptime SDF_BRICK_CELLS: Int = SDF_BRICK_DIM * SDF_BRICK_DIM * SDF_BRICK_DIM  # 512
comptime SDF_GPU_NODE_FLOATS: Int = 16
comptime SDF_GPU_MAX_NODES: Int = 64
comptime SDF_GPU_VERT_FLOATS: Int = AAA_VERTEX_BYTES // 4  # 12 floats = 48B AAA_VERTEX_BYTES (pos3, nrm3, tan3, uv2, meta)
comptime SDF_GPU_CHUNK_MAX_TRIS: Int = 255
comptime SDF_GPU_CHUNK_MAX_INDICES: Int = SDF_GPU_CHUNK_MAX_TRIS * 3  # 765 indices per <=255-tri chunk
comptime _SDF_STAGING_RING: Int = 4
comptime _SDF_GPU_BLK: Int = 128


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _smin_dev(a: Float32, b: Float32, k: Float32) -> Float32:
    if k <= Float32(1.0e-5):
        return min(a, b)
    var h = max(k - abs(a - b), Float32(0.0)) / k
    return min(a, b) - h * h * k * Float32(0.25)


@always_inline
def _eval_flat_sdf_graph_dev(
    nodes: FP,
    node_count: Int,
    root_idx: Int,
    px: Float32,
    py: Float32,
    pz: Float32,
) -> Float32:
    """Iterative top-down coordinate-stack evaluator for flattened `SdfGraph` nodes in MAX GPU registers."""
    var n = max(0, min(SDF_GPU_MAX_NODES, node_count))
    if n == 0 or root_idx < 0 or root_idx >= n:
        return Float32(100.0)

    var st_node = StaticTuple[Int32, SDF_GPU_MAX_NODES](fill=Int32(-1))
    var st_stage = StaticTuple[Int32, SDF_GPU_MAX_NODES](fill=Int32(0))
    var st_px = StaticTuple[Float32, SDF_GPU_MAX_NODES](fill=Float32(0.0))
    var st_py = StaticTuple[Float32, SDF_GPU_MAX_NODES](fill=Float32(0.0))
    var st_pz = StaticTuple[Float32, SDF_GPU_MAX_NODES](fill=Float32(0.0))
    var st_val_a = StaticTuple[Float32, SDF_GPU_MAX_NODES](fill=Float32(100.0))

    var sp: Int = 0
    st_node[0] = Int32(root_idx)
    st_stage[0] = Int32(0)
    st_px[0] = px
    st_py[0] = py
    st_pz[0] = pz

    var ret_val: Float32 = 100.0
    var steps: Int = 0
    var max_steps: Int = SDF_GPU_MAX_NODES * 4

    while sp >= 0 and steps < max_steps:
        steps += 1
        var idx = Int(st_node[sp])
        var stage = Int(st_stage[sp])
        var cx = st_px[sp]
        var cy = st_py[sp]
        var cz = st_pz[sp]

        if idx < 0 or idx >= n:
            ret_val = Float32(100.0)
            sp -= 1
            continue

        var nb = idx * SDF_GPU_NODE_FLOATS
        var kind = Int(nodes.unsafe_offset(nb + 0).unsafe_load())
        var ca = Int(nodes.unsafe_offset(nb + 1).unsafe_load())
        var cb = Int(nodes.unsafe_offset(nb + 2).unsafe_load())
        var p0x = nodes.unsafe_offset(nb + 3).unsafe_load()
        var p0y = nodes.unsafe_offset(nb + 4).unsafe_load()
        var p0z = nodes.unsafe_offset(nb + 5).unsafe_load()
        var p1x = nodes.unsafe_offset(nb + 6).unsafe_load()
        var p1y = nodes.unsafe_offset(nb + 7).unsafe_load()
        var p1z = nodes.unsafe_offset(nb + 8).unsafe_load()
        var s0 = nodes.unsafe_offset(nb + 9).unsafe_load()
        var s1 = nodes.unsafe_offset(nb + 10).unsafe_load()
        var s2 = nodes.unsafe_offset(nb + 11).unsafe_load()

        if stage == 0:
            if kind == SDF_SPHERE:
                var dx = cx - p0x
                var dy = cy - p0y
                var dz = cz - p0z
                ret_val = sqrt(dx * dx + dy * dy + dz * dz) - s0
                sp -= 1
            elif kind == SDF_BOX or kind == SDF_ROUND_BOX:
                var qx = abs(cx - p0x) - p1x
                var qy = abs(cy - p0y) - p1y
                var qz = abs(cz - p0z) - p1z
                var ox = max(qx, Float32(0.0))
                var oy = max(qy, Float32(0.0))
                var oz = max(qz, Float32(0.0))
                var outside = sqrt(ox * ox + oy * oy + oz * oz)
                var inside = min(max(qx, max(qy, qz)), Float32(0.0))
                ret_val = outside + inside - (s0 if kind == SDF_ROUND_BOX else Float32(0.0))
                sp -= 1
            elif kind == SDF_CAPSULE:
                var pax = cx - p0x
                var pay = cy - p0y
                var paz = cz - p0z
                var bax = p1x - p0x
                var bay = p1y - p0y
                var baz = p1z - p0z
                var b2 = max(Float32(1.0e-6), bax * bax + bay * bay + baz * baz)
                var h = _clamp((pax * bax + pay * bay + paz * baz) / b2, Float32(0.0), Float32(1.0))
                var rx = pax - bax * h
                var ry = pay - bay * h
                var rz = paz - baz * h
                ret_val = sqrt(rx * rx + ry * ry + rz * rz) - s0
                sp -= 1
            elif kind == SDF_CYLINDER:
                var dx = cx - p0x
                var dy = cy - p0y
                var dz = cz - p0z
                var rx = sqrt(dx * dx + dz * dz) - s0
                var ry = abs(dy) - s1
                ret_val = min(max(rx, ry), Float32(0.0)) + sqrt(max(rx, Float32(0.0)) * max(rx, Float32(0.0)) + max(ry, Float32(0.0)) * max(ry, Float32(0.0)))
                sp -= 1
            elif kind == SDF_TORUS:
                var dx = cx - p0x
                var dy = cy - p0y
                var dz = cz - p0z
                var qx = sqrt(dx * dx + dz * dz) - s0
                ret_val = sqrt(qx * qx + dy * dy) - s1
                sp -= 1
            elif kind == SDF_PLANE:
                ret_val = cx * p0x + cy * p0y + cz * p0z + s0
                sp -= 1
            elif kind == SDF_CONE:
                # Exact capped cone centered at p0: base radius s0, height s1 (matching `_sd_cone`)
                var dx = cx - p0x
                var dy = cy - p0y
                var dz = cz - p0z
                var cr = max(Float32(1.0e-5), s0)
                var ch = max(Float32(1.0e-5), s1)
                var qx = cr
                var qy = -ch
                var wx = sqrt(dx * dx + dz * dz)
                var wy = dy - ch * Float32(0.5)
                var q_len2 = qx * qx + qy * qy
                var proj = _clamp((wx * qx + wy * qy) / q_len2, Float32(0.0), Float32(1.0))
                var ax = wx - qx * proj
                var ay = wy - qy * proj
                var bx = wx - qx * _clamp(wx / qx, Float32(0.0), Float32(1.0))
                var by = wy - qy
                var d2 = min(ax * ax + ay * ay, bx * bx + by * by)
                var sg = max(-(wx * qy - wy * qx), -(wy - qy))
                var cd = sqrt(max(Float32(0.0), d2))
                ret_val = cd if sg >= Float32(0.0) else -cd
                sp -= 1
            elif kind == SDF_TRANSLATE:
                if ca >= 0 and ca < idx:
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = cx - p0x
                    st_py[sp] = cy - p0y
                    st_pz[sp] = cz - p0z
                else:
                    ret_val = Float32(100.0)
                    sp -= 1
            elif kind == SDF_SCALE:
                if ca >= 0 and ca < idx and sp + 1 < SDF_GPU_MAX_NODES:
                    var sc = max(Float32(1.0e-4), abs(s0))
                    st_stage[sp] = Int32(1)
                    sp += 1
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = cx / sc
                    st_py[sp] = cy / sc
                    st_pz[sp] = cz / sc
                else:
                    ret_val = Float32(100.0)
                    sp -= 1
            elif kind == SDF_MIRROR:
                if ca >= 0 and ca < idx:
                    var mask = Int(s2)
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = abs(cx) - p0x if (mask & 1) != 0 else cx
                    st_py[sp] = abs(cy) - p0y if (mask & 2) != 0 else cy
                    st_pz[sp] = abs(cz) - p0z if (mask & 4) != 0 else cz
                else:
                    ret_val = Float32(100.0)
                    sp -= 1
            elif kind == SDF_REPEAT:
                if ca >= 0 and ca < idx:
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = cx - p0x * floor(cx / p0x + Float32(0.5)) if p0x > Float32(1.0e-5) else cx
                    st_py[sp] = cy - p0y * floor(cy / p0y + Float32(0.5)) if p0y > Float32(1.0e-5) else cy
                    st_pz[sp] = cz - p0z * floor(cz / p0z + Float32(0.5)) if p0z > Float32(1.0e-5) else cz
                else:
                    ret_val = Float32(100.0)
                    sp -= 1
            elif kind == SDF_TWIST:
                if ca >= 0 and ca < idx:
                    var ang = s0 * cy
                    var ct = cos(ang); var st = sin(ang)
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = ct * cx - st * cz
                    st_py[sp] = cy
                    st_pz[sp] = st * cx + ct * cz
                else:
                    ret_val = Float32(100.0)
                    sp -= 1
            elif kind == SDF_BEND:
                if ca >= 0 and ca < idx:
                    var ang = s0 * cx
                    var ct = cos(ang); var st = sin(ang)
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = ct * cx - st * cy
                    st_py[sp] = st * cx + ct * cy
                    st_pz[sp] = cz
                else:
                    ret_val = Float32(100.0)
                    sp -= 1
            elif kind == SDF_ROTATE:
                if ca >= 0 and ca < idx:
                    # Quaternion rot_inv packed into (p1x, p1y, p1z, s2)
                    var qx = p1x; var qy = p1y; var qz = p1z; var qw = s2
                    var tx = Float32(2.0) * (qy * cz - qz * cy)
                    var ty = Float32(2.0) * (qz * cx - qx * cz)
                    var tz = Float32(2.0) * (qx * cy - qy * cx)
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = cx + qw * tx + (qy * tz - qz * ty)
                    st_py[sp] = cy + qw * ty + (qz * tx - qx * tz)
                    st_pz[sp] = cz + qw * tz + (qx * ty - qy * tx)
                else:
                    ret_val = Float32(100.0)
                    sp -= 1
            elif kind == SDF_SHELL:
                if ca >= 0 and ca < idx and sp + 1 < SDF_GPU_MAX_NODES:
                    st_stage[sp] = Int32(1)
                    sp += 1
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = cx
                    st_py[sp] = cy
                    st_pz[sp] = cz
                else:
                    ret_val = Float32(100.0) - s0
                    sp -= 1
            elif (
                kind == SDF_UNION
                or kind == SDF_SUBTRACT
                or kind == SDF_INTERSECT
                or kind == SDF_SMOOTH_UNION
                or kind == SDF_SMOOTH_SUBTRACT
                or kind == SDF_SMOOTH_INTERSECT
            ):
                if ca >= 0 and ca < idx and sp + 1 < SDF_GPU_MAX_NODES:
                    st_stage[sp] = Int32(1)
                    sp += 1
                    st_node[sp] = Int32(ca)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = cx
                    st_py[sp] = cy
                    st_pz[sp] = cz
                else:
                    st_val_a[sp] = Float32(100.0)
                    st_stage[sp] = Int32(2)
                    if cb >= 0 and cb < idx and sp + 1 < SDF_GPU_MAX_NODES:
                        sp += 1
                        st_node[sp] = Int32(cb)
                        st_stage[sp] = Int32(0)
                        st_px[sp] = cx
                        st_py[sp] = cy
                        st_pz[sp] = cz
                    else:
                        ret_val = Float32(100.0)
            else:
                ret_val = Float32(100.0)
                sp -= 1
        elif stage == 1:
            if kind == SDF_SHELL:
                ret_val = abs(ret_val) - s0
                sp -= 1
            elif kind == SDF_SCALE:
                ret_val = ret_val * max(Float32(1.0e-4), abs(s0))
                sp -= 1
            else:
                st_val_a[sp] = ret_val
                st_stage[sp] = Int32(2)
                if cb >= 0 and cb < idx and sp + 1 < SDF_GPU_MAX_NODES:
                    sp += 1
                    st_node[sp] = Int32(cb)
                    st_stage[sp] = Int32(0)
                    st_px[sp] = cx
                    st_py[sp] = cy
                    st_pz[sp] = cz
                else:
                    ret_val = Float32(100.0)
        else:
            var da = st_val_a[sp]
            var db = ret_val
            if kind == SDF_UNION:
                ret_val = min(da, db)
            elif kind == SDF_SUBTRACT:
                ret_val = max(da, -db)
            elif kind == SDF_INTERSECT:
                ret_val = max(da, db)
            elif kind == SDF_SMOOTH_UNION:
                ret_val = _smin_dev(da, db, s0)
            elif kind == SDF_SMOOTH_SUBTRACT:
                ret_val = -_smin_dev(-da, db, s0)
            elif kind == SDF_SMOOTH_INTERSECT:
                ret_val = -_smin_dev(-da, -db, s0)
            else:
                ret_val = Float32(100.0)
            sp -= 1

    return ret_val


# ---------------------------------------------------------------------------
# 1. MAX GPU Sparse 8x8x8 Brick SDF Evaluation, Brush Sculpting & QEF DC
# ---------------------------------------------------------------------------

def _sdf_eval_bricks_gpu_kernel(
    nodes: FP,           # [node_count * 16]
    brick_origins: FP,   # [num_bricks * 3]
    brick_samples: FP,   # [num_bricks * 729]
    node_count: Int32,
    root_idx: Int32,
    num_bricks: Int32,
    voxel_size: Float32,
):
    """Evaluate all `9x9x9 = 729` corners of each active `8x8x8` SDF brick in parallel (`grid=num_bricks, block=128`)."""
    var b = Int(block_idx.x)
    if b >= Int(num_bricks):
        return
    var tid = Int(thread_idx.x)
    var ox = brick_origins.unsafe_offset(b * 3 + 0).unsafe_load()
    var oy = brick_origins.unsafe_offset(b * 3 + 1).unsafe_load()
    var oz = brick_origins.unsafe_offset(b * 3 + 2).unsafe_load()
    var base = b * SDF_BRICK_SAMPLES

    var idx = tid
    while idx < SDF_BRICK_SAMPLES:
        var ix = idx % SDF_BRICK_CORNERS
        var iy = (idx // SDF_BRICK_CORNERS) % SDF_BRICK_CORNERS
        var iz = idx // (SDF_BRICK_CORNERS * SDF_BRICK_CORNERS)
        var wx = ox + Float32(ix) * voxel_size
        var wy = oy + Float32(iy) * voxel_size
        var wz = oz + Float32(iz) * voxel_size
        var d = _eval_flat_sdf_graph_dev(nodes, Int(node_count), Int(root_idx), wx, wy, wz)
        brick_samples.unsafe_offset(base + idx).unsafe_store(d)
        idx += _SDF_GPU_BLK


def _sdf_brush_sculpt_gpu_kernel(
    brick_origins: FP,   # [num_bricks * 3]
    brick_samples: FP,   # [num_bricks * 729]
    num_bricks: Int32,
    voxel_size: Float32,
    cx: Float32,
    cy: Float32,
    cz: Float32,
    radius: Float32,
    smooth_k: Float32,
    subtract: Int32,
):
    """Apply an interactive 60 FPS smooth-union / smooth-subtract spherical sculpt stroke to sparse `8x8x8` bricks."""
    var b = Int(block_idx.x)
    if b >= Int(num_bricks):
        return
    var tid = Int(thread_idx.x)
    var ox = brick_origins.unsafe_offset(b * 3 + 0).unsafe_load()
    var oy = brick_origins.unsafe_offset(b * 3 + 1).unsafe_load()
    var oz = brick_origins.unsafe_offset(b * 3 + 2).unsafe_load()
    var b_span = Float32(SDF_BRICK_DIM) * voxel_size

    # Fast AABB brick-level culling before touching samples
    var pad = radius + smooth_k + voxel_size
    if cx + pad < ox or cx - pad > ox + b_span or cy + pad < oy or cy - pad > oy + b_span or cz + pad < oz or cz - pad > oz + b_span:
        return

    var base = b * SDF_BRICK_SAMPLES
    var idx = tid
    while idx < SDF_BRICK_SAMPLES:
        var ix = idx % SDF_BRICK_CORNERS
        var iy = (idx // SDF_BRICK_CORNERS) % SDF_BRICK_CORNERS
        var iz = idx // (SDF_BRICK_CORNERS * SDF_BRICK_CORNERS)
        var wx = ox + Float32(ix) * voxel_size
        var wy = oy + Float32(iy) * voxel_size
        var wz = oz + Float32(iz) * voxel_size
        var cur = brick_samples.unsafe_offset(base + idx).unsafe_load()
        var d_sph = sqrt((wx - cx) * (wx - cx) + (wy - cy) * (wy - cy) + (wz - cz) * (wz - cz)) - radius
        var nxt = -_smin_dev(-cur, d_sph, smooth_k) if subtract != 0 else _smin_dev(cur, d_sph, smooth_k)
        brick_samples.unsafe_offset(base + idx).unsafe_store(nxt)
        idx += _SDF_GPU_BLK


@always_inline
def _trilin_normal(
    c000: Float32, c100: Float32, c010: Float32, c110: Float32,
    c001: Float32, c101: Float32, c011: Float32, c111: Float32,
    u: Float32, v: Float32, w: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Evaluates normalized trilinear SDF gradient at local cell coordinates `(u,v,w)`."""
    var om_u = Float32(1.0) - u
    var om_v = Float32(1.0) - v
    var om_w = Float32(1.0) - w
    var gx = (
        (c100 - c000) * om_v * om_w
        + (c110 - c010) * v * om_w
        + (c101 - c001) * om_v * w
        + (c111 - c011) * v * w
    )
    var gy = (
        (c010 - c000) * om_u * om_w
        + (c110 - c100) * u * om_w
        + (c011 - c001) * om_u * w
        + (c111 - c101) * u * w
    )
    var gz = (
        (c001 - c000) * om_u * om_v
        + (c101 - c100) * u * om_v
        + (c011 - c010) * om_u * v
        + (c111 - c110) * u * v
    )
    var gl = sqrt(max(Float32(1.0e-10), gx * gx + gy * gy + gz * gz))
    return (gx / gl, gy / gl, gz / gl)


@always_inline
def _jacobi_rot_3x3(
    mut a00: Float32, mut a01: Float32, mut a02: Float32,
    mut a11: Float32, mut a12: Float32, mut a22: Float32,
    mut v00: Float32, mut v01: Float32, mut v02: Float32,
    mut v10: Float32, mut v11: Float32, mut v12: Float32,
    mut v20: Float32, mut v21: Float32, mut v22: Float32,
    p: Int, q: Int,
):
    """Single 2x2 Givens rotation zeroing off-diagonal `(p, q)` of symmetric 3x3 matrix `A`."""
    var app = a00 if p == 0 else (a11 if p == 1 else a22)
    var aqq = a00 if q == 0 else (a11 if q == 1 else a22)
    var apq = a01 if (p == 0 and q == 1) else (a02 if (p == 0 and q == 2) else a12)
    if abs(apq) < Float32(1.0e-7):
        return
    var tau = (aqq - app) / (Float32(2.0) * apq)
    var t = (Float32(1.0) / (tau + sqrt(Float32(1.0) + tau * tau))) if tau >= Float32(0.0) else (
        Float32(-1.0) / (-tau + sqrt(Float32(1.0) + tau * tau))
    )
    var c = Float32(1.0) / sqrt(Float32(1.0) + t * t)
    var s = t * c
    var n_app = c * c * app - Float32(2.0) * s * c * apq + s * s * aqq
    var n_aqq = s * s * app + Float32(2.0) * s * c * apq + c * c * aqq
    if p == 0 and q == 1:
        var r02 = c * a02 - s * a12
        var r12 = s * a02 + c * a12
        a00 = n_app; a11 = n_aqq; a01 = Float32(0.0); a02 = r02; a12 = r12
        var tv00 = c * v00 - s * v01; var tv01 = s * v00 + c * v01
        var tv10 = c * v10 - s * v11; var tv11 = s * v10 + c * v11
        var tv20 = c * v20 - s * v21; var tv21 = s * v20 + c * v21
        v00 = tv00; v01 = tv01; v10 = tv10; v11 = tv11; v20 = tv20; v21 = tv21
    elif p == 0 and q == 2:
        var r01 = c * a01 - s * a12
        var r12 = s * a01 + c * a12
        a00 = n_app; a22 = n_aqq; a02 = Float32(0.0); a01 = r01; a12 = r12
        var tv00 = c * v00 - s * v02; var tv02 = s * v00 + c * v02
        var tv10 = c * v10 - s * v12; var tv12 = s * v10 + c * v12
        var tv20 = c * v20 - s * v22; var tv22 = s * v20 + c * v22
        v00 = tv00; v02 = tv02; v10 = tv10; v12 = tv12; v20 = tv20; v22 = tv22
    else:
        var r01 = c * a01 - s * a02
        var r02 = s * a01 + c * a02
        a11 = n_app; a22 = n_aqq; a12 = Float32(0.0); a01 = r01; a02 = r02
        var tv01 = c * v01 - s * v02; var tv02 = s * v01 + c * v02
        var tv11 = c * v11 - s * v12; var tv12 = s * v11 + c * v12
        var tv21 = c * v21 - s * v22; var tv22 = s * v21 + c * v22
        v01 = tv01; v02 = tv02; v11 = tv11; v12 = tv12; v21 = tv21; v22 = tv22


@always_inline
def _solve_qef_jacobi_3x3(
    ata00: Float32, ata01: Float32, ata02: Float32,
    ata11: Float32, ata12: Float32, ata22: Float32,
    atb0: Float32, atb1: Float32, atb2: Float32,
    mx: Float32, my: Float32, mz: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Solves regularized 3x3 symmetric QEF via 5-sweep Jacobi eigendecomposition + truncated pseudoinverse."""
    var reg: Float32 = 0.03
    var a00 = ata00 + reg; var a01 = ata01; var a02 = ata02
    var a11 = ata11 + reg; var a12 = ata12; var a22 = ata22 + reg
    # Solve around mass point m: A * dx = atb - ATA * m
    var r0 = atb0 - (ata00 * mx + ata01 * my + ata02 * mz)
    var r1 = atb1 - (ata01 * mx + ata11 * my + ata12 * mz)
    var r2 = atb2 - (ata02 * mx + ata12 * my + ata22 * mz)
    var v00: Float32 = 1.0; var v01: Float32 = 0.0; var v02: Float32 = 0.0
    var v10: Float32 = 0.0; var v11: Float32 = 1.0; var v12: Float32 = 0.0
    var v20: Float32 = 0.0; var v21: Float32 = 0.0; var v22: Float32 = 1.0
    for _ in range(5):
        _jacobi_rot_3x3(a00, a01, a02, a11, a12, a22, v00, v01, v02, v10, v11, v12, v20, v21, v22, 0, 1)
        _jacobi_rot_3x3(a00, a01, a02, a11, a12, a22, v00, v01, v02, v10, v11, v12, v20, v21, v22, 0, 2)
        _jacobi_rot_3x3(a00, a01, a02, a11, a12, a22, v00, v01, v02, v10, v11, v12, v20, v21, v22, 1, 2)
    # V^T * r
    var y0 = v00 * r0 + v10 * r1 + v20 * r2
    var y1 = v01 * r0 + v11 * r1 + v21 * r2
    var y2 = v02 * r0 + v12 * r1 + v22 * r2
    var eps: Float32 = 0.02
    var z0 = (y0 / a00) if a00 > eps else Float32(0.0)
    var z1 = (y1 / a11) if a11 > eps else Float32(0.0)
    var z2 = (y2 / a22) if a22 > eps else Float32(0.0)
    var dx = v00 * z0 + v01 * z1 + v02 * z2
    var dy = v10 * z0 + v11 * z1 + v12 * z2
    var dz = v20 * z0 + v21 * z1 + v22 * z2
    return (
        _clamp(mx + dx, Float32(0.02), Float32(0.98)),
        _clamp(my + dy, Float32(0.02), Float32(0.98)),
        _clamp(mz + dz, Float32(0.02), Float32(0.98)),
    )


@always_inline
def _sdf_dc_acc_edge(
    fa: Float32,
    fb: Float32,
    ax: Float32,
    ay: Float32,
    az: Float32,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    c000: Float32,
    c100: Float32,
    c010: Float32,
    c110: Float32,
    c001: Float32,
    c101: Float32,
    c011: Float32,
    c111: Float32,
    mut px_sum: Float32,
    mut py_sum: Float32,
    mut pz_sum: Float32,
    mut n_cross: Float32,
    mut a00: Float32,
    mut a01: Float32,
    mut a02: Float32,
    mut a11: Float32,
    mut a12: Float32,
    mut a22: Float32,
    mut b0: Float32,
    mut b1: Float32,
    mut b2: Float32,
):
    if (fa < Float32(0.0)) != (fb < Float32(0.0)):
        var t = _clamp(fa / (fa - fb), Float32(0.0), Float32(1.0))
        var ex = ax + dx * t
        var ey = ay + dy * t
        var ez = az + dz * t
        px_sum += ex
        py_sum += ey
        pz_sum += ez
        n_cross += Float32(1.0)
        var en = _trilin_normal(c000, c100, c010, c110, c001, c101, c011, c111, ex, ey, ez)
        var enx = en[0]
        var eny = en[1]
        var enz = en[2]
        var d = enx * ex + eny * ey + enz * ez
        a00 += enx * enx
        a01 += enx * eny
        a02 += enx * enz
        a11 += eny * eny
        a12 += eny * enz
        a22 += enz * enz
        b0 += enx * d
        b1 += eny * d
        b2 += enz * d


@always_inline
def _store_sdf_aaa_vertex_48b(
    out_verts: FP,
    vb: Int,
    px: Float32,
    py: Float32,
    pz: Float32,
    nx_in: Float32,
    ny_in: Float32,
    nz_in: Float32,
):
    """Packs a full 48-byte `AAA_VERTEX_BYTES` vertex `(pos3, nrm3, tan3, uv2, meta)` directly on GPU
    so `FlintAaaVulkanRenderer` copies straight into growable `buf_vertices` without fixed-scratch drops (#075)."""
    var nl = sqrt(max(Float32(1.0e-10), nx_in * nx_in + ny_in * ny_in + nz_in * nz_in))
    var nx = nx_in / nl
    var ny = ny_in / nl
    var nz = nz_in / nl
    var upx = Float32(0.0) if abs(ny) < Float32(0.9) else Float32(1.0)
    var upy = Float32(1.0) if abs(ny) < Float32(0.9) else Float32(0.0)
    var upz = Float32(0.0)
    var tx = upy * nz - upz * ny
    var ty = upz * nx - upx * nz
    var tz = upx * ny - upy * nx
    var tl = sqrt(max(Float32(1.0e-10), tx * tx + ty * ty + tz * tz))
    tx /= tl
    ty /= tl
    tz /= tl
    var ax = abs(nx)
    var ay = abs(ny)
    var az = abs(nz)
    var u: Float32
    var v: Float32
    if ay >= ax and ay >= az:
        u = px
        v = pz
    elif ax >= az:
        u = pz
        v = py
    else:
        u = px
        v = py
    out_verts.unsafe_offset(vb + 0).unsafe_store(px)
    out_verts.unsafe_offset(vb + 1).unsafe_store(py)
    out_verts.unsafe_offset(vb + 2).unsafe_store(pz)
    out_verts.unsafe_offset(vb + 3).unsafe_store(nx)
    out_verts.unsafe_offset(vb + 4).unsafe_store(ny)
    out_verts.unsafe_offset(vb + 5).unsafe_store(nz)
    out_verts.unsafe_offset(vb + 6).unsafe_store(tx)
    out_verts.unsafe_offset(vb + 7).unsafe_store(ty)
    out_verts.unsafe_offset(vb + 8).unsafe_store(tz)
    out_verts.unsafe_offset(vb + 9).unsafe_store(u)
    out_verts.unsafe_offset(vb + 10).unsafe_store(v)
    out_verts.unsafe_offset(vb + 11).unsafe_store(Float32(0.0))


def _sdf_dc_cells_dirty_gpu_kernel(
    brick_origins: FP,   # [num_bricks * 3]
    brick_samples: FP,   # [num_bricks * 729]
    dirty_ids: Pointer[Int32, MutAnyOrigin],  # [num_dirty]
    out_verts: FP,       # [num_bricks * 512 * 12] (48B AAA_VERTEX_BYTES)
    out_active: FP,      # [num_bricks * 512]
    num_dirty: Int32,
    voxel_size: Float32,
):
    """Dirty-filtered parallel GPU Dual Contouring cell vertex solver (`grid=num_dirty, block=128`).
    Re-solves ONLY `dirty_bricks` + 1-ring `+1` neighbors instead of all resident bricks."""
    var di = Int(block_idx.x)
    if di >= Int(num_dirty):
        return
    var b = Int(dirty_ids.unsafe_offset(di).unsafe_load())
    var tid = Int(thread_idx.x)
    var ox = brick_origins.unsafe_offset(b * 3 + 0).unsafe_load()
    var oy = brick_origins.unsafe_offset(b * 3 + 1).unsafe_load()
    var oz = brick_origins.unsafe_offset(b * 3 + 2).unsafe_load()
    var sbase = b * SDF_BRICK_SAMPLES
    var cbase = b * SDF_BRICK_CELLS

    var cell = tid
    while cell < SDF_BRICK_CELLS:
        var cx = cell % SDF_BRICK_DIM
        var cy = (cell // SDF_BRICK_DIM) % SDF_BRICK_DIM
        var cz = cell // (SDF_BRICK_DIM * SDF_BRICK_DIM)

        var c000 = brick_samples.unsafe_offset(sbase + (cz * 9 + cy) * 9 + cx).unsafe_load()
        var c100 = brick_samples.unsafe_offset(sbase + (cz * 9 + cy) * 9 + (cx + 1)).unsafe_load()
        var c010 = brick_samples.unsafe_offset(sbase + (cz * 9 + (cy + 1)) * 9 + cx).unsafe_load()
        var c110 = brick_samples.unsafe_offset(sbase + (cz * 9 + (cy + 1)) * 9 + (cx + 1)).unsafe_load()
        var c001 = brick_samples.unsafe_offset(sbase + ((cz + 1) * 9 + cy) * 9 + cx).unsafe_load()
        var c101 = brick_samples.unsafe_offset(sbase + ((cz + 1) * 9 + cy) * 9 + (cx + 1)).unsafe_load()
        var c011 = brick_samples.unsafe_offset(sbase + ((cz + 1) * 9 + (cy + 1)) * 9 + cx).unsafe_load()
        var c111 = brick_samples.unsafe_offset(sbase + ((cz + 1) * 9 + (cy + 1)) * 9 + (cx + 1)).unsafe_load()

        var min_c = min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111)))
        var max_c = max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111)))

        if min_c < Float32(0.0) and max_c >= Float32(0.0):
            var px_sum: Float32 = 0.0; var py_sum: Float32 = 0.0; var pz_sum: Float32 = 0.0
            var n_cross: Float32 = 0.0
            var a00: Float32 = 0.0; var a01: Float32 = 0.0; var a02: Float32 = 0.0
            var a11: Float32 = 0.0; var a12: Float32 = 0.0; var a22: Float32 = 0.0
            var b0: Float32 = 0.0; var b1: Float32 = 0.0; var b2: Float32 = 0.0

            _sdf_dc_acc_edge(c000, c100, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c010, c110, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c001, c101, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c011, c111, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c000, c010, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c100, c110, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c001, c011, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c101, c111, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c000, c001, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c100, c101, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c010, c011, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c110, c111, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)

            var inv_c = Float32(1.0) / max(Float32(1.0), n_cross)
            var mx = _clamp(px_sum * inv_c, Float32(0.05), Float32(0.95))
            var my = _clamp(py_sum * inv_c, Float32(0.05), Float32(0.95))
            var mz = _clamp(pz_sum * inv_c, Float32(0.05), Float32(0.95))

            var qef_p = _solve_qef_jacobi_3x3(a00, a01, a02, a11, a12, a22, b0, b1, b2, mx, my, mz)
            var lx = qef_p[0]; var ly = qef_p[1]; var lz = qef_p[2]
            var nrm = _trilin_normal(c000, c100, c010, c110, c001, c101, c011, c111, lx, ly, lz)

            var vb = (cbase + cell) * SDF_GPU_VERT_FLOATS
            _store_sdf_aaa_vertex_48b(
                out_verts,
                vb,
                ox + (Float32(cx) + lx) * voxel_size,
                oy + (Float32(cy) + ly) * voxel_size,
                oz + (Float32(cz) + lz) * voxel_size,
                nrm[0],
                nrm[1],
                nrm[2],
            )
            out_active.unsafe_offset(cbase + cell).unsafe_store(Float32(1.0))
        else:
            out_active.unsafe_offset(cbase + cell).unsafe_store(Float32(0.0))

        cell += _SDF_GPU_BLK


def _sdf_dc_cells_gpu_kernel(
    brick_origins: FP,   # [num_bricks * 3]
    brick_samples: FP,   # [num_bricks * 729]
    out_verts: FP,       # [num_bricks * 512 * 6] (px,py,pz, nx,ny,nz) — directly in SharedGpuBuffer!
    out_active: FP,      # [num_bricks * 512] (1.0 if sign-change surface cell, 0.0 otherwise)
    num_bricks: Int32,
    voxel_size: Float32,
):
    """Parallel GPU Dual Contouring cell vertex solver (`grid=num_bricks, block=128`).

    Each thread accumulates Hermite edge-crossing planes `(p_i, n_i)` across all 12 cube edges,
    solves the regularized 3x3 symmetric QEF via 5-sweep Jacobi eigendecomposition to preserve
    sharp edges/corners, and writes directly into zero-copy `SharedGpuBuffer` VRAM.
    """
    var b = Int(block_idx.x)
    if b >= Int(num_bricks):
        return
    var tid = Int(thread_idx.x)
    var ox = brick_origins.unsafe_offset(b * 3 + 0).unsafe_load()
    var oy = brick_origins.unsafe_offset(b * 3 + 1).unsafe_load()
    var oz = brick_origins.unsafe_offset(b * 3 + 2).unsafe_load()
    var sbase = b * SDF_BRICK_SAMPLES
    var cbase = b * SDF_BRICK_CELLS

    var cell = tid
    while cell < SDF_BRICK_CELLS:
        var cx = cell % SDF_BRICK_DIM
        var cy = (cell // SDF_BRICK_DIM) % SDF_BRICK_DIM
        var cz = cell // (SDF_BRICK_DIM * SDF_BRICK_DIM)

        # Load 8 corners of cell `(cx, cy, cz)`
        var c000 = brick_samples.unsafe_offset(sbase + (cz * 9 + cy) * 9 + cx).unsafe_load()
        var c100 = brick_samples.unsafe_offset(sbase + (cz * 9 + cy) * 9 + (cx + 1)).unsafe_load()
        var c010 = brick_samples.unsafe_offset(sbase + (cz * 9 + (cy + 1)) * 9 + cx).unsafe_load()
        var c110 = brick_samples.unsafe_offset(sbase + (cz * 9 + (cy + 1)) * 9 + (cx + 1)).unsafe_load()
        var c001 = brick_samples.unsafe_offset(sbase + ((cz + 1) * 9 + cy) * 9 + cx).unsafe_load()
        var c101 = brick_samples.unsafe_offset(sbase + ((cz + 1) * 9 + cy) * 9 + (cx + 1)).unsafe_load()
        var c011 = brick_samples.unsafe_offset(sbase + ((cz + 1) * 9 + (cy + 1)) * 9 + cx).unsafe_load()
        var c111 = brick_samples.unsafe_offset(sbase + ((cz + 1) * 9 + (cy + 1)) * 9 + (cx + 1)).unsafe_load()

        var min_c = min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111)))
        var max_c = max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111)))

        if min_c < Float32(0.0) and max_c >= Float32(0.0):
            var px_sum: Float32 = 0.0; var py_sum: Float32 = 0.0; var pz_sum: Float32 = 0.0
            var n_cross: Float32 = 0.0
            var a00: Float32 = 0.0; var a01: Float32 = 0.0; var a02: Float32 = 0.0
            var a11: Float32 = 0.0; var a12: Float32 = 0.0; var a22: Float32 = 0.0
            var b0: Float32 = 0.0; var b1: Float32 = 0.0; var b2: Float32 = 0.0

            # 4 X-edges
            _sdf_dc_acc_edge(c000, c100, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c010, c110, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c001, c101, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c011, c111, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            # 4 Y-edges
            _sdf_dc_acc_edge(c000, c010, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c100, c110, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c001, c011, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c101, c111, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            # 4 Z-edges
            _sdf_dc_acc_edge(c000, c001, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c100, c101, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c010, c011, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)
            _sdf_dc_acc_edge(c110, c111, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, c000, c100, c010, c110, c001, c101, c011, c111, px_sum, py_sum, pz_sum, n_cross, a00, a01, a02, a11, a12, a22, b0, b1, b2)

            var inv_c = Float32(1.0) / max(Float32(1.0), n_cross)
            var mx = _clamp(px_sum * inv_c, Float32(0.05), Float32(0.95))
            var my = _clamp(py_sum * inv_c, Float32(0.05), Float32(0.95))
            var mz = _clamp(pz_sum * inv_c, Float32(0.05), Float32(0.95))

            var qef_p = _solve_qef_jacobi_3x3(a00, a01, a02, a11, a12, a22, b0, b1, b2, mx, my, mz)
            var lx = qef_p[0]; var ly = qef_p[1]; var lz = qef_p[2]
            var nrm = _trilin_normal(c000, c100, c010, c110, c001, c101, c011, c111, lx, ly, lz)

            var vb = (cbase + cell) * SDF_GPU_VERT_FLOATS
            _store_sdf_aaa_vertex_48b(
                out_verts,
                vb,
                ox + (Float32(cx) + lx) * voxel_size,
                oy + (Float32(cy) + ly) * voxel_size,
                oz + (Float32(cz) + lz) * voxel_size,
                nrm[0],
                nrm[1],
                nrm[2],
            )
            out_active.unsafe_offset(cbase + cell).unsafe_store(Float32(1.0))
        else:
            out_active.unsafe_offset(cbase + cell).unsafe_store(Float32(0.0))

        cell += _SDF_GPU_BLK


def flatten_sdf_graph_for_gpu(graph: SdfGraph) -> Tuple[List[Float32], Int, Int]:
    """Flatten `SdfGraph.nodes` into `(flat_f32[N*16], node_count, root_idx)` for MAX GPU."""
    var n = min(SDF_GPU_MAX_NODES, len(graph.nodes))
    var flat = List[Float32](capacity=max(1, n) * SDF_GPU_NODE_FLOATS)
    for i in range(n):
        ref nd = graph.nodes[i]
        flat.append(Float32(nd.kind))
        flat.append(Float32(nd.child_a))
        flat.append(Float32(nd.child_b))
        flat.append(nd.p0.x)
        flat.append(nd.p0.y)
        flat.append(nd.p0.z)
        if nd.kind == SDF_ROTATE:
            flat.append(nd.rot_inv.x)
            flat.append(nd.rot_inv.y)
            flat.append(nd.rot_inv.z)
        else:
            flat.append(nd.p1.x)
            flat.append(nd.p1.y)
            flat.append(nd.p1.z)
        flat.append(nd.s0)
        flat.append(nd.s1)
        if nd.kind == SDF_ROTATE:
            flat.append(nd.rot_inv.w)
        elif nd.kind == SDF_MIRROR:
            flat.append(Float32(nd.i0))
        else:
            flat.append(nd.s2)
        flat.append(Float32(nd.material_id))
        flat.append(nd.color.x)
        flat.append(nd.color.y)
        flat.append(nd.color.z)
    if n == 0:
        for _ in range(SDF_GPU_NODE_FLOATS):
            flat.append(Float32(0.0))
    return (flat^, n, graph.root)


struct SparseBrickSdfResult(Copyable, Movable):
    """Result of MAX GPU sparse `8x8x8` brick SDF evaluation & Dual Contouring."""

    var active_bricks: Int
    var active_cells: Int
    var mesh: NativeMesh
    var used_zero_copy: Bool

    def __init__(out self):
        self.active_bricks = 0
        self.active_cells = 0
        self.mesh = NativeMesh()
        self.used_zero_copy = False


def evaluate_and_contour_sdf_gpu(
    mut ctx: DeviceContext[],
    graph: SdfGraph,
    bounds_min: Vec3,
    bounds_max: Vec3,
    mut shared_verts_out: Optional[SharedGpuBuffer],
    bricks_per_axis: Int = 4,
    brush_center: Vec3 = Vec3(0.0, 0.0, 0.0),
    brush_radius: Float32 = 0.0,
    brush_subtract: Bool = True,
) raises -> SparseBrickSdfResult:
    """Evaluate a sparse `8x8x8` brick SDF volume + optional live sculpt brush + Dual Contouring on MAX GPU.

    Unified directly onto the shared `GpuSdfVolume` sparse-brick backend (Lipschitz brick allocation,
    dirty + 1-ring QEF Dual Contouring, GPU prefix-sum compaction, and `VkDrawIndexedIndirectCommand`).
    """
    var res = SparseBrickSdfResult()
    var bpa = max(1, min(16, bricks_per_axis))
    var extent = max(
        max(bounds_max.x - bounds_min.x, bounds_max.y - bounds_min.y),
        max(bounds_max.z - bounds_min.z, Float32(0.2)),
    )
    var brick_span = extent / Float32(bpa)
    var voxel_size = brick_span / Float32(SDF_BRICK_DIM)

    var vol = GpuSdfVolume(ctx, graph, graph.root, bounds_min, bounds_max, voxel_size)
    if brush_radius > Float32(1.0e-3):
        _ = vol.apply_brush_stroke(
            brush_center,
            brush_radius,
            Float32(0.4),
            SDF_BRUSH_SUBTRACT if brush_subtract else SDF_BRUSH_ADD,
        )

    var sb_opt: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None
    if shared_verts_out:
        sb_opt = Pointer[SharedGpuBuffer, MutAnyOrigin](
            unsafe_from_address=Int(Pointer(to=shared_verts_out.value()))
        )
    var desc = vol.extract_surface_zero_readback(sb_opt, None, None, True)
    var mesh = vol.to_native_mesh(sb_opt)

    res.active_bricks = vol.brick_count
    res.active_cells = len(mesh.positions) // 3
    res.mesh = mesh^
    res.used_zero_copy = desc.used_shared_gpu_buffer and (
        shared_verts_out.value().is_zero_copy() if shared_verts_out else False
    )
    return res^


# ---------------------------------------------------------------------------
# 2. 60 FPS Parallel MAX GPU Shallow-Water Hydraulic & Thermal Erosion
# ---------------------------------------------------------------------------

def _erosion_flux_gpu_kernel(
    height: FP,
    water: FP,
    flux_l: FP,
    flux_r: FP,
    flux_t: FP,
    flux_b: FP,
    nx: Int32,
    nz: Int32,
    dt: Float32,
    rain_rate: Float32,
    pipe_coeff: Float32,
):
    """Pass 1 (`16x16` tiled GPU): rainfall injection & virtual-pipe shallow-water outflow flux."""
    var x = Int(global_idx.x)
    var z = Int(global_idx.y)
    var w = Int(nx)
    var h = Int(nz)
    if x >= w or z >= h:
        return
    var idx = z * w + x

    var hc = height.unsafe_offset(idx).unsafe_load()
    var wc = water.unsafe_offset(idx).unsafe_load() + dt * rain_rate
    water.unsafe_offset(idx).unsafe_store(wc)
    var surf = hc + wc

    var fl = flux_l.unsafe_offset(idx).unsafe_load()
    var fr = flux_r.unsafe_offset(idx).unsafe_load()
    var ft = flux_t.unsafe_offset(idx).unsafe_load()
    var fb = flux_b.unsafe_offset(idx).unsafe_load()

    if x > 0:
        var s_l = height.unsafe_offset(idx - 1).unsafe_load() + water.unsafe_offset(idx - 1).unsafe_load()
        fl = max(Float32(0.0), fl + dt * pipe_coeff * (surf - s_l))
    else:
        fl = Float32(0.0)
    if x + 1 < w:
        var s_r = height.unsafe_offset(idx + 1).unsafe_load() + water.unsafe_offset(idx + 1).unsafe_load()
        fr = max(Float32(0.0), fr + dt * pipe_coeff * (surf - s_r))
    else:
        fr = Float32(0.0)
    if z > 0:
        var s_t = height.unsafe_offset(idx - w).unsafe_load() + water.unsafe_offset(idx - w).unsafe_load()
        ft = max(Float32(0.0), ft + dt * pipe_coeff * (surf - s_t))
    else:
        ft = Float32(0.0)
    if z + 1 < h:
        var s_b = height.unsafe_offset(idx + w).unsafe_load() + water.unsafe_offset(idx + w).unsafe_load()
        fb = max(Float32(0.0), fb + dt * pipe_coeff * (surf - s_b))
    else:
        fb = Float32(0.0)

    var sum_f = fl + fr + ft + fb
    if sum_f > Float32(1.0e-6):
        var k = min(Float32(1.0), wc / (sum_f * dt + Float32(1.0e-6)))
        fl *= k
        fr *= k
        ft *= k
        fb *= k

    flux_l.unsafe_offset(idx).unsafe_store(fl)
    flux_r.unsafe_offset(idx).unsafe_store(fr)
    flux_t.unsafe_offset(idx).unsafe_store(ft)
    flux_b.unsafe_offset(idx).unsafe_store(fb)


def _erosion_transport_gpu_kernel(
    height: FP,
    water: FP,
    sed_in: FP,
    sed_out: FP,
    flux_l: FP,
    flux_r: FP,
    flux_t: FP,
    flux_b: FP,
    nx: Int32,
    nz: Int32,
    cell_size: Float32,
    dt: Float32,
    capacity_k: Float32,
    erode_k: Float32,
    deposit_k: Float32,
    evap_k: Float32,
):
    """Pass 2 (`16x16` tiled GPU): water volume update, velocity, erosion/deposition & semi-Lagrangian sediment transport."""
    var x = Int(global_idx.x)
    var z = Int(global_idx.y)
    var w = Int(nx)
    var h = Int(nz)
    if x >= w or z >= h:
        return
    var idx = z * w + x

    var fl = flux_l.unsafe_offset(idx).unsafe_load()
    var fr = flux_r.unsafe_offset(idx).unsafe_load()
    var ft = flux_t.unsafe_offset(idx).unsafe_load()
    var fb = flux_b.unsafe_offset(idx).unsafe_load()

    var in_l = flux_r.unsafe_offset(idx - 1).unsafe_load() if x > 0 else Float32(0.0)
    var in_r = flux_l.unsafe_offset(idx + 1).unsafe_load() if x + 1 < w else Float32(0.0)
    var in_t = flux_b.unsafe_offset(idx - w).unsafe_load() if z > 0 else Float32(0.0)
    var in_b = flux_t.unsafe_offset(idx + w).unsafe_load() if z + 1 < h else Float32(0.0)

    var w_old = water.unsafe_offset(idx).unsafe_load()
    var dv = dt * ((in_l + in_r + in_t + in_b) - (fl + fr + ft + fb))
    var w_new = max(Float32(0.0), w_old + dv)

    var vx = Float32(0.5) * ((in_l - fl) + (fr - in_r))
    var vz = Float32(0.5) * ((in_t - ft) + (fb - in_b))
    var speed = sqrt(vx * vx + vz * vz)

    # Local terrain slope sin(alpha)
    var h_l = height.unsafe_offset(idx - 1).unsafe_load() if x > 0 else height.unsafe_offset(idx).unsafe_load()
    var h_r = height.unsafe_offset(idx + 1).unsafe_load() if x + 1 < w else height.unsafe_offset(idx).unsafe_load()
    var h_t = height.unsafe_offset(idx - w).unsafe_load() if z > 0 else height.unsafe_offset(idx).unsafe_load()
    var h_b = height.unsafe_offset(idx + w).unsafe_load() if z + 1 < h else height.unsafe_offset(idx).unsafe_load()
    var gx = (h_r - h_l) / (Float32(2.0) * cell_size)
    var gz = (h_b - h_t) / (Float32(2.0) * cell_size)
    var slope = max(Float32(0.04), sqrt(gx * gx + gz * gz) / sqrt(Float32(1.0) + gx * gx + gz * gz))

    var cap = capacity_k * slope * speed
    var sed_c = sed_in.unsafe_offset(idx).unsafe_load()
    var hc = height.unsafe_offset(idx).unsafe_load()

    if cap > sed_c:
        var amt = min((cap - sed_c) * erode_k * dt, Float32(0.25))
        hc -= amt
        sed_c += amt
    else:
        var amt = (sed_c - cap) * deposit_k * dt
        hc += amt
        sed_c = max(Float32(0.0), sed_c - amt)

    # Semi-Lagrangian bilinear sediment advection
    var sx = _clamp(Float32(x) - vx * dt / max(Float32(0.1), cell_size), Float32(0.0), Float32(w - 1))
    var sz = _clamp(Float32(z) - vz * dt / max(Float32(0.1), cell_size), Float32(0.0), Float32(h - 1))
    var x0 = min(w - 2, max(0, Int(floor(sx))))
    var z0 = min(h - 2, max(0, Int(floor(sz))))
    var tx = sx - Float32(x0)
    var tz = sz - Float32(z0)
    var s00 = sed_in.unsafe_offset(z0 * w + x0).unsafe_load()
    var s10 = sed_in.unsafe_offset(z0 * w + x0 + 1).unsafe_load()
    var s01 = sed_in.unsafe_offset((z0 + 1) * w + x0).unsafe_load()
    var s11 = sed_in.unsafe_offset((z0 + 1) * w + x0 + 1).unsafe_load()
    var adv_sed = (s00 * (Float32(1.0) - tx) + s10 * tx) * (Float32(1.0) - tz) + (s01 * (Float32(1.0) - tx) + s11 * tx) * tz

    height.unsafe_offset(idx).unsafe_store(hc)
    sed_out.unsafe_offset(idx).unsafe_store(Float32(0.5) * sed_c + Float32(0.5) * adv_sed)
    water.unsafe_offset(idx).unsafe_store(w_new * (Float32(1.0) - evap_k * dt))


struct GpuErosionResult(Copyable, Movable):
    var iterations: Int
    var cells: Int
    var mean_abs_delta_m: Float32
    var used_zero_copy: Bool

    def __init__(out self):
        self.iterations = 0
        self.cells = 0
        self.mean_abs_delta_m = Float32(0.0)
        self.used_zero_copy = False


def erode_terrain_gpu(
    mut ctx: DeviceContext[],
    mut terrain: TerrainField,
    mut shared_height_out: Optional[SharedGpuBuffer],
    iterations: Int = 60,
    dt: Float32 = 0.05,
    rain_rate: Float32 = 0.018,
    capacity_k: Float32 = 4.5,
    erode_k: Float32 = 0.35,
    deposit_k: Float32 = 0.25,
    evap_k: Float32 = 0.08,
) raises -> GpuErosionResult:
    """Run parallel shallow-water hydraulic erosion directly on MAX GPU with optional zero-copy `SharedGpuBuffer`."""
    var res = GpuErosionResult()
    var nx = terrain.nx
    var nz = terrain.nz
    var n = nx * nz
    res.cells = n
    res.iterations = iterations
    if n <= 0 or iterations <= 0:
        return res^

    var d_h = ctx.enqueue_create_buffer[DType.float32](n)
    var h_ptr = _dptr(d_h)
    var use_zc = False
    if shared_height_out:
        ref sb = shared_height_out.value()
        if sb.has_gpu_device_memory() and sb.num_floats >= n:
            sb.write_host(terrain.heights)
            h_ptr = sb.max_device_ptr()
            use_zc = sb.is_zero_copy()
    if not use_zc:
        var hh = ctx.enqueue_create_host_buffer[DType.float32](n)
        for i in range(n):
            hh[i] = terrain.heights[i]
        ctx.enqueue_copy(d_h, hh)

    var d_w = ctx.enqueue_create_buffer[DType.float32](n)
    var d_s0 = ctx.enqueue_create_buffer[DType.float32](n)
    var d_s1 = ctx.enqueue_create_buffer[DType.float32](n)
    var d_fl = ctx.enqueue_create_buffer[DType.float32](n)
    var d_fr = ctx.enqueue_create_buffer[DType.float32](n)
    var d_ft = ctx.enqueue_create_buffer[DType.float32](n)
    var d_fb = ctx.enqueue_create_buffer[DType.float32](n)

    var h_zero = ctx.enqueue_create_host_buffer[DType.float32](n)
    for i in range(n):
        h_zero[i] = Float32(0.0)
    ctx.enqueue_copy(d_w, h_zero)
    ctx.enqueue_copy(d_s0, h_zero)
    ctx.enqueue_copy(d_s1, h_zero)
    ctx.enqueue_copy(d_fl, h_zero)
    ctx.enqueue_copy(d_fr, h_zero)
    ctx.enqueue_copy(d_ft, h_zero)
    ctx.enqueue_copy(d_fb, h_zero)
    ctx.synchronize()
    _ = h_zero[0]

    var gx = (nx + 15) // 16
    var gz = (nz + 15) // 16
    var pipe_c = Float32(9.81) / max(Float32(0.25), terrain.cell_size)

    for it in range(iterations):
        var s_in = _dptr(d_s0) if (it % 2 == 0) else _dptr(d_s1)
        var s_out = _dptr(d_s1) if (it % 2 == 0) else _dptr(d_s0)
        ctx.enqueue_function[_erosion_flux_gpu_kernel](
            h_ptr, _dptr(d_w), _dptr(d_fl), _dptr(d_fr), _dptr(d_ft), _dptr(d_fb),
            Int32(nx), Int32(nz), dt, rain_rate, pipe_c,
            grid_dim=(gx, gz), block_dim=(16, 16),
        )
        ctx.enqueue_function[_erosion_transport_gpu_kernel](
            h_ptr, _dptr(d_w), s_in, s_out, _dptr(d_fl), _dptr(d_fr), _dptr(d_ft), _dptr(d_fb),
            Int32(nx), Int32(nz), terrain.cell_size, dt, capacity_k, erode_k, deposit_k, evap_k,
            grid_dim=(gx, gz), block_dim=(16, 16),
        )

    var h_water = ctx.enqueue_create_host_buffer[DType.float32](n)
    var h_sed = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(h_water, d_w)
    if iterations % 2 == 0:
        ctx.enqueue_copy(h_sed, d_s0)
    else:
        ctx.enqueue_copy(h_sed, d_s1)
    ctx.synchronize()

    var new_h = List[Float32]()
    if shared_height_out and use_zc:
        new_h = shared_height_out.value().read_host()
    else:
        var hh_out = ctx.enqueue_create_host_buffer[DType.float32](n)
        ctx.enqueue_copy(hh_out, d_h)
        ctx.synchronize()
        for i in range(n):
            new_h.append(hh_out[i])

    var acc_delta: Float64 = 0.0
    for i in range(n):
        acc_delta += Float64(abs(new_h[i] - terrain.heights[i]))
        terrain.heights[i] = new_h[i]
        terrain.sediment[i] = max(Float32(0.0), h_sed[i])
        terrain.wetness[i] = _clamp(h_water[i] * Float32(4.0), Float32(0.0), Float32(1.0))
    terrain.compute_splat_weights_u24()

    res.mean_abs_delta_m = Float32(acc_delta / Float64(max(1, n)))
    res.used_zero_copy = use_zc
    return res^


# ---------------------------------------------------------------------------
# 3. Persistent Sparse-Brick `GpuSdfVolume` Cache & Zero-Readback GPU Surface Descriptor
# ---------------------------------------------------------------------------

comptime SDF_BRUSH_ADD: Int = 0
comptime SDF_BRUSH_SUBTRACT: Int = 1
comptime SDF_BRUSH_FLATTEN: Int = 2
comptime SDF_BRUSH_SMOOTH: Int = 3


def _pack_brick_coord(bx: Int, by: Int, bz: Int) -> Int64:
    var ux = Int64(bx + 1048576) & Int64(0x1FFFFF)
    var uy = Int64(by + 1048576) & Int64(0x1FFFFF)
    var uz = Int64(bz + 1048576) & Int64(0x1FFFFF)
    return (ux << Int64(42)) | (uy << Int64(21)) | uz


def _sdf_dirty_brush_gpu_kernel(
    brick_origins: FP,
    dirty_ids: Pointer[Int32, MutAnyOrigin],
    brick_samples: FP,
    num_dirty: Int32,
    voxel_size: Float32,
    cx: Float32,
    cy: Float32,
    cz: Float32,
    radius: Float32,
    strength: Float32,
    brush_kind: Int32,
):
    """Apply persistent brush stroke ONLY to dirty sparse bricks in device VRAM (zero host sync)."""
    var di = Int(block_idx.x)
    if di >= Int(num_dirty):
        return
    var b = Int(dirty_ids.unsafe_offset(di).unsafe_load())
    var ox = brick_origins.unsafe_offset(b * 3 + 0).unsafe_load()
    var oy = brick_origins.unsafe_offset(b * 3 + 1).unsafe_load()
    var oz = brick_origins.unsafe_offset(b * 3 + 2).unsafe_load()
    var base = b * SDF_BRICK_SAMPLES
    var k_blend = max(Float32(0.01), abs(strength) * radius * Float32(0.35))
    var idx = Int(thread_idx.x)
    while idx < SDF_BRICK_SAMPLES:
        var ix = idx % SDF_BRICK_CORNERS
        var iy = (idx // SDF_BRICK_CORNERS) % SDF_BRICK_CORNERS
        var iz = idx // (SDF_BRICK_CORNERS * SDF_BRICK_CORNERS)
        var wx = ox + Float32(ix) * voxel_size
        var wy = oy + Float32(iy) * voxel_size
        var wz = oz + Float32(iz) * voxel_size
        var d_cur = brick_samples.unsafe_offset(base + idx).unsafe_load()
        var dx = wx - cx; var dy = wy - cy; var dz = wz - cz
        var dist = sqrt(dx * dx + dy * dy + dz * dz)
        var d_brush = dist - radius
        var d_new = d_cur
        if brush_kind == Int32(SDF_BRUSH_ADD):
            d_new = _smin_dev(d_cur, d_brush, k_blend)
        elif brush_kind == Int32(SDF_BRUSH_SUBTRACT):
            d_new = -_smin_dev(-d_cur, d_brush, k_blend)
        elif brush_kind == Int32(SDF_BRUSH_FLATTEN):
            if dist < radius:
                var w = (Float32(1.0) - dist / max(Float32(1e-5), radius)) * min(Float32(1.0), abs(strength))
                d_new = d_cur * (Float32(1.0) - w) + (wy - cy) * w
        else:
            if dist < radius:
                var w = (Float32(1.0) - dist / max(Float32(1e-5), radius)) * min(Float32(0.5), abs(strength))
                d_new = d_cur * (Float32(1.0) - w)
        brick_samples.unsafe_offset(base + idx).unsafe_store(d_new)
        idx += _SDF_GPU_BLK


@always_inline
def _lookup_dc_cell_slot(
    b: Int,
    lx: Int,
    ly: Int,
    lz: Int,
    brick_neighbors: Pointer[Int32, MutAnyOrigin],
) -> Int32:
    """Resolves a Dual Contouring cell vertex index across brick seams via 7-way neighbor table:
    slot 0=(-1,0,0), 1=(0,-1,0), 2=(0,0,-1), 3=(-1,-1,0), 4=(-1,0,-1), 5=(0,-1,-1), 6=(-1,-1,-1)."""
    var nx = lx; var ny = ly; var nz = lz
    var nb = b
    var ox = 1 if lx < 0 else 0
    var oy = 1 if ly < 0 else 0
    var oz = 1 if lz < 0 else 0
    var mask = ox | (oy << 1) | (oz << 2)
    if mask != 0:
        var nslot: Int
        if mask == 1:
            nslot = 0
        elif mask == 2:
            nslot = 1
        elif mask == 4:
            nslot = 2
        elif mask == 3:
            nslot = 3
        elif mask == 5:
            nslot = 4
        elif mask == 6:
            nslot = 5
        else:
            nslot = 6
        nb = Int(brick_neighbors.unsafe_offset(b * 7 + nslot).unsafe_load())
        if nb < 0:
            return Int32(-1)
        if ox != 0:
            nx = SDF_BRICK_DIM - 1
        if oy != 0:
            ny = SDF_BRICK_DIM - 1
        if oz != 0:
            nz = SDF_BRICK_DIM - 1
    return Int32(nb * SDF_BRICK_CELLS + (nz * SDF_BRICK_DIM + ny) * SDF_BRICK_DIM + nx)


@always_inline
def _dc_quad_valid(
    c0: Int32, c1: Int32, c2: Int32, c3: Int32, cell_active: FP
) -> Bool:
    if c0 < 0 or c1 < 0 or c2 < 0 or c3 < 0:
        return False
    return (
        cell_active.unsafe_offset(Int(c0)).unsafe_load() > Float32(0.5)
        and cell_active.unsafe_offset(Int(c1)).unsafe_load() > Float32(0.5)
        and cell_active.unsafe_offset(Int(c2)).unsafe_load() > Float32(0.5)
        and cell_active.unsafe_offset(Int(c3)).unsafe_load() > Float32(0.5)
    )


def _sdf_count_brick_tris_gpu_kernel(
    brick_samples: FP,
    cell_active: FP,
    brick_neighbors: Pointer[Int32, MutAnyOrigin],
    cell_tri_counts: Pointer[Int32, MutAnyOrigin],
    brick_tri_counts: Pointer[Int32, MutAnyOrigin],
    num_bricks: Int32,
):
    """128-thread parallel X/Y/Z edge-crossing + neighbor-brick triangle counter (`grid=num_bricks, block=128`)."""
    var b = Int(block_idx.x)
    if b >= Int(num_bricks):
        return
    var tid = Int(thread_idx.x)
    var s_base = b * SDF_BRICK_SAMPLES
    var c_base = b * SDF_BRICK_CELLS
    var sh = stack_allocation[_SDF_GPU_BLK, Int32, address_space=AddressSpace.shared]()

    var local_tris = Int32(0)
    var cell = tid
    while cell < SDF_BRICK_CELLS:
        var lx = cell % SDF_BRICK_DIM
        var ly = (cell // SDF_BRICK_DIM) % SDF_BRICK_DIM
        var lz = cell // (SDF_BRICK_DIM * SDF_BRICK_DIM)
        var d0 = brick_samples.unsafe_offset(s_base + (lz * 9 + ly) * 9 + lx).unsafe_load()
        var cnt = Int32(0)

        # X-edge: (lx, ly, lz) -> (lx+1, ly, lz)
        var dx = brick_samples.unsafe_offset(s_base + (lz * 9 + ly) * 9 + (lx + 1)).unsafe_load()
        if (d0 < Float32(0.0)) != (dx < Float32(0.0)):
            var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
            var c1 = _lookup_dc_cell_slot(b, lx, ly - 1, lz, brick_neighbors)
            var c2 = _lookup_dc_cell_slot(b, lx, ly - 1, lz - 1, brick_neighbors)
            var c3 = _lookup_dc_cell_slot(b, lx, ly, lz - 1, brick_neighbors)
            if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                cnt += Int32(2)

        # Y-edge: (lx, ly, lz) -> (lx, ly+1, lz)
        var dy = brick_samples.unsafe_offset(s_base + (lz * 9 + (ly + 1)) * 9 + lx).unsafe_load()
        if (d0 < Float32(0.0)) != (dy < Float32(0.0)):
            var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
            var c1 = _lookup_dc_cell_slot(b, lx, ly, lz - 1, brick_neighbors)
            var c2 = _lookup_dc_cell_slot(b, lx - 1, ly, lz - 1, brick_neighbors)
            var c3 = _lookup_dc_cell_slot(b, lx - 1, ly, lz, brick_neighbors)
            if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                cnt += Int32(2)

        # Z-edge: (lx, ly, lz) -> (lx, ly, lz+1)
        var dz = brick_samples.unsafe_offset(s_base + ((lz + 1) * 9 + ly) * 9 + lx).unsafe_load()
        if (d0 < Float32(0.0)) != (dz < Float32(0.0)):
            var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
            var c1 = _lookup_dc_cell_slot(b, lx - 1, ly, lz, brick_neighbors)
            var c2 = _lookup_dc_cell_slot(b, lx - 1, ly - 1, lz, brick_neighbors)
            var c3 = _lookup_dc_cell_slot(b, lx, ly - 1, lz, brick_neighbors)
            if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                cnt += Int32(2)

        cell_tri_counts.unsafe_offset(c_base + cell).unsafe_store(cnt)
        local_tris += cnt
        cell += _SDF_GPU_BLK

    sh.unsafe_offset(tid).unsafe_store(local_tris)
    barrier()
    var stride = _SDF_GPU_BLK // 2
    while stride > 0:
        if tid < stride:
            sh.unsafe_offset(tid).unsafe_store(
                sh.unsafe_offset(tid).unsafe_load() + sh.unsafe_offset(tid + stride).unsafe_load()
            )
        barrier()
        stride //= 2
    if tid == 0:
        brick_tri_counts.unsafe_offset(b).unsafe_store(sh.unsafe_offset(0).unsafe_load())


def _sdf_count_dirty_brick_tris_gpu_kernel(
    brick_samples: FP,
    cell_active: FP,
    brick_neighbors: Pointer[Int32, MutAnyOrigin],
    dirty_ids: Pointer[Int32, MutAnyOrigin],
    cell_tri_counts: Pointer[Int32, MutAnyOrigin],
    brick_tri_counts: Pointer[Int32, MutAnyOrigin],
    num_dirty: Int32,
):
    """Dirty-filtered 128-thread X/Y/Z edge-crossing triangle counter (`grid=num_dirty, block=128`)."""
    var di = Int(block_idx.x)
    if di >= Int(num_dirty):
        return
    var b = Int(dirty_ids.unsafe_offset(di).unsafe_load())
    var tid = Int(thread_idx.x)
    var s_base = b * SDF_BRICK_SAMPLES
    var c_base = b * SDF_BRICK_CELLS
    var sh = stack_allocation[_SDF_GPU_BLK, Int32, address_space=AddressSpace.shared]()

    var local_tris = Int32(0)
    var cell = tid
    while cell < SDF_BRICK_CELLS:
        var lx = cell % SDF_BRICK_DIM
        var ly = (cell // SDF_BRICK_DIM) % SDF_BRICK_DIM
        var lz = cell // (SDF_BRICK_DIM * SDF_BRICK_DIM)
        var d0 = brick_samples.unsafe_offset(s_base + (lz * 9 + ly) * 9 + lx).unsafe_load()
        var cnt = Int32(0)

        var dx = brick_samples.unsafe_offset(s_base + (lz * 9 + ly) * 9 + (lx + 1)).unsafe_load()
        if (d0 < Float32(0.0)) != (dx < Float32(0.0)):
            var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
            var c1 = _lookup_dc_cell_slot(b, lx, ly - 1, lz, brick_neighbors)
            var c2 = _lookup_dc_cell_slot(b, lx, ly - 1, lz - 1, brick_neighbors)
            var c3 = _lookup_dc_cell_slot(b, lx, ly, lz - 1, brick_neighbors)
            if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                cnt += Int32(2)

        var dy = brick_samples.unsafe_offset(s_base + (lz * 9 + (ly + 1)) * 9 + lx).unsafe_load()
        if (d0 < Float32(0.0)) != (dy < Float32(0.0)):
            var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
            var c1 = _lookup_dc_cell_slot(b, lx, ly, lz - 1, brick_neighbors)
            var c2 = _lookup_dc_cell_slot(b, lx - 1, ly, lz - 1, brick_neighbors)
            var c3 = _lookup_dc_cell_slot(b, lx - 1, ly, lz, brick_neighbors)
            if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                cnt += Int32(2)

        var dz = brick_samples.unsafe_offset(s_base + ((lz + 1) * 9 + ly) * 9 + lx).unsafe_load()
        if (d0 < Float32(0.0)) != (dz < Float32(0.0)):
            var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
            var c1 = _lookup_dc_cell_slot(b, lx - 1, ly, lz, brick_neighbors)
            var c2 = _lookup_dc_cell_slot(b, lx - 1, ly - 1, lz, brick_neighbors)
            var c3 = _lookup_dc_cell_slot(b, lx, ly - 1, lz, brick_neighbors)
            if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                cnt += Int32(2)

        cell_tri_counts.unsafe_offset(c_base + cell).unsafe_store(cnt)
        local_tris += cnt
        cell += _SDF_GPU_BLK

    sh.unsafe_offset(tid).unsafe_store(local_tris)
    barrier()
    var stride = _SDF_GPU_BLK // 2
    while stride > 0:
        if tid < stride:
            sh.unsafe_offset(tid).unsafe_store(
                sh.unsafe_offset(tid).unsafe_load() + sh.unsafe_offset(tid + stride).unsafe_load()
            )
        barrier()
        stride //= 2
    if tid == 0:
        brick_tri_counts.unsafe_offset(b).unsafe_store(sh.unsafe_offset(0).unsafe_load())


def _sdf_prefix_sum_bricks_gpu_kernel(
    brick_tri_counts: Pointer[Int32, MutAnyOrigin],
    brick_tri_offsets: Pointer[Int32, MutAnyOrigin],
    total_tris_out: Pointer[Int32, MutAnyOrigin],
    indirect_cmd_out: Pointer[UInt32, MutAnyOrigin],         # Summary VkDrawIndexedIndirectCommand[5]
    chunk_indirect_cmds_out: Pointer[UInt32, MutAnyOrigin],  # Direct <=255-tri chunked VkDrawIndexedIndirectCommand[max_chunks * 5]
    chunk_count_out: Pointer[UInt32, MutAnyOrigin],          # Target active <=255-tri chunk count [1] (SharedGpuBuffer or internal)
    internal_chunk_count_out: Pointer[UInt32, MutAnyOrigin], # Internal volume d_chunk_count [1] kept in sync
    max_tris: Int32,
    max_chunks: Int32,
    num_bricks: Int32,
):
    """GPU exclusive prefix sum across brick triangle counts + direct `<=255`-triangle chunked
    `VkDrawIndexedIndirectCommand` population (`indexCount, instanceCount, firstIndex, vertexOffset,
    firstInstance`, zero fallback to `num_chunks = 1`, `grid=1, block=128`)."""
    var tid = Int(thread_idx.x)
    var nb = Int(num_bricks)
    var sh = stack_allocation[_SDF_GPU_BLK, Int32, address_space=AddressSpace.shared]()
    var running = Int32(0)
    var base = 0
    while base < nb:
        var idx = base + tid
        var val = brick_tri_counts.unsafe_offset(idx).unsafe_load() if idx < nb else Int32(0)
        sh.unsafe_offset(tid).unsafe_store(val)
        barrier()
        # Hillis-Steele inclusive scan across 128 lanes
        var step = 1
        while step < _SDF_GPU_BLK:
            var prev = sh.unsafe_offset(tid - step).unsafe_load() if tid >= step else Int32(0)
            barrier()
            sh.unsafe_offset(tid).unsafe_store(sh.unsafe_offset(tid).unsafe_load() + prev)
            barrier()
            step *= 2
        if idx < nb:
            var excl = running + (sh.unsafe_offset(tid - 1).unsafe_load() if tid > 0 else Int32(0))
            brick_tri_offsets.unsafe_offset(idx).unsafe_store(excl)
        running += sh.unsafe_offset(_SDF_GPU_BLK - 1).unsafe_load()
        barrier()
        base += _SDF_GPU_BLK
    var clamped = min(running, max_tris) if running > Int32(0) else Int32(0)
    var active_chunks = (
        (clamped + Int32(SDF_GPU_CHUNK_MAX_TRIS - 1)) // Int32(SDF_GPU_CHUNK_MAX_TRIS)
        if clamped > Int32(0)
        else Int32(0)
    )
    if tid == 0:
        total_tris_out.unsafe_offset(0).unsafe_store(clamped)
        chunk_count_out.unsafe_offset(0).unsafe_store(UInt32(active_chunks))
        internal_chunk_count_out.unsafe_offset(0).unsafe_store(UInt32(active_chunks))
        indirect_cmd_out.unsafe_offset(0).unsafe_store(UInt32(clamped * Int32(3)))
        indirect_cmd_out.unsafe_offset(1).unsafe_store(UInt32(1) if clamped > Int32(0) else UInt32(0))
        indirect_cmd_out.unsafe_offset(2).unsafe_store(UInt32(0))
        indirect_cmd_out.unsafe_offset(3).unsafe_store(UInt32(0))
        indirect_cmd_out.unsafe_offset(4).unsafe_store(UInt32(0))
    var mc = Int(max_chunks)
    var ci = tid
    while ci < mc:
        var start_tri = Int32(ci * SDF_GPU_CHUNK_MAX_TRIS)
        var rem_tris = clamped - start_tri
        var c_tris = min(Int32(SDF_GPU_CHUNK_MAX_TRIS), rem_tris) if rem_tris > Int32(0) else Int32(0)
        var bw = ci * 5
        chunk_indirect_cmds_out.unsafe_offset(bw + 0).unsafe_store(UInt32(c_tris * Int32(3)))
        chunk_indirect_cmds_out.unsafe_offset(bw + 1).unsafe_store(UInt32(1) if c_tris > Int32(0) else UInt32(0))
        chunk_indirect_cmds_out.unsafe_offset(bw + 2).unsafe_store(UInt32(start_tri * Int32(3)))
        chunk_indirect_cmds_out.unsafe_offset(bw + 3).unsafe_store(UInt32(0))
        chunk_indirect_cmds_out.unsafe_offset(bw + 4).unsafe_store(UInt32(ci))
        ci += _SDF_GPU_BLK


@always_inline
def _sdf_emit_quad_tris(
    verts: FP,
    tri_indices_out: Pointer[UInt32, MutAnyOrigin],
    limit_tris: Int,
    mut tri_cursor: Int,
    flip: Bool,
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
):
    """Splits a Dual Contouring quad `(c0, c1, c2, c3)` along its shorter 3D diagonal
    (`|p2 - p0|^2` vs `|p3 - p1|^2`) for superior triangle aspect ratios while preserving
    exact manifold winding."""
    if tri_cursor + 2 <= limit_tris:
        var b0 = Int(c0) * SDF_GPU_VERT_FLOATS
        var b1 = Int(c1) * SDF_GPU_VERT_FLOATS
        var b2 = Int(c2) * SDF_GPU_VERT_FLOATS
        var b3 = Int(c3) * SDF_GPU_VERT_FLOATS
        var d02x = verts.unsafe_offset(b2 + 0).unsafe_load() - verts.unsafe_offset(b0 + 0).unsafe_load()
        var d02y = verts.unsafe_offset(b2 + 1).unsafe_load() - verts.unsafe_offset(b0 + 1).unsafe_load()
        var d02z = verts.unsafe_offset(b2 + 2).unsafe_load() - verts.unsafe_offset(b0 + 2).unsafe_load()
        var d13x = verts.unsafe_offset(b3 + 0).unsafe_load() - verts.unsafe_offset(b1 + 0).unsafe_load()
        var d13y = verts.unsafe_offset(b3 + 1).unsafe_load() - verts.unsafe_offset(b1 + 1).unsafe_load()
        var d13z = verts.unsafe_offset(b3 + 2).unsafe_load() - verts.unsafe_offset(b1 + 2).unsafe_load()
        var d02_sq = d02x * d02x + d02y * d02y + d02z * d02z
        var d13_sq = d13x * d13x + d13y * d13y + d13z * d13z
        var o = tri_cursor * 3
        if d02_sq <= d13_sq:
            if not flip:
                tri_indices_out.unsafe_offset(o + 0).unsafe_store(UInt32(c0))
                tri_indices_out.unsafe_offset(o + 1).unsafe_store(UInt32(c1))
                tri_indices_out.unsafe_offset(o + 2).unsafe_store(UInt32(c2))
                tri_indices_out.unsafe_offset(o + 3).unsafe_store(UInt32(c0))
                tri_indices_out.unsafe_offset(o + 4).unsafe_store(UInt32(c2))
                tri_indices_out.unsafe_offset(o + 5).unsafe_store(UInt32(c3))
            else:
                tri_indices_out.unsafe_offset(o + 0).unsafe_store(UInt32(c0))
                tri_indices_out.unsafe_offset(o + 1).unsafe_store(UInt32(c2))
                tri_indices_out.unsafe_offset(o + 2).unsafe_store(UInt32(c1))
                tri_indices_out.unsafe_offset(o + 3).unsafe_store(UInt32(c0))
                tri_indices_out.unsafe_offset(o + 4).unsafe_store(UInt32(c3))
                tri_indices_out.unsafe_offset(o + 5).unsafe_store(UInt32(c2))
        else:
            if not flip:
                tri_indices_out.unsafe_offset(o + 0).unsafe_store(UInt32(c0))
                tri_indices_out.unsafe_offset(o + 1).unsafe_store(UInt32(c1))
                tri_indices_out.unsafe_offset(o + 2).unsafe_store(UInt32(c3))
                tri_indices_out.unsafe_offset(o + 3).unsafe_store(UInt32(c1))
                tri_indices_out.unsafe_offset(o + 4).unsafe_store(UInt32(c2))
                tri_indices_out.unsafe_offset(o + 5).unsafe_store(UInt32(c3))
            else:
                tri_indices_out.unsafe_offset(o + 0).unsafe_store(UInt32(c0))
                tri_indices_out.unsafe_offset(o + 1).unsafe_store(UInt32(c3))
                tri_indices_out.unsafe_offset(o + 2).unsafe_store(UInt32(c1))
                tri_indices_out.unsafe_offset(o + 3).unsafe_store(UInt32(c1))
                tri_indices_out.unsafe_offset(o + 4).unsafe_store(UInt32(c3))
                tri_indices_out.unsafe_offset(o + 5).unsafe_store(UInt32(c2))
    tri_cursor += 2


def _sdf_compact_brick_tris_gpu_kernel(
    brick_samples: FP,
    cell_active: FP,
    verts: FP,
    brick_neighbors: Pointer[Int32, MutAnyOrigin],
    brick_tri_offsets: Pointer[Int32, MutAnyOrigin],
    cell_tri_counts: Pointer[Int32, MutAnyOrigin],
    tri_indices_out: Pointer[UInt32, MutAnyOrigin],
    max_tris: Int32,
    num_bricks: Int32,
):
    """128-thread parallel X/Y/Z edge-crossing + shared-memory prefix-sum triangle compactor
    using shorter-diagonal quad splits and writing tightly packed `uint32` triangle indices
    directly into VRAM / `SharedGpuBuffer`."""
    var b = Int(block_idx.x)
    if b >= Int(num_bricks):
        return
    var tid = Int(thread_idx.x)
    var s_base = b * SDF_BRICK_SAMPLES
    var c_base = b * SDF_BRICK_CELLS
    var sh = stack_allocation[SDF_BRICK_CELLS, Int32, address_space=AddressSpace.shared]()

    # Load all 512 cell triangle counts into shared memory (4 cells per thread)
    var c = tid
    while c < SDF_BRICK_CELLS:
        sh.unsafe_offset(c).unsafe_store(cell_tri_counts.unsafe_offset(c_base + c).unsafe_load())
        c += _SDF_GPU_BLK
    barrier()

    # Parallel Hillis-Steele inclusive prefix sum over 512 cells in shared memory
    var sh_tmp = stack_allocation[SDF_BRICK_CELLS, Int32, address_space=AddressSpace.shared]()
    var step = 1
    while step < SDF_BRICK_CELLS:
        c = tid
        while c < SDF_BRICK_CELLS:
            var v = sh.unsafe_offset(c).unsafe_load()
            if c >= step:
                v += sh.unsafe_offset(c - step).unsafe_load()
            sh_tmp.unsafe_offset(c).unsafe_store(v)
            c += _SDF_GPU_BLK
        barrier()
        c = tid
        while c < SDF_BRICK_CELLS:
            sh.unsafe_offset(c).unsafe_store(sh_tmp.unsafe_offset(c).unsafe_load())
            c += _SDF_GPU_BLK
        barrier()
        step *= 2

    var brick_off = Int(brick_tri_offsets.unsafe_offset(b).unsafe_load())
    var limit_tris = Int(max_tris)

    c = tid
    while c < SDF_BRICK_CELLS:
        var my_cnt = Int(cell_tri_counts.unsafe_offset(c_base + c).unsafe_load())
        if my_cnt > 0:
            var excl_cell = Int(sh.unsafe_offset(c - 1).unsafe_load()) if c > 0 else 0
            var tri_cursor = brick_off + excl_cell
            var lx = c % SDF_BRICK_DIM
            var ly = (c // SDF_BRICK_DIM) % SDF_BRICK_DIM
            var lz = c // (SDF_BRICK_DIM * SDF_BRICK_DIM)
            var d0 = brick_samples.unsafe_offset(s_base + (lz * 9 + ly) * 9 + lx).unsafe_load()

            var dx = brick_samples.unsafe_offset(s_base + (lz * 9 + ly) * 9 + (lx + 1)).unsafe_load()
            if (d0 < Float32(0.0)) != (dx < Float32(0.0)):
                var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
                var c1 = _lookup_dc_cell_slot(b, lx, ly - 1, lz, brick_neighbors)
                var c2 = _lookup_dc_cell_slot(b, lx, ly - 1, lz - 1, brick_neighbors)
                var c3 = _lookup_dc_cell_slot(b, lx, ly, lz - 1, brick_neighbors)
                if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                    _sdf_emit_quad_tris(verts, tri_indices_out, limit_tris, tri_cursor, d0 >= Float32(0.0), c0, c1, c2, c3)

            var dy = brick_samples.unsafe_offset(s_base + (lz * 9 + (ly + 1)) * 9 + lx).unsafe_load()
            if (d0 < Float32(0.0)) != (dy < Float32(0.0)):
                var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
                var c1 = _lookup_dc_cell_slot(b, lx, ly, lz - 1, brick_neighbors)
                var c2 = _lookup_dc_cell_slot(b, lx - 1, ly, lz - 1, brick_neighbors)
                var c3 = _lookup_dc_cell_slot(b, lx - 1, ly, lz, brick_neighbors)
                if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                    _sdf_emit_quad_tris(verts, tri_indices_out, limit_tris, tri_cursor, d0 >= Float32(0.0), c0, c1, c2, c3)

            var dz = brick_samples.unsafe_offset(s_base + ((lz + 1) * 9 + ly) * 9 + lx).unsafe_load()
            if (d0 < Float32(0.0)) != (dz < Float32(0.0)):
                var c0 = _lookup_dc_cell_slot(b, lx, ly, lz, brick_neighbors)
                var c1 = _lookup_dc_cell_slot(b, lx - 1, ly, lz, brick_neighbors)
                var c2 = _lookup_dc_cell_slot(b, lx - 1, ly - 1, lz, brick_neighbors)
                var c3 = _lookup_dc_cell_slot(b, lx, ly - 1, lz, brick_neighbors)
                if _dc_quad_valid(c0, c1, c2, c3, cell_active):
                    _sdf_emit_quad_tris(verts, tri_indices_out, limit_tris, tri_cursor, d0 >= Float32(0.0), c0, c1, c2, c3)
        c += _SDF_GPU_BLK


def _sdf_init_new_bricks_gpu_kernel(
    brick_samples: FP,
    start_brick: Int32,
    new_count: Int32,
    bg_val: Float32,
):
    """Initializes dynamically allocated sparse bricks in device VRAM to background distance."""
    var rel = Int(block_idx.x)
    if rel >= Int(new_count):
        return
    var b = Int(start_brick) + rel
    var base = b * SDF_BRICK_SAMPLES
    var idx = Int(thread_idx.x)
    while idx < SDF_BRICK_SAMPLES:
        brick_samples.unsafe_offset(base + idx).unsafe_store(bg_val)
        idx += _SDF_GPU_BLK


struct SdfZeroReadbackDescriptor(Copyable, ImplicitlyCopyable, Movable):
    """Zero-readback GPU surface extraction descriptor pointing directly into persistent VRAM
    with packed 48-byte `AAA_VERTEX_BYTES` vertices, growable staging byte/element counts,
    a summary `VkDrawIndexedIndirectCommand` (`20` bytes), and direct `<=255`-triangle chunked
    `VkDrawIndexedIndirectCommand` records (zero fallback to `num_chunks = 1`) (#075)."""

    var vertex_device_ptr: Int
    var index_device_ptr: Int
    var indirect_cmd_device_ptr: Int
    var indirect_cmd_bytes: Int
    var chunk_indirect_device_ptr: Int
    var chunk_count_device_ptr: Int
    var chunk_indirect_stride_bytes: Int
    var chunk_max_tris: Int
    var max_indirect_chunks: Int
    var chunk_indirect_bytes: Int
    var active_indirect_chunks: Int
    var vertex_stride_bytes: Int
    var vertex_buffer_bytes: Int
    var index_buffer_bytes: Int
    var required_vertex_floats: Int
    var required_index_words: Int
    var required_chunk_indirect_words: Int
    var needs_staging_grow: Bool
    var allocated_bricks: Int
    var dirty_bricks_updated: Int
    var dc_bricks_dispatched: Int
    var max_vertex_slots: Int
    var triangle_count: Int
    var used_shared_gpu_buffer: Bool
    var chunk_indirect_used_shared_buffer: Bool
    var chunk_count_used_shared_buffer: Bool
    var zero_readback_ready: Bool
    var host_readbacks_performed: Int

    def __init__(out self):
        self.vertex_device_ptr = 0
        self.index_device_ptr = 0
        self.indirect_cmd_device_ptr = 0
        self.indirect_cmd_bytes = 20
        self.chunk_indirect_device_ptr = 0
        self.chunk_count_device_ptr = 0
        self.chunk_indirect_stride_bytes = 20
        self.chunk_max_tris = SDF_GPU_CHUNK_MAX_TRIS
        self.max_indirect_chunks = 0
        self.chunk_indirect_bytes = 0
        self.active_indirect_chunks = 0
        self.vertex_stride_bytes = AAA_VERTEX_BYTES
        self.vertex_buffer_bytes = 0
        self.index_buffer_bytes = 0
        self.required_vertex_floats = 0
        self.required_index_words = 0
        self.required_chunk_indirect_words = 0
        self.needs_staging_grow = False
        self.allocated_bricks = 0
        self.dirty_bricks_updated = 0
        self.dc_bricks_dispatched = 0
        self.max_vertex_slots = 0
        self.triangle_count = 0
        self.used_shared_gpu_buffer = False
        self.chunk_indirect_used_shared_buffer = False
        self.chunk_count_used_shared_buffer = False
        self.zero_readback_ready = False
        self.host_readbacks_performed = 0


struct GpuSdfVolume(Movable):
    """Persistent GPU sparse-brick `8x8x8` SDF volume with dynamic dirty-brick allocation,
    reusable `d_dirty` / `d_dc_ids` device buffers & persistent pinned `HostBuffer` staging,
    48-byte `AAA_VERTEX_BYTES` QEF Dual Contouring with shorter-diagonal quad splits, 128-thread
    GPU prefix-sum triangle compaction, and direct `<=255`-triangle chunked
    `VkDrawIndexedIndirectCommand` output (#075)."""

    var ctx: DeviceContext[]
    var voxel_size: Float32
    var bmin: Vec3
    var brick_table: Dict[Int64, Int]
    var brick_coords_host: List[Int]   # [bx, by, bz] per brick
    var brick_origins_host: List[Float32]
    var brick_neighbors_host: List[Int32]  # 7 neighbor brick slots per brick
    var brick_count: Int
    var brick_capacity: Int
    var max_indirect_chunks: Int
    var dirty_bricks: List[Int]
    var d_origins: DeviceBuffer[DType.float32]
    var d_neighbors: DeviceBuffer[DType.int32]
    var d_samples: DeviceBuffer[DType.float32]
    var d_verts: DeviceBuffer[DType.float32]
    var d_active: DeviceBuffer[DType.float32]
    var d_cell_tri_counts: DeviceBuffer[DType.int32]
    var d_brick_tri_counts: DeviceBuffer[DType.int32]
    var d_brick_tri_offsets: DeviceBuffer[DType.int32]
    var d_total_tris: DeviceBuffer[DType.int32]
    var d_indirect_cmd: DeviceBuffer[DType.uint32]
    var d_chunk_indirect_cmds: DeviceBuffer[DType.uint32]
    var d_chunk_count: DeviceBuffer[DType.uint32]
    var d_tri_indices: DeviceBuffer[DType.uint32]
    var d_dirty: DeviceBuffer[DType.int32]
    var d_dc_ids: DeviceBuffer[DType.int32]
    var h_dirty_staging: HostBuffer[DType.int32]
    var h_dc_ids_staging: HostBuffer[DType.int32]
    var h_origins_staging: HostBuffer[DType.float32]
    var h_neighbors_staging: HostBuffer[DType.int32]
    var _dirty_ring_slot: Int
    var _dc_ring_slot: Int
    var _origins_ring_slot: Int
    var _neighbors_ring_slot: Int
    var dirty_buf_allocs: Int
    var pinned_neighbor_uploads: Int
    var d2d_capacity_copies: Int
    var host_sync_count: Int
    var total_strokes: Int
    var total_dirty_updates: Int
    var dynamic_bricks_allocated: Int
    var has_initial_dc: Bool
    var _last_vert_ptr: Int

    def _rebuild_neighbors_and_upload(mut self) raises:
        """Recomputes 7-way negative neighbor brick indices (`-x,-y,-z,-xy,-xz,-yz,-xyz`) and
        uploads `d_origins` / `d_neighbors` asynchronously via persistent pinned ring-buffered
        `HostBuffer`s (zero per-stroke `map_to_host()` allocations or pageable host staging)."""
        var need_nbrs = max(1, self.brick_count) * 7
        if len(self.brick_neighbors_host) < need_nbrs:
            self.brick_neighbors_host.resize(need_nbrs, Int32(-1))
        else:
            self.brick_neighbors_host.shrink(need_nbrs)
        var nbr_off = (self._neighbors_ring_slot % _SDF_STAGING_RING) * (self.brick_capacity * 7)
        for b in range(self.brick_count):
            var bx = self.brick_coords_host[b * 3 + 0]
            var by = self.brick_coords_host[b * 3 + 1]
            var bz = self.brick_coords_host[b * 3 + 2]
            var offs = [
                (-1, 0, 0), (0, -1, 0), (0, 0, -1),
                (-1, -1, 0), (-1, 0, -1), (0, -1, -1), (-1, -1, -1),
            ]
            for k in range(7):
                var key = _pack_brick_coord(bx + offs[k][0], by + offs[k][1], bz + offs[k][2])
                var n_opt = self.brick_table.get(key)
                var n_val = Int32(n_opt.value()) if n_opt else Int32(-1)
                self.brick_neighbors_host[b * 7 + k] = n_val
                self.h_neighbors_staging[nbr_off + b * 7 + k] = n_val
        var n_orig = len(self.brick_origins_host)
        if n_orig > 0:
            var orig_off = (self._origins_ring_slot % _SDF_STAGING_RING) * (self.brick_capacity * 3)
            self._origins_ring_slot += 1
            for i in range(n_orig):
                self.h_origins_staging[orig_off + i] = self.brick_origins_host[i]
            self.ctx.enqueue_copy(
                self.d_origins.create_sub_buffer[DType.float32](0, n_orig),
                self.h_origins_staging.create_sub_buffer[DType.float32](orig_off, n_orig),
            )
        var n_nbr = self.brick_count * 7
        if n_nbr > 0:
            self._neighbors_ring_slot += 1
            self.ctx.enqueue_copy(
                self.d_neighbors.create_sub_buffer[DType.int32](0, n_nbr),
                self.h_neighbors_staging.create_sub_buffer[DType.int32](nbr_off, n_nbr),
            )
        self.pinned_neighbor_uploads += 1

    def _ensure_capacity(mut self, needed_bricks: Int) raises:
        """Grows persistent GPU VRAM buffers preserving existing `d_samples` via device-to-device
        `ctx.enqueue_copy` (zero host readback / staging round-trip)."""
        if needed_bricks <= self.brick_capacity:
            return
        var new_cap = max(needed_bricks, max(8, self.brick_capacity * 2))
        var new_d_samples = self.ctx.enqueue_create_buffer[DType.float32](new_cap * SDF_BRICK_SAMPLES)
        if self.brick_count > 0:
            var copy_n = self.brick_count * SDF_BRICK_SAMPLES
            self.ctx.enqueue_copy(
                new_d_samples.create_sub_buffer[DType.float32](0, copy_n),
                self.d_samples.create_sub_buffer[DType.float32](0, copy_n),
            )
            self.d2d_capacity_copies += 1
        self.brick_capacity = new_cap
        var new_max_tris = new_cap * SDF_BRICK_CELLS * 6
        self.max_indirect_chunks = max(1, (new_max_tris + SDF_GPU_CHUNK_MAX_TRIS - 1) // SDF_GPU_CHUNK_MAX_TRIS)
        self.d_origins = self.ctx.enqueue_create_buffer[DType.float32](new_cap * 3)
        self.d_neighbors = self.ctx.enqueue_create_buffer[DType.int32](new_cap * 7)
        self.d_samples = new_d_samples^
        self.d_verts = self.ctx.enqueue_create_buffer[DType.float32](new_cap * SDF_BRICK_CELLS * SDF_GPU_VERT_FLOATS)
        self.d_active = self.ctx.enqueue_create_buffer[DType.float32](new_cap * SDF_BRICK_CELLS)
        self.d_cell_tri_counts = self.ctx.enqueue_create_buffer[DType.int32](new_cap * SDF_BRICK_CELLS)
        self.d_brick_tri_counts = self.ctx.enqueue_create_buffer[DType.int32](new_cap)
        self.d_brick_tri_offsets = self.ctx.enqueue_create_buffer[DType.int32](new_cap)
        self.d_chunk_indirect_cmds = self.ctx.enqueue_create_buffer[DType.uint32](self.max_indirect_chunks * 5)
        self.d_tri_indices = self.ctx.enqueue_create_buffer[DType.uint32](new_cap * SDF_BRICK_CELLS * 18)
        self.d_dirty = self.ctx.enqueue_create_buffer[DType.int32](new_cap)
        self.d_dc_ids = self.ctx.enqueue_create_buffer[DType.int32](new_cap)
        self.h_dirty_staging = self.ctx.enqueue_create_host_buffer[DType.int32](new_cap * _SDF_STAGING_RING)
        self.h_dc_ids_staging = self.ctx.enqueue_create_host_buffer[DType.int32](new_cap * _SDF_STAGING_RING)
        self.h_origins_staging = self.ctx.enqueue_create_host_buffer[DType.float32](new_cap * 3 * _SDF_STAGING_RING)
        self.h_neighbors_staging = self.ctx.enqueue_create_host_buffer[DType.int32](new_cap * 7 * _SDF_STAGING_RING)
        self._dirty_ring_slot = 0
        self._dc_ring_slot = 0
        self._origins_ring_slot = 0
        self._neighbors_ring_slot = 0
        self.dirty_buf_allocs += 1
        self.has_initial_dc = False

    def __init__(
        out self,
        ctx: DeviceContext[],
        graph: SdfGraph,
        root_idx: Int,
        bmin: Vec3,
        bmax: Vec3,
        voxel_size: Float32 = Float32(0.08),
    ) raises:
        # Discover the sparse bricks in locals before constructing the GPU resource owner.
        var spacing = max(Float32(0.01), voxel_size)
        var brick_table = Dict[Int64, Int]()
        var brick_coords_host = List[Int]()
        var brick_origins_host = List[Float32]()
        var dirty_bricks = List[Int]()

        var brick_span = spacing * Float32(SDF_BRICK_DIM)
        var nx = max(1, Int(floor((bmax.x - bmin.x) / brick_span - Float32(1.0e-4))) + 1)
        var ny = max(1, Int(floor((bmax.y - bmin.y) / brick_span - Float32(1.0e-4))) + 1)
        var nz = max(1, Int(floor((bmax.z - bmin.z) / brick_span - Float32(1.0e-4))) + 1)

        var flat_pack = flatten_sdf_graph_for_gpu(graph)
        var nodes_flat = flat_pack[0].copy()
        var node_count = flat_pack[1]
        var band = brick_span * Float32(1.1)

        for bz in range(nz):
            for by in range(ny):
                for bx in range(nx):
                    var ox = bmin.x + Float32(bx) * brick_span
                    var oy = bmin.y + Float32(by) * brick_span
                    var oz = bmin.z + Float32(bz) * brick_span
                    var cen = Vec3(ox + brick_span * Float32(0.5), oy + brick_span * Float32(0.5), oz + brick_span * Float32(0.5))
                    if abs(graph._eval_node_dist(root_idx, cen, 0)) <= band:
                        var slot = len(brick_origins_host) // 3
                        brick_table[_pack_brick_coord(bx, by, bz)] = slot
                        brick_coords_host.append(bx)
                        brick_coords_host.append(by)
                        brick_coords_host.append(bz)
                        brick_origins_host.append(ox)
                        brick_origins_host.append(oy)
                        brick_origins_host.append(oz)
                        dirty_bricks.append(slot)

        if len(brick_origins_host) == 0:
            brick_table[_pack_brick_coord(0, 0, 0)] = 0
            brick_coords_host.append(0)
            brick_coords_host.append(0)
            brick_coords_host.append(0)
            brick_origins_host.append(bmin.x)
            brick_origins_host.append(bmin.y)
            brick_origins_host.append(bmin.z)
            dirty_bricks.append(0)

        self.ctx = ctx
        self.voxel_size = spacing
        self.bmin = bmin
        self.brick_table = brick_table^
        self.brick_coords_host = brick_coords_host^
        self.brick_origins_host = brick_origins_host^
        self.brick_neighbors_host = List[Int32]()
        self.dirty_bricks = dirty_bricks^
        self._dirty_ring_slot = 0
        self._dc_ring_slot = 0
        self._origins_ring_slot = 0
        self._neighbors_ring_slot = 0
        self.dirty_buf_allocs = 0
        self.pinned_neighbor_uploads = 0
        self.d2d_capacity_copies = 0
        self.host_sync_count = 0
        self.total_strokes = 0
        self.total_dirty_updates = 0
        self.dynamic_bricks_allocated = 0
        self.has_initial_dc = False
        self._last_vert_ptr = 0

        self.brick_count = len(self.brick_origins_host) // 3
        self.brick_capacity = max(self.brick_count + 8, self.brick_count * 2)
        var init_max_tris = self.brick_capacity * SDF_BRICK_CELLS * 6
        self.max_indirect_chunks = max(1, (init_max_tris + SDF_GPU_CHUNK_MAX_TRIS - 1) // SDF_GPU_CHUNK_MAX_TRIS)
        self.d_origins = self.ctx.enqueue_create_buffer[DType.float32](self.brick_capacity * 3)
        self.d_neighbors = self.ctx.enqueue_create_buffer[DType.int32](self.brick_capacity * 7)
        self.d_samples = self.ctx.enqueue_create_buffer[DType.float32](self.brick_capacity * SDF_BRICK_SAMPLES)
        self.d_verts = self.ctx.enqueue_create_buffer[DType.float32](self.brick_capacity * SDF_BRICK_CELLS * SDF_GPU_VERT_FLOATS)
        self.d_active = self.ctx.enqueue_create_buffer[DType.float32](self.brick_capacity * SDF_BRICK_CELLS)
        self.d_cell_tri_counts = self.ctx.enqueue_create_buffer[DType.int32](self.brick_capacity * SDF_BRICK_CELLS)
        self.d_brick_tri_counts = self.ctx.enqueue_create_buffer[DType.int32](self.brick_capacity)
        self.d_brick_tri_offsets = self.ctx.enqueue_create_buffer[DType.int32](self.brick_capacity)
        self.d_total_tris = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.d_indirect_cmd = self.ctx.enqueue_create_buffer[DType.uint32](5)
        self.d_chunk_indirect_cmds = self.ctx.enqueue_create_buffer[DType.uint32](self.max_indirect_chunks * 5)
        self.d_chunk_count = self.ctx.enqueue_create_buffer[DType.uint32](1)
        self.d_tri_indices = self.ctx.enqueue_create_buffer[DType.uint32](self.brick_capacity * SDF_BRICK_CELLS * 18)
        self.d_dirty = self.ctx.enqueue_create_buffer[DType.int32](self.brick_capacity)
        self.d_dc_ids = self.ctx.enqueue_create_buffer[DType.int32](self.brick_capacity)
        self.h_dirty_staging = self.ctx.enqueue_create_host_buffer[DType.int32](self.brick_capacity * _SDF_STAGING_RING)
        self.h_dc_ids_staging = self.ctx.enqueue_create_host_buffer[DType.int32](self.brick_capacity * _SDF_STAGING_RING)
        self.h_origins_staging = self.ctx.enqueue_create_host_buffer[DType.float32](self.brick_capacity * 3 * _SDF_STAGING_RING)
        self.h_neighbors_staging = self.ctx.enqueue_create_host_buffer[DType.int32](self.brick_capacity * 7 * _SDF_STAGING_RING)
        self.dirty_buf_allocs = 1

        var d_nodes = self.ctx.enqueue_create_buffer[DType.float32](max(1, len(nodes_flat)))
        if len(nodes_flat) > 0:
            self.ctx.enqueue_copy(
                d_nodes.create_sub_buffer[DType.float32](0, len(nodes_flat)),
                nodes_flat.unsafe_ptr(),
            )
            _ = len(nodes_flat)
        self._rebuild_neighbors_and_upload()

        self.ctx.enqueue_function[_sdf_eval_bricks_gpu_kernel](
            _dptr(d_nodes),
            _dptr(self.d_origins),
            _dptr(self.d_samples),
            Int32(node_count),
            Int32(root_idx),
            Int32(self.brick_count),
            self.voxel_size,
            grid_dim=self.brick_count,
            block_dim=_SDF_GPU_BLK,
        )
        self.ctx.synchronize()

    @staticmethod
    def from_sparse_grid(ctx: DeviceContext[], grid: SparseSdfGrid) raises -> Self:
        """Uploads any `SparseSdfGrid` (including voxelized `NativeMesh`/`SubdCage` volumes) directly into `GpuSdfVolume`."""
        var dummy = SdfGraph()
        var root = dummy.sphere(Float32(0.01))
        var sp = max(Float32(0.01), grid.spacing)
        var vol = Self(ctx, dummy, root, grid.origin, grid.origin + Vec3(sp, sp, sp), sp)
        var nb = grid.brick_count()
        if nb <= 0:
            return vol^
        vol.brick_table.clear()
        vol.brick_coords_host.clear()
        vol.brick_origins_host.clear()
        vol.dirty_bricks.clear()
        vol.brick_count = 0
        vol._ensure_capacity(nb)
        var brick_span = sp * Float32(SDF_BRICK_DIM)
        for b in range(nb):
            var bx = grid.brick_coords[b * 3 + 0]
            var by = grid.brick_coords[b * 3 + 1]
            var bz = grid.brick_coords[b * 3 + 2]
            vol.brick_table[_pack_brick_coord(bx, by, bz)] = b
            vol.brick_coords_host.append(bx)
            vol.brick_coords_host.append(by)
            vol.brick_coords_host.append(bz)
            vol.brick_origins_host.append(grid.origin.x + Float32(bx) * brick_span)
            vol.brick_origins_host.append(grid.origin.y + Float32(by) * brick_span)
            vol.brick_origins_host.append(grid.origin.z + Float32(bz) * brick_span)
            vol.dirty_bricks.append(b)
        vol.brick_count = nb
        vol.has_initial_dc = False
        vol._rebuild_neighbors_and_upload()
        with vol.d_samples.map_to_host() as hs:
            for b in range(nb):
                var bx = grid.brick_coords[b * 3 + 0] * BRICK
                var by = grid.brick_coords[b * 3 + 1] * BRICK
                var bz = grid.brick_coords[b * 3 + 2] * BRICK
                var sbase = b * SDF_BRICK_SAMPLES
                for lz in range(SDF_BRICK_CORNERS):
                    for ly in range(SDF_BRICK_CORNERS):
                        for lx in range(SDF_BRICK_CORNERS):
                            hs[sbase + (lz * 9 + ly) * 9 + lx] = grid.value(bx + lx, by + ly, bz + lz)
        vol.ctx.synchronize()
        return vol^

    @staticmethod
    def from_mesh(
        ctx: DeviceContext[],
        mesh: NativeMesh,
        voxel_size: Float32 = Float32(0.06),
        band_voxels: Int = 3,
    ) raises -> Self:
        """Voxelizes a `NativeMesh` into a narrow-band `SparseSdfGrid` and uploads it into `GpuSdfVolume`."""
        var grid = voxelize_mesh_to_sparse_sdf(mesh, voxel_size, band_voxels)
        return Self.from_sparse_grid(ctx, grid)

    @staticmethod
    def from_subd_cage(
        ctx: DeviceContext[],
        cage: SubdCage,
        subd_levels: Int = 2,
        voxel_size: Float32 = Float32(0.06),
        band_voxels: Int = 3,
    ) raises -> Self:
        """Subdivides a `SubdCage`, voxelizes to `SparseSdfGrid`, and uploads directly into `GpuSdfVolume`."""
        var grid = voxelize_subd_to_sparse_sdf(cage, subd_levels, voxel_size, band_voxels)
        return Self.from_sparse_grid(ctx, grid)

    def apply_brush_stroke(
        mut self,
        center: Vec3,
        radius: Float32,
        strength: Float32,
        brush_kind: Int = SDF_BRUSH_ADD,
    ) raises -> Int:
        """Apply a brush stroke to overlapping bricks in persistent GPU VRAM, dynamically allocating
        any newly touched sparse bricks on additive strokes so sculpts can grow freely beyond initial bounds."""
        var brick_span = self.voxel_size * Float32(SDF_BRICK_DIM)
        var r_pad = radius + self.voxel_size * Float32(2.0)

        # Dynamic dirty-brick allocation for newly touched space (additive strokes)
        var newly_added = 0
        var start_new = self.brick_count
        if brush_kind == SDF_BRUSH_ADD:
            var bx0 = Int(floor((center.x - r_pad - self.bmin.x) / brick_span))
            var by0 = Int(floor((center.y - r_pad - self.bmin.y) / brick_span))
            var bz0 = Int(floor((center.z - r_pad - self.bmin.z) / brick_span))
            var bx1 = Int(floor((center.x + r_pad - self.bmin.x) / brick_span))
            var by1 = Int(floor((center.y + r_pad - self.bmin.y) / brick_span))
            var bz1 = Int(floor((center.z + r_pad - self.bmin.z) / brick_span))
            var to_add = List[Int]()
            for bz in range(bz0, bz1 + 1):
                for by in range(by0, by1 + 1):
                    for bx in range(bx0, bx1 + 1):
                        var key = _pack_brick_coord(bx, by, bz)
                        if not self.brick_table.get(key):
                            to_add.append(bx)
                            to_add.append(by)
                            to_add.append(bz)
            newly_added = len(to_add) // 3
            if newly_added > 0:
                self._ensure_capacity(self.brick_count + newly_added)
                for i in range(newly_added):
                    var bx = to_add[i * 3 + 0]
                    var by = to_add[i * 3 + 1]
                    var bz = to_add[i * 3 + 2]
                    var slot = self.brick_count
                    self.brick_table[_pack_brick_coord(bx, by, bz)] = slot
                    self.brick_coords_host.append(bx)
                    self.brick_coords_host.append(by)
                    self.brick_coords_host.append(bz)
                    self.brick_origins_host.append(self.bmin.x + Float32(bx) * brick_span)
                    self.brick_origins_host.append(self.bmin.y + Float32(by) * brick_span)
                    self.brick_origins_host.append(self.bmin.z + Float32(bz) * brick_span)
                    self.brick_count += 1
                self.dynamic_bricks_allocated += newly_added
                self._rebuild_neighbors_and_upload()
                self.ctx.enqueue_function[_sdf_init_new_bricks_gpu_kernel](
                    _dptr(self.d_samples),
                    Int32(start_new),
                    Int32(newly_added),
                    brick_span * Float32(2.0),
                    grid_dim=newly_added,
                    block_dim=_SDF_GPU_BLK,
                )

        var dirty = List[Int]()
        for b in range(self.brick_count):
            var ox = self.brick_origins_host[b * 3]
            var oy = self.brick_origins_host[b * 3 + 1]
            var oz = self.brick_origins_host[b * 3 + 2]
            var cx = max(ox, min(center.x, ox + brick_span))
            var cy = max(oy, min(center.y, oy + brick_span))
            var cz = max(oz, min(center.z, oz + brick_span))
            var d2 = (cx - center.x) * (cx - center.x) + (cy - center.y) * (cy - center.y) + (cz - center.z) * (cz - center.z)
            if d2 <= r_pad * r_pad:
                dirty.append(b)
        self.dirty_bricks = dirty.copy()
        self.total_strokes += 1
        self.total_dirty_updates += len(dirty)
        if len(dirty) == 0:
            return 0
        var n_dirty = len(dirty)
        var dirty_off = (self._dirty_ring_slot % _SDF_STAGING_RING) * self.brick_capacity
        self._dirty_ring_slot += 1
        for i in range(n_dirty):
            self.h_dirty_staging[dirty_off + i] = Int32(dirty[i])
        self.ctx.enqueue_copy(
            self.d_dirty.create_sub_buffer[DType.int32](0, n_dirty),
            self.h_dirty_staging.create_sub_buffer[DType.int32](dirty_off, n_dirty),
        )
        self.ctx.enqueue_function[_sdf_dirty_brush_gpu_kernel](
            _dptr(self.d_origins),
            Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(self.d_dirty.unsafe_ptr())),
            _dptr(self.d_samples),
            Int32(n_dirty),
            self.voxel_size,
            center.x,
            center.y,
            center.z,
            radius,
            strength,
            Int32(brush_kind),
            grid_dim=n_dirty,
            block_dim=_SDF_GPU_BLK,
        )
        return n_dirty

    def extract_surface_zero_readback(
        mut self,
        shared_verts_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None,
        shared_indices_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None,
        shared_indirect_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None,
        readback_triangle_count: Bool = False,
        shared_chunk_indirect_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None,
        shared_chunk_indirect_ptr: Int = 0,
        shared_chunk_count_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None,
        shared_chunk_count_ptr: Int = 0,
    ) raises -> SdfZeroReadbackDescriptor:
        """Run dirty-filtered (dirty + 1-ring `+1` neighbors) 128-thread GPU Jacobi QEF Dual Contouring
        + seam-free edge crossing with shorter-diagonal quad splits + GPU prefix-sum triangle compaction
        + direct `<=255`-triangle chunked `VkDrawIndexedIndirectCommand` & exact active `UInt32` chunk
        count population into VRAM or Vulkan-bound `SharedGpuBuffer` with ZERO CPU readback (#075)."""
        var desc = SdfZeroReadbackDescriptor()
        var p_active = _dptr(self.d_active)
        var p_nbrs = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(self.d_neighbors.unsafe_ptr()))
        var p_ctri = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(self.d_cell_tri_counts.unsafe_ptr()))
        var p_btri = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(self.d_brick_tri_counts.unsafe_ptr()))
        var p_boff = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(self.d_brick_tri_offsets.unsafe_ptr()))
        var p_tot = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(self.d_total_tris.unsafe_ptr()))
        var p_ind = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(self.d_indirect_cmd.unsafe_ptr()))
        var p_chunk_ind = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(self.d_chunk_indirect_cmds.unsafe_ptr()))
        var p_chunk_cnt_int = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(self.d_chunk_count.unsafe_ptr()))
        var p_chunk_cnt = p_chunk_cnt_int

        var v_ptr = _dptr(self.d_verts)
        var i_ptr = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(self.d_tri_indices.unsafe_ptr()))
        var req_v_slots = self.brick_count * SDF_BRICK_CELLS
        var req_v_floats = req_v_slots * SDF_GPU_VERT_FLOATS
        var max_tris = self.brick_capacity * SDF_BRICK_CELLS * 6
        var req_i_words = self.brick_count * SDF_BRICK_CELLS * 18
        var used_sb = False
        var chunk_used_sb = False
        var chunk_cnt_used_sb = False
        var needs_grow = False

        if shared_verts_out:
            ref sbv = shared_verts_out.value()[unsafe_offset=0]
            if sbv.has_gpu_device_memory() and sbv.num_floats >= req_v_floats:
                v_ptr = sbv.max_device_ptr()
                used_sb = True
            else:
                needs_grow = True
        if shared_indices_out:
            ref sbi = shared_indices_out.value()[unsafe_offset=0]
            if sbi.has_gpu_device_memory() and sbi.num_floats >= req_i_words:
                i_ptr = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(sbi.max_device_ptr()))
                max_tris = min(max_tris, sbi.num_floats // 3)
                used_sb = True
            else:
                needs_grow = True
        var eff_max_chunks = min(
            self.max_indirect_chunks,
            max(1, (max_tris + SDF_GPU_CHUNK_MAX_TRIS - 1) // SDF_GPU_CHUNK_MAX_TRIS),
        )
        if shared_indirect_out:
            ref sbind = shared_indirect_out.value()[unsafe_offset=0]
            if sbind.has_gpu_device_memory() and sbind.num_floats >= 5:
                p_ind = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(sbind.max_device_ptr()))
                used_sb = True
        if shared_chunk_indirect_out:
            ref sbci = shared_chunk_indirect_out.value()[unsafe_offset=0]
            if sbci.has_gpu_device_memory() and sbci.num_floats >= eff_max_chunks * 5:
                p_chunk_ind = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(sbci.max_device_ptr()))
                used_sb = True
                chunk_used_sb = True
            else:
                needs_grow = True
        elif shared_chunk_indirect_ptr != 0:
            p_chunk_ind = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=shared_chunk_indirect_ptr)
            used_sb = True
            chunk_used_sb = True
        if shared_chunk_count_out:
            ref sbcc = shared_chunk_count_out.value()[unsafe_offset=0]
            if sbcc.has_gpu_device_memory() and sbcc.num_floats >= 1:
                p_chunk_cnt = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(sbcc.max_device_ptr()))
                used_sb = True
                chunk_cnt_used_sb = True
            else:
                needs_grow = True
        elif shared_chunk_count_ptr != 0:
            p_chunk_cnt = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=shared_chunk_count_ptr)
            used_sb = True
            chunk_cnt_used_sb = True

        # Build dirty + 1-ring `+1` neighbor dispatch set (or full volume on initial extract / buffer swap)
        var full_rebuild = (not self.has_initial_dc) or (Int(v_ptr) != self._last_vert_ptr)
        var dc_bricks = List[Int]()
        if full_rebuild:
            for b in range(self.brick_count):
                dc_bricks.append(b)
        else:
            var seen = List[Bool](length=self.brick_count, fill=False)
            for di in range(len(self.dirty_bricks)):
                var b = self.dirty_bricks[di]
                if b < 0 or b >= self.brick_count:
                    continue
                var bx = self.brick_coords_host[b * 3 + 0]
                var by = self.brick_coords_host[b * 3 + 1]
                var bz = self.brick_coords_host[b * 3 + 2]
                for dz in range(2):
                    for dy in range(2):
                        for dx in range(2):
                            var n_opt = self.brick_table.get(_pack_brick_coord(bx + dx, by + dy, bz + dz))
                            if n_opt:
                                var nb = n_opt.value()
                                if nb >= 0 and nb < self.brick_count and not seen[nb]:
                                    seen[nb] = True
                                    dc_bricks.append(nb)

        var n_dc = len(dc_bricks)
        if full_rebuild and self.brick_count > 0:
            self.ctx.enqueue_function[_sdf_dc_cells_gpu_kernel](
                _dptr(self.d_origins),
                _dptr(self.d_samples),
                v_ptr,
                p_active,
                Int32(self.brick_count),
                self.voxel_size,
                grid_dim=self.brick_count,
                block_dim=_SDF_GPU_BLK,
            )
            self.ctx.enqueue_function[_sdf_count_brick_tris_gpu_kernel](
                _dptr(self.d_samples),
                p_active,
                p_nbrs,
                p_ctri,
                p_btri,
                Int32(self.brick_count),
                grid_dim=self.brick_count,
                block_dim=_SDF_GPU_BLK,
            )
        elif n_dc > 0:
            var dc_off = (self._dc_ring_slot % _SDF_STAGING_RING) * self.brick_capacity
            self._dc_ring_slot += 1
            for i in range(n_dc):
                self.h_dc_ids_staging[dc_off + i] = Int32(dc_bricks[i])
            self.ctx.enqueue_copy(
                self.d_dc_ids.create_sub_buffer[DType.int32](0, n_dc),
                self.h_dc_ids_staging.create_sub_buffer[DType.int32](dc_off, n_dc),
            )
            var p_dc = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(self.d_dc_ids.unsafe_ptr()))
            self.ctx.enqueue_function[_sdf_dc_cells_dirty_gpu_kernel](
                _dptr(self.d_origins),
                _dptr(self.d_samples),
                p_dc,
                v_ptr,
                p_active,
                Int32(n_dc),
                self.voxel_size,
                grid_dim=n_dc,
                block_dim=_SDF_GPU_BLK,
            )
            self.ctx.enqueue_function[_sdf_count_dirty_brick_tris_gpu_kernel](
                _dptr(self.d_samples),
                p_active,
                p_nbrs,
                p_dc,
                p_ctri,
                p_btri,
                Int32(n_dc),
                grid_dim=n_dc,
                block_dim=_SDF_GPU_BLK,
            )

        self.ctx.enqueue_function[_sdf_prefix_sum_bricks_gpu_kernel](
            p_btri,
            p_boff,
            p_tot,
            p_ind,
            p_chunk_ind,
            p_chunk_cnt,
            p_chunk_cnt_int,
            Int32(max_tris),
            Int32(eff_max_chunks),
            Int32(self.brick_count),
            grid_dim=1,
            block_dim=_SDF_GPU_BLK,
        )
        self.ctx.enqueue_function[_sdf_compact_brick_tris_gpu_kernel](
            _dptr(self.d_samples),
            p_active,
            v_ptr,
            p_nbrs,
            p_boff,
            p_ctri,
            i_ptr,
            Int32(max_tris),
            Int32(self.brick_count),
            grid_dim=self.brick_count,
            block_dim=_SDF_GPU_BLK,
        )
        self.has_initial_dc = True
        self._last_vert_ptr = Int(v_ptr)

        desc.vertex_device_ptr = Int(v_ptr)
        desc.index_device_ptr = Int(i_ptr)
        desc.indirect_cmd_device_ptr = Int(p_ind)
        desc.indirect_cmd_bytes = 20
        desc.chunk_indirect_device_ptr = Int(p_chunk_ind)
        desc.chunk_count_device_ptr = Int(p_chunk_cnt)
        desc.chunk_indirect_stride_bytes = 20
        desc.chunk_max_tris = SDF_GPU_CHUNK_MAX_TRIS
        desc.max_indirect_chunks = eff_max_chunks
        desc.chunk_indirect_bytes = eff_max_chunks * 20
        desc.vertex_stride_bytes = AAA_VERTEX_BYTES
        desc.vertex_buffer_bytes = req_v_slots * AAA_VERTEX_BYTES
        desc.index_buffer_bytes = max_tris * 3 * 4
        desc.required_vertex_floats = req_v_floats
        desc.required_index_words = req_i_words
        desc.required_chunk_indirect_words = eff_max_chunks * 5
        desc.needs_staging_grow = needs_grow
        desc.allocated_bricks = self.brick_count
        desc.dirty_bricks_updated = len(self.dirty_bricks)
        desc.dc_bricks_dispatched = n_dc
        desc.max_vertex_slots = req_v_slots
        desc.used_shared_gpu_buffer = used_sb
        desc.chunk_indirect_used_shared_buffer = chunk_used_sb
        desc.chunk_count_used_shared_buffer = chunk_cnt_used_sb
        desc.zero_readback_ready = (
            desc.vertex_device_ptr != 0
            and desc.index_device_ptr != 0
            and desc.indirect_cmd_device_ptr != 0
            and desc.chunk_indirect_device_ptr != 0
            and desc.chunk_count_device_ptr != 0
        )
        if readback_triangle_count:
            self.ctx.synchronize()
            self.host_sync_count += 1
            desc.triangle_count = self.read_triangle_count()
            desc.active_indirect_chunks = self.read_active_chunk_count(
                shared_chunk_count_out if chunk_cnt_used_sb else None
            )
            desc.host_readbacks_performed = 1
        else:
            desc.host_readbacks_performed = 0
        self.dirty_bricks.clear()
        return desc^

    def synchronize(mut self) raises:
        """Explicitly synchronizes the GPU stream when a caller requires host completion."""
        self.ctx.synchronize()
        self.host_sync_count += 1

    def read_triangle_count(self) raises -> Int:
        """Optional diagnostic helper reading back the 4-byte compacted GPU triangle count."""
        self.ctx.synchronize()
        with self.d_total_tris.map_to_host() as ht:
            return Int(ht[0])

    def read_active_chunk_count(
        self,
        shared_chunk_count_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None,
    ) raises -> Int:
        """Diagnostic helper reading back the GPU-populated active `<=255`-triangle chunk count
        (either from `shared_chunk_count_out` or internal `d_chunk_count`)."""
        self.ctx.synchronize()
        if (
            shared_chunk_count_out
            and shared_chunk_count_out.value()[].has_gpu_device_memory()
            and shared_chunk_count_out.value()[].num_floats >= 1
        ):
            var raw = shared_chunk_count_out.value()[].read_host()
            return Int(bitcast[DType.uint32](raw[0]))
        with self.d_chunk_count.map_to_host() as hc:
            return Int(hc[0])

    def read_indirect_draw_command(self) raises -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32]:
        """Diagnostic helper reading back the 20-byte summary `VkDrawIndexedIndirectCommand` populated on GPU."""
        self.ctx.synchronize()
        with self.d_indirect_cmd.map_to_host() as hi:
            return (hi[0], hi[1], hi[2], hi[3], hi[4])

    def read_chunk_indirect_commands(
        self,
        shared_chunk_indirect_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None,
        shared_chunk_count_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None,
    ) raises -> List[Tuple[UInt32, UInt32, UInt32, UInt32, UInt32]]:
        """Diagnostic helper reading back all active `<=255`-triangle chunked
        `VkDrawIndexedIndirectCommand` records populated directly on GPU (either from
        `shared_chunk_indirect_out` or internal `d_chunk_indirect_cmds`)."""
        var n_chunks = self.read_active_chunk_count(shared_chunk_count_out)
        var out = List[Tuple[UInt32, UInt32, UInt32, UInt32, UInt32]](capacity=max(1, n_chunks))
        if n_chunks <= 0:
            return out^
        var lim = min(n_chunks, self.max_indirect_chunks)
        if (
            shared_chunk_indirect_out
            and shared_chunk_indirect_out.value()[].has_gpu_device_memory()
            and shared_chunk_indirect_out.value()[].num_floats >= lim * 5
        ):
            var raw = shared_chunk_indirect_out.value()[].read_host()
            for ci in range(lim):
                var bw = ci * 5
                out.append((
                    bitcast[DType.uint32](raw[bw + 0]),
                    bitcast[DType.uint32](raw[bw + 1]),
                    bitcast[DType.uint32](raw[bw + 2]),
                    bitcast[DType.uint32](raw[bw + 3]),
                    bitcast[DType.uint32](raw[bw + 4]),
                ))
            return out^
        with self.d_chunk_indirect_cmds.map_to_host() as hi:
            for ci in range(lim):
                var bw = ci * 5
                out.append((hi[bw + 0], hi[bw + 1], hi[bw + 2], hi[bw + 3], hi[bw + 4]))
        return out^

    def to_native_mesh(
        self, shared_verts_out: Optional[Pointer[SharedGpuBuffer, MutAnyOrigin]] = None
    ) raises -> NativeMesh:
        """Exports the compacted GPU sparse-brick surface into a compacted `NativeMesh`."""
        var mesh = NativeMesh()
        var n_tris = self.read_triangle_count()
        if n_tris <= 0 or self.brick_count <= 0:
            return mesh^
        var n_idx = n_tris * 3
        var raw_indices = List[UInt32](capacity=n_idx)
        with self.d_tri_indices.map_to_host() as hi:
            for k in range(n_idx):
                raw_indices.append(hi[k])
        var total_vfloats = self.brick_count * SDF_BRICK_CELLS * SDF_GPU_VERT_FLOATS
        var verts_host = List[Float32]()
        if shared_verts_out and shared_verts_out.value()[].has_gpu_device_memory() and shared_verts_out.value()[].num_floats >= total_vfloats:
            verts_host = shared_verts_out.value()[].read_host()
        else:
            verts_host = List[Float32](capacity=total_vfloats)
            with self.d_verts.map_to_host() as hv:
                for k in range(total_vfloats):
                    verts_host.append(hv[k])

        var total_slots = self.brick_count * SDF_BRICK_CELLS
        var remap = List[Int](length=total_slots, fill=-1)
        var inv_span = Float32(1.0) / max(Float32(1.0e-4), self.voxel_size * Float32(SDF_BRICK_DIM * 4))
        for k in range(n_idx):
            var slot = Int(raw_indices[k])
            if slot < 0 or slot >= total_slots:
                continue
            var mapped = remap[slot]
            if mapped < 0:
                mapped = len(mesh.positions) // 3
                remap[slot] = mapped
                var vb = slot * SDF_GPU_VERT_FLOATS
                var px = verts_host[vb + 0]
                var py = verts_host[vb + 1]
                var pz = verts_host[vb + 2]
                mesh.positions.append(px)
                mesh.positions.append(py)
                mesh.positions.append(pz)
                mesh.normals.append(verts_host[vb + 3])
                mesh.normals.append(verts_host[vb + 4])
                mesh.normals.append(verts_host[vb + 5])
                mesh.texcoords.append((px - self.bmin.x) * inv_span)
                mesh.texcoords.append((pz - self.bmin.z) * inv_span)
                mesh.colors.append(UInt8(215))
                mesh.colors.append(UInt8(210))
                mesh.colors.append(UInt8(200))
                mesh.colors.append(UInt8(255))
            mesh.indices.append(mapped)
        return mesh^
