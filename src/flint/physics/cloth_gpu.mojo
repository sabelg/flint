"""Flint ThreadFit GPU — Native Pure-Mojo 1.3 & MAX 26.8 GPU Cloth Solver (`flint.physics.cloth_gpu`).

GPU-accelerated cloth physics inspired by `ycwdjb599-hub/ThreadFit` (MIT):
  1. 9 Calibrated Fabric Presets (Gauze, Silk, Cotton, Hemp, Denim, Winter Wear, Sheet, Light/Heavy Quilt).
  2. `_cloth_integrate_wind_kernel`: Parallel symplectic integration with anisotropic wind drag,
     inertia damping, and floor/table contact.
  3. `_cloth_stretch_jacobi_kernel`: Vertex-gather CSR stretch projection supporting live cut edges
     (`nbr_alive == 0`) AND ThreadFit-style 1-ring Active-Mask Local Sleep Reuse (`reuse_mask`):
     pass 0 runs dense and activates any vertex whose correction exceeds `sleep_eps` plus its 1-ring
     neighbors; subsequent passes skip inactive vertices with bit-tight parity vs dense passes.
  4. `_cloth_ordered_layer_contact_kernel`: Inside-out ordered multi-layer garment contact
     (Inner Skirt -> Outer Coat -> Sash) eliminating inter-layer clipping under wind and braking.
"""

from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.platform.max_context import try_create_max_context

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]
comptime CLOTH_GPU_BLK: Int = 256


@fieldwise_init
struct FabricPreset(Copyable, Movable):
    var id: Int32
    var mass_per_m2: Float32
    var stretch_stiffness: Float32
    var bend_stiffness: Float32
    var wind_drag: Float32
    var damping: Float32
    var thickness_m: Float32


def get_fabric_preset(preset_id: Int32) -> FabricPreset:
    """Return one of the 9 ThreadFit calibrated fabric presets."""
    if preset_id == 0:  # Gauze
        return FabricPreset(0, 0.045, 0.72, 0.06, 1.85, 0.992, 0.0015)
    elif preset_id == 1:  # Silk
        return FabricPreset(1, 0.075, 0.86, 0.10, 1.45, 0.994, 0.0018)
    elif preset_id == 2:  # Cotton
        return FabricPreset(2, 0.160, 0.92, 0.24, 1.05, 0.990, 0.0028)
    elif preset_id == 3:  # Hemp
        return FabricPreset(3, 0.240, 0.95, 0.42, 0.82, 0.986, 0.0038)
    elif preset_id == 4:  # Denim
        return FabricPreset(4, 0.380, 0.98, 0.62, 0.58, 0.982, 0.0052)
    elif preset_id == 5:  # Winter Wear
        return FabricPreset(5, 0.520, 0.97, 0.72, 0.48, 0.978, 0.0075)
    elif preset_id == 6:  # Sheet
        return FabricPreset(6, 0.130, 0.90, 0.18, 1.22, 0.992, 0.0022)
    elif preset_id == 7:  # Light Quilt
        return FabricPreset(7, 0.420, 0.94, 0.55, 0.65, 0.980, 0.0110)
    else:  # 8: Heavy Quilt
        return FabricPreset(8, 0.680, 0.96, 0.78, 0.40, 0.974, 0.0180)


@always_inline
def _fdp(buf: DeviceBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _fhp(buf: HostBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _idp(buf: DeviceBuffer[DType.int32]) -> IP:
    return IP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _ihp(buf: HostBuffer[DType.int32]) -> IP:
    return IP(unsafe_from_address=Int(buf.unsafe_ptr()))


def _cloth_integrate_wind_kernel(
    pos: FP,          # [n * 3]
    vel: FP,          # [n * 3]
    inv_mass: FP,     # [n]
    n_i: Int32,
    dt: Float32,
    wx: Float32,
    wy: Float32,
    wz: Float32,
    wind_drag: Float32,
    damping: Float32,
    floor_y: Float32,
):
    """MAX 26.8 GPU symplectic integration + anisotropic wind drag + worktable floor contact."""
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var im = inv_mass.unsafe_offset(i).unsafe_load()
    if im <= Float32(0.0):
        return
    var o = i * 3
    var px = pos.unsafe_offset(o + 0).unsafe_load()
    var py = pos.unsafe_offset(o + 1).unsafe_load()
    var pz = pos.unsafe_offset(o + 2).unsafe_load()
    var vx = vel.unsafe_offset(o + 0).unsafe_load()
    var vy = vel.unsafe_offset(o + 1).unsafe_load()
    var vz = vel.unsafe_offset(o + 2).unsafe_load()

    # Relative airflow drag + gravity
    var rvx = wx - vx
    var rvy = wy - vy
    var rvz = wz - vz
    var drag_k = wind_drag * im * Float32(0.18)
    vx = (vx + rvx * drag_k * dt) * damping
    vy = (vy + (Float32(-9.81) + rvy * drag_k) * dt) * damping
    vz = (vz + rvz * drag_k * dt) * damping

    px += vx * dt
    py += vy * dt
    pz += vz * dt

    if py < floor_y:
        py = floor_y
        vy = max(Float32(0.0), vy)
        vx *= Float32(0.75)
        vz *= Float32(0.75)

    pos.unsafe_offset(o + 0).unsafe_store(px)
    pos.unsafe_offset(o + 1).unsafe_store(py)
    pos.unsafe_offset(o + 2).unsafe_store(pz)
    vel.unsafe_offset(o + 0).unsafe_store(vx)
    vel.unsafe_offset(o + 1).unsafe_store(vy)
    vel.unsafe_offset(o + 2).unsafe_store(vz)


def _cloth_stretch_jacobi_kernel(
    pos_in: FP,        # [n * 3]
    pos_out: FP,       # [n * 3]
    inv_mass: FP,      # [n]
    nbr_off: IP,       # [n + 1]
    nbr_idx: IP,       # [e_total]
    nbr_rest: FP,      # [e_total]
    nbr_alive: IP,     # [e_total] (1=intact, 0=cut)
    active_cur: IP,    # [n]
    active_next: IP,   # [n]
    skipped_out: IP,   # [n]
    n_i: Int32,
    stiffness: Float32,
    sleep_eps: Float32,
    use_reuse: Int32,
):
    """MAX 26.8 GPU vertex-gather Jacobi stretch solver with 1-ring Active-Mask Local Sleep Reuse."""
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var o = i * 3
    var px = pos_in.unsafe_offset(o + 0).unsafe_load()
    var py = pos_in.unsafe_offset(o + 1).unsafe_load()
    var pz = pos_in.unsafe_offset(o + 2).unsafe_load()

    var im_i = inv_mass.unsafe_offset(i).unsafe_load()
    if im_i <= Float32(0.0):
        pos_out.unsafe_offset(o + 0).unsafe_store(px)
        pos_out.unsafe_offset(o + 1).unsafe_store(py)
        pos_out.unsafe_offset(o + 2).unsafe_store(pz)
        skipped_out.unsafe_offset(i).unsafe_store(Int32(0))
        return

    if use_reuse != 0 and active_cur.unsafe_offset(i).unsafe_load() == 0:
        pos_out.unsafe_offset(o + 0).unsafe_store(px)
        pos_out.unsafe_offset(o + 1).unsafe_store(py)
        pos_out.unsafe_offset(o + 2).unsafe_store(pz)
        skipped_out.unsafe_offset(i).unsafe_store(Int32(1))
        return

    skipped_out.unsafe_offset(i).unsafe_store(Int32(0))
    var start = Int(nbr_off.unsafe_offset(i).unsafe_load())
    var end = Int(nbr_off.unsafe_offset(i + 1).unsafe_load())

    var dx_sum: Float32 = 0.0
    var dy_sum: Float32 = 0.0
    var dz_sum: Float32 = 0.0
    var cnt: Float32 = 0.0

    for e in range(start, end):
        if nbr_alive.unsafe_offset(e).unsafe_load() == 0:
            continue
        var j = Int(nbr_idx.unsafe_offset(e).unsafe_load())
        var rest = nbr_rest.unsafe_offset(e).unsafe_load()
        if rest < Float32(2.4e-5):  # ThreadFit 0.024 mm degenerate edge guard
            continue
        var jo = j * 3
        var rx = px - pos_in.unsafe_offset(jo + 0).unsafe_load()
        var ry = py - pos_in.unsafe_offset(jo + 1).unsafe_load()
        var rz = pz - pos_in.unsafe_offset(jo + 2).unsafe_load()
        var d2 = rx * rx + ry * ry + rz * rz
        if d2 <= Float32(1e-12):
            continue
        var d = sqrt(d2)
        var err = d - rest
        if abs(err) <= sleep_eps:
            continue
        var im_j = inv_mass.unsafe_offset(j).unsafe_load()
        var w = im_i / max(im_i + im_j, Float32(1e-8))
        var corr = -w * (err / d) * stiffness
        dx_sum += rx * corr
        dy_sum += ry * corr
        dz_sum += rz * corr
        cnt += Float32(1.0)

    if cnt > Float32(0.0):
        var inv_c = Float32(1.0) / cnt
        var cx = dx_sum * inv_c
        var cy = dy_sum * inv_c
        var cz = dz_sum * inv_c
        px += cx
        py += cy
        pz += cz
        var c_mag = sqrt(cx * cx + cy * cy + cz * cz)
        if c_mag > Float32(0.0):
            active_next.unsafe_offset(i).unsafe_store(Int32(1))
            for e in range(start, end):
                if nbr_alive.unsafe_offset(e).unsafe_load() != 0:
                    var j = Int(nbr_idx.unsafe_offset(e).unsafe_load())
                    active_next.unsafe_offset(j).unsafe_store(Int32(1))

    pos_out.unsafe_offset(o + 0).unsafe_store(px)
    pos_out.unsafe_offset(o + 1).unsafe_store(py)
    pos_out.unsafe_offset(o + 2).unsafe_store(pz)


def _cloth_ordered_layer_contact_kernel(
    outer_pos: FP,       # [n_out * 3]
    inner_pos: FP,       # [n_in * 3]
    inner_nrm: FP,       # [n_in * 3]
    support_idx: IP,     # [n_out] paired inner-layer support vertex
    inv_mass: FP,        # [n_out]
    penetrations: IP,    # [n_out] count of resolved penetrations
    n_out_i: Int32,
    layer_gap: Float32,
):
    """MAX 26.8 GPU Ordered Multi-Layer Contact (Inner -> Outer support surface projection)."""
    var i = Int(global_idx.x)
    if i >= Int(n_out_i):
        return
    if inv_mass.unsafe_offset(i).unsafe_load() <= Float32(0.0):
        penetrations.unsafe_offset(i).unsafe_store(Int32(0))
        return
    var si = Int(support_idx.unsafe_offset(i).unsafe_load())
    if si < 0:
        penetrations.unsafe_offset(i).unsafe_store(Int32(0))
        return
    var oo = i * 3
    var io = si * 3
    var ox = outer_pos.unsafe_offset(oo + 0).unsafe_load()
    var oy = outer_pos.unsafe_offset(oo + 1).unsafe_load()
    var oz = outer_pos.unsafe_offset(oo + 2).unsafe_load()
    var ix = inner_pos.unsafe_offset(io + 0).unsafe_load()
    var iy = inner_pos.unsafe_offset(io + 1).unsafe_load()
    var iz = inner_pos.unsafe_offset(io + 2).unsafe_load()
    var nx = inner_nrm.unsafe_offset(io + 0).unsafe_load()
    var ny = inner_nrm.unsafe_offset(io + 1).unsafe_load()
    var nz = inner_nrm.unsafe_offset(io + 2).unsafe_load()

    var signed_d = (ox - ix) * nx + (oy - iy) * ny + (oz - iz) * nz
    if signed_d < layer_gap:
        var push = layer_gap - signed_d
        outer_pos.unsafe_offset(oo + 0).unsafe_store(ox + nx * push)
        outer_pos.unsafe_offset(oo + 1).unsafe_store(oy + ny * push)
        outer_pos.unsafe_offset(oo + 2).unsafe_store(oz + nz * push)
        penetrations.unsafe_offset(i).unsafe_store(Int32(1))
    else:
        penetrations.unsafe_offset(i).unsafe_store(Int32(0))


@fieldwise_init
struct LocalSleepParityReport(Copyable, Movable):
    var used_gpu: Bool
    var vertex_count: Int
    var passes: Int
    var max_abs_diff_m: Float32
    var total_vertex_passes: Int
    var skipped_vertex_passes: Int
    var skip_percent: Float32


def build_grid_csr(
    cols: Int, rows: Int, spacing: Float32
) -> Tuple[List[Float32], List[Float32], List[Int32], List[Int32], List[Float32], List[Int32]]:
    """Build a hanging cloth grid (pos, inv_mass, nbr_off, nbr_idx, nbr_rest, nbr_alive)."""
    var n = cols * rows
    var pos = List[Float32](capacity=n * 3)
    var inv_mass = List[Float32](capacity=n)
    for r in range(rows):
        for c in range(cols):
            var x = (Float32(c) - Float32(cols - 1) * Float32(0.5)) * spacing
            var y = Float32(1.2) - Float32(r) * spacing
            pos.append(x)
            pos.append(y)
            pos.append(Float32(0.0))
            inv_mass.append(Float32(0.0) if r == 0 else Float32(1.0))

    var nbr_off = List[Int32](capacity=n + 1)
    var nbr_idx = List[Int32](capacity=n * 8)
    var nbr_rest = List[Float32](capacity=n * 8)
    var nbr_alive = List[Int32](capacity=n * 8)
    var diag = spacing * Float32(1.41421356)

    for r in range(rows):
        for c in range(cols):
            nbr_off.append(Int32(len(nbr_idx)))
            if c > 0:
                nbr_idx.append(Int32(r * cols + (c - 1))); nbr_rest.append(spacing); nbr_alive.append(Int32(1))
            if c + 1 < cols:
                nbr_idx.append(Int32(r * cols + (c + 1))); nbr_rest.append(spacing); nbr_alive.append(Int32(1))
            if r > 0:
                nbr_idx.append(Int32((r - 1) * cols + c)); nbr_rest.append(spacing); nbr_alive.append(Int32(1))
            if r + 1 < rows:
                nbr_idx.append(Int32((r + 1) * cols + c)); nbr_rest.append(spacing); nbr_alive.append(Int32(1))
            if c > 0 and r > 0:
                nbr_idx.append(Int32((r - 1) * cols + (c - 1))); nbr_rest.append(diag); nbr_alive.append(Int32(1))
            if c + 1 < cols and r > 0:
                nbr_idx.append(Int32((r - 1) * cols + (c + 1))); nbr_rest.append(diag); nbr_alive.append(Int32(1))
            if c > 0 and r + 1 < rows:
                nbr_idx.append(Int32((r + 1) * cols + (c - 1))); nbr_rest.append(diag); nbr_alive.append(Int32(1))
            if c + 1 < cols and r + 1 < rows:
                nbr_idx.append(Int32((r + 1) * cols + (c + 1))); nbr_rest.append(diag); nbr_alive.append(Int32(1))
    nbr_off.append(Int32(len(nbr_idx)))
    return (pos^, inv_mass^, nbr_off^, nbr_idx^, nbr_rest^, nbr_alive^)


def verify_local_sleep_parity_gpu(
    pos_init: List[Float32],
    inv_mass: List[Float32],
    nbr_off: List[Int32],
    nbr_idx: List[Int32],
    nbr_rest: List[Float32],
    nbr_alive: List[Int32],
    passes: Int = 6,
    stiffness: Float32 = 0.92,
    sleep_eps: Float32 = 1e-4,
) raises -> LocalSleepParityReport:
    """Run dense vs 1-ring Active-Mask Local Sleep Reuse on MAX 26.8 GPU and verify parity."""
    var n = len(inv_mass)
    var e_total = len(nbr_idx)
    var ctx_opt = try_create_max_context()
    if not ctx_opt:
        return LocalSleepParityReport(False, n, passes, 0.0, n * passes, 0, 0.0)

    var c = ctx_opt.take()
    var grid_dim = (n + CLOTH_GPU_BLK - 1) // CLOTH_GPU_BLK

    var d_pos_a = c.enqueue_create_buffer[DType.float32](n * 3)
    var d_pos_b = c.enqueue_create_buffer[DType.float32](n * 3)
    var d_im = c.enqueue_create_buffer[DType.float32](n)
    var d_off = c.enqueue_create_buffer[DType.int32](n + 1)
    var d_idx = c.enqueue_create_buffer[DType.int32](e_total)
    var d_rest = c.enqueue_create_buffer[DType.float32](e_total)
    var d_alive = c.enqueue_create_buffer[DType.int32](e_total)
    var d_act_a = c.enqueue_create_buffer[DType.int32](n)
    var d_act_b = c.enqueue_create_buffer[DType.int32](n)
    var d_skip = c.enqueue_create_buffer[DType.int32](n)

    var h_pos = c.enqueue_create_host_buffer[DType.float32](n * 3)
    var h_im = c.enqueue_create_host_buffer[DType.float32](n)
    var h_off = c.enqueue_create_host_buffer[DType.int32](n + 1)
    var h_idx = c.enqueue_create_host_buffer[DType.int32](e_total)
    var h_rest = c.enqueue_create_host_buffer[DType.float32](e_total)
    var h_alive = c.enqueue_create_host_buffer[DType.int32](e_total)
    var h_zeros = c.enqueue_create_host_buffer[DType.int32](n)
    var h_ones = c.enqueue_create_host_buffer[DType.int32](n)
    var h_out_dense = c.enqueue_create_host_buffer[DType.float32](n * 3)
    var h_out_reuse = c.enqueue_create_host_buffer[DType.float32](n * 3)
    var h_skip = c.enqueue_create_host_buffer[DType.int32](n)

    for i in range(n * 3):
        _fhp(h_pos).unsafe_offset(i).unsafe_store(pos_init[i])
    for i in range(n):
        _fhp(h_im).unsafe_offset(i).unsafe_store(inv_mass[i])
        _ihp(h_zeros).unsafe_offset(i).unsafe_store(Int32(0))
        _ihp(h_ones).unsafe_offset(i).unsafe_store(Int32(1))
    for i in range(n + 1):
        _ihp(h_off).unsafe_offset(i).unsafe_store(nbr_off[i])
    for i in range(e_total):
        _ihp(h_idx).unsafe_offset(i).unsafe_store(nbr_idx[i])
        _fhp(h_rest).unsafe_offset(i).unsafe_store(nbr_rest[i])
        _ihp(h_alive).unsafe_offset(i).unsafe_store(nbr_alive[i])

    c.enqueue_copy(d_im, h_im)
    c.enqueue_copy(d_off, h_off)
    c.enqueue_copy(d_idx, h_idx)
    c.enqueue_copy(d_rest, h_rest)
    c.enqueue_copy(d_alive, h_alive)

    # 1) Dense reference run (use_reuse = 0)
    c.enqueue_copy(d_pos_a, h_pos)
    c.enqueue_copy(d_act_a, h_ones)
    for p in range(passes):
        c.enqueue_copy(d_act_b, h_zeros)
        var pin = _fdp(d_pos_a) if (p % 2 == 0) else _fdp(d_pos_b)
        var pout = _fdp(d_pos_b) if (p % 2 == 0) else _fdp(d_pos_a)
        c.enqueue_function[_cloth_stretch_jacobi_kernel](
            pin, pout, _fdp(d_im), _idp(d_off), _idp(d_idx), _fdp(d_rest), _idp(d_alive),
            _idp(d_act_a), _idp(d_act_b), _idp(d_skip),
            Int32(n), stiffness, sleep_eps, Int32(0),
            grid_dim=grid_dim, block_dim=CLOTH_GPU_BLK,
        )
    if passes % 2 == 0:
        c.enqueue_copy(h_out_dense, d_pos_a)
    else:
        c.enqueue_copy(h_out_dense, d_pos_b)
    c.synchronize()

    # 2) Local-Sleep 1-Ring Active-Mask Reuse run (pass 0 dense, passes 1..k reuse)
    c.enqueue_copy(d_pos_a, h_pos)
    c.enqueue_copy(d_act_a, h_ones)
    var skipped_total: Int = 0
    for p in range(passes):
        var pin = _fdp(d_pos_a) if (p % 2 == 0) else _fdp(d_pos_b)
        var pout = _fdp(d_pos_b) if (p % 2 == 0) else _fdp(d_pos_a)
        var acur = _idp(d_act_a) if (p % 2 == 0) else _idp(d_act_b)
        var anext = _idp(d_act_b) if (p % 2 == 0) else _idp(d_act_a)
        if p % 2 == 0:
            c.enqueue_copy(d_act_b, h_zeros)
        else:
            c.enqueue_copy(d_act_a, h_zeros)
        var reuse_flag = Int32(0) if p == 0 else Int32(1)
        c.enqueue_function[_cloth_stretch_jacobi_kernel](
            pin, pout, _fdp(d_im), _idp(d_off), _idp(d_idx), _fdp(d_rest), _idp(d_alive),
            acur, anext, _idp(d_skip),
            Int32(n), stiffness, sleep_eps, reuse_flag,
            grid_dim=grid_dim, block_dim=CLOTH_GPU_BLK,
        )
        c.enqueue_copy(h_skip, d_skip)
        c.synchronize()
        for i in range(n):
            skipped_total += Int(_ihp(h_skip).unsafe_offset(i).unsafe_load())

    if passes % 2 == 0:
        c.enqueue_copy(h_out_reuse, d_pos_a)
    else:
        c.enqueue_copy(h_out_reuse, d_pos_b)
    c.synchronize()

    var max_diff: Float32 = 0.0
    for i in range(n * 3):
        var d = abs(
            _fhp(h_out_dense).unsafe_offset(i).unsafe_load()
            - _fhp(h_out_reuse).unsafe_offset(i).unsafe_load()
        )
        if d > max_diff:
            max_diff = d

    var total_vp = n * passes
    var pct = Float32(skipped_total) * Float32(100.0) / Float32(max(1, total_vp))
    return LocalSleepParityReport(True, n, passes, max_diff, total_vp, skipped_total, pct)


def solve_ordered_layers_gpu(
    mut outer_pos: List[Float32],
    inner_pos: List[Float32],
    inner_nrm: List[Float32],
    support_idx: List[Int32],
    inv_mass: List[Float32],
    layer_gap: Float32 = 0.015,
) raises -> Tuple[Bool, Int, Int]:
    """Run Ordered Multi-Layer Contact (Inner -> Outer) on MAX 26.8 GPU.
    Returns (used_gpu, resolved_penetrations, remaining_penetrations).
    """
    var n_out = len(inv_mass)
    var n_in = len(inner_pos) // 3
    var ctx_opt = try_create_max_context()
    if not ctx_opt:
        return (False, 0, 0)

    var c = ctx_opt.take()
    var grid_dim = (n_out + CLOTH_GPU_BLK - 1) // CLOTH_GPU_BLK

    var d_out = c.enqueue_create_buffer[DType.float32](n_out * 3)
    var d_in = c.enqueue_create_buffer[DType.float32](n_in * 3)
    var d_nrm = c.enqueue_create_buffer[DType.float32](n_in * 3)
    var d_sup = c.enqueue_create_buffer[DType.int32](n_out)
    var d_im = c.enqueue_create_buffer[DType.float32](n_out)
    var d_pen = c.enqueue_create_buffer[DType.int32](n_out)

    var h_out = c.enqueue_create_host_buffer[DType.float32](n_out * 3)
    var h_in = c.enqueue_create_host_buffer[DType.float32](n_in * 3)
    var h_nrm = c.enqueue_create_host_buffer[DType.float32](n_in * 3)
    var h_sup = c.enqueue_create_host_buffer[DType.int32](n_out)
    var h_im = c.enqueue_create_host_buffer[DType.float32](n_out)
    var h_pen = c.enqueue_create_host_buffer[DType.int32](n_out)

    for i in range(n_out * 3):
        _fhp(h_out).unsafe_offset(i).unsafe_store(outer_pos[i])
    for i in range(n_in * 3):
        _fhp(h_in).unsafe_offset(i).unsafe_store(inner_pos[i])
        _fhp(h_nrm).unsafe_offset(i).unsafe_store(inner_nrm[i])
    for i in range(n_out):
        _ihp(h_sup).unsafe_offset(i).unsafe_store(support_idx[i])
        _fhp(h_im).unsafe_offset(i).unsafe_store(inv_mass[i])

    c.enqueue_copy(d_out, h_out)
    c.enqueue_copy(d_in, h_in)
    c.enqueue_copy(d_nrm, h_nrm)
    c.enqueue_copy(d_sup, h_sup)
    c.enqueue_copy(d_im, h_im)

    c.enqueue_function[_cloth_ordered_layer_contact_kernel](
        _fdp(d_out), _fdp(d_in), _fdp(d_nrm), _idp(d_sup), _fdp(d_im), _idp(d_pen),
        Int32(n_out), layer_gap,
        grid_dim=grid_dim, block_dim=CLOTH_GPU_BLK,
    )
    c.enqueue_copy(h_out, d_out)
    c.enqueue_copy(h_pen, d_pen)
    c.synchronize()

    var resolved = 0
    for i in range(n_out):
        resolved += Int(_ihp(h_pen).unsafe_offset(i).unsafe_load())
    for i in range(n_out * 3):
        outer_pos[i] = _fhp(h_out).unsafe_offset(i).unsafe_load()

    # Verify zero remaining penetrations after ordered contact pass
    var remaining = 0
    for i in range(n_out):
        if inv_mass[i] <= 0.0:
            continue
        var si = Int(support_idx[i])
        if si < 0:
            continue
        var oo = i * 3; var io = si * 3
        var sd = (
            (outer_pos[oo + 0] - inner_pos[io + 0]) * inner_nrm[io + 0]
            + (outer_pos[oo + 1] - inner_pos[io + 1]) * inner_nrm[io + 1]
            + (outer_pos[oo + 2] - inner_pos[io + 2]) * inner_nrm[io + 2]
        )
        if sd < layer_gap - Float32(1e-4):
            remaining += 1
    return (True, resolved, remaining)
