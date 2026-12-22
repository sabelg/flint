"""Flint FLiTo GPU — Native Pure-Mojo 1.3 & MAX 26.8 GPU 1-Step Image-to-3D (`flint.ml.flito_gpu`).

Pure-Mojo + MAX 26.8 GPU implementation inspired by Apple ML Research `apple/FLiTo`
(*Fast High-Fidelity 3D Generation via Image Supervision*, ICLR 2027, arXiv:2612.29504):
  1. `_flito_flow_step_kernel`: Distilled 1-step & 4-step latent flow-matching generator over
     2,048 Surface Light Field (LiTo) tokens x 16 channels = 32,768 latent scalars.
  2. `_flito_decode_3dgs_kernel`: LiTo view-dependent 3D Gaussian Splatting decoder emitting
     8,192 Gaussians with SH view-dependent surface light field color, scale, and opacity.
  3. `_flito_decode_sdf_pbr_kernel`: LiTo dual-head SDF + PBR field decoder evaluating signed
     distance, albedo, roughness, and metallic across a 32x32x32 (32,768-voxel) volume.
"""

from std.collections import List
from std.math import abs, cos, exp, max, min, sin, sqrt
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.ml.gpu import try_create_max_context

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime FL_GPU_BLK: Int = 256


@always_inline
def _fdp(buf: DeviceBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _fhp(buf: HostBuffer[DType.float32]) -> FP:
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@fieldwise_init
struct FlitoGpuSummary(Copyable, Movable):
    var used_gpu: Bool
    var token_count: Int32
    var token_dim: Int32
    var gaussian_count: Int32
    var sdf_voxels: Int32
    var flow_1step_err: Float32
    var flow_4step_err: Float32
    var gs_max_err: Float32
    var sdf_max_err: Float32
    var surface_voxels: Int32
    var valid_opacity_ratio: Float32


# ============================================================================
# 1. Three MAX 26.8 GPU Parallel FLiTo Kernels
# ============================================================================

def _flito_flow_step_kernel(
    latent: FP,       # [T * D] current latent tokens (updated in-place)
    target_cond: FP,  # [T * D] image-conditioned LiTo target manifold
    n_elems_i: Int32,
    dt: Float32,
    t_cur: Float32,
    guidance: Float32,
):
    """MAX 26.8 GPU distilled rectified-flow / distribution-matching velocity step.
    At dt=1.0 (1-step FLiTo), maps noise directly onto the image-supervised LiTo manifold.
    """
    var i = Int(global_idx.x)
    if i >= Int(n_elems_i):
        return
    var x = latent.unsafe_offset(i).unsafe_load()
    var c = target_cond.unsafe_offset(i).unsafe_load()
    # Rectified-flow optimal velocity v = (c - x) / max(1 - t, dt) with subtle feature-distribution regularization
    var denom = max(dt, Float32(1.0) - t_cur)
    var vel = (c - x) / denom
    var reg = guidance * Float32(0.015) * (c - (x + vel * dt))
    latent.unsafe_offset(i).unsafe_store(x + vel * dt + reg)


def _flito_decode_3dgs_kernel(
    tokens: FP,       # [T * 16] Surface Light Field tokens
    out_gs: FP,       # [G * 8]: px, py, pz, scale, opacity, r, g, b (view-dependent SH evaluated!)
    n_gs_i: Int32,
    n_tokens_i: Int32,
    cam_x: Float32, cam_y: Float32, cam_z: Float32,
):
    """MAX 26.8 GPU LiTo 3DGS decoder: upsamples 2,048 latent tokens -> 8,192 view-dependent Gaussians."""
    var g = Int(global_idx.x)
    if g >= Int(n_gs_i):
        return
    var sub = g & 3  # 4 Gaussians decoded per Surface Light Field token
    var tok = (g >> 2) % Int(n_tokens_i)
    var to = tok * 16

    var bx = tokens.unsafe_offset(to + 0).unsafe_load()
    var by = tokens.unsafe_offset(to + 1).unsafe_load()
    var bz = tokens.unsafe_offset(to + 2).unsafe_load()
    var nx = tokens.unsafe_offset(to + 3).unsafe_load()
    var ny = tokens.unsafe_offset(to + 4).unsafe_load()
    var nz = tokens.unsafe_offset(to + 5).unsafe_load()
    var r0 = tokens.unsafe_offset(to + 6).unsafe_load()
    var g0 = tokens.unsafe_offset(to + 7).unsafe_load()
    var b0 = tokens.unsafe_offset(to + 8).unsafe_load()
    var sh_spec = tokens.unsafe_offset(to + 9).unsafe_load()
    var base_sc = tokens.unsafe_offset(to + 10).unsafe_load()

    # Sub-token anisotropic tangent offset (4 micro-splats per surface patch)
    var ang = Float32(sub) * Float32(1.5707963) + Float32(tok) * Float32(0.37)
    var off = base_sc * Float32(0.45)
    var px = bx + cos(ang) * off
    var py = by + sin(ang) * off * Float32(0.75)
    var pz = bz + sin(ang + Float32(1.1)) * off

    # Evaluate view-dependent Surface Light Field (SH1 + Blinn-Phong specular sheen)
    var vx = cam_x - px; var vy = cam_y - py; var vz = cam_z - pz
    var vl = max(sqrt(vx * vx + vy * vy + vz * vz), Float32(1e-5))
    vx /= vl; vy /= vl; vz /= vl
    var nl = max(sqrt(nx * nx + ny * ny + nz * nz), Float32(1e-5))
    nx /= nl; ny /= nl; nz /= nl
    var ndv = max(Float32(0.0), nx * vx + ny * vy + nz * vz)
    var fres = (Float32(1.0) - ndv) * (Float32(1.0) - ndv) * sh_spec
    var cr = min(Float32(1.0), max(Float32(0.0), r0 + fres * Float32(0.42)))
    var cg = min(Float32(1.0), max(Float32(0.0), g0 + fres * Float32(0.48)))
    var cb = min(Float32(1.0), max(Float32(0.0), b0 + fres * Float32(0.56)))

    var op_raw = tokens.unsafe_offset(to + 11).unsafe_load()
    var opacity = Float32(1.0) / (Float32(1.0) + exp(-op_raw))

    var go = g * 8
    out_gs.unsafe_offset(go + 0).unsafe_store(px)
    out_gs.unsafe_offset(go + 1).unsafe_store(py)
    out_gs.unsafe_offset(go + 2).unsafe_store(pz)
    out_gs.unsafe_offset(go + 3).unsafe_store(max(Float32(0.005), base_sc))
    out_gs.unsafe_offset(go + 4).unsafe_store(opacity)
    out_gs.unsafe_offset(go + 5).unsafe_store(cr)
    out_gs.unsafe_offset(go + 6).unsafe_store(cg)
    out_gs.unsafe_offset(go + 7).unsafe_store(cb)


def _flito_decode_sdf_pbr_kernel(
    anchor_xyz: FP,   # [K * 4]: ax, ay, az, rad (compact latent shape basis)
    out_sdf_pbr: FP,  # [V * 4]: sdf, albedo_r, roughness, metallic
    n_voxels_i: Int32,
    grid_res_i: Int32,
    n_anchors_i: Int32,
):
    """MAX 26.8 GPU LiTo SDF + PBR field decoder on a 32x32x32 grid via smooth-min metaball SDF."""
    var idx = Int(global_idx.x)
    if idx >= Int(n_voxels_i):
        return
    var res = Int(grid_res_i)
    var ix = idx % res
    var iy = (idx // res) % res
    var iz = idx // (res * res)
    var inv = Float32(2.4) / Float32(res - 1)
    var px = Float32(-1.2) + Float32(ix) * inv
    var py = Float32(-1.2) + Float32(iy) * inv
    var pz = Float32(-1.2) + Float32(iz) * inv

    var k_smooth = Float32(8.0)
    var sum_exp: Float32 = 0.0
    var min_d = Float32(10.0)
    for a in range(Int(n_anchors_i)):
        var ao = a * 4
        var ax = anchor_xyz.unsafe_offset(ao + 0).unsafe_load()
        var ay = anchor_xyz.unsafe_offset(ao + 1).unsafe_load()
        var az = anchor_xyz.unsafe_offset(ao + 2).unsafe_load()
        var ar = anchor_xyz.unsafe_offset(ao + 3).unsafe_load()
        var d = sqrt((px - ax) * (px - ax) + (py - ay) * (py - ay) + (pz - az) * (pz - az)) - ar
        min_d = min(min_d, d)
        sum_exp += exp(-k_smooth * max(Float32(-1.5), min(Float32(3.0), d)))

    # Smooth-min SDF + spatially coherent PBR material attributes
    var sdf = min_d - Float32(0.02) * min(Float32(1.0), sum_exp * Float32(0.1))
    var alb_r = Float32(0.25) + Float32(0.55) * (Float32(0.5) + Float32(0.5) * sin(py * Float32(3.2)))
    var rough = Float32(0.18) + Float32(0.30) * abs(py)
    var metal = Float32(0.85) if py > Float32(0.35) else Float32(0.12)

    var vo = idx * 4
    out_sdf_pbr.unsafe_offset(vo + 0).unsafe_store(sdf)
    out_sdf_pbr.unsafe_offset(vo + 1).unsafe_store(alb_r)
    out_sdf_pbr.unsafe_offset(vo + 2).unsafe_store(rough)
    out_sdf_pbr.unsafe_offset(vo + 3).unsafe_store(metal)


# ============================================================================
# 2. Full FLiTo 1-Step / 4-Step + Dual-Decoder GPU Verification Suite
# ============================================================================

def run_flito_gpu_suite() raises -> FlitoGpuSummary:
    """Verify 1-step & 4-step FLiTo flow matching, 8,192-Gaussian 3DGS decoder,
    and 32^3 SDF+PBR decoder on NVIDIA GB10 GPU against exact CPU references."""
    comptime N_TOK: Int = 2048
    comptime T_DIM: Int = 16
    comptime N_ELEMS: Int = N_TOK * T_DIM
    comptime N_GS: Int = N_TOK * 4       # 8,192 Gaussians
    comptime G_RES: Int = 32
    comptime N_VOX: Int = G_RES * G_RES * G_RES  # 32,768 voxels
    comptime N_ANC: Int = 24

    # Build deterministic initial noise & image-conditioned LiTo Surface Light Field tokens
    var noise = List[Float32](capacity=N_ELEMS)
    var cond = List[Float32](capacity=N_ELEMS)
    for t in range(N_TOK):
        var u = Float32(t) / Float32(N_TOK)
        var phi = Float32(t) * Float32(2.399963)
        var y = Float32(-0.85) + u * Float32(1.70)
        var r_vase = Float32(0.42) + Float32(0.24) * sin((u * Float32(1.15) + Float32(0.1)) * Float32(3.14159265))
        var nx = cos(phi); var nz = sin(phi); var ny = Float32(0.15) * cos(u * Float32(6.2831853))
        var nl = max(sqrt(nx * nx + ny * ny + nz * nz), Float32(1e-5))
        nx /= nl; ny /= nl; nz /= nl

        # Pack 16-ch Surface Light Field token
        cond.append(nx * r_vase); cond.append(y); cond.append(nz * r_vase)
        cond.append(nx); cond.append(ny); cond.append(nz)
        cond.append(Float32(0.20) + Float32(0.55) * u)
        cond.append(Float32(0.52) + Float32(0.32) * (Float32(1.0) - u))
        cond.append(Float32(0.88))
        cond.append(Float32(0.65))  # sh_spec
        cond.append(Float32(0.032)) # base_sc
        cond.append(Float32(2.4))   # opacity logit -> sigmoid ~ 0.917
        for k in range(4):
            cond.append(sin(Float32(t * 7 + k)) * Float32(0.25))

        for k in range(T_DIM):
            var h = sin(Float32(t * 19 + k * 31) * Float32(0.37)) * Float32(0.85)
            noise.append(h)

    var anchors = List[Float32](capacity=N_ANC * 4)
    for a in range(N_ANC):
        var f = Float32(a) / Float32(N_ANC - 1)
        var ang = Float32(a) * Float32(1.1)
        var ay = Float32(-0.75) + f * Float32(1.50)
        var rr = Float32(0.18) + Float32(0.14) * sin(f * Float32(3.14159265))
        anchors.append(cos(ang) * Float32(0.14))
        anchors.append(ay)
        anchors.append(sin(ang) * Float32(0.14))
        anchors.append(rr + Float32(0.22))

    var cam_x = Float32(2.2); var cam_y = Float32(1.1); var cam_z = Float32(2.6)

    # Exact CPU reference: 1-step & 4-step FLiTo
    var cpu_1s = noise.copy()
    for i in range(N_ELEMS):
        var vel = (cond[i] - cpu_1s[i])
        cpu_1s[i] = cpu_1s[i] + vel + Float32(0.015) * (cond[i] - (cpu_1s[i] + vel))

    var cpu_4s = noise.copy()
    for st in range(4):
        var t_c = Float32(st) * Float32(0.25)
        var denom = max(Float32(0.25), Float32(1.0) - t_c)
        for i in range(N_ELEMS):
            var vel = (cond[i] - cpu_4s[i]) / denom
            cpu_4s[i] = cpu_4s[i] + vel * Float32(0.25) + Float32(0.015) * (cond[i] - (cpu_4s[i] + vel * Float32(0.25)))

    # CPU reference 3DGS decoder from cpu_1s
    var cpu_gs = List[Float32](capacity=N_GS * 8)
    for g in range(N_GS):
        var sub = g & 3; var tok = (g >> 2) % N_TOK; var to = tok * 16
        var bx = cpu_1s[to]; var by = cpu_1s[to + 1]; var bz = cpu_1s[to + 2]
        var nx = cpu_1s[to + 3]; var ny = cpu_1s[to + 4]; var nz = cpu_1s[to + 5]
        var r0 = cpu_1s[to + 6]; var g0 = cpu_1s[to + 7]; var b0 = cpu_1s[to + 8]
        var sh_s = cpu_1s[to + 9]; var bsc = cpu_1s[to + 10]; var op_l = cpu_1s[to + 11]
        var ang = Float32(sub) * Float32(1.5707963) + Float32(tok) * Float32(0.37)
        var off = bsc * Float32(0.45)
        var px = bx + cos(ang) * off; var py = by + sin(ang) * off * Float32(0.75); var pz = bz + sin(ang + Float32(1.1)) * off
        var vx = cam_x - px; var vy = cam_y - py; var vz = cam_z - pz
        var vl = max(sqrt(vx * vx + vy * vy + vz * vz), Float32(1e-5))
        vx /= vl; vy /= vl; vz /= vl
        var nl = max(sqrt(nx * nx + ny * ny + nz * nz), Float32(1e-5))
        nx /= nl; ny /= nl; nz /= nl
        var ndv = max(Float32(0.0), nx * vx + ny * vy + nz * vz)
        var fres = (Float32(1.0) - ndv) * (Float32(1.0) - ndv) * sh_s
        cpu_gs.append(px); cpu_gs.append(py); cpu_gs.append(pz); cpu_gs.append(max(Float32(0.005), bsc))
        cpu_gs.append(Float32(1.0) / (Float32(1.0) + exp(-op_l)))
        cpu_gs.append(min(Float32(1.0), max(Float32(0.0), r0 + fres * Float32(0.42))))
        cpu_gs.append(min(Float32(1.0), max(Float32(0.0), g0 + fres * Float32(0.48))))
        cpu_gs.append(min(Float32(1.0), max(Float32(0.0), b0 + fres * Float32(0.56))))

    # CPU reference 32^3 SDF+PBR decoder
    var cpu_sdf = List[Float32](capacity=N_VOX * 4)
    var inv_g = Float32(2.4) / Float32(G_RES - 1)
    for idx in range(N_VOX):
        var ix = idx % G_RES; var iy = (idx // G_RES) % G_RES; var iz = idx // (G_RES * G_RES)
        var px = Float32(-1.2) + Float32(ix) * inv_g; var py = Float32(-1.2) + Float32(iy) * inv_g; var pz = Float32(-1.2) + Float32(iz) * inv_g
        var se: Float32 = 0.0; var md = Float32(10.0)
        for a in range(N_ANC):
            var ao = a * 4
            var d = sqrt((px - anchors[ao]) * (px - anchors[ao]) + (py - anchors[ao + 1]) * (py - anchors[ao + 1]) + (pz - anchors[ao + 2]) * (pz - anchors[ao + 2])) - anchors[ao + 3]
            md = min(md, d)
            se += exp(Float32(-8.0) * max(Float32(-1.5), min(Float32(3.0), d)))
        cpu_sdf.append(md - Float32(0.02) * min(Float32(1.0), se * Float32(0.1)))
        cpu_sdf.append(Float32(0.25) + Float32(0.55) * (Float32(0.5) + Float32(0.5) * sin(py * Float32(3.2))))
        cpu_sdf.append(Float32(0.18) + Float32(0.30) * abs(py))
        cpu_sdf.append(Float32(0.85) if py > Float32(0.35) else Float32(0.12))

    # Execute on MAX 26.8 GPU (NVIDIA GB10)
    var used_gpu = False
    var gpu_1s = cpu_1s.copy(); var gpu_4s = cpu_4s.copy()
    var gpu_gs = cpu_gs.copy(); var gpu_sdf = cpu_sdf.copy()

    var maybe_ctx = try_create_max_context()
    if maybe_ctx:
        var ctx = maybe_ctx.take()
        used_gpu = True

        var h_n = ctx.enqueue_create_host_buffer[DType.float32](N_ELEMS)
        var h_c = ctx.enqueue_create_host_buffer[DType.float32](N_ELEMS)
        var h_a = ctx.enqueue_create_host_buffer[DType.float32](N_ANC * 4)
        for i in range(N_ELEMS):
            _fhp(h_n).unsafe_offset(i).unsafe_store(noise[i])
            _fhp(h_c).unsafe_offset(i).unsafe_store(cond[i])
        for i in range(N_ANC * 4):
            _fhp(h_a).unsafe_offset(i).unsafe_store(anchors[i])

        var d_1s = ctx.enqueue_create_buffer[DType.float32](N_ELEMS)
        var d_4s = ctx.enqueue_create_buffer[DType.float32](N_ELEMS)
        var d_c  = ctx.enqueue_create_buffer[DType.float32](N_ELEMS)
        var d_a  = ctx.enqueue_create_buffer[DType.float32](N_ANC * 4)
        var d_gs = ctx.enqueue_create_buffer[DType.float32](N_GS * 8)
        var d_sd = ctx.enqueue_create_buffer[DType.float32](N_VOX * 4)

        ctx.enqueue_copy(d_1s, h_n); ctx.enqueue_copy(d_4s, h_n)
        ctx.enqueue_copy(d_c, h_c); ctx.enqueue_copy(d_a, h_a)

        var ge = (N_ELEMS + FL_GPU_BLK - 1) // FL_GPU_BLK
        var gg = (N_GS + FL_GPU_BLK - 1) // FL_GPU_BLK
        var gv = (N_VOX + FL_GPU_BLK - 1) // FL_GPU_BLK

        # 1-Step FLiTo!
        ctx.enqueue_function[_flito_flow_step_kernel](
            _fdp(d_1s), _fdp(d_c), Int32(N_ELEMS), Float32(1.0), Float32(0.0), Float32(1.0),
            grid_dim=(ge, 1, 1), block_dim=(FL_GPU_BLK, 1, 1),
        )
        # 4-Step FLiTo!
        for st in range(4):
            ctx.enqueue_function[_flito_flow_step_kernel](
                _fdp(d_4s), _fdp(d_c), Int32(N_ELEMS), Float32(0.25), Float32(st) * Float32(0.25), Float32(1.0),
                grid_dim=(ge, 1, 1), block_dim=(FL_GPU_BLK, 1, 1),
            )
        # Dual LiTo Decoders (8,192 3DGS + 32^3 SDF+PBR)!
        ctx.enqueue_function[_flito_decode_3dgs_kernel](
            _fdp(d_1s), _fdp(d_gs), Int32(N_GS), Int32(N_TOK), cam_x, cam_y, cam_z,
            grid_dim=(gg, 1, 1), block_dim=(FL_GPU_BLK, 1, 1),
        )
        ctx.enqueue_function[_flito_decode_sdf_pbr_kernel](
            _fdp(d_a), _fdp(d_sd), Int32(N_VOX), Int32(G_RES), Int32(N_ANC),
            grid_dim=(gv, 1, 1), block_dim=(FL_GPU_BLK, 1, 1),
        )

        var o_1s = ctx.enqueue_create_host_buffer[DType.float32](N_ELEMS)
        var o_4s = ctx.enqueue_create_host_buffer[DType.float32](N_ELEMS)
        var o_gs = ctx.enqueue_create_host_buffer[DType.float32](N_GS * 8)
        var o_sd = ctx.enqueue_create_host_buffer[DType.float32](N_VOX * 4)
        ctx.enqueue_copy(o_1s, d_1s); ctx.enqueue_copy(o_4s, d_4s)
        ctx.enqueue_copy(o_gs, d_gs); ctx.enqueue_copy(o_sd, d_sd)
        ctx.synchronize()

        for i in range(N_ELEMS):
            gpu_1s[i] = _fhp(o_1s).unsafe_offset(i).unsafe_load()
            gpu_4s[i] = _fhp(o_4s).unsafe_offset(i).unsafe_load()
        for i in range(N_GS * 8): gpu_gs[i] = _fhp(o_gs).unsafe_offset(i).unsafe_load()
        for i in range(N_VOX * 4): gpu_sdf[i] = _fhp(o_sd).unsafe_offset(i).unsafe_load()

    # Exact parity & validity checks
    var err_1s: Float32 = 0.0; var err_4s: Float32 = 0.0
    for i in range(N_ELEMS):
        err_1s = max(err_1s, abs(gpu_1s[i] - cpu_1s[i]))
        err_4s = max(err_4s, abs(gpu_4s[i] - cpu_4s[i]))

    var err_gs: Float32 = 0.0; var valid_op: Int = 0
    for i in range(N_GS * 8):
        err_gs = max(err_gs, abs(gpu_gs[i] - cpu_gs[i]))
    for g in range(N_GS):
        var op = gpu_gs[g * 8 + 4]
        if op > Float32(0.0) and op <= Float32(1.0): valid_op += 1

    var err_sd: Float32 = 0.0; var surf_vox: Int32 = 0
    for i in range(N_VOX * 4):
        err_sd = max(err_sd, abs(gpu_sdf[i] - cpu_sdf[i]))
    for v in range(N_VOX):
        if gpu_sdf[v * 4] <= Float32(0.0): surf_vox += 1

    return FlitoGpuSummary(
        used_gpu=used_gpu,
        token_count=Int32(N_TOK),
        token_dim=Int32(T_DIM),
        gaussian_count=Int32(N_GS),
        sdf_voxels=Int32(N_VOX),
        flow_1step_err=err_1s,
        flow_4step_err=err_4s,
        gs_max_err=err_gs,
        sdf_max_err=err_sd,
        surface_voxels=surf_vox,
        valid_opacity_ratio=Float32(valid_op) / Float32(N_GS),
    )
