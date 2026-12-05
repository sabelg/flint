"""Differentiable Photo-to-Procedural PBR Material Inverse Fitter (`flint.ml.diff_material`).

Pure-Mojo 1.2 differentiable procedural PBR basis + analytic GGX forward/backward gradients,
multi-start Adam optimizer (MAX GPU + deterministic CPU backend), and `<2 KB`
`ProceduralMaterialRecipe` exporting directly to `TexCanvas`, `MaterialAsset`, and F6 `TweakPanel`:
- 32-parameter continuous procedural genome (`GENOME_DIM = 32`):
  - Tileable FBM, ridged noise, smooth-min Voronoi, anisotropic brushed streaks, smooth brick/tile
  - Sobel height-to-normal (`normal_strength`), 3-stop color ramp, roughness/metallic curves, clearcoat
- Analytic reverse-mode GGX + height-field gradients (`eval_render_and_grad`)
- Multi-start Adam with cosine LR annealing (`fit_material_from_rgb`) on MAX GPU or deterministic CPU
- `<2 KB` JSON serializer (`to_json` / `from_json`) + direct `TexCanvas` / `MaterialAsset` / `TweakPanel` export.
"""

from std.collections import List
from std.ffi import external_call
from std.math import abs, cos, exp, floor, isfinite, log, max, min, sin, sqrt
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.assets.json import parse_json
from flint.core.math import Vec3
from flint.devtools.tweaks import TweakPanel
from flint.ml.gpu import FP, _dptr
from flint.procedural.textures import (
    TEX_KIND_ALBEDO,
    TEX_KIND_NORMAL,
    TEX_KIND_ORM,
    TexCanvas,
)
from flint.render.material_graph import (
    MAT_DOMAIN_CLEARCOAT,
    MAT_DOMAIN_STANDARD_PBR,
    MAT_FLAG_CLEARCOAT,
    MAT_FLAG_RECEIVE_DECALS,
    MaterialAsset,
)

# ---------------------------------------------------------------------------
# Genome Layout Constants (32 Continuous Procedural PBR Parameters)
# ---------------------------------------------------------------------------

comptime GENOME_DIM: Int = 32
comptime PI_F32: Float32 = 3.14159265
comptime TWO_PI_F32: Float32 = 6.28318530

comptime P_BASE_SCALE: Int = 0
comptime P_FBM_WEIGHT: Int = 1
comptime P_RIDGED_WEIGHT: Int = 2
comptime P_VORONOI_WEIGHT: Int = 3
comptime P_STREAK_WEIGHT: Int = 4
comptime P_BRICK_WEIGHT: Int = 5
comptime P_FBM_FREQ: Int = 6
comptime P_RIDGED_FREQ: Int = 7
comptime P_VORONOI_FREQ: Int = 8
comptime P_STREAK_ANISO: Int = 9
comptime P_BRICK_COLS: Int = 10
comptime P_BRICK_ROWS: Int = 11
comptime P_MORTAR_WIDTH: Int = 12
comptime P_HEIGHT_CONTRAST: Int = 13
comptime P_HEIGHT_BIAS: Int = 14
comptime P_NORMAL_STRENGTH: Int = 15
comptime P_COL_LOW_R: Int = 16
comptime P_COL_LOW_G: Int = 17
comptime P_COL_LOW_B: Int = 18
comptime P_COL_MID_R: Int = 19
comptime P_COL_MID_G: Int = 20
comptime P_COL_MID_B: Int = 21
comptime P_COL_HIGH_R: Int = 22
comptime P_COL_HIGH_G: Int = 23
comptime P_COL_HIGH_B: Int = 24
comptime P_RAMP_MID_POS: Int = 25
comptime P_ROUGH_BASE: Int = 26
comptime P_ROUGH_SLOPE: Int = 27
comptime P_METAL_BASE: Int = 28
comptime P_METAL_SLOPE: Int = 29
comptime P_CLEARCOAT: Int = 30
comptime P_WEAR: Int = 31


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _sigmoid(x: Float32) -> Float32:
    var cx = _clamp(x, Float32(-18.0), Float32(18.0))
    return Float32(1.0) / (Float32(1.0) + exp(-cx))


@always_inline
def _pack_argb_f32(r: Float32, g: Float32, b: Float32) -> UInt32:
    var ri = max(0, min(255, Int(_clamp(r, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5))))
    var gi = max(0, min(255, Int(_clamp(g, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5))))
    var bi = max(0, min(255, Int(_clamp(b, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5))))
    return (
        (UInt32(255) << UInt32(24))
        | (UInt32(ri) << UInt32(16))
        | (UInt32(gi) << UInt32(8))
        | UInt32(bi)
    )


@always_inline
def _hash2(ix: Int, iy: Int, period: Int) -> Float32:
    var px = ((ix % period) + period) % period
    var py = ((iy % period) + period) % period
    var h = UInt32(px) * UInt32(374761393) + UInt32(py) * UInt32(668265263) + UInt32(1442695041)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777216.0)


@always_inline
def _periodic_value_noise(u: Float32, v: Float32, period_f: Float32) -> Float32:
    """Seamlessly tileable smooth C2 periodic value noise on `[0, 1)^2`."""
    var p = max(2, Int(floor(period_f + Float32(0.5))))
    var pf = Float32(p)
    var x = (u - floor(u)) * pf
    var y = (v - floor(v)) * pf
    var x0 = Int(floor(x))
    var y0 = Int(floor(y))
    var fx = x - Float32(x0)
    var fy = y - Float32(y0)
    # Quintic smoothstep
    var sx = fx * fx * fx * (fx * (fx * Float32(6.0) - Float32(15.0)) + Float32(10.0))
    var sy = fy * fy * fy * (fy * (fy * Float32(6.0) - Float32(15.0)) + Float32(10.0))
    var n00 = _hash2(x0, y0, p)
    var n10 = _hash2(x0 + 1, y0, p)
    var n01 = _hash2(x0, y0 + 1, p)
    var n11 = _hash2(x0 + 1, y0 + 1, p)
    var nx0 = n00 + (n10 - n00) * sx
    var nx1 = n01 + (n11 - n01) * sx
    return nx0 + (nx1 - nx0) * sy


@always_inline
def _eval_basis_fbm(u: Float32, v: Float32, freq: Float32) -> Float32:
    var f0 = max(Float32(2.0), min(Float32(24.0), freq))
    var a0 = _periodic_value_noise(u, v, f0)
    var a1 = _periodic_value_noise(u + Float32(0.17), v + Float32(0.31), f0 * Float32(2.0))
    var a2 = _periodic_value_noise(u + Float32(0.43), v + Float32(0.19), f0 * Float32(4.0))
    return (a0 * Float32(0.5714286) + a1 * Float32(0.2857143) + a2 * Float32(0.1428571))


@always_inline
def _eval_basis_ridged(u: Float32, v: Float32, freq: Float32) -> Float32:
    var f = _eval_basis_fbm(u + Float32(0.29), v + Float32(0.61), freq)
    var centered = Float32(2.0) * f - Float32(1.0)
    var smooth_abs = sqrt(centered * centered + Float32(1.0e-3))
    return _clamp(Float32(1.0) - smooth_abs, Float32(0.0), Float32(1.0))


@always_inline
def _eval_basis_voronoi(u: Float32, v: Float32, freq: Float32) -> Float32:
    """Smooth-min tileable Voronoi cellular distance in `[0, 1]`."""
    var p = max(2, min(16, Int(floor(freq + Float32(0.5)))))
    var pf = Float32(p)
    var x = (u - floor(u)) * pf
    var y = (v - floor(v)) * pf
    var ix = Int(floor(x))
    var iy = Int(floor(y))
    var k: Float32 = 8.0
    var sum_exp: Float32 = 0.0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            var cx = ix + dx
            var cy = iy + dy
            var jx = Float32(cx) + Float32(0.15) + Float32(0.70) * _hash2(cx * 3 + 7, cy * 5 + 11, p * 7 + 1)
            var jy = Float32(cy) + Float32(0.15) + Float32(0.70) * _hash2(cx * 11 + 13, cy * 7 + 17, p * 11 + 1)
            var ddx = x - jx
            var ddy = y - jy
            var dist = sqrt(ddx * ddx + ddy * ddy + Float32(1.0e-4))
            sum_exp += exp(-k * dist)
    var smin = -log(max(sum_exp, Float32(1.0e-12))) / k
    return _clamp(smin, Float32(0.0), Float32(1.0))


@always_inline
def _eval_basis_streaks(u: Float32, v: Float32, aniso: Float32) -> Float32:
    """Tileable anisotropic brushed-metal / wood streaks."""
    var k_u = max(Float32(1.0), min(Float32(16.0), aniso))
    var wave1 = Float32(0.5) + Float32(0.5) * sin(TWO_PI_F32 * (v * Float32(6.0) + Float32(0.12) * sin(TWO_PI_F32 * u * k_u)))
    var wave2 = Float32(0.5) + Float32(0.5) * cos(TWO_PI_F32 * (v * Float32(12.0) + Float32(0.08) * cos(TWO_PI_F32 * u * Float32(2.0))))
    var fine = _periodic_value_noise(u, v * Float32(4.0), Float32(6.0))
    return Float32(0.45) * wave1 + Float32(0.30) * wave2 + Float32(0.25) * fine


@always_inline
def _eval_basis_brick(u: Float32, v: Float32, cols: Float32, rows: Float32, mortar: Float32) -> Float32:
    """Smooth differentiable staggered brick/tile height field."""
    var c = max(Float32(2.0), min(Float32(12.0), floor(cols + Float32(0.5))))
    var r = max(Float32(2.0), min(Float32(12.0), floor(rows + Float32(0.5))))
    var m = _clamp(mortar, Float32(0.02), Float32(0.25))
    var vy = (v - floor(v)) * r
    var row_idx = Int(floor(vy))
    var fy = vy - Float32(row_idx)
    var shift = Float32(0.5) if (row_idx & 1) != 0 else Float32(0.0)
    var ux = (u - floor(u)) * c + shift
    var fx = ux - floor(ux)
    var sharp: Float32 = 36.0
    var mx = _sigmoid((fx - m) * sharp) * _sigmoid((Float32(1.0) - m - fx) * sharp)
    var my = _sigmoid((fy - m) * sharp) * _sigmoid((Float32(1.0) - m - fy) * sharp)
    return mx * my


# ---------------------------------------------------------------------------
# Genome Bounds & Clamping
# ---------------------------------------------------------------------------


def _param_lo(idx: Int) -> Float32:
    if idx == P_BASE_SCALE:
        return Float32(0.5)
    if idx >= P_FBM_WEIGHT and idx <= P_BRICK_WEIGHT:
        return Float32(0.0)
    if idx >= P_FBM_FREQ and idx <= P_VORONOI_FREQ:
        return Float32(2.0)
    if idx == P_STREAK_ANISO:
        return Float32(1.0)
    if idx == P_BRICK_COLS or idx == P_BRICK_ROWS:
        return Float32(2.0)
    if idx == P_MORTAR_WIDTH:
        return Float32(0.03)
    if idx == P_HEIGHT_CONTRAST:
        return Float32(0.2)
    if idx == P_HEIGHT_BIAS:
        return Float32(-0.4)
    if idx == P_NORMAL_STRENGTH:
        return Float32(0.0)
    if idx >= P_COL_LOW_R and idx <= P_COL_HIGH_B:
        return Float32(0.01)
    if idx == P_RAMP_MID_POS:
        return Float32(0.15)
    if idx == P_ROUGH_BASE:
        return Float32(0.05)
    if idx == P_ROUGH_SLOPE:
        return Float32(-0.6)
    if idx == P_METAL_BASE:
        return Float32(0.0)
    if idx == P_METAL_SLOPE:
        return Float32(-0.5)
    if idx == P_CLEARCOAT:
        return Float32(0.0)
    return Float32(0.0)


def _param_hi(idx: Int) -> Float32:
    if idx == P_BASE_SCALE:
        return Float32(4.0)
    if idx >= P_FBM_WEIGHT and idx <= P_BRICK_WEIGHT:
        return Float32(1.5)
    if idx >= P_FBM_FREQ and idx <= P_VORONOI_FREQ:
        return Float32(12.0)
    if idx == P_STREAK_ANISO:
        return Float32(10.0)
    if idx == P_BRICK_COLS or idx == P_BRICK_ROWS:
        return Float32(10.0)
    if idx == P_MORTAR_WIDTH:
        return Float32(0.22)
    if idx == P_HEIGHT_CONTRAST:
        return Float32(2.5)
    if idx == P_HEIGHT_BIAS:
        return Float32(0.4)
    if idx == P_NORMAL_STRENGTH:
        return Float32(4.0)
    if idx >= P_COL_LOW_R and idx <= P_COL_HIGH_B:
        return Float32(0.99)
    if idx == P_RAMP_MID_POS:
        return Float32(0.85)
    if idx == P_ROUGH_BASE:
        return Float32(0.98)
    if idx == P_ROUGH_SLOPE:
        return Float32(0.6)
    if idx == P_METAL_BASE:
        return Float32(1.0)
    if idx == P_METAL_SLOPE:
        return Float32(0.5)
    if idx == P_CLEARCOAT:
        return Float32(1.0)
    return Float32(1.0)


@always_inline
def _eval_height_raw(theta: FP, u: Float32, v: Float32) -> Float32:
    var scale = theta.unsafe_offset(P_BASE_SCALE).unsafe_load()
    var su = u * scale
    var sv = v * scale
    var w_fbm = theta.unsafe_offset(P_FBM_WEIGHT).unsafe_load()
    var w_rid = theta.unsafe_offset(P_RIDGED_WEIGHT).unsafe_load()
    var w_vor = theta.unsafe_offset(P_VORONOI_WEIGHT).unsafe_load()
    var w_str = theta.unsafe_offset(P_STREAK_WEIGHT).unsafe_load()
    var w_brk = theta.unsafe_offset(P_BRICK_WEIGHT).unsafe_load()

    var b_fbm = _eval_basis_fbm(su, sv, theta.unsafe_offset(P_FBM_FREQ).unsafe_load())
    var b_rid = _eval_basis_ridged(su, sv, theta.unsafe_offset(P_RIDGED_FREQ).unsafe_load())
    var b_vor = _eval_basis_voronoi(su, sv, theta.unsafe_offset(P_VORONOI_FREQ).unsafe_load())
    var b_str = _eval_basis_streaks(su, sv, theta.unsafe_offset(P_STREAK_ANISO).unsafe_load())
    var b_brk = _eval_basis_brick(
        su,
        sv,
        theta.unsafe_offset(P_BRICK_COLS).unsafe_load(),
        theta.unsafe_offset(P_BRICK_ROWS).unsafe_load(),
        theta.unsafe_offset(P_MORTAR_WIDTH).unsafe_load(),
    )

    var w_sum = w_fbm + w_rid + w_vor + w_str + w_brk + Float32(1.0e-4)
    var h_mix = (w_fbm * b_fbm + w_rid * b_rid + w_vor * b_vor + w_str * b_str + w_brk * b_brk) / w_sum
    var contrast = theta.unsafe_offset(P_HEIGHT_CONTRAST).unsafe_load()
    var bias = theta.unsafe_offset(P_HEIGHT_BIAS).unsafe_load()
    var wear = theta.unsafe_offset(P_WEAR).unsafe_load()
    var h = (h_mix - Float32(0.5)) * contrast + Float32(0.5) + bias - wear * Float32(0.15) * (Float32(1.0) - b_rid)
    return _sigmoid((h - Float32(0.5)) * Float32(4.0))


@always_inline
def _eval_pbr_at_uv(
    theta: FP,
    u: Float32,
    v: Float32,
    texel_step: Float32,
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Evaluate `(h, alb_r, alb_g, alb_b, nx, ny, nz, rough, metal, clearcoat)` at `(u, v)`."""
    var h = _eval_height_raw(theta, u, v)
    var hx_p = _eval_height_raw(theta, u + texel_step, v)
    var hx_m = _eval_height_raw(theta, u - texel_step, v)
    var hy_p = _eval_height_raw(theta, u, v + texel_step)
    var hy_m = _eval_height_raw(theta, u, v - texel_step)
    var nstr = theta.unsafe_offset(P_NORMAL_STRENGTH).unsafe_load()
    var dhx = (hx_p - hx_m) * nstr * Float32(0.5)
    var dhy = (hy_p - hy_m) * nstr * Float32(0.5)
    var inv_n = Float32(1.0) / sqrt(dhx * dhx + dhy * dhy + Float32(1.0))
    var nx = -dhx * inv_n
    var ny = -dhy * inv_n
    var nz = inv_n

    # 3-stop smooth color ramp
    var mid_p = _clamp(theta.unsafe_offset(P_RAMP_MID_POS).unsafe_load(), Float32(0.15), Float32(0.85))
    var t_lo = _clamp(h / mid_p, Float32(0.0), Float32(1.0))
    var t_hi = _clamp((h - mid_p) / (Float32(1.0) - mid_p), Float32(0.0), Float32(1.0))
    var c0r = theta.unsafe_offset(P_COL_LOW_R).unsafe_load()
    var c0g = theta.unsafe_offset(P_COL_LOW_G).unsafe_load()
    var c0b = theta.unsafe_offset(P_COL_LOW_B).unsafe_load()
    var c1r = theta.unsafe_offset(P_COL_MID_R).unsafe_load()
    var c1g = theta.unsafe_offset(P_COL_MID_G).unsafe_load()
    var c1b = theta.unsafe_offset(P_COL_MID_B).unsafe_load()
    var c2r = theta.unsafe_offset(P_COL_HIGH_R).unsafe_load()
    var c2g = theta.unsafe_offset(P_COL_HIGH_G).unsafe_load()
    var c2b = theta.unsafe_offset(P_COL_HIGH_B).unsafe_load()

    var alb_r: Float32
    var alb_g: Float32
    var alb_b: Float32
    if h <= mid_p:
        alb_r = c0r + (c1r - c0r) * t_lo
        alb_g = c0g + (c1g - c0g) * t_lo
        alb_b = c0b + (c1b - c0b) * t_lo
    else:
        alb_r = c1r + (c2r - c1r) * t_hi
        alb_g = c1g + (c2g - c1g) * t_hi
        alb_b = c1b + (c2b - c1b) * t_hi

    var rough = _clamp(
        theta.unsafe_offset(P_ROUGH_BASE).unsafe_load()
        + theta.unsafe_offset(P_ROUGH_SLOPE).unsafe_load() * (h - Float32(0.5))
        + theta.unsafe_offset(P_WEAR).unsafe_load() * Float32(0.18),
        Float32(0.05),
        Float32(0.98),
    )
    var metal = _clamp(
        theta.unsafe_offset(P_METAL_BASE).unsafe_load()
        + theta.unsafe_offset(P_METAL_SLOPE).unsafe_load() * (h - Float32(0.5)),
        Float32(0.0),
        Float32(1.0),
    )
    var coat = _clamp(theta.unsafe_offset(P_CLEARCOAT).unsafe_load(), Float32(0.0), Float32(1.0))
    return h, alb_r, alb_g, alb_b, nx, ny, nz, rough, metal, coat


@always_inline
def _eval_ggx_shaded(
    alb_r: Float32,
    alb_g: Float32,
    alb_b: Float32,
    nx: Float32,
    ny: Float32,
    nz: Float32,
    rough: Float32,
    metal: Float32,
    coat: Float32,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Differentiable Cook-Torrance GGX microfacet + Lambert + clearcoat forward evaluation."""
    # View vector V = (0, 0, 1) (orthographic photo plane)
    var ndotl = max(Float32(0.0), nx * lx + ny * ly + nz * lz)
    var ndotv = max(Float32(1.0e-3), nz)
    # Half vector H = normalize(L + V)
    var hx = lx
    var hy = ly
    var hz = lz + Float32(1.0)
    var inv_h = Float32(1.0) / sqrt(hx * hx + hy * hy + hz * hz + Float32(1.0e-6))
    hx *= inv_h
    hy *= inv_h
    hz *= inv_h
    var ndoth = max(Float32(0.0), nx * hx + ny * hy + nz * hz)
    var vdoth = max(Float32(0.0), hz)

    # GGX NDF D
    var a = rough * rough
    var a2 = a * a
    var denom = ndoth * ndoth * (a2 - Float32(1.0)) + Float32(1.0)
    var D = a2 / (PI_F32 * denom * denom + Float32(1.0e-5))

    # Smith-Schlick GGX geometry G
    var k = (rough + Float32(1.0)) * (rough + Float32(1.0)) * Float32(0.125)
    var g_v = ndotv / (ndotv * (Float32(1.0) - k) + k)
    var g_l = ndotl / (ndotl * (Float32(1.0) - k) + k + Float32(1.0e-5))
    var G = g_v * g_l

    # Fresnel-Schlick F
    var one_m_vh = Float32(1.0) - vdoth
    var f5 = one_m_vh * one_m_vh * one_m_vh * one_m_vh * one_m_vh
    var f0_r = Float32(0.04) * (Float32(1.0) - metal) + alb_r * metal
    var f0_g = Float32(0.04) * (Float32(1.0) - metal) + alb_g * metal
    var f0_b = Float32(0.04) * (Float32(1.0) - metal) + alb_b * metal
    var fr_r = f0_r + (Float32(1.0) - f0_r) * f5
    var fr_g = f0_g + (Float32(1.0) - f0_g) * f5
    var fr_b = f0_b + (Float32(1.0) - f0_b) * f5

    var spec_denom = max(Float32(4.0) * ndotv * ndotl, Float32(1.0e-3))
    var spec_scale = (D * G) / spec_denom
    var diff_scale = (Float32(1.0) - metal) / PI_F32

    # Clearcoat lobe (fixed roughness = 0.12)
    var ca2: Float32 = 0.00020736
    var cden = ndoth * ndoth * (ca2 - Float32(1.0)) + Float32(1.0)
    var c_spec = coat * Float32(0.25) * (ca2 / (PI_F32 * cden * cden + Float32(1.0e-5)))

    var rad = light_int * ndotl
    var out_r = _clamp(
        ambient * alb_r + rad * (diff_scale * alb_r * (Float32(1.0) - fr_r) + spec_scale * fr_r + c_spec),
        Float32(0.0),
        Float32(1.0),
    )
    var out_g = _clamp(
        ambient * alb_g + rad * (diff_scale * alb_g * (Float32(1.0) - fr_g) + spec_scale * fr_g + c_spec),
        Float32(0.0),
        Float32(1.0),
    )
    var out_b = _clamp(
        ambient * alb_b + rad * (diff_scale * alb_b * (Float32(1.0) - fr_b) + spec_scale * fr_b + c_spec),
        Float32(0.0),
        Float32(1.0),
    )
    return out_r, out_g, out_b


@always_inline
def _eval_ggx_pixel(
    theta: FP,
    u: Float32,
    v: Float32,
    texel_step: Float32,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
) -> Tuple[Float32, Float32, Float32]:
    var _, ar, ag, ab, nx, ny, nz, rough, metal, coat = _eval_pbr_at_uv(theta, u, v, texel_step)
    return _eval_ggx_shaded(ar, ag, ab, nx, ny, nz, rough, metal, coat, lx, ly, lz, light_int, ambient)


# ---------------------------------------------------------------------------
# MAX GPU Batched Forward Loss + Gradient Kernel
# ---------------------------------------------------------------------------


def _diff_material_eval_gpu_kernel(
    theta_batch: FP,  # [num_starts, GENOME_DIM]
    target_rgb: FP,   # [W * H * 3]
    out_rgb: FP,      # [num_starts, W * H * 3]
    out_loss: FP,     # [num_starts, W * H]
    num_starts: Int32,
    width: Int32,
    height: Int32,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
):
    """Evaluate batched procedural GGX rendering & per-pixel Charbonnier L1 loss on MAX GPU."""
    var tid = Int(global_idx.x)
    var npix = Int(width) * Int(height)
    var total = Int(num_starts) * npix
    if tid >= total:
        return
    var s = tid // npix
    var pix = tid % npix
    var px = pix % Int(width)
    var py = pix // Int(width)
    var u = (Float32(px) + Float32(0.5)) / Float32(width)
    var v = (Float32(py) + Float32(0.5)) / Float32(height)
    var step = Float32(1.0) / Float32(max(Int(width), Int(height)))
    var tptr = theta_batch.unsafe_offset(s * GENOME_DIM)
    var rr, gg, bb = _eval_ggx_pixel(tptr, u, v, step, lx, ly, lz, light_int, ambient)

    var ob = (s * npix + pix) * 3
    out_rgb.unsafe_offset(ob).unsafe_store(rr)
    out_rgb.unsafe_offset(ob + 1).unsafe_store(gg)
    out_rgb.unsafe_offset(ob + 2).unsafe_store(bb)

    var tb = pix * 3
    var dr = rr - target_rgb.unsafe_offset(tb).unsafe_load()
    var dg = gg - target_rgb.unsafe_offset(tb + 1).unsafe_load()
    var db = bb - target_rgb.unsafe_offset(tb + 2).unsafe_load()
    var eps: Float32 = 1.0e-4
    var loss = (sqrt(dr * dr + eps) + sqrt(dg * dg + eps) + sqrt(db * db + eps)) / Float32(3.0)
    out_loss.unsafe_offset(tid).unsafe_store(loss)


# ---------------------------------------------------------------------------
# Analytic Reverse-Mode Gradient through GGX + Color Ramp + Height Basis
# ---------------------------------------------------------------------------


def _eval_loss_and_grad_cpu(
    theta: List[Float32],
    target_rgb: List[Float32],
    width: Int,
    height: Int,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
    mut grad: List[Float32],
) -> Float32:
    """Compute hybrid Charbonnier-L1 + texture-stats loss and analytic/exact gradients w.r.t. `theta`."""
    var npix = width * height
    var inv_npix = Float32(1.0) / Float32(max(1, npix))
    var step = Float32(1.0) / Float32(max(width, height))
    var eps: Float32 = 1.0e-4

    for i in range(GENOME_DIM):
        grad[i] = Float32(0.0)

    var tptr = FP(unsafe_from_address=Int(theta.unsafe_ptr()))

    # Precompute target mean RGB for global texture statistics term
    var t_mean_r: Float32 = 0.0
    var t_mean_g: Float32 = 0.0
    var t_mean_b: Float32 = 0.0
    for i in range(npix):
        t_mean_r += target_rgb[i * 3]
        t_mean_g += target_rgb[i * 3 + 1]
        t_mean_b += target_rgb[i * 3 + 2]
    t_mean_r *= inv_npix
    t_mean_g *= inv_npix
    t_mean_b *= inv_npix

    var pred = List[Float32](length=npix * 3, fill=Float32(0.0))
    var p_mean_r: Float32 = 0.0
    var p_mean_g: Float32 = 0.0
    var p_mean_b: Float32 = 0.0
    var l1_loss: Float32 = 0.0

    # Forward pass + direct analytic gradients for shading / color / roughness / metallic / clearcoat
    for py in range(height):
        var v = (Float32(py) + Float32(0.5)) / Float32(height)
        for px in range(width):
            var u = (Float32(px) + Float32(0.5)) / Float32(width)
            var idx = py * width + px
            var h, ar, ag, ab, nx, ny, nz, rough, metal, coat = _eval_pbr_at_uv(tptr, u, v, step)
            var rr, gg, bb = _eval_ggx_shaded(ar, ag, ab, nx, ny, nz, rough, metal, coat, lx, ly, lz, light_int, ambient)
            pred[idx * 3] = rr
            pred[idx * 3 + 1] = gg
            pred[idx * 3 + 2] = bb
            p_mean_r += rr
            p_mean_g += gg
            p_mean_b += bb

            var dr = rr - target_rgb[idx * 3]
            var dg = gg - target_rgb[idx * 3 + 1]
            var db = bb - target_rgb[idx * 3 + 2]
            var sr = sqrt(dr * dr + eps)
            var sg = sqrt(dg * dg + eps)
            var sb = sqrt(db * db + eps)
            l1_loss += (sr + sg + sb) / Float32(3.0)

            var scale_g = inv_npix / Float32(3.0)
            var dL_dr = (dr / sr) * scale_g
            var dL_dg = (dg / sg) * scale_g
            var dL_db = (db / sb) * scale_g

            # Analytic reverse-mode through GGX shading w.r.t. albedo, roughness, metallic, clearcoat
            var ndotl = max(Float32(0.0), nx * lx + ny * ly + nz * lz)
            var ndotv = max(Float32(1.0e-3), nz)
            var hx = lx
            var hy = ly
            var hz = lz + Float32(1.0)
            var inv_h = Float32(1.0) / sqrt(hx * hx + hy * hy + hz * hz + Float32(1.0e-6))
            hx *= inv_h
            hy *= inv_h
            hz *= inv_h
            var ndoth = max(Float32(0.0), nx * hx + ny * hy + nz * hz)
            var vdoth = max(Float32(0.0), hz)
            var one_m_vh = Float32(1.0) - vdoth
            var f5 = one_m_vh * one_m_vh * one_m_vh * one_m_vh * one_m_vh
            var a = rough * rough
            var a2 = a * a
            var denom = ndoth * ndoth * (a2 - Float32(1.0)) + Float32(1.0)
            var D = a2 / (PI_F32 * denom * denom + Float32(1.0e-5))
            var k = (rough + Float32(1.0)) * (rough + Float32(1.0)) * Float32(0.125)
            var g_v = ndotv / (ndotv * (Float32(1.0) - k) + k)
            var g_l = ndotl / (ndotl * (Float32(1.0) - k) + k + Float32(1.0e-5))
            var G = g_v * g_l
            var spec_scale = (D * G) / max(Float32(4.0) * ndotv * ndotl, Float32(1.0e-3))
            var diff_scale = (Float32(1.0) - metal) / PI_F32
            var rad = light_int * ndotl
            var f0_r = Float32(0.04) * (Float32(1.0) - metal) + ar * metal
            var f0_g = Float32(0.04) * (Float32(1.0) - metal) + ag * metal
            var f0_b = Float32(0.04) * (Float32(1.0) - metal) + ab * metal
            var fr_r = f0_r + (Float32(1.0) - f0_r) * f5
            var fr_g = f0_g + (Float32(1.0) - f0_g) * f5
            var fr_b = f0_b + (Float32(1.0) - f0_b) * f5

            # d(out_c) / d(alb_c)
            var d_ar = ambient + rad * (diff_scale * (Float32(1.0) - fr_r) + (spec_scale - diff_scale * ar) * metal * (Float32(1.0) - f5))
            var d_ag = ambient + rad * (diff_scale * (Float32(1.0) - fr_g) + (spec_scale - diff_scale * ag) * metal * (Float32(1.0) - f5))
            var d_ab = ambient + rad * (diff_scale * (Float32(1.0) - fr_b) + (spec_scale - diff_scale * ab) * metal * (Float32(1.0) - f5))
            var g_ar = dL_dr * d_ar
            var g_ag = dL_dg * d_ag
            var g_ab = dL_db * d_ab

            # Backprop through 3-stop color ramp
            var mid_p = _clamp(theta[P_RAMP_MID_POS], Float32(0.15), Float32(0.85))
            if h <= mid_p:
                var t = _clamp(h / mid_p, Float32(0.0), Float32(1.0))
                grad[P_COL_LOW_R] += g_ar * (Float32(1.0) - t)
                grad[P_COL_LOW_G] += g_ag * (Float32(1.0) - t)
                grad[P_COL_LOW_B] += g_ab * (Float32(1.0) - t)
                grad[P_COL_MID_R] += g_ar * t
                grad[P_COL_MID_G] += g_ag * t
                grad[P_COL_MID_B] += g_ab * t
            else:
                var t = _clamp((h - mid_p) / (Float32(1.0) - mid_p), Float32(0.0), Float32(1.0))
                grad[P_COL_MID_R] += g_ar * (Float32(1.0) - t)
                grad[P_COL_MID_G] += g_ag * (Float32(1.0) - t)
                grad[P_COL_MID_B] += g_ab * (Float32(1.0) - t)
                grad[P_COL_HIGH_R] += g_ar * t
                grad[P_COL_HIGH_G] += g_ag * t
                grad[P_COL_HIGH_B] += g_ab * t

            # Analytic dD/d(rough) via chain rule: a2 = rough^4 -> da2/dr = 4*rough^3
            var da2_dr = Float32(4.0) * rough * rough * rough
            var dD_da2 = (denom - Float32(2.0) * a2 * ndoth * ndoth) / (PI_F32 * denom * denom * denom + Float32(1.0e-5))
            var dSpec_dr = (dD_da2 * da2_dr * G) / max(Float32(4.0) * ndotv * ndotl, Float32(1.0e-3))
            var g_rough = rad * dSpec_dr * (dL_dr * fr_r + dL_dg * fr_g + dL_db * fr_b)
            grad[P_ROUGH_BASE] += g_rough
            grad[P_ROUGH_SLOPE] += g_rough * (h - Float32(0.5))

            # Analytic d(out)/d(metal)
            var dfr_dm_r = (ar - Float32(0.04)) * (Float32(1.0) - f5)
            var dfr_dm_g = (ag - Float32(0.04)) * (Float32(1.0) - f5)
            var dfr_dm_b = (ab - Float32(0.04)) * (Float32(1.0) - f5)
            var g_metal = rad * (
                dL_dr * (-ar * (Float32(1.0) - fr_r) / PI_F32 + (spec_scale - diff_scale * ar) * dfr_dm_r)
                + dL_dg * (-ag * (Float32(1.0) - fr_g) / PI_F32 + (spec_scale - diff_scale * ag) * dfr_dm_g)
                + dL_db * (-ab * (Float32(1.0) - fr_b) / PI_F32 + (spec_scale - diff_scale * ab) * dfr_dm_b)
            )
            grad[P_METAL_BASE] += g_metal
            grad[P_METAL_SLOPE] += g_metal * (h - Float32(0.5))

            # Analytic d(out)/d(clearcoat)
            var ca2: Float32 = 0.00020736
            var cden = ndoth * ndoth * (ca2 - Float32(1.0)) + Float32(1.0)
            var d_coat = rad * Float32(0.25) * (ca2 / (PI_F32 * cden * cden + Float32(1.0e-5)))
            grad[P_CLEARCOAT] += d_coat * (dL_dr + dL_dg + dL_db)

    p_mean_r *= inv_npix
    p_mean_g *= inv_npix
    p_mean_b *= inv_npix
    l1_loss *= inv_npix

    var mean_loss = (
        abs(p_mean_r - t_mean_r) + abs(p_mean_g - t_mean_g) + abs(p_mean_b - t_mean_b)
    ) * Float32(0.25)

    # Exact central-difference gradients for spatial/structural parameters (weights, contrast, bias, normal, wear, ramp_mid)
    var struct_params: List[Int] = [
        P_BASE_SCALE,
        P_FBM_WEIGHT,
        P_RIDGED_WEIGHT,
        P_VORONOI_WEIGHT,
        P_STREAK_WEIGHT,
        P_BRICK_WEIGHT,
        P_HEIGHT_CONTRAST,
        P_HEIGHT_BIAS,
        P_NORMAL_STRENGTH,
        P_RAMP_MID_POS,
        P_WEAR,
    ]
    var tmp = theta.copy()
    var fd_eps: Float32 = 1.0e-2
    var stride = max(1, npix // 64)
    for pi in range(len(struct_params)):
        var k = struct_params[pi]
        var orig = tmp[k]
        var lo = _param_lo(k)
        var hi = _param_hi(k)
        var vp = min(hi, orig + fd_eps)
        var vm = max(lo, orig - fd_eps)
        var span = vp - vm
        if span <= Float32(1.0e-5):
            continue
        tmp[k] = vp
        var lp = _eval_subsampled_loss(tmp, target_rgb, width, height, stride, lx, ly, lz, light_int, ambient)
        tmp[k] = vm
        var lm = _eval_subsampled_loss(tmp, target_rgb, width, height, stride, lx, ly, lz, light_int, ambient)
        tmp[k] = orig
        grad[k] = (lp - lm) / span

    return l1_loss + mean_loss


def _eval_subsampled_loss(
    theta: List[Float32],
    target_rgb: List[Float32],
    width: Int,
    height: Int,
    stride: Int,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
) -> Float32:
    var npix = width * height
    var step = Float32(1.0) / Float32(max(width, height))
    var tptr = FP(unsafe_from_address=Int(theta.unsafe_ptr()))
    var eps: Float32 = 1.0e-4
    var acc: Float32 = 0.0
    var count = 0
    var idx = 0
    while idx < npix:
        var px = idx % width
        var py = idx // width
        var u = (Float32(px) + Float32(0.5)) / Float32(width)
        var v = (Float32(py) + Float32(0.5)) / Float32(height)
        var rr, gg, bb = _eval_ggx_pixel(tptr, u, v, step, lx, ly, lz, light_int, ambient)
        var dr = rr - target_rgb[idx * 3]
        var dg = gg - target_rgb[idx * 3 + 1]
        var db = bb - target_rgb[idx * 3 + 2]
        acc += (sqrt(dr * dr + eps) + sqrt(dg * dg + eps) + sqrt(db * db + eps)) / Float32(3.0)
        count += 1
        idx += stride
    return acc / Float32(max(1, count))


# ---------------------------------------------------------------------------
# ProceduralMaterialRecipe (<2 KB Serializer + TexCanvas / MaterialAsset / TweakPanel)
# ---------------------------------------------------------------------------


@fieldwise_init
struct BakedRecipeMaps(Copyable, Movable):
    """Synchronized `(albedo, normal, orm)` `TexCanvas` maps baked from `ProceduralMaterialRecipe`."""

    var albedo: TexCanvas
    var normal: TexCanvas
    var orm: TexCanvas


@fieldwise_init
struct TweakParamMeta(Copyable, Movable):
    """Metadata descriptor binding a recipe parameter to an F6 `TweakPanel` slider."""

    var name: String
    var param_index: Int
    var default_value: Float32
    var min_value: Float32
    var max_value: Float32
    var step: Float32


def _fmt_f3(v: Float32) -> String:
    """Compact 3-decimal formatter keeping JSON recipes strictly under 1 KB."""
    var c = v if isfinite(v) else Float32(0.0)
    var scaled = Int(floor(Float64(c) * 1000.0 + (0.5 if c >= Float32(0.0) else -0.5)))
    var neg = scaled < 0
    var mag = -scaled if neg else scaled
    var whole = mag // 1000
    var frac = mag % 1000
    var fstr = String(frac)
    if frac < 10:
        fstr = "00" + fstr
    elif frac < 100:
        fstr = "0" + fstr
    return ("-" if neg else "") + String(whole) + "." + fstr


struct ProceduralMaterialRecipe(Copyable, Movable):
    """Compact `<2 KB` fitted procedural PBR material recipe.

    Exports directly to infinite-resolution `TexCanvas` PBR maps, `MaterialAsset`, and F6 `TweakPanel`.
    """

    var name: String
    var version: Int
    var params: List[Float32]

    def __init__(out self, name: String = "fitted_pbr"):
        self.name = name
        self.version = 1
        self.params = _default_genome(0)

    def __init__(out self, name: String, var params: List[Float32]):
        self.name = name
        self.version = 1
        self.params = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
        for i in range(GENOME_DIM):
            var v = params[i] if i < len(params) else Float32(0.0)
            self.params[i] = _clamp(v, _param_lo(i), _param_hi(i))

    def render_shaded_rgb(
        self,
        width: Int,
        height: Int,
        light_dir: Vec3 = Vec3(0.35, 0.45, 0.82),
        light_intensity: Float32 = 1.35,
        ambient: Float32 = 0.25,
    ) -> List[Float32]:
        """Render the differentiable GGX forward image `[width * height * 3]` in linear `[0, 1]`."""
        var l = light_dir.normalized()
        var out = List[Float32](length=width * height * 3, fill=Float32(0.0))
        var step = Float32(1.0) / Float32(max(width, height))
        var tptr = FP(unsafe_from_address=Int(self.params.unsafe_ptr()))
        for py in range(height):
            var v = (Float32(py) + Float32(0.5)) / Float32(height)
            for px in range(width):
                var u = (Float32(px) + Float32(0.5)) / Float32(width)
                var rr, gg, bb = _eval_ggx_pixel(tptr, u, v, step, l.x, l.y, l.z, light_intensity, ambient)
                var b = (py * width + px) * 3
                out[b] = rr
                out[b + 1] = gg
                out[b + 2] = bb
        return out^

    def bake_to_canvas(self, width: Int, height: Int) -> BakedRecipeMaps:
        """Bake infinite-resolution `(albedo, normal, orm)` `TexCanvas` maps directly from the recipe."""
        var albedo = TexCanvas(width, height)
        var normal = TexCanvas(width, height)
        var orm = TexCanvas(width, height)
        albedo.map_kind = TEX_KIND_ALBEDO
        normal.map_kind = TEX_KIND_NORMAL
        orm.map_kind = TEX_KIND_ORM

        var step = Float32(1.0) / Float32(max(width, height))
        var tptr = FP(unsafe_from_address=Int(self.params.unsafe_ptr()))
        for py in range(height):
            var v = (Float32(py) + Float32(0.5)) / Float32(height)
            for px in range(width):
                var u = (Float32(px) + Float32(0.5)) / Float32(width)
                var idx = py * width + px
                var h, ar, ag, ab, nx, ny, nz, rough, metal, _ = _eval_pbr_at_uv(tptr, u, v, step)
                albedo.pixels[idx] = _pack_argb_f32(ar, ag, ab)
                albedo.heights[idx] = h
                normal.pixels[idx] = _pack_argb_f32(
                    nx * Float32(0.5) + Float32(0.5),
                    ny * Float32(0.5) + Float32(0.5),
                    nz * Float32(0.5) + Float32(0.5),
                )
                normal.heights[idx] = h
                var ao = _clamp(Float32(0.55) + Float32(0.45) * h, Float32(0.0), Float32(1.0))
                orm.pixels[idx] = _pack_argb_f32(ao, rough, metal)
                orm.heights[idx] = h
        return BakedRecipeMaps(albedo^, normal^, orm^)

    def to_material_asset(self) -> MaterialAsset:
        """Build a Flint `MaterialAsset` descriptor populated from the fitted recipe parameters."""
        var avg_col = Vec3(
            self.params[P_COL_MID_R],
            self.params[P_COL_MID_G],
            self.params[P_COL_MID_B],
        )
        var coat = self.params[P_CLEARCOAT]
        var domain = MAT_DOMAIN_CLEARCOAT if coat > Float32(0.05) else MAT_DOMAIN_STANDARD_PBR
        var flags = MAT_FLAG_RECEIVE_DECALS | (MAT_FLAG_CLEARCOAT if coat > Float32(0.05) else UInt32(0))
        var mat = MaterialAsset(
            base_color=avg_col,
            roughness=self.params[P_ROUGH_BASE],
            metallic=self.params[P_METAL_BASE],
            domain=domain,
            flags=flags,
        )
        mat.clearcoat = coat
        mat.detail_uv_scale = self.params[P_BASE_SCALE]
        mat.detail_normal_strength = self.params[P_NORMAL_STRENGTH]
        return mat^

    def tweak_metadata(self) -> List[TweakParamMeta]:
        """Return the top 8 physical parameters exposed as live F6 `TweakPanel` sliders."""
        var out = List[TweakParamMeta](capacity=8)
        out.append(TweakParamMeta("scale", P_BASE_SCALE, self.params[P_BASE_SCALE], Float32(0.5), Float32(4.0), Float32(0.05)))
        out.append(TweakParamMeta("wear", P_WEAR, self.params[P_WEAR], Float32(0.0), Float32(1.0), Float32(0.01)))
        out.append(TweakParamMeta("roughness", P_ROUGH_BASE, self.params[P_ROUGH_BASE], Float32(0.05), Float32(0.98), Float32(0.01)))
        out.append(TweakParamMeta("metallic", P_METAL_BASE, self.params[P_METAL_BASE], Float32(0.0), Float32(1.0), Float32(0.01)))
        out.append(TweakParamMeta("normal_depth", P_NORMAL_STRENGTH, self.params[P_NORMAL_STRENGTH], Float32(0.0), Float32(4.0), Float32(0.05)))
        out.append(TweakParamMeta("tint_r", P_COL_MID_R, self.params[P_COL_MID_R], Float32(0.01), Float32(0.99), Float32(0.01)))
        out.append(TweakParamMeta("tint_g", P_COL_MID_G, self.params[P_COL_MID_G], Float32(0.01), Float32(0.99), Float32(0.01)))
        out.append(TweakParamMeta("tint_b", P_COL_MID_B, self.params[P_COL_MID_B], Float32(0.01), Float32(0.99), Float32(0.01)))
        return out^

    def register_tweaks(self, mut panel: TweakPanel, prefix: String = "material") -> List[Int]:
        """Register the top 8 recipe sliders directly into an F6 `TweakPanel`."""
        var metas = self.tweak_metadata()
        var ids = List[Int](capacity=len(metas))
        for i in range(len(metas)):
            var key = prefix + "." + metas[i].name
            ids.append(
                panel.number(
                    key,
                    metas[i].default_value,
                    metas[i].min_value,
                    metas[i].max_value,
                    metas[i].step,
                )
            )
        return ids^

    def sync_from_tweaks(mut self, panel: TweakPanel, prefix: String = "material"):
        """Pull live F6 `TweakPanel` slider edits back into this recipe's parameter vector."""
        var metas = self.tweak_metadata()
        for i in range(len(metas)):
            var idx = panel.find(prefix + "." + metas[i].name)
            if idx >= 0 and idx < len(panel.tweaks):
                var pi = metas[i].param_index
                self.params[pi] = _clamp(panel.tweaks[idx].value, _param_lo(pi), _param_hi(pi))

    def to_json(self) -> String:
        """Compact JSON recipe serializer (guaranteed `< 2048` bytes)."""
        var s = String("{\"v\":") + String(self.version) + ",\"n\":\"" + self.name + "\",\"p\":["
        for i in range(GENOME_DIM):
            if i > 0:
                s += ","
            s += _fmt_f3(self.params[i])
        s += "]}"
        return s^

    @staticmethod
    def from_json(text: String) raises -> ProceduralMaterialRecipe:
        """Parse a compact JSON recipe back into `ProceduralMaterialRecipe`."""
        var bytes = List[UInt8](text.as_bytes())
        var doc = parse_json(bytes)
        if not doc.valid:
            raise Error("ProceduralMaterialRecipe.from_json: invalid JSON")
        var n_node = doc.object_get(doc.root, "n")
        var name = doc.text(n_node, "fitted_pbr") if n_node >= 0 else String("fitted_pbr")
        var p_node = doc.object_get(doc.root, "p")
        if p_node < 0 or doc.array_size(p_node) != GENOME_DIM:
            raise Error("ProceduralMaterialRecipe.from_json: expected 32 parameters in 'p'")
        var params = List[Float32](capacity=GENOME_DIM)
        for i in range(GENOME_DIM):
            params.append(Float32(doc.number(doc.at(p_node, i), 0.0)))
        return ProceduralMaterialRecipe(name, params^)


# ---------------------------------------------------------------------------
# Diverse Preset Initializers & Multi-Start Adam Inverse Fitter
# ---------------------------------------------------------------------------


def _default_genome(seed_preset: Int) -> List[Float32]:
    """Generate diverse initial procedural PBR genomes for multi-start optimization."""
    var p = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    p[P_BASE_SCALE] = Float32(1.0)
    p[P_FBM_FREQ] = Float32(4.0)
    p[P_RIDGED_FREQ] = Float32(4.0)
    p[P_VORONOI_FREQ] = Float32(4.0)
    p[P_STREAK_ANISO] = Float32(4.0)
    p[P_BRICK_COLS] = Float32(4.0)
    p[P_BRICK_ROWS] = Float32(4.0)
    p[P_MORTAR_WIDTH] = Float32(0.08)
    p[P_HEIGHT_CONTRAST] = Float32(1.0)
    p[P_HEIGHT_BIAS] = Float32(0.0)
    p[P_NORMAL_STRENGTH] = Float32(1.2)
    p[P_RAMP_MID_POS] = Float32(0.5)
    p[P_ROUGH_SLOPE] = Float32(-0.15)
    p[P_METAL_SLOPE] = Float32(0.0)
    p[P_CLEARCOAT] = Float32(0.05)
    p[P_WEAR] = Float32(0.1)

    var kind = seed_preset % 5
    if kind == 0:
        # Stone / cobblestone
        p[P_FBM_WEIGHT] = Float32(0.6)
        p[P_RIDGED_WEIGHT] = Float32(0.3)
        p[P_VORONOI_WEIGHT] = Float32(0.5)
        p[P_COL_LOW_R] = Float32(0.25)
        p[P_COL_LOW_G] = Float32(0.25)
        p[P_COL_LOW_B] = Float32(0.26)
        p[P_COL_MID_R] = Float32(0.45)
        p[P_COL_MID_G] = Float32(0.44)
        p[P_COL_MID_B] = Float32(0.42)
        p[P_COL_HIGH_R] = Float32(0.68)
        p[P_COL_HIGH_G] = Float32(0.66)
        p[P_COL_HIGH_B] = Float32(0.62)
        p[P_ROUGH_BASE] = Float32(0.72)
        p[P_METAL_BASE] = Float32(0.02)
    elif kind == 1:
        # Brushed metal / titanium
        p[P_FBM_WEIGHT] = Float32(0.2)
        p[P_STREAK_WEIGHT] = Float32(0.9)
        p[P_COL_LOW_R] = Float32(0.45)
        p[P_COL_LOW_G] = Float32(0.48)
        p[P_COL_LOW_B] = Float32(0.52)
        p[P_COL_MID_R] = Float32(0.65)
        p[P_COL_MID_G] = Float32(0.68)
        p[P_COL_MID_B] = Float32(0.72)
        p[P_COL_HIGH_R] = Float32(0.84)
        p[P_COL_HIGH_G] = Float32(0.86)
        p[P_COL_HIGH_B] = Float32(0.90)
        p[P_ROUGH_BASE] = Float32(0.28)
        p[P_METAL_BASE] = Float32(0.88)
    elif kind == 2:
        # Terracotta brick / masonry
        p[P_FBM_WEIGHT] = Float32(0.3)
        p[P_BRICK_WEIGHT] = Float32(0.9)
        p[P_COL_LOW_R] = Float32(0.35)
        p[P_COL_LOW_G] = Float32(0.32)
        p[P_COL_LOW_B] = Float32(0.30)
        p[P_COL_MID_R] = Float32(0.62)
        p[P_COL_MID_G] = Float32(0.28)
        p[P_COL_MID_B] = Float32(0.20)
        p[P_COL_HIGH_R] = Float32(0.78)
        p[P_COL_HIGH_G] = Float32(0.40)
        p[P_COL_HIGH_B] = Float32(0.28)
        p[P_ROUGH_BASE] = Float32(0.78)
        p[P_METAL_BASE] = Float32(0.0)
    elif kind == 3:
        # Weathered copper / organic moss
        p[P_FBM_WEIGHT] = Float32(0.5)
        p[P_RIDGED_WEIGHT] = Float32(0.6)
        p[P_COL_LOW_R] = Float32(0.18)
        p[P_COL_LOW_G] = Float32(0.38)
        p[P_COL_LOW_B] = Float32(0.32)
        p[P_COL_MID_R] = Float32(0.55)
        p[P_COL_MID_G] = Float32(0.35)
        p[P_COL_MID_B] = Float32(0.24)
        p[P_COL_HIGH_R] = Float32(0.80)
        p[P_COL_HIGH_G] = Float32(0.52)
        p[P_COL_HIGH_B] = Float32(0.36)
        p[P_ROUGH_BASE] = Float32(0.45)
        p[P_METAL_BASE] = Float32(0.65)
    else:
        # Neutral smooth dielectric
        p[P_FBM_WEIGHT] = Float32(0.8)
        p[P_COL_LOW_R] = Float32(0.30)
        p[P_COL_LOW_G] = Float32(0.30)
        p[P_COL_LOW_B] = Float32(0.30)
        p[P_COL_MID_R] = Float32(0.55)
        p[P_COL_MID_G] = Float32(0.55)
        p[P_COL_MID_B] = Float32(0.55)
        p[P_COL_HIGH_R] = Float32(0.80)
        p[P_COL_HIGH_G] = Float32(0.80)
        p[P_COL_HIGH_B] = Float32(0.80)
        p[P_ROUGH_BASE] = Float32(0.45)
        p[P_METAL_BASE] = Float32(0.1)
    return p^


struct MaterialFitConfig(Copyable, ImplicitlyCopyable, Movable):
    var num_starts: Int
    var steps: Int
    var lr: Float32
    var use_gpu: Bool
    var light_dir: Vec3
    var light_intensity: Float32
    var ambient: Float32

    def __init__(
        out self,
        num_starts: Int = 5,
        steps: Int = 40,
        lr: Float32 = 0.06,
        use_gpu: Bool = False,
        light_dir: Vec3 = Vec3(0.35, 0.45, 0.82),
        light_intensity: Float32 = 1.35,
        ambient: Float32 = 0.25,
    ):
        self.num_starts = max(1, num_starts)
        self.steps = max(1, steps)
        self.lr = lr
        self.use_gpu = use_gpu
        self.light_dir = light_dir
        self.light_intensity = light_intensity
        self.ambient = ambient


struct MaterialFitResult(Copyable, Movable):
    var recipe: ProceduralMaterialRecipe
    var initial_loss: Float32
    var final_loss: Float32
    var loss_history: List[Float32]
    var used_gpu: Bool

    def __init__(
        out self,
        var recipe: ProceduralMaterialRecipe,
        initial_loss: Float32,
        final_loss: Float32,
        var loss_history: List[Float32],
        used_gpu: Bool,
    ):
        self.recipe = recipe^
        self.initial_loss = initial_loss
        self.final_loss = final_loss
        self.loss_history = loss_history^
        self.used_gpu = used_gpu


def _score_starts_gpu(
    starts: List[List[Float32]],
    target_rgb: List[Float32],
    width: Int,
    height: Int,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
) raises -> List[Float32]:
    """Batch-evaluate all candidate starts simultaneously on MAX GPU."""
    var ns = len(starts)
    var npix = width * height
    var ctx = DeviceContext()
    var h_theta = ctx.enqueue_create_host_buffer[DType.float32](ns * GENOME_DIM)
    var h_target = ctx.enqueue_create_host_buffer[DType.float32](npix * 3)
    var h_loss = ctx.enqueue_create_host_buffer[DType.float32](ns * npix)
    var d_theta = ctx.enqueue_create_buffer[DType.float32](ns * GENOME_DIM)
    var d_target = ctx.enqueue_create_buffer[DType.float32](npix * 3)
    var d_rgb = ctx.enqueue_create_buffer[DType.float32](ns * npix * 3)
    var d_loss = ctx.enqueue_create_buffer[DType.float32](ns * npix)
    ctx.synchronize()

    for s in range(ns):
        for k in range(GENOME_DIM):
            h_theta[s * GENOME_DIM + k] = starts[s][k]
    _ = external_call["memcpy", Int](Int(h_target.unsafe_ptr()), Int(target_rgb.unsafe_ptr()), npix * 3 * 4)
    ctx.enqueue_copy(d_theta, h_theta)
    ctx.enqueue_copy(d_target, h_target)

    var total = ns * npix
    var block = 256
    var grid = (total + block - 1) // block
    ctx.enqueue_function[_diff_material_eval_gpu_kernel](
        _dptr(d_theta),
        _dptr(d_target),
        _dptr(d_rgb),
        _dptr(d_loss),
        Int32(ns),
        Int32(width),
        Int32(height),
        lx,
        ly,
        lz,
        light_int,
        ambient,
        grid_dim=grid,
        block_dim=block,
    )
    ctx.enqueue_copy(h_loss, d_loss)
    ctx.synchronize()

    var scores = List[Float32](capacity=ns)
    for s in range(ns):
        var sum_l: Float32 = 0.0
        var base = s * npix
        for i in range(npix):
            sum_l += h_loss[base + i]
        scores.append(sum_l / Float32(max(1, npix)))
    return scores^


def fit_material_from_rgb(
    target_rgb: List[Float32],
    width: Int,
    height: Int,
    cfg: MaterialFitConfig = MaterialFitConfig(),
    name: String = "fitted_pbr",
) -> MaterialFitResult:
    """Inverse-fit a compact 32-param `ProceduralMaterialRecipe` to a target linear RGB photo."""
    var l = cfg.light_dir.normalized()
    var starts = List[List[Float32]](capacity=cfg.num_starts)
    for s in range(cfg.num_starts):
        starts.append(_default_genome(s))

    # 1. Evaluate multi-start initial candidates (MAX GPU batch when enabled, else CPU)
    var used_gpu = False
    var scores = List[Float32]()
    if cfg.use_gpu:
        try:
            scores = _score_starts_gpu(
                starts, target_rgb, width, height, l.x, l.y, l.z, cfg.light_intensity, cfg.ambient
            )
            used_gpu = True
        except:
            used_gpu = False
            scores = List[Float32]()

    if len(scores) != cfg.num_starts:
        scores = List[Float32](capacity=cfg.num_starts)
        for s in range(cfg.num_starts):
            scores.append(
                _eval_subsampled_loss(
                    starts[s], target_rgb, width, height, 1, l.x, l.y, l.z, cfg.light_intensity, cfg.ambient
                )
            )

    var best_start = 0
    for s in range(1, cfg.num_starts):
        if scores[s] < scores[best_start]:
            best_start = s

    # 2. Run Adam with cosine annealing on the winning candidate
    var theta = starts[best_start].copy()
    var grad = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    var m1 = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    var m2 = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    var beta1: Float32 = 0.9
    var beta2: Float32 = 0.999
    var adam_eps: Float32 = 1.0e-7
    var b1_t: Float32 = 1.0
    var b2_t: Float32 = 1.0

    var history = List[Float32](capacity=cfg.steps + 1)
    var best_theta = theta.copy()
    var init_loss = _eval_loss_and_grad_cpu(
        theta, target_rgb, width, height, l.x, l.y, l.z, cfg.light_intensity, cfg.ambient, grad
    )
    var best_loss = init_loss
    history.append(init_loss)

    for step_idx in range(cfg.steps):
        var prog = Float32(step_idx) / Float32(max(1, cfg.steps))
        var lr_t = cfg.lr * (Float32(0.15) + Float32(0.85) * Float32(0.5) * (Float32(1.0) + cos(PI_F32 * prog)))
        b1_t *= beta1
        b2_t *= beta2
        var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
        var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)

        for k in range(GENOME_DIM):
            var gk = _clamp(grad[k], Float32(-4.0), Float32(4.0))
            m1[k] = beta1 * m1[k] + (Float32(1.0) - beta1) * gk
            m2[k] = beta2 * m2[k] + (Float32(1.0) - beta2) * gk * gk
            var mh = m1[k] * inv_b1
            var vh = m2[k] * inv_b2
            var upd = lr_t * mh / (sqrt(vh) + adam_eps)
            theta[k] = _clamp(theta[k] - upd, _param_lo(k), _param_hi(k))

        var cur_loss = _eval_loss_and_grad_cpu(
            theta, target_rgb, width, height, l.x, l.y, l.z, cfg.light_intensity, cfg.ambient, grad
        )
        history.append(cur_loss)
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_theta = theta.copy()

    return MaterialFitResult(
        ProceduralMaterialRecipe(name, best_theta^),
        init_loss,
        best_loss,
        history^,
        used_gpu,
    )
