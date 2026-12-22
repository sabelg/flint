"""Differentiable Photo-to-Procedural PBR Material Inverse Fitter (`flint.ml.diff_material`).

Pure-Mojo 1.2 differentiable procedural PBR basis + full 32-parameter analytic GGX/height
forward/backward kernels, batched multi-start Adam optimizer running end-to-end on a persistent
MAX GPU `DeviceContext` (with deterministic CPU fallback), pure-Mojo PNG/JPEG photo loading, and
`<2 KB` `ProceduralMaterialRecipe` exporting directly to `TexCanvas`, `MaterialAsset`, and F6
`TweakPanel`:
- 32-parameter continuous procedural genome (`GENOME_DIM = 32`), ALL 32 parameters unfrozen and
  smoothly differentiated analytically (including `P_FBM_FREQ`, `P_RIDGED_FREQ`, `P_VORONOI_FREQ`,
  `P_STREAK_ANISO`, `P_BRICK_COLS`, `P_BRICK_ROWS`, `P_MORTAR_WIDTH`, plus full GGX `dD/dr` + `dG/dr`).
- Batched MAX GPU forward + analytic-backward shared-memory reduction (`_diff_material_grad_gpu_kernel`)
  + GPU-resident Adam (`_diff_material_adam_gpu_kernel`) executing all starts simultaneously on a
  shared persistent `DeviceContext`.
- Pure-Mojo PNG & JPEG photo loader (`load_image_rgb_linear`, `fit_material_from_image_file`).
- `<2 KB` JSON serializer (`to_json` / `from_json`) + direct `TexCanvas` / `MaterialAsset` / `TweakPanel`.
"""

from std.collections import List
from std.ffi import external_call
from std.math import abs, cos, exp, floor, isfinite, log, max, min, sin, sqrt
from std.memory import stack_allocation
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.platform.max_context import open_max_context
from max.gpu.memory import AddressSpace
from flint.assets.image import NativeImage, decode_png, linear_to_srgb_u8, srgb_u8_to_linear
from flint.assets.jpeg import decode_jpeg
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.ui.tweaks import TweakPanel
from flint.ml.gpu import FP, _dptr, max_stream_handle
from flint.platform.os import read_bytes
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
comptime _GPU_GRAD_BLOCK: Int = 128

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
def _pack_argb_srgb_f32(r: Float32, g: Float32, b: Float32) -> UInt32:
    """Encode linear [0, 1] RGB albedo into sRGB 8-bit ARGB8888 for `TEX_KIND_ALBEDO` (`srgb=True`) canvases (#085)."""
    var ri = linear_to_srgb_u8(_clamp(r, Float32(0.0), Float32(1.0)))
    var gi = linear_to_srgb_u8(_clamp(g, Float32(0.0), Float32(1.0)))
    var bi = linear_to_srgb_u8(_clamp(b, Float32(0.0), Float32(1.0)))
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
def _periodic_value_noise_int(u: Float32, v: Float32, p: Int) -> Float32:
    """Seamlessly tileable C2 periodic value noise at integer period `p`."""
    var pp = max(2, p)
    var pf = Float32(pp)
    var x = (u - floor(u)) * pf
    var y = (v - floor(v)) * pf
    var x0 = Int(floor(x))
    var y0 = Int(floor(y))
    var fx = x - Float32(x0)
    var fy = y - Float32(y0)
    var sx = fx * fx * fx * (fx * (fx * Float32(6.0) - Float32(15.0)) + Float32(10.0))
    var sy = fy * fy * fy * (fy * (fy * Float32(6.0) - Float32(15.0)) + Float32(10.0))
    var n00 = _hash2(x0, y0, pp)
    var n10 = _hash2(x0 + 1, y0, pp)
    var n01 = _hash2(x0, y0 + 1, pp)
    var n11 = _hash2(x0 + 1, y0 + 1, pp)
    var nx0 = n00 + (n10 - n00) * sx
    var nx1 = n01 + (n11 - n01) * sx
    return nx0 + (nx1 - nx0) * sy


@always_inline
def _periodic_value_noise_val_deriv(u: Float32, v: Float32, period_f: Float32) -> Tuple[Float32, Float32]:
    """Smoothly differentiable tileable periodic value noise returning `(value, d_val / d_period)`."""
    var pf = _clamp(period_f, Float32(2.0), Float32(48.0))
    var p0 = Int(floor(pf))
    var frac = pf - Float32(p0)
    var n0 = _periodic_value_noise_int(u, v, p0)
    var n1 = _periodic_value_noise_int(u, v, p0 + 1)
    return n0 + (n1 - n0) * frac, n1 - n0


@always_inline
def _eval_basis_fbm_wd(u: Float32, v: Float32, freq: Float32) -> Tuple[Float32, Float32]:
    """Differentiable 3-octave tileable FBM returning `(val, d_val / d_freq)`."""
    var f0 = _clamp(freq, Float32(2.0), Float32(12.0))
    var a0, d0 = _periodic_value_noise_val_deriv(u, v, f0)
    var a1, d1 = _periodic_value_noise_val_deriv(u + Float32(0.17), v + Float32(0.31), f0 * Float32(2.0))
    var a2, d2 = _periodic_value_noise_val_deriv(u + Float32(0.43), v + Float32(0.19), f0 * Float32(4.0))
    var val = a0 * Float32(0.5714286) + a1 * Float32(0.2857143) + a2 * Float32(0.1428571)
    var df = d0 * Float32(0.5714286) + d1 * Float32(0.5714286) + d2 * Float32(0.5714284)
    return val, df


@always_inline
def _eval_basis_ridged_wd(u: Float32, v: Float32, freq: Float32) -> Tuple[Float32, Float32]:
    """Differentiable ridged multifractal returning `(val, d_val / d_freq)`."""
    var f, df = _eval_basis_fbm_wd(u + Float32(0.29), v + Float32(0.61), freq)
    var centered = Float32(2.0) * f - Float32(1.0)
    var smooth_abs = sqrt(centered * centered + Float32(1.0e-3))
    var val = _clamp(Float32(1.0) - smooth_abs, Float32(0.0), Float32(1.0))
    var dval_df = -(Float32(2.0) * centered / smooth_abs)
    return val, dval_df * df


@always_inline
def _eval_basis_voronoi_int(u: Float32, v: Float32, p: Int) -> Float32:
    """Smooth-min tileable Voronoi cellular distance at integer frequency `p`."""
    var pp = max(2, min(16, p))
    var pf = Float32(pp)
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
            var jx = Float32(cx) + Float32(0.15) + Float32(0.70) * _hash2(cx * 3 + 7, cy * 5 + 11, pp * 7 + 1)
            var jy = Float32(cy) + Float32(0.15) + Float32(0.70) * _hash2(cx * 11 + 13, cy * 7 + 17, pp * 11 + 1)
            var ddx = x - jx
            var ddy = y - jy
            var dist = sqrt(ddx * ddx + ddy * ddy + Float32(1.0e-4))
            sum_exp += exp(-k * dist)
    var smin = -log(max(sum_exp, Float32(1.0e-12))) / k
    return _clamp(smin, Float32(0.0), Float32(1.0))


@always_inline
def _eval_basis_voronoi_wd(u: Float32, v: Float32, freq: Float32) -> Tuple[Float32, Float32]:
    """Smoothly differentiable tileable Voronoi returning `(val, d_val / d_freq)`."""
    var f = _clamp(freq, Float32(2.0), Float32(12.0))
    var p0 = Int(floor(f))
    var frac = f - Float32(p0)
    var v0 = _eval_basis_voronoi_int(u, v, p0)
    var v1 = _eval_basis_voronoi_int(u, v, p0 + 1)
    return v0 + (v1 - v0) * frac, v1 - v0


@always_inline
def _eval_basis_streaks_wd(u: Float32, v: Float32, aniso: Float32) -> Tuple[Float32, Float32]:
    """Tileable anisotropic brushed-metal / wood streaks returning `(val, d_val / d_aniso)`."""
    var k_u = _clamp(aniso, Float32(1.0), Float32(10.0))
    var inner = TWO_PI_F32 * u * k_u
    var arg1 = TWO_PI_F32 * (v * Float32(6.0) + Float32(0.12) * sin(inner))
    var wave1 = Float32(0.5) + Float32(0.5) * sin(arg1)
    var wave2 = Float32(0.5) + Float32(0.5) * cos(TWO_PI_F32 * (v * Float32(12.0) + Float32(0.08) * cos(TWO_PI_F32 * u * Float32(2.0))))
    var fine = _periodic_value_noise_int(u, v * Float32(4.0), 6)
    var val = Float32(0.45) * wave1 + Float32(0.30) * wave2 + Float32(0.25) * fine
    var d_wave1 = Float32(0.5) * cos(arg1) * TWO_PI_F32 * Float32(0.12) * cos(inner) * TWO_PI_F32 * u
    return val, Float32(0.45) * d_wave1


@always_inline
def _eval_basis_brick_int_wd(
    u: Float32,
    v: Float32,
    c: Int,
    r: Int,
    m: Float32,
) -> Tuple[Float32, Float32]:
    """Differentiable brick cell at integer `(c, r)` returning `(val, d_val / d_mortar)`."""
    var cf = Float32(max(2, min(12, c)))
    var rf = Float32(max(2, min(12, r)))
    var vy = (v - floor(v)) * rf
    var row_idx = Int(floor(vy))
    var fy = vy - Float32(row_idx)
    var shift = Float32(0.5) if (row_idx & 1) != 0 else Float32(0.0)
    var ux = (u - floor(u)) * cf + shift
    var fx = ux - floor(ux)
    var sharp: Float32 = 36.0
    var sx0 = _sigmoid((fx - m) * sharp)
    var sx1 = _sigmoid((Float32(1.0) - m - fx) * sharp)
    var sy0 = _sigmoid((fy - m) * sharp)
    var sy1 = _sigmoid((Float32(1.0) - m - fy) * sharp)
    var mx = sx0 * sx1
    var my = sy0 * sy1
    var dmx_dm = -sharp * (sx0 * (Float32(1.0) - sx0) * sx1 + sx0 * sx1 * (Float32(1.0) - sx1))
    var dmy_dm = -sharp * (sy0 * (Float32(1.0) - sy0) * sy1 + sy0 * sy1 * (Float32(1.0) - sy1))
    return mx * my, dmx_dm * my + mx * dmy_dm


@always_inline
def _eval_basis_brick_wd(
    u: Float32,
    v: Float32,
    cols: Float32,
    rows: Float32,
    mortar: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Smoothly differentiable staggered brick returning `(val, d/d_cols, d/d_rows, d/d_mortar)`."""
    var cf = _clamp(cols, Float32(2.0), Float32(10.0))
    var rf = _clamp(rows, Float32(2.0), Float32(10.0))
    var m = _clamp(mortar, Float32(0.03), Float32(0.22))
    var c0 = Int(floor(cf))
    var r0 = Int(floor(rf))
    var fc = cf - Float32(c0)
    var fr = rf - Float32(r0)
    var b00, dm00 = _eval_basis_brick_int_wd(u, v, c0, r0, m)
    var b10, dm10 = _eval_basis_brick_int_wd(u, v, c0 + 1, r0, m)
    var b01, dm01 = _eval_basis_brick_int_wd(u, v, c0, r0 + 1, m)
    var b11, dm11 = _eval_basis_brick_int_wd(u, v, c0 + 1, r0 + 1, m)
    var b0 = b00 + (b10 - b00) * fc
    var b1 = b01 + (b11 - b01) * fc
    var val = b0 + (b1 - b0) * fr
    var d_cols = (b10 - b00) * (Float32(1.0) - fr) + (b11 - b01) * fr
    var d_rows = b1 - b0
    var dm0 = dm00 + (dm10 - dm00) * fc
    var dm1 = dm01 + (dm11 - dm01) * fc
    var d_mortar = dm0 + (dm1 - dm0) * fr
    return val, d_cols, d_rows, d_mortar


# ---------------------------------------------------------------------------
# Genome Bounds & Clamping
# ---------------------------------------------------------------------------


@always_inline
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


@always_inline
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

    var b_fbm, _ = _eval_basis_fbm_wd(su, sv, theta.unsafe_offset(P_FBM_FREQ).unsafe_load())
    var b_rid, _ = _eval_basis_ridged_wd(su, sv, theta.unsafe_offset(P_RIDGED_FREQ).unsafe_load())
    var b_vor, _ = _eval_basis_voronoi_wd(su, sv, theta.unsafe_offset(P_VORONOI_FREQ).unsafe_load())
    var b_str, _ = _eval_basis_streaks_wd(su, sv, theta.unsafe_offset(P_STREAK_ANISO).unsafe_load())
    var b_brk, _, _, _ = _eval_basis_brick_wd(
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

    var a = rough * rough
    var a2 = a * a
    var denom = ndoth * ndoth * (a2 - Float32(1.0)) + Float32(1.0)
    var D = a2 / (PI_F32 * denom * denom + Float32(1.0e-5))

    var k = (rough + Float32(1.0)) * (rough + Float32(1.0)) * Float32(0.125)
    var g_v = ndotv / (ndotv * (Float32(1.0) - k) + k)
    var g_l = ndotl / (ndotl * (Float32(1.0) - k) + k + Float32(1.0e-5))
    var G = g_v * g_l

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
# Unified Full 32-Parameter Analytic Forward + Reverse-Mode Kernel Body
# (Single source executed identically on MAX GPU and CPU fallback!)
# ---------------------------------------------------------------------------


@always_inline
def _default_studio_sh9(ambient: Float32) -> Tuple[StaticTuple[Float32, 9], StaticTuple[Float32, 9], StaticTuple[Float32, 9]]:
    """Constructs a studio-dome 9-band SH diffuse IBL scaled by `ambient`."""
    # DC band scaled by 1/C0 so flat normal (0,0,1) averages near `ambient`, with subtle sky/ground + key tilt
    var c0 = ambient * Float32(3.5449077)
    var c_sky = ambient * Float32(0.18)
    var c_key = ambient * Float32(0.12)
    var sh_r = StaticTuple[Float32, 9](c0, c_sky * Float32(0.95), c_key, Float32(0.0), Float32(0.0), Float32(0.0), c_sky * Float32(0.15), Float32(0.0), Float32(0.0))
    var sh_g = StaticTuple[Float32, 9](c0, c_sky, c_key * Float32(0.98), Float32(0.0), Float32(0.0), Float32(0.0), c_sky * Float32(0.15), Float32(0.0), Float32(0.0))
    var sh_b = StaticTuple[Float32, 9](c0, c_sky * Float32(1.08), c_key * Float32(0.92), Float32(0.0), Float32(0.0), Float32(0.0), c_sky * Float32(0.18), Float32(0.0), Float32(0.0))
    return sh_r, sh_g, sh_b


@always_inline
def _eval_sh9_ibl_grad_n(
    nx: Float32,
    ny: Float32,
    nz: Float32,
    sh_r: StaticTuple[Float32, 9],
    sh_g: StaticTuple[Float32, 9],
    sh_b: StaticTuple[Float32, 9],
) -> Tuple[Vec3, Vec3, Vec3, Vec3]:
    """Evaluates `eval_sh9_ibl` plus exact analytic partial derivatives `(dI/dnx, dI/dny, dI/dnz)`."""
    var ibl = eval_sh9_ibl(nx, ny, nz, sh_r, sh_g, sh_b)
    comptime C1: Float32 = 0.48860251
    comptime C2: Float32 = 1.09254843
    comptime C3: Float32 = 0.31539157
    comptime C4: Float32 = 0.54627422
    var db3_dx = C1
    var db4_dx = C2 * ny
    var db7_dx = C2 * nz
    var db8_dx = Float32(2.0) * C4 * nx
    var db1_dy = C1
    var db4_dy = C2 * nx
    var db5_dy = C2 * nz
    var db8_dy = Float32(-2.0) * C4 * ny
    var db2_dz = C1
    var db5_dz = C2 * ny
    var db6_dz = Float32(6.0) * C3 * nz
    var db7_dz = C2 * nx
    var mr = Float32(1.0) if ibl.x > Float32(0.0) else Float32(0.0)
    var mg = Float32(1.0) if ibl.y > Float32(0.0) else Float32(0.0)
    var mb = Float32(1.0) if ibl.z > Float32(0.0) else Float32(0.0)
    var d_dx = Vec3(
        mr * (sh_r[3] * db3_dx + sh_r[4] * db4_dx + sh_r[7] * db7_dx + sh_r[8] * db8_dx),
        mg * (sh_g[3] * db3_dx + sh_g[4] * db4_dx + sh_g[7] * db7_dx + sh_g[8] * db8_dx),
        mb * (sh_b[3] * db3_dx + sh_b[4] * db4_dx + sh_b[7] * db7_dx + sh_b[8] * db8_dx),
    )
    var d_dy = Vec3(
        mr * (sh_r[1] * db1_dy + sh_r[4] * db4_dy + sh_r[5] * db5_dy + sh_r[8] * db8_dy),
        mg * (sh_g[1] * db1_dy + sh_g[4] * db4_dy + sh_g[5] * db5_dy + sh_g[8] * db8_dy),
        mb * (sh_b[1] * db1_dy + sh_b[4] * db4_dy + sh_b[5] * db5_dy + sh_b[8] * db8_dy),
    )
    var d_dz = Vec3(
        mr * (sh_r[2] * db2_dz + sh_r[5] * db5_dz + sh_r[6] * db6_dz + sh_r[7] * db7_dz),
        mg * (sh_g[2] * db2_dz + sh_g[5] * db5_dz + sh_g[6] * db6_dz + sh_g[7] * db7_dz),
        mb * (sh_b[2] * db2_dz + sh_b[5] * db5_dz + sh_b[6] * db6_dz + sh_b[7] * db7_dz),
    )
    return ibl, d_dx, d_dy, d_dz


@always_inline
def _load_sh9_from_ptr(
    sh9_ptr: FP,
    ambient: Float32,
    has_scene_sh9: Int32,
) -> Tuple[StaticTuple[Float32, 9], StaticTuple[Float32, 9], StaticTuple[Float32, 9]]:
    """Loads uploaded scene SH9 RGB coefficients `[27]` or falls back to studio dome SH9."""
    if has_scene_sh9 == 0:
        return _default_studio_sh9(ambient)
    var sh_r = StaticTuple[Float32, 9](fill=Float32(0.0))
    var sh_g = StaticTuple[Float32, 9](fill=Float32(0.0))
    var sh_b = StaticTuple[Float32, 9](fill=Float32(0.0))
    comptime for k in range(9):
        sh_r[k] = sh9_ptr.unsafe_offset(k).unsafe_load()
        sh_g[k] = sh9_ptr.unsafe_offset(9 + k).unsafe_load()
        sh_b[k] = sh9_ptr.unsafe_offset(18 + k).unsafe_load()
    return sh_r, sh_g, sh_b


@always_inline
def _eval_ggx_pixel_sh9(
    theta: FP,
    u: Float32,
    v: Float32,
    texel_step: Float32,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
    sh9_ibl_weight: Float32,
    sh_r: StaticTuple[Float32, 9],
    sh_g: StaticTuple[Float32, 9],
    sh_b: StaticTuple[Float32, 9],
) -> Tuple[Float32, Float32, Float32]:
    """Forward GGX + optional scene SH9 diffuse IBL pixel evaluation."""
    var _, ar, ag, ab, nx, ny, nz, rough, metal, coat = _eval_pbr_at_uv(theta, u, v, texel_step)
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
    var a = rough * rough
    var a2 = a * a
    var denom = ndoth * ndoth * (a2 - Float32(1.0)) + Float32(1.0)
    var D = a2 / (PI_F32 * denom * denom + Float32(1.0e-5))
    var k = (rough + Float32(1.0)) * (rough + Float32(1.0)) * Float32(0.125)
    var G = (ndotv / (ndotv * (Float32(1.0) - k) + k)) * (ndotl / (ndotl * (Float32(1.0) - k) + k + Float32(1.0e-5)))
    var one_m_vh = Float32(1.0) - vdoth
    var f5 = one_m_vh * one_m_vh * one_m_vh * one_m_vh * one_m_vh
    var f0_r = Float32(0.04) * (Float32(1.0) - metal) + ar * metal
    var f0_g = Float32(0.04) * (Float32(1.0) - metal) + ag * metal
    var f0_b = Float32(0.04) * (Float32(1.0) - metal) + ab * metal
    var fr_r = f0_r + (Float32(1.0) - f0_r) * f5
    var fr_g = f0_g + (Float32(1.0) - f0_g) * f5
    var fr_b = f0_b + (Float32(1.0) - f0_b) * f5
    var spec_scale = (D * G) / max(Float32(4.0) * ndotv * ndotl, Float32(1.0e-3))
    var diff_scale = (Float32(1.0) - metal) / PI_F32
    var ca2: Float32 = 0.00020736
    var cden = ndoth * ndoth * (ca2 - Float32(1.0)) + Float32(1.0)
    var c_spec = coat * Float32(0.25) * (ca2 / (PI_F32 * cden * cden + Float32(1.0e-5)))
    var amb_r = ambient
    var amb_g = ambient
    var amb_b = ambient
    if sh9_ibl_weight > Float32(0.0):
        var ibl = eval_sh9_ibl(nx, ny, nz, sh_r, sh_g, sh_b)
        var w_sh = _clamp(sh9_ibl_weight, Float32(0.0), Float32(1.0))
        var w_flat = Float32(1.0) - w_sh
        amb_r = w_flat * ambient + w_sh * ibl.x
        amb_g = w_flat * ambient + w_sh * ibl.y
        amb_b = w_flat * ambient + w_sh * ibl.z
    var rad = light_int * ndotl
    return (
        _clamp(amb_r * ar + rad * (diff_scale * ar * (Float32(1.0) - fr_r) + spec_scale * fr_r + c_spec), Float32(0.0), Float32(1.0)),
        _clamp(amb_g * ag + rad * (diff_scale * ag * (Float32(1.0) - fr_g) + spec_scale * fr_g + c_spec), Float32(0.0), Float32(1.0)),
        _clamp(amb_b * ab + rad * (diff_scale * ab * (Float32(1.0) - fr_b) + spec_scale * fr_b + c_spec), Float32(0.0), Float32(1.0)),
    )


@always_inline
def _rgb_lum(r: Float32, g: Float32, b: Float32) -> Float32:
    return Float32(0.299) * r + Float32(0.587) * g + Float32(0.114) * b


@always_inline
def _spatial_feat6(
    buf: FP,
    x: Int,
    y: Int,
    w: Int,
    h: Int,
) -> StaticTuple[Float32, 6]:
    """Compute 6-channel `[R, G, B, dL/dx, dL/dy, Laplacian]` feature vector at `(x, y)`."""
    var xm = max(0, x - 1)
    var xp = min(w - 1, x + 1)
    var ym = max(0, y - 1)
    var yp = min(h - 1, y + 1)
    var ic = (y * w + x) * 3
    var il = (y * w + xm) * 3
    var ir = (y * w + xp) * 3
    var iu = (ym * w + x) * 3
    var id_ = (yp * w + x) * 3
    var cr = buf.unsafe_offset(ic).unsafe_load()
    var cg = buf.unsafe_offset(ic + 1).unsafe_load()
    var cb = buf.unsafe_offset(ic + 2).unsafe_load()
    var lc = _rgb_lum(cr, cg, cb)
    var ll = _rgb_lum(buf.unsafe_offset(il).unsafe_load(), buf.unsafe_offset(il + 1).unsafe_load(), buf.unsafe_offset(il + 2).unsafe_load())
    var lr = _rgb_lum(buf.unsafe_offset(ir).unsafe_load(), buf.unsafe_offset(ir + 1).unsafe_load(), buf.unsafe_offset(ir + 2).unsafe_load())
    var lu = _rgb_lum(buf.unsafe_offset(iu).unsafe_load(), buf.unsafe_offset(iu + 1).unsafe_load(), buf.unsafe_offset(iu + 2).unsafe_load())
    var ld = _rgb_lum(buf.unsafe_offset(id_).unsafe_load(), buf.unsafe_offset(id_ + 1).unsafe_load(), buf.unsafe_offset(id_ + 2).unsafe_load())
    return StaticTuple[Float32, 6](
        cr,
        cg,
        cb,
        lr - ll,
        ld - lu,
        Float32(4.0) * lc - ll - lr - lu - ld,
    )


@always_inline
def _gram6_pixel_rgb_grad(
    pred_buf: FP,
    uv_mask: FP,
    has_uv_mask: Int32,
    px: Int,
    py: Int,
    w: Int,
    h: Int,
    gram_diff6: StaticTuple[Float32, 36],
    gram_weight: Float32,
    inv_active: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Exact analytic reverse-mode transpose of the 6-channel spatial Gram loss w.r.t. `(R, G, B)` at `(px, py)`."""
    var gw = gram_weight * Float32(4.0 / 36.0) * inv_active
    var d_r = Float32(0.0)
    var d_g = Float32(0.0)
    var d_b = Float32(0.0)
    var d_lum = Float32(0.0)

    # Check the 5 pixels `q` whose 5-point stencil can read `(px, py)`
    for k in range(5):
        var qx = px + (0 if k == 0 else (-1 if k == 1 else (1 if k == 2 else 0)))
        var qy = py + (0 if k < 3 else (-1 if k == 3 else 1))
        if qx < 0 or qx >= w or qy < 0 or qy >= h:
            continue
        var q_idx = qy * w + qx
        if has_uv_mask != 0 and uv_mask.unsafe_offset(q_idx).unsafe_load() <= Float32(0.0):
            continue
        var fq = _spatial_feat6(pred_buf, qx, qy, w, h)
        # Compute f_bar[a] = gw * sum_b gram_diff6[a*6 + b] * fq[b]
        var fb = StaticTuple[Float32, 6](fill=Float32(0.0))
        comptime for a in range(6):
            var acc = Float32(0.0)
            comptime for b in range(6):
                acc += gram_diff6[a * 6 + b] * fq[b]
            fb[a] = gw * acc

        if qx == px and qy == py:
            d_r += fb[0]
            d_g += fb[1]
            d_b += fb[2]
            d_lum += Float32(4.0) * fb[5]
        var qxm = max(0, qx - 1)
        var qxp = min(w - 1, qx + 1)
        var qym = max(0, qy - 1)
        var qyp = min(h - 1, qy + 1)
        if qxm == px and qy == py:
            d_lum += -fb[3] - fb[5]
        if qxp == px and qy == py:
            d_lum += fb[3] - fb[5]
        if qx == px and qym == py:
            d_lum += -fb[4] - fb[5]
        if qx == px and qyp == py:
            d_lum += fb[4] - fb[5]

    return (
        d_r + Float32(0.299) * d_lum,
        d_g + Float32(0.587) * d_lum,
        d_b + Float32(0.114) * d_lum,
    )


@always_inline
def _accum_pixel_forward_and_grad(
    theta: FP,
    u: Float32,
    v: Float32,
    step: Float32,
    tr: Float32,
    tg: Float32,
    tb: Float32,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
    inv_npix: Float32,
    mut g: StaticTuple[Float32, GENOME_DIM],
    sh9_ibl_weight: Float32,
    sh_r: StaticTuple[Float32, 9],
    sh_g: StaticTuple[Float32, 9],
    sh_b: StaticTuple[Float32, 9],
    extra_dL_dr: Float32 = Float32(0.0),
    extra_dL_dg: Float32 = Float32(0.0),
    extra_dL_db: Float32 = Float32(0.0),
) -> Float32:
    """Fused forward PBR/GGX evaluation + full 32-parameter analytic reverse-mode gradient accumulation."""
    var scale = theta.unsafe_offset(P_BASE_SCALE).unsafe_load()
    var su = u * scale
    var sv = v * scale
    var w_fbm = theta.unsafe_offset(P_FBM_WEIGHT).unsafe_load()
    var w_rid = theta.unsafe_offset(P_RIDGED_WEIGHT).unsafe_load()
    var w_vor = theta.unsafe_offset(P_VORONOI_WEIGHT).unsafe_load()
    var w_str = theta.unsafe_offset(P_STREAK_WEIGHT).unsafe_load()
    var w_brk = theta.unsafe_offset(P_BRICK_WEIGHT).unsafe_load()

    var b_fbm, db_fbm_df = _eval_basis_fbm_wd(su, sv, theta.unsafe_offset(P_FBM_FREQ).unsafe_load())
    var b_rid, db_rid_df = _eval_basis_ridged_wd(su, sv, theta.unsafe_offset(P_RIDGED_FREQ).unsafe_load())
    var b_vor, db_vor_df = _eval_basis_voronoi_wd(su, sv, theta.unsafe_offset(P_VORONOI_FREQ).unsafe_load())
    var b_str, db_str_da = _eval_basis_streaks_wd(su, sv, theta.unsafe_offset(P_STREAK_ANISO).unsafe_load())
    var b_brk, db_brk_dc, db_brk_dr, db_brk_dm = _eval_basis_brick_wd(
        su,
        sv,
        theta.unsafe_offset(P_BRICK_COLS).unsafe_load(),
        theta.unsafe_offset(P_BRICK_ROWS).unsafe_load(),
        theta.unsafe_offset(P_MORTAR_WIDTH).unsafe_load(),
    )

    var w_sum = w_fbm + w_rid + w_vor + w_str + w_brk + Float32(1.0e-4)
    var inv_wsum = Float32(1.0) / w_sum
    var h_mix = (w_fbm * b_fbm + w_rid * b_rid + w_vor * b_vor + w_str * b_str + w_brk * b_brk) * inv_wsum
    var contrast = theta.unsafe_offset(P_HEIGHT_CONTRAST).unsafe_load()
    var bias = theta.unsafe_offset(P_HEIGHT_BIAS).unsafe_load()
    var wear = theta.unsafe_offset(P_WEAR).unsafe_load()
    var h_lin = (h_mix - Float32(0.5)) * contrast + Float32(0.5) + bias - wear * Float32(0.15) * (Float32(1.0) - b_rid)
    var h = _sigmoid((h_lin - Float32(0.5)) * Float32(4.0))

    # Neighboring heights for Sobel normal AND scale spatial derivative
    var hx_p = _eval_height_raw(theta, u + step, v)
    var hx_m = _eval_height_raw(theta, u - step, v)
    var hy_p = _eval_height_raw(theta, u, v + step)
    var hy_m = _eval_height_raw(theta, u, v - step)
    var nstr = theta.unsafe_offset(P_NORMAL_STRENGTH).unsafe_load()
    var dx_raw = (hx_p - hx_m) * Float32(0.5)
    var dy_raw = (hy_p - hy_m) * Float32(0.5)
    var dhx = dx_raw * nstr
    var dhy = dy_raw * nstr
    var n_sq = dhx * dhx + dhy * dhy + Float32(1.0)
    var inv_n = Float32(1.0) / sqrt(n_sq)
    var nx = -dhx * inv_n
    var ny = -dhy * inv_n
    var nz = inv_n

    # 3-stop color ramp
    var mid_p = _clamp(theta.unsafe_offset(P_RAMP_MID_POS).unsafe_load(), Float32(0.15), Float32(0.85))
    var c0r = theta.unsafe_offset(P_COL_LOW_R).unsafe_load()
    var c0g = theta.unsafe_offset(P_COL_LOW_G).unsafe_load()
    var c0b = theta.unsafe_offset(P_COL_LOW_B).unsafe_load()
    var c1r = theta.unsafe_offset(P_COL_MID_R).unsafe_load()
    var c1g = theta.unsafe_offset(P_COL_MID_G).unsafe_load()
    var c1b = theta.unsafe_offset(P_COL_MID_B).unsafe_load()
    var c2r = theta.unsafe_offset(P_COL_HIGH_R).unsafe_load()
    var c2g = theta.unsafe_offset(P_COL_HIGH_G).unsafe_load()
    var c2b = theta.unsafe_offset(P_COL_HIGH_B).unsafe_load()

    var ar: Float32
    var ag: Float32
    var ab: Float32
    var dar_dh: Float32
    var dag_dh: Float32
    var dab_dh: Float32
    var dar_dmid: Float32
    var dag_dmid: Float32
    var dab_dmid: Float32
    var t_ramp: Float32
    var is_lo = h <= mid_p
    if is_lo:
        t_ramp = _clamp(h / mid_p, Float32(0.0), Float32(1.0))
        ar = c0r + (c1r - c0r) * t_ramp
        ag = c0g + (c1g - c0g) * t_ramp
        ab = c0b + (c1b - c0b) * t_ramp
        var inv_m = Float32(1.0) / mid_p
        dar_dh = (c1r - c0r) * inv_m
        dag_dh = (c1g - c0g) * inv_m
        dab_dh = (c1b - c0b) * inv_m
        var dt_dmid = -h * inv_m * inv_m
        dar_dmid = (c1r - c0r) * dt_dmid
        dag_dmid = (c1g - c0g) * dt_dmid
        dab_dmid = (c1b - c0b) * dt_dmid
    else:
        var om = Float32(1.0) - mid_p
        var inv_om = Float32(1.0) / om
        t_ramp = _clamp((h - mid_p) * inv_om, Float32(0.0), Float32(1.0))
        ar = c1r + (c2r - c1r) * t_ramp
        ag = c1g + (c2g - c1g) * t_ramp
        ab = c1b + (c2b - c1b) * t_ramp
        dar_dh = (c2r - c1r) * inv_om
        dag_dh = (c2g - c1g) * inv_om
        dab_dh = (c2b - c1b) * inv_om
        var dt_dmid = (h - Float32(1.0)) * inv_om * inv_om
        dar_dmid = (c2r - c1r) * dt_dmid
        dag_dmid = (c2g - c1g) * dt_dmid
        dab_dmid = (c2b - c1b) * dt_dmid

    var r_slope = theta.unsafe_offset(P_ROUGH_SLOPE).unsafe_load()
    var m_slope = theta.unsafe_offset(P_METAL_SLOPE).unsafe_load()
    var rough_raw = theta.unsafe_offset(P_ROUGH_BASE).unsafe_load() + r_slope * (h - Float32(0.5)) + wear * Float32(0.18)
    var rough = _clamp(rough_raw, Float32(0.05), Float32(0.98))
    var metal_raw = theta.unsafe_offset(P_METAL_BASE).unsafe_load() + m_slope * (h - Float32(0.5))
    var metal = _clamp(metal_raw, Float32(0.0), Float32(1.0))
    var coat = _clamp(theta.unsafe_offset(P_CLEARCOAT).unsafe_load(), Float32(0.0), Float32(1.0))

    # Forward GGX
    var ndotl_raw = nx * lx + ny * ly + nz * lz
    var ndotl = max(Float32(0.0), ndotl_raw)
    var ndotv = max(Float32(1.0e-3), nz)
    var hx = lx
    var hy = ly
    var hz = lz + Float32(1.0)
    var inv_h_len = Float32(1.0) / sqrt(hx * hx + hy * hy + hz * hz + Float32(1.0e-6))
    hx *= inv_h_len
    hy *= inv_h_len
    hz *= inv_h_len
    var ndoth_raw = nx * hx + ny * hy + nz * hz
    var ndoth = max(Float32(0.0), ndoth_raw)
    var vdoth = max(Float32(0.0), hz)
    var one_m_vh = Float32(1.0) - vdoth
    var f5 = one_m_vh * one_m_vh * one_m_vh * one_m_vh * one_m_vh

    var a = rough * rough
    var a2 = a * a
    var denom = ndoth * ndoth * (a2 - Float32(1.0)) + Float32(1.0)
    var d_den = PI_F32 * denom * denom + Float32(1.0e-5)
    var D = a2 / d_den

    var k = (rough + Float32(1.0)) * (rough + Float32(1.0)) * Float32(0.125)
    var gv_den = ndotv * (Float32(1.0) - k) + k
    var gl_den = ndotl * (Float32(1.0) - k) + k + Float32(1.0e-5)
    var g_v = ndotv / gv_den
    var g_l = ndotl / gl_den
    var G = g_v * g_l

    var f0_r = Float32(0.04) * (Float32(1.0) - metal) + ar * metal
    var f0_g = Float32(0.04) * (Float32(1.0) - metal) + ag * metal
    var f0_b = Float32(0.04) * (Float32(1.0) - metal) + ab * metal
    var fr_r = f0_r + (Float32(1.0) - f0_r) * f5
    var fr_g = f0_g + (Float32(1.0) - f0_g) * f5
    var fr_b = f0_b + (Float32(1.0) - f0_b) * f5

    var spec_denom = max(Float32(4.0) * ndotv * ndotl, Float32(1.0e-3))
    var spec_scale = (D * G) / spec_denom
    var diff_scale = (Float32(1.0) - metal) / PI_F32

    var ca2: Float32 = 0.00020736
    var cden = ndoth * ndoth * (ca2 - Float32(1.0)) + Float32(1.0)
    var c_den_full = PI_F32 * cden * cden + Float32(1.0e-5)
    var c_ndf = ca2 / c_den_full
    var c_spec = coat * Float32(0.25) * c_ndf

    var rad = light_int * ndotl
    var term_r = diff_scale * ar * (Float32(1.0) - fr_r) + spec_scale * fr_r + c_spec
    var term_g = diff_scale * ag * (Float32(1.0) - fr_g) + spec_scale * fr_g + c_spec
    var term_b = diff_scale * ab * (Float32(1.0) - fr_b) + spec_scale * fr_b + c_spec

    # Optional 9-band SH diffuse IBL irradiance blended with scalar ambient
    var amb_r = ambient
    var amb_g = ambient
    var amb_b = ambient
    var damb_dnx = Vec3()
    var damb_dny = Vec3()
    var damb_dnz = Vec3()
    if sh9_ibl_weight > Float32(0.0):
        var ibl, di_dx, di_dy, di_dz = _eval_sh9_ibl_grad_n(nx, ny, nz, sh_r, sh_g, sh_b)
        var w_sh = _clamp(sh9_ibl_weight, Float32(0.0), Float32(1.0))
        var w_flat = Float32(1.0) - w_sh
        amb_r = w_flat * ambient + w_sh * ibl.x
        amb_g = w_flat * ambient + w_sh * ibl.y
        amb_b = w_flat * ambient + w_sh * ibl.z
        damb_dnx = di_dx * w_sh
        damb_dny = di_dy * w_sh
        damb_dnz = di_dz * w_sh

    var rr = _clamp(amb_r * ar + rad * term_r, Float32(0.0), Float32(1.0))
    var gg = _clamp(amb_g * ag + rad * term_g, Float32(0.0), Float32(1.0))
    var bb = _clamp(amb_b * ab + rad * term_b, Float32(0.0), Float32(1.0))

    # Per-pixel Charbonnier L1 loss + optional 6-channel spatial Gram loss gradient
    var dr = rr - tr
    var dg = gg - tg
    var db = bb - tb
    var eps: Float32 = 1.0e-4
    var sr = sqrt(dr * dr + eps)
    var sg = sqrt(dg * dg + eps)
    var sb = sqrt(db * db + eps)
    var pix_loss = (sr + sg + sb) / Float32(3.0)

    var scale_g = inv_npix / Float32(3.0)
    var dL_dr = (dr / sr) * scale_g + extra_dL_dr
    var dL_dg = (dg / sg) * scale_g + extra_dL_dg
    var dL_db = (db / sb) * scale_g + extra_dL_db

    # --- Backward: Albedo -> Color Ramp + ramp_mid_pos + dL/dh ---
    var d_ar = amb_r + rad * (diff_scale * (Float32(1.0) - fr_r) + (spec_scale - diff_scale * ar) * metal * (Float32(1.0) - f5))
    var d_ag = amb_g + rad * (diff_scale * (Float32(1.0) - fr_g) + (spec_scale - diff_scale * ag) * metal * (Float32(1.0) - f5))
    var d_ab = amb_b + rad * (diff_scale * (Float32(1.0) - fr_b) + (spec_scale - diff_scale * ab) * metal * (Float32(1.0) - f5))
    var g_ar = dL_dr * d_ar
    var g_ag = dL_dg * d_ag
    var g_ab = dL_db * d_ab

    if is_lo:
        g[P_COL_LOW_R] += g_ar * (Float32(1.0) - t_ramp)
        g[P_COL_LOW_G] += g_ag * (Float32(1.0) - t_ramp)
        g[P_COL_LOW_B] += g_ab * (Float32(1.0) - t_ramp)
        g[P_COL_MID_R] += g_ar * t_ramp
        g[P_COL_MID_G] += g_ag * t_ramp
        g[P_COL_MID_B] += g_ab * t_ramp
    else:
        g[P_COL_MID_R] += g_ar * (Float32(1.0) - t_ramp)
        g[P_COL_MID_G] += g_ag * (Float32(1.0) - t_ramp)
        g[P_COL_MID_B] += g_ab * (Float32(1.0) - t_ramp)
        g[P_COL_HIGH_R] += g_ar * t_ramp
        g[P_COL_HIGH_G] += g_ag * t_ramp
        g[P_COL_HIGH_B] += g_ab * t_ramp

    g[P_RAMP_MID_POS] += g_ar * dar_dmid + g_ag * dag_dmid + g_ab * dab_dmid

    # --- Backward: Roughness (full analytic dD/dr + dG/dr!) ---
    var da2_dr = Float32(4.0) * rough * rough * rough
    var dD_da2 = (denom - Float32(2.0) * a2 * ndoth * ndoth) / (PI_F32 * denom * denom * denom + Float32(1.0e-5))
    var dD_dr = dD_da2 * da2_dr
    var dk_dr = (rough + Float32(1.0)) * Float32(0.25)
    var dgv_dk = -ndotv * (Float32(1.0) - ndotv) / (gv_den * gv_den)
    var dgl_dk = -ndotl * (Float32(1.0) - ndotl) / (gl_den * gl_den)
    var dG_dr = (dgv_dk * g_l + g_v * dgl_dk) * dk_dr
    var dSpec_dr = (dD_dr * G + D * dG_dr) / spec_denom
    var g_rough = rad * dSpec_dr * (dL_dr * fr_r + dL_dg * fr_g + dL_db * fr_b)
    g[P_ROUGH_BASE] += g_rough
    g[P_ROUGH_SLOPE] += g_rough * (h - Float32(0.5))
    g[P_WEAR] += g_rough * Float32(0.18)

    # --- Backward: Metallic ---
    var dfr_dm_r = (ar - Float32(0.04)) * (Float32(1.0) - f5)
    var dfr_dm_g = (ag - Float32(0.04)) * (Float32(1.0) - f5)
    var dfr_dm_b = (ab - Float32(0.04)) * (Float32(1.0) - f5)
    var g_metal = rad * (
        dL_dr * (-ar * (Float32(1.0) - fr_r) / PI_F32 + (spec_scale - diff_scale * ar) * dfr_dm_r)
        + dL_dg * (-ag * (Float32(1.0) - fr_g) / PI_F32 + (spec_scale - diff_scale * ag) * dfr_dm_g)
        + dL_db * (-ab * (Float32(1.0) - fr_b) / PI_F32 + (spec_scale - diff_scale * ab) * dfr_dm_b)
    )
    g[P_METAL_BASE] += g_metal
    g[P_METAL_SLOPE] += g_metal * (h - Float32(0.5))

    # --- Backward: Clearcoat ---
    var d_coat = rad * Float32(0.25) * c_ndf
    g[P_CLEARCOAT] += d_coat * (dL_dr + dL_dg + dL_db)

    # --- Backward: Surface Normal (nx, ny, nz) -> P_NORMAL_STRENGTH ---
    var g_spec_fr = rad * (dL_dr * fr_r + dL_dg * fr_g + dL_db * fr_b)
    var dD_dndoth = -Float32(4.0) * a2 * ndoth * (a2 - Float32(1.0)) / (PI_F32 * denom * denom * denom + Float32(1.0e-5))
    var dc_dndoth = -coat * Float32(0.25) * Float32(4.0) * ca2 * ndoth * (ca2 - Float32(1.0)) / (PI_F32 * cden * cden * cden + Float32(1.0e-5))
    var dL_dndoth = (g_spec_fr * (dD_dndoth * G / spec_denom) + rad * (dL_dr + dL_dg + dL_db) * dc_dndoth) if (ndoth_raw > Float32(0.0)) else Float32(0.0)
    var dL_dndotl = (light_int * (dL_dr * term_r + dL_dg * term_g + dL_db * term_b)) if (ndotl_raw > Float32(0.0)) else Float32(0.0)

    var g_nx = dL_dndotl * lx + dL_dndoth * hx + dL_dr * ar * damb_dnx.x + dL_dg * ag * damb_dnx.y + dL_db * ab * damb_dnx.z
    var g_ny = dL_dndotl * ly + dL_dndoth * hy + dL_dr * ar * damb_dny.x + dL_dg * ag * damb_dny.y + dL_db * ab * damb_dny.z
    var g_nz = dL_dndotl * lz + dL_dndoth * hz + dL_dr * ar * damb_dnz.x + dL_dg * ag * damb_dnz.y + dL_db * ab * damb_dnz.z
    var inv_n3 = inv_n * inv_n * inv_n
    var dL_ddhx = -g_nx * inv_n + (g_nx * dhx + g_ny * dhy - g_nz) * dhx * inv_n3
    var dL_ddhy = -g_ny * inv_n + (g_nx * dhx + g_ny * dhy - g_nz) * dhy * inv_n3
    g[P_NORMAL_STRENGTH] += dL_ddhx * dx_raw + dL_ddhy * dy_raw

    # --- Backward: Height `h` -> ALL height-basis weights, frequencies, brick, mortar, scale ---
    var g_h = (
        g_ar * dar_dh + g_ag * dag_dh + g_ab * dab_dh
        + g_rough * r_slope
        + g_metal * m_slope
    )
    var g_hlin = g_h * Float32(4.0) * h * (Float32(1.0) - h)
    g[P_HEIGHT_CONTRAST] += g_hlin * (h_mix - Float32(0.5))
    g[P_HEIGHT_BIAS] += g_hlin
    g[P_WEAR] += g_hlin * (-Float32(0.15) * (Float32(1.0) - b_rid))

    var g_hmix = g_hlin * contrast
    g[P_FBM_WEIGHT] += g_hmix * (b_fbm - h_mix) * inv_wsum
    g[P_RIDGED_WEIGHT] += g_hmix * (b_rid - h_mix) * inv_wsum
    g[P_VORONOI_WEIGHT] += g_hmix * (b_vor - h_mix) * inv_wsum
    g[P_STREAK_WEIGHT] += g_hmix * (b_str - h_mix) * inv_wsum
    g[P_BRICK_WEIGHT] += g_hmix * (b_brk - h_mix) * inv_wsum

    var g_bfbm = g_hmix * w_fbm * inv_wsum
    var g_brid = g_hmix * w_rid * inv_wsum + g_hlin * wear * Float32(0.15)
    var g_bvor = g_hmix * w_vor * inv_wsum
    var g_bstr = g_hmix * w_str * inv_wsum
    var g_bbrk = g_hmix * w_brk * inv_wsum

    # ALL 7 previously-frozen parameters differentiated analytically!
    g[P_FBM_FREQ] += g_bfbm * db_fbm_df
    g[P_RIDGED_FREQ] += g_brid * db_rid_df
    g[P_VORONOI_FREQ] += g_bvor * db_vor_df
    g[P_STREAK_ANISO] += g_bstr * db_str_da
    g[P_BRICK_COLS] += g_bbrk * db_brk_dc
    g[P_BRICK_ROWS] += g_bbrk * db_brk_dr
    g[P_MORTAR_WIDTH] += g_bbrk * db_brk_dm

    # Base scale analytic spatial chain rule: d(h(u*s, v*s))/ds = (u * dh/du + v * dh/dv) / s
    var safe_scale = max(Float32(0.25), scale)
    var dh_du = dx_raw / max(Float32(1.0e-4), step)
    var dh_dv = dy_raw / max(Float32(1.0e-4), step)
    g[P_BASE_SCALE] += g_h * (u * dh_du + v * dh_dv) / safe_scale

    return pix_loss


# ---------------------------------------------------------------------------
# MAX GPU Batched Forward + Analytic-Backward + Adam Kernels
# ---------------------------------------------------------------------------


def _diff_material_grad_gpu_kernel(
    theta_batch: FP,  # [num_starts, GENOME_DIM]
    target_rgb: FP,   # [W * H * 3]
    uv_mask: FP,      # [W * H] optional UV-atlas triangle mask
    sh9_coeffs: FP,   # [27] uploaded scene SH9 diffuse IBL coefficients (9R, 9G, 9B)
    pred_scratch: FP, # [num_starts, W * H * 3] forward RGB scratch for 6-ch spatial Gram loss
    out_loss: FP,     # [num_starts]
    out_grad: FP,     # [num_starts, GENOME_DIM]
    num_starts: Int32,
    width: Int32,
    height: Int32,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    light_int: Float32,
    ambient: Float32,
    sh9_ibl_weight: Float32,
    gram_weight: Float32,
    has_uv_mask: Int32,
    has_scene_sh9: Int32,
    inv_active_pix: Float32,
):
    """Fused MAX GPU forward + full 32-parameter analytic backward with optional UV-atlas
    triangle mask, uploaded scene SH9 IBL coefficients, and exact 6-channel spatial Gram loss.

    Grid: `num_starts` blocks, Block: `_GPU_GRAD_BLOCK` (128) threads.
    Reuses a single 18 KiB shared reduction slab for both 6x6 Gram and 32-param gradient reduction.
    """
    var s = Int(block_idx.x)
    if s >= Int(num_starts):
        return
    var tid = Int(thread_idx.x)
    var w = Int(width)
    var h = Int(height)
    var npix = w * h
    var step = Float32(1.0) / Float32(max(w, h))
    var tptr = theta_batch.unsafe_offset(s * GENOME_DIM)
    var pbuf = pred_scratch.unsafe_offset(s * npix * 3)
    var sh_r, sh_g, sh_b = _load_sh9_from_ptr(sh9_coeffs, ambient, has_scene_sh9)

    # Single shared-memory reduction slab (128 * 36 * 4 B = 18.4 KiB)
    var sh_slab = stack_allocation[_GPU_GRAD_BLOCK * 36, Float32, address_space=AddressSpace.shared]()

    # Optional Pass 0: 6-channel [R, G, B, dL/dx, dL/dy, Laplacian] spatial Gram matrix difference
    var gram_diff6 = StaticTuple[Float32, 36](fill=Float32(0.0))
    var gram_loss_val = Float32(0.0)
    if gram_weight > Float32(0.0):
        # Pass 0a: evaluate forward shaded RGB into per-start device scratch
        var pix0 = tid
        while pix0 < npix:
            var px = pix0 % w
            var py = pix0 // w
            var u = (Float32(px) + Float32(0.5)) / Float32(w)
            var v = (Float32(py) + Float32(0.5)) / Float32(h)
            var pr, pg, pb = _eval_ggx_pixel_sh9(
                tptr, u, v, step, lx, ly, lz, light_int, ambient, sh9_ibl_weight, sh_r, sh_g, sh_b
            )
            var pb_off = pix0 * 3
            pbuf.unsafe_offset(pb_off).unsafe_store(pr)
            pbuf.unsafe_offset(pb_off + 1).unsafe_store(pg)
            pbuf.unsafe_offset(pb_off + 2).unsafe_store(pb)
            pix0 += _GPU_GRAD_BLOCK
        barrier()

        # Pass 0b: accumulate 6x6 Gram difference over active UV-atlas pixels
        var loc_d = StaticTuple[Float32, 36](fill=Float32(0.0))
        var pix1 = tid
        while pix1 < npix:
            if has_uv_mask == 0 or uv_mask.unsafe_offset(pix1).unsafe_load() > Float32(0.0):
                var px = pix1 % w
                var py = pix1 // w
                var fp = _spatial_feat6(pbuf, px, py, w, h)
                var ft = _spatial_feat6(target_rgb, px, py, w, h)
                comptime for a in range(6):
                    comptime for b in range(6):
                        loc_d[a * 6 + b] += fp[a] * fp[b] - ft[a] * ft[b]
            pix1 += _GPU_GRAD_BLOCK
        comptime for k in range(36):
            sh_slab[unsafe_offset=k * _GPU_GRAD_BLOCK + tid] = loc_d[k] * inv_active_pix
        barrier()
        var gs = _GPU_GRAD_BLOCK // 2
        while gs > 0:
            if tid < gs:
                comptime for k in range(36):
                    var off = k * _GPU_GRAD_BLOCK + tid
                    sh_slab[unsafe_offset=off] += sh_slab[unsafe_offset=off + gs]
            barrier()
            gs //= 2
        comptime for k in range(36):
            var dv = sh_slab[unsafe_offset=k * _GPU_GRAD_BLOCK]
            gram_diff6[k] = dv
            gram_loss_val += dv * dv
        gram_loss_val = gram_weight * gram_loss_val / Float32(36.0)
        barrier()

    var local_g = StaticTuple[Float32, GENOME_DIM](fill=Float32(0.0))
    var local_loss: Float32 = 0.0

    var pix = tid
    while pix < npix:
        var px = pix % w
        var py = pix // w
        var active = has_uv_mask == 0 or uv_mask.unsafe_offset(pix).unsafe_load() > Float32(0.0)
        var extra_r = Float32(0.0)
        var extra_g = Float32(0.0)
        var extra_b = Float32(0.0)
        if gram_weight > Float32(0.0):
            extra_r, extra_g, extra_b = _gram6_pixel_rgb_grad(
                pbuf, uv_mask, has_uv_mask, px, py, w, h, gram_diff6, gram_weight, inv_active_pix
            )
        if active or (gram_weight > Float32(0.0) and (extra_r != Float32(0.0) or extra_g != Float32(0.0) or extra_b != Float32(0.0))):
            var u = (Float32(px) + Float32(0.5)) / Float32(w)
            var v = (Float32(py) + Float32(0.5)) / Float32(h)
            var tb = pix * 3
            var tr = target_rgb.unsafe_offset(tb).unsafe_load()
            var tg = target_rgb.unsafe_offset(tb + 1).unsafe_load()
            var tbv = target_rgb.unsafe_offset(tb + 2).unsafe_load()
            var l_pix = _accum_pixel_forward_and_grad(
                tptr, u, v, step, tr, tg, tbv, lx, ly, lz, light_int, ambient,
                inv_active_pix if active else Float32(0.0),
                local_g, sh9_ibl_weight, sh_r, sh_g, sh_b, extra_r, extra_g, extra_b,
            )
            if active:
                local_loss += l_pix
        pix += _GPU_GRAD_BLOCK

    # Reuse `sh_slab` for loss (lane 32) and all 32 gradient lanes (lanes 0..31)
    comptime for k in range(GENOME_DIM):
        sh_slab[unsafe_offset=k * _GPU_GRAD_BLOCK + tid] = local_g[k]
    sh_slab[unsafe_offset=GENOME_DIM * _GPU_GRAD_BLOCK + tid] = local_loss * inv_active_pix
    barrier()

    var stride = _GPU_GRAD_BLOCK // 2
    while stride > 0:
        if tid < stride:
            comptime for k in range(GENOME_DIM + 1):
                var off = k * _GPU_GRAD_BLOCK + tid
                sh_slab[unsafe_offset=off] += sh_slab[unsafe_offset=off + stride]
        barrier()
        stride //= 2

    if tid == 0:
        out_loss.unsafe_offset(s).unsafe_store(sh_slab[unsafe_offset=GENOME_DIM * _GPU_GRAD_BLOCK] + gram_loss_val)
    if tid < GENOME_DIM:
        out_grad.unsafe_offset(s * GENOME_DIM + tid).unsafe_store(sh_slab[unsafe_offset=tid * _GPU_GRAD_BLOCK])


def _diff_material_adam_gpu_kernel(
    theta_batch: FP,  # [num_starts, GENOME_DIM]
    grad_batch: FP,   # [num_starts, GENOME_DIM]
    m1_batch: FP,     # [num_starts, GENOME_DIM]
    m2_batch: FP,     # [num_starts, GENOME_DIM]
    loss_batch: FP,   # [num_starts]
    best_loss: FP,    # [num_starts]
    best_theta: FP,   # [num_starts, GENOME_DIM]
    num_starts: Int32,
    lr_t: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
    do_update: Int32,
):
    """GPU-resident batched Adam step + per-start best-checkpoint tracker across all 32 params."""
    var tid = Int(global_idx.x)
    var total = Int(num_starts) * GENOME_DIM
    if tid >= total:
        return
    var s = tid // GENOME_DIM
    var k = tid % GENOME_DIM

    var cur_loss = loss_batch.unsafe_offset(s).unsafe_load()
    var prev_best = best_loss.unsafe_offset(s).unsafe_load()
    var cur_theta = theta_batch.unsafe_offset(tid).unsafe_load()
    if cur_loss < prev_best:
        best_theta.unsafe_offset(tid).unsafe_store(cur_theta)
        if k == 0:
            best_loss.unsafe_offset(s).unsafe_store(cur_loss)

    if do_update == 0:
        return

    var beta1: Float32 = 0.9
    var beta2: Float32 = 0.999
    var adam_eps: Float32 = 1.0e-7
    var gk = _clamp(grad_batch.unsafe_offset(tid).unsafe_load(), Float32(-4.0), Float32(4.0))
    var m1 = beta1 * m1_batch.unsafe_offset(tid).unsafe_load() + (Float32(1.0) - beta1) * gk
    var m2 = beta2 * m2_batch.unsafe_offset(tid).unsafe_load() + (Float32(1.0) - beta2) * gk * gk
    m1_batch.unsafe_offset(tid).unsafe_store(m1)
    m2_batch.unsafe_offset(tid).unsafe_store(m2)
    var mh = m1 * inv_b1
    var vh = m2 * inv_b2
    var upd = lr_t * mh / (sqrt(vh) + adam_eps)
    var nxt = _clamp(cur_theta - upd, _param_lo(k), _param_hi(k))
    theta_batch.unsafe_offset(tid).unsafe_store(nxt)


# ---------------------------------------------------------------------------
# CPU Analytic Reverse-Mode Reference (exact parity with GPU kernel)
# ---------------------------------------------------------------------------


def rasterize_uv_atlas_mask(mesh: NativeMesh, width: Int, height: Int) -> List[Float32]:
    """Rasterizes `mesh` UV triangles into a `[width * height]` binary coverage mask (`1.0` inside, `0.0` outside)."""
    var w = max(1, width)
    var h = max(1, height)
    var mask = List[Float32](length=w * h, fill=Float32(0.0))
    var vc = mesh.vertex_count()
    var fc = len(mesh.indices) // 3
    if vc < 3 or fc == 0 or len(mesh.texcoords) < vc * 2:
        return mask^
    var wf = Float32(w)
    var hf = Float32(h)
    for f in range(fc):
        var i0 = mesh.indices[f * 3]
        var i1 = mesh.indices[f * 3 + 1]
        var i2 = mesh.indices[f * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var x0 = mesh.texcoords[i0 * 2] * wf
        var y0 = mesh.texcoords[i0 * 2 + 1] * hf
        var x1 = mesh.texcoords[i1 * 2] * wf
        var y1 = mesh.texcoords[i1 * 2 + 1] * hf
        var x2 = mesh.texcoords[i2 * 2] * wf
        var y2 = mesh.texcoords[i2 * 2 + 1] * hf
        var det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < Float32(1.0e-8):
            continue
        var inv_det = Float32(1.0) / det
        var min_x = max(0, Int(min(x0, min(x1, x2))))
        var max_x = min(w - 1, Int(max(x0, max(x1, x2))))
        var min_y = max(0, Int(min(y0, min(y1, y2))))
        var max_y = min(h - 1, Int(max(y0, max(y1, y2))))
        for py in range(min_y, max_y + 1):
            var dy = Float32(py) + Float32(0.5) - y2
            for px in range(min_x, max_x + 1):
                var dx = Float32(px) + Float32(0.5) - x2
                var wa = ((y1 - y2) * dx + (x2 - x1) * dy) * inv_det
                var wb = ((y2 - y0) * dx + (x0 - x2) * dy) * inv_det
                var wc = Float32(1.0) - wa - wb
                if wa >= Float32(-1.0e-4) and wb >= Float32(-1.0e-4) and wc >= Float32(-1.0e-4):
                    mask[py * w + px] = Float32(1.0)
    return mask^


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
    sh9_ibl_weight: Float32 = Float32(0.0),
    gram_weight: Float32 = Float32(0.0),
    uv_mask: List[Float32] = List[Float32](),
    has_scene_sh9: Bool = False,
    scene_sh9: StaticTuple[Float32, 27] = StaticTuple[Float32, 27](fill=Float32(0.0)),
) -> Float32:
    """Compute Charbonnier-L1 + optional UV-atlas mask + scene SH9 IBL + 6-channel spatial Gram loss
    and exact analytic gradients for ALL 32 parameters."""
    var npix = width * height
    var has_mask = Int32(1 if len(uv_mask) >= npix else 0)
    var active_cnt = 0
    if has_mask != 0:
        for i in range(npix):
            if uv_mask[i] > Float32(0.0):
                active_cnt += 1
    else:
        active_cnt = npix
    var inv_active = Float32(1.0) / Float32(max(1, active_cnt))
    var step = Float32(1.0) / Float32(max(width, height))
    var tptr = FP(unsafe_from_address=Int(theta.unsafe_ptr()))
    var mask_ptr = FP(unsafe_from_address=Int(uv_mask.unsafe_ptr())) if has_mask != 0 else tptr
    var targ_ptr = FP(unsafe_from_address=Int(target_rgb.unsafe_ptr()))

    var sh_r: StaticTuple[Float32, 9]
    var sh_g: StaticTuple[Float32, 9]
    var sh_b: StaticTuple[Float32, 9]
    if has_scene_sh9:
        sh_r = StaticTuple[Float32, 9](fill=Float32(0.0))
        sh_g = StaticTuple[Float32, 9](fill=Float32(0.0))
        sh_b = StaticTuple[Float32, 9](fill=Float32(0.0))
        comptime for k in range(9):
            sh_r[k] = scene_sh9[k]
            sh_g[k] = scene_sh9[9 + k]
            sh_b[k] = scene_sh9[18 + k]
    else:
        sh_r, sh_g, sh_b = _default_studio_sh9(ambient)

    var acc_g = StaticTuple[Float32, GENOME_DIM](fill=Float32(0.0))
    var loss_acc: Float32 = 0.0

    var gram_diff6 = StaticTuple[Float32, 36](fill=Float32(0.0))
    var gram_loss_val = Float32(0.0)
    var pred_rgb = List[Float32]()
    if gram_weight > Float32(0.0):
        pred_rgb = List[Float32](length=npix * 3, fill=Float32(0.0))
        for py in range(height):
            var v = (Float32(py) + Float32(0.5)) / Float32(height)
            for px in range(width):
                var u = (Float32(px) + Float32(0.5)) / Float32(width)
                var pr, pg, pb = _eval_ggx_pixel_sh9(
                    tptr, u, v, step, lx, ly, lz, light_int, ambient, sh9_ibl_weight, sh_r, sh_g, sh_b
                )
                var idx = (py * width + px) * 3
                pred_rgb[idx] = pr
                pred_rgb[idx + 1] = pg
                pred_rgb[idx + 2] = pb
        var p_ptr = FP(unsafe_from_address=Int(pred_rgb.unsafe_ptr()))
        for py in range(height):
            for px in range(width):
                var p_idx = py * width + px
                if has_mask != 0 and uv_mask[p_idx] <= Float32(0.0):
                    continue
                var fp = _spatial_feat6(p_ptr, px, py, width, height)
                var ft = _spatial_feat6(targ_ptr, px, py, width, height)
                comptime for a in range(6):
                    comptime for b in range(6):
                        gram_diff6[a * 6 + b] += (fp[a] * fp[b] - ft[a] * ft[b]) * inv_active
        comptime for k in range(36):
            gram_loss_val += gram_diff6[k] * gram_diff6[k]
        gram_loss_val = gram_weight * gram_loss_val / Float32(36.0)

    var p_ptr_b = FP(unsafe_from_address=Int(pred_rgb.unsafe_ptr())) if len(pred_rgb) > 0 else tptr
    for py in range(height):
        var v = (Float32(py) + Float32(0.5)) / Float32(height)
        for px in range(width):
            var p_idx = py * width + px
            var active = has_mask == 0 or uv_mask[p_idx] > Float32(0.0)
            var extra_r = Float32(0.0)
            var extra_g = Float32(0.0)
            var extra_b = Float32(0.0)
            if gram_weight > Float32(0.0):
                extra_r, extra_g, extra_b = _gram6_pixel_rgb_grad(
                    p_ptr_b, mask_ptr, has_mask, px, py, width, height, gram_diff6, gram_weight, inv_active
                )
            if active or (gram_weight > Float32(0.0) and (extra_r != Float32(0.0) or extra_g != Float32(0.0) or extra_b != Float32(0.0))):
                var u = (Float32(px) + Float32(0.5)) / Float32(width)
                var idx = p_idx * 3
                var l_pix = _accum_pixel_forward_and_grad(
                    tptr,
                    u,
                    v,
                    step,
                    target_rgb[idx],
                    target_rgb[idx + 1],
                    target_rgb[idx + 2],
                    lx,
                    ly,
                    lz,
                    light_int,
                    ambient,
                    inv_active if active else Float32(0.0),
                    acc_g,
                    sh9_ibl_weight,
                    sh_r,
                    sh_g,
                    sh_b,
                    extra_r,
                    extra_g,
                    extra_b,
                )
                if active:
                    loss_acc += l_pix

    var _ka_theta = Int(Pointer(to=theta))
    var _ka_mask = Int(Pointer(to=uv_mask))
    var _ka_pred = Int(Pointer(to=pred_rgb))
    var _ka_targ = Int(Pointer(to=target_rgb))
    _ = _ka_theta
    _ = _ka_mask
    _ = _ka_pred
    _ = _ka_targ
    for k in range(GENOME_DIM):
        grad[k] = acc_g[k]
    return loss_acc * inv_active + gram_loss_val


def eval_analytic_grad(
    recipe: ProceduralMaterialRecipe,
    target_rgb: List[Float32],
    width: Int,
    height: Int,
    mut out_grad: List[Float32],
    light_dir: Vec3 = Vec3(0.35, 0.45, 0.82),
    light_intensity: Float32 = 1.35,
    ambient: Float32 = 0.25,
) -> Float32:
    """Public helper writing `out_grad[32]` and returning loss for unit testing and inspection."""
    var l = light_dir.normalized()
    if len(out_grad) != GENOME_DIM:
        out_grad = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    return _eval_loss_and_grad_cpu(
        recipe.params, target_rgb, width, height, l.x, l.y, l.z, light_intensity, ambient, out_grad
    )


# ---------------------------------------------------------------------------
# Pure-Mojo PNG & JPEG Image File Loader for Reference Photos
# ---------------------------------------------------------------------------


def load_image_rgb_linear(
    path: String,
    mut out_width: Int,
    mut out_height: Int,
    max_size: Int = 64,
) raises -> List[Float32]:
    """Load a PNG or JPEG reference photo using pure-Mojo decoders and convert to linear RGB `[0, 1]`.

    Box-downsamples oversized photos to fit within `max_size x max_size` for fast inverse fitting.
    """
    var raw = read_bytes(path)
    if len(raw) < 8:
        raise Error("load_image_rgb_linear: file missing or too small: " + path)

    var img: NativeImage
    if raw[0] == 0x89 and raw[1] == 0x50 and raw[2] == 0x4E and raw[3] == 0x47:
        img = decode_png(raw, maximum_size=2048)
    elif raw[0] == 0xFF and raw[1] == 0xD8:
        img = decode_jpeg(raw, maximum_size=2048)
    else:
        raise Error("load_image_rgb_linear: unsupported image format (expected PNG or JPEG): " + path)

    if not img.valid or img.width <= 0 or img.height <= 0 or len(img.pixels) < img.width * img.height:
        raise Error("load_image_rgb_linear: failed to decode image: " + path)

    var cap = max(4, max_size)
    var out_w = img.width
    var out_h = img.height
    if out_w > cap or out_h > cap:
        if out_w >= out_h:
            out_h = max(1, (out_h * cap) // out_w)
            out_w = cap
        else:
            out_w = max(1, (out_w * cap) // out_h)
            out_h = cap

    var rgb = List[Float32](length=out_w * out_h * 3, fill=Float32(0.0))
    for oy in range(out_h):
        var sy0 = (oy * img.height) // out_h
        var sy1 = max(sy0 + 1, ((oy + 1) * img.height) // out_h)
        for ox in range(out_w):
            var sx0 = (ox * img.width) // out_w
            var sx1 = max(sx0 + 1, ((ox + 1) * img.width) // out_w)
            var ar: Float32 = 0.0
            var ag: Float32 = 0.0
            var ab: Float32 = 0.0
            var cnt = 0
            for sy in range(sy0, min(img.height, sy1)):
                var row = sy * img.width
                for sx in range(sx0, min(img.width, sx1)):
                    var p = img.pixels[row + sx]
                    ar += srgb_u8_to_linear(Int((p >> UInt32(16)) & UInt32(0xFF)))
                    ag += srgb_u8_to_linear(Int((p >> UInt32(8)) & UInt32(0xFF)))
                    ab += srgb_u8_to_linear(Int(p & UInt32(0xFF)))
                    cnt += 1
            var inv_c = Float32(1.0) / Float32(max(1, cnt))
            var dst = (oy * out_w + ox) * 3
            rgb[dst] = ar * inv_c
            rgb[dst + 1] = ag * inv_c
            rgb[dst + 2] = ab * inv_c
    out_width = out_w
    out_height = out_h
    return rgb^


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
        var updated_fstr = "00" + fstr
        fstr = updated_fstr^
    elif frac < 100:
        var updated_fstr = "0" + fstr
        fstr = updated_fstr^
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
                albedo.pixels[idx] = _pack_argb_srgb_f32(ar, ag, ab)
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
# Diverse Preset Initializers & Multi-Start GPU/CPU Adam Inverse Fitter
# ---------------------------------------------------------------------------


def _default_genome(seed_preset: Int) -> List[Float32]:
    """Generate diverse initial procedural PBR genomes for multi-start optimization."""
    var p = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    p[P_BASE_SCALE] = Float32(1.0)
    p[P_FBM_FREQ] = Float32(4.25)
    p[P_RIDGED_FREQ] = Float32(4.25)
    p[P_VORONOI_FREQ] = Float32(4.25)
    p[P_STREAK_ANISO] = Float32(4.0)
    p[P_BRICK_COLS] = Float32(4.25)
    p[P_BRICK_ROWS] = Float32(4.25)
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
    var sh9_ibl_weight: Float32
    var gram_loss_weight: Float32
    var has_scene_sh9: Bool
    var scene_sh9: StaticTuple[Float32, 27]

    def __init__(
        out self,
        num_starts: Int = 5,
        steps: Int = 40,
        lr: Float32 = 0.06,
        use_gpu: Bool = True,
        light_dir: Vec3 = Vec3(0.35, 0.45, 0.82),
        light_intensity: Float32 = 1.35,
        ambient: Float32 = 0.25,
        sh9_ibl_weight: Float32 = 0.35,
        gram_loss_weight: Float32 = 0.05,
    ):
        self.num_starts = max(1, num_starts)
        self.steps = max(1, steps)
        self.lr = lr
        self.use_gpu = use_gpu
        self.light_dir = light_dir
        self.light_intensity = light_intensity
        self.ambient = ambient
        self.sh9_ibl_weight = sh9_ibl_weight
        self.gram_loss_weight = gram_loss_weight
        self.has_scene_sh9 = False
        self.scene_sh9 = StaticTuple[Float32, 27](fill=Float32(0.0))

    def set_scene_sh9(
        mut self,
        sh_r: StaticTuple[Float32, 9],
        sh_g: StaticTuple[Float32, 9],
        sh_b: StaticTuple[Float32, 9],
        weight: Float32 = Float32(1.0),
    ):
        """Attach scene 9-band SH diffuse IBL coefficients (`27` floats) for GPU/CPU fitting."""
        comptime for k in range(9):
            self.scene_sh9[k] = sh_r[k]
            self.scene_sh9[9 + k] = sh_g[k]
            self.scene_sh9[18 + k] = sh_b[k]
        self.has_scene_sh9 = True
        self.sh9_ibl_weight = _clamp(weight, Float32(0.0), Float32(1.0))


struct MaterialFitResult(Copyable, Movable):
    var recipe: ProceduralMaterialRecipe
    var initial_loss: Float32
    var final_loss: Float32
    var loss_history: List[Float32]
    var used_gpu: Bool
    var used_gpu_backward: Bool
    var gpu_stream: Int

    def __init__(
        out self,
        var recipe: ProceduralMaterialRecipe,
        initial_loss: Float32,
        final_loss: Float32,
        var loss_history: List[Float32],
        used_gpu: Bool,
        used_gpu_backward: Bool = False,
        gpu_stream: Int = 0,
    ):
        self.recipe = recipe^
        self.initial_loss = initial_loss
        self.final_loss = final_loss
        self.loss_history = loss_history^
        self.used_gpu = used_gpu
        self.used_gpu_backward = used_gpu_backward
        self.gpu_stream = gpu_stream


def _fit_batched_gpu(
    ctx: DeviceContext[],
    starts: List[List[Float32]],
    target_rgb: List[Float32],
    width: Int,
    height: Int,
    cfg: MaterialFitConfig,
    name: String,
    uv_mask: List[Float32] = List[Float32](),
) raises -> MaterialFitResult:
    """Execute ALL multi-start forward + analytic-backward + Adam iterations on MAX GPU."""
    var ns = len(starts)
    var npix = width * height
    var l = cfg.light_dir.normalized()
    var stream_h = max_stream_handle(ctx)
    var has_mask = Int32(1 if len(uv_mask) >= npix else 0)
    var active_cnt = 0
    if has_mask != 0:
        for i in range(npix):
            if uv_mask[i] > Float32(0.0):
                active_cnt += 1
    else:
        active_cnt = npix
    var inv_active = Float32(1.0) / Float32(max(1, active_cnt))
    var has_sh9 = Int32(1 if cfg.has_scene_sh9 else 0)

    var h_theta = ctx.enqueue_create_host_buffer[DType.float32](ns * GENOME_DIM)
    var h_target = ctx.enqueue_create_host_buffer[DType.float32](npix * 3)
    var h_mask = ctx.enqueue_create_host_buffer[DType.float32](max(1, npix))
    var h_sh9 = ctx.enqueue_create_host_buffer[DType.float32](27)
    var h_zeros = ctx.enqueue_create_host_buffer[DType.float32](ns * GENOME_DIM)
    var h_init_best = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var h_loss = ctx.enqueue_create_host_buffer[DType.float32](ns)

    var d_theta = ctx.enqueue_create_buffer[DType.float32](ns * GENOME_DIM)
    var d_grad = ctx.enqueue_create_buffer[DType.float32](ns * GENOME_DIM)
    var d_m1 = ctx.enqueue_create_buffer[DType.float32](ns * GENOME_DIM)
    var d_m2 = ctx.enqueue_create_buffer[DType.float32](ns * GENOME_DIM)
    var d_best_theta = ctx.enqueue_create_buffer[DType.float32](ns * GENOME_DIM)
    var d_best_loss = ctx.enqueue_create_buffer[DType.float32](ns)
    var d_loss = ctx.enqueue_create_buffer[DType.float32](ns)
    var d_target = ctx.enqueue_create_buffer[DType.float32](npix * 3)
    var d_mask = ctx.enqueue_create_buffer[DType.float32](max(1, npix))
    var d_sh9 = ctx.enqueue_create_buffer[DType.float32](27)
    var d_pred_scratch = ctx.enqueue_create_buffer[DType.float32](
        ns * npix * 3 if cfg.gram_loss_weight > Float32(0.0) else 1
    )
    ctx.synchronize()

    for s in range(ns):
        h_init_best[s] = Float32(1.0e9)
        for k in range(GENOME_DIM):
            h_theta[s * GENOME_DIM + k] = starts[s][k]
            h_zeros[s * GENOME_DIM + k] = Float32(0.0)
    _ = external_call["memcpy", Int](Int(h_target.unsafe_ptr()), Int(target_rgb.unsafe_ptr()), npix * 3 * 4)
    if has_mask != 0:
        _ = external_call["memcpy", Int](Int(h_mask.unsafe_ptr()), Int(uv_mask.unsafe_ptr()), npix * 4)
    else:
        for i in range(max(1, npix)):
            h_mask[i] = Float32(1.0)
    comptime for k in range(27):
        h_sh9[k] = cfg.scene_sh9[k]

    ctx.enqueue_copy(d_theta, h_theta)
    ctx.enqueue_copy(d_best_theta, h_theta)
    ctx.enqueue_copy(d_m1, h_zeros)
    ctx.enqueue_copy(d_m2, h_zeros)
    ctx.enqueue_copy(d_best_loss, h_init_best)
    ctx.enqueue_copy(d_target, h_target)
    ctx.enqueue_copy(d_mask, h_mask)
    ctx.enqueue_copy(d_sh9, h_sh9)

    var adam_total = ns * GENOME_DIM
    var adam_block = 32
    var adam_grid = (adam_total + adam_block - 1) // adam_block

    var beta1: Float32 = 0.9
    var beta2: Float32 = 0.999
    var b1_t: Float32 = 1.0
    var b2_t: Float32 = 1.0

    # Initial forward + analytic backward on GPU
    ctx.enqueue_function[_diff_material_grad_gpu_kernel](
        _dptr(d_theta),
        _dptr(d_target),
        _dptr(d_mask),
        _dptr(d_sh9),
        _dptr(d_pred_scratch),
        _dptr(d_loss),
        _dptr(d_grad),
        Int32(ns),
        Int32(width),
        Int32(height),
        l.x,
        l.y,
        l.z,
        cfg.light_intensity,
        cfg.ambient,
        cfg.sh9_ibl_weight,
        cfg.gram_loss_weight,
        has_mask,
        has_sh9,
        inv_active,
        grid_dim=ns,
        block_dim=_GPU_GRAD_BLOCK,
    )
    ctx.enqueue_copy(h_loss, d_loss)
    ctx.synchronize()

    var init_loss = h_loss[0]
    for s in range(1, ns):
        if h_loss[s] < init_loss:
            init_loss = h_loss[s]
    var history = List[Float32](capacity=cfg.steps + 1)
    history.append(init_loss)

    # Full batched Adam optimization loop resident on MAX GPU (zero host copies per step!)
    for step_idx in range(cfg.steps):
        var prog = Float32(step_idx) / Float32(max(1, cfg.steps))
        var lr_t = cfg.lr * (Float32(0.15) + Float32(0.85) * Float32(0.5) * (Float32(1.0) + cos(PI_F32 * prog)))
        b1_t *= beta1
        b2_t *= beta2
        var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
        var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)

        ctx.enqueue_function[_diff_material_adam_gpu_kernel](
            _dptr(d_theta),
            _dptr(d_grad),
            _dptr(d_m1),
            _dptr(d_m2),
            _dptr(d_loss),
            _dptr(d_best_loss),
            _dptr(d_best_theta),
            Int32(ns),
            lr_t,
            inv_b1,
            inv_b2,
            Int32(1),
            grid_dim=adam_grid,
            block_dim=adam_block,
        )
        ctx.enqueue_function[_diff_material_grad_gpu_kernel](
            _dptr(d_theta),
            _dptr(d_target),
            _dptr(d_mask),
            _dptr(d_sh9),
            _dptr(d_pred_scratch),
            _dptr(d_loss),
            _dptr(d_grad),
            Int32(ns),
            Int32(width),
            Int32(height),
            l.x,
            l.y,
            l.z,
            cfg.light_intensity,
            cfg.ambient,
            cfg.sh9_ibl_weight,
            cfg.gram_loss_weight,
            has_mask,
            has_sh9,
            inv_active,
            grid_dim=ns,
            block_dim=_GPU_GRAD_BLOCK,
        )

    # Record final best checkpoint
    ctx.enqueue_function[_diff_material_adam_gpu_kernel](
        _dptr(d_theta),
        _dptr(d_grad),
        _dptr(d_m1),
        _dptr(d_m2),
        _dptr(d_loss),
        _dptr(d_best_loss),
        _dptr(d_best_theta),
        Int32(ns),
        Float32(0.0),
        Float32(1.0),
        Float32(1.0),
        Int32(0),
        grid_dim=adam_grid,
        block_dim=adam_block,
    )
    ctx.enqueue_copy(h_loss, d_best_loss)
    ctx.enqueue_copy(h_theta, d_best_theta)
    ctx.synchronize()

    var best_s = 0
    for s in range(1, ns):
        if h_loss[s] < h_loss[best_s]:
            best_s = s
    var best_loss = h_loss[best_s]
    history.append(best_loss)

    var best_theta = List[Float32](capacity=GENOME_DIM)
    for k in range(GENOME_DIM):
        best_theta.append(h_theta[best_s * GENOME_DIM + k])

    return MaterialFitResult(
        ProceduralMaterialRecipe(name, best_theta^),
        init_loss,
        best_loss,
        history^,
        True,
        True,
        stream_h,
    )


def fit_material_from_rgb(
    target_rgb: List[Float32],
    width: Int,
    height: Int,
    cfg: MaterialFitConfig = MaterialFitConfig(),
    name: String = "fitted_pbr",
    shared_ctx: Optional[DeviceContext[]] = None,
    uv_mask: List[Float32] = List[Float32](),
) -> MaterialFitResult:
    """Inverse-fit a compact 32-param `ProceduralMaterialRecipe` to a target linear RGB photo.

    Supports optional UV-atlas triangle coverage mask (`uv_mask`), uploaded scene SH9 diffuse IBL
    coefficients (`cfg.set_scene_sh9`), and differentiable 6-channel spatial Gram loss (`cfg.gram_loss_weight`).
    """
    var starts = List[List[Float32]](capacity=cfg.num_starts)
    for s in range(cfg.num_starts):
        starts.append(_default_genome(s))

    if cfg.use_gpu or Bool(shared_ctx):
        try:
            if shared_ctx:
                return _fit_batched_gpu(shared_ctx.value(), starts, target_rgb, width, height, cfg, name, uv_mask)
            var ctx = open_max_context()
            return _fit_batched_gpu(ctx, starts, target_rgb, width, height, cfg, name, uv_mask)
        except:
            pass

    # Deterministic CPU fallback with the exact same 32-param analytic reverse-mode equations
    var l = cfg.light_dir.normalized()
    var grad = List[Float32](length=GENOME_DIM, fill=Float32(0.0))
    var best_start = 0
    var best_init_score = Float32(1.0e9)
    for s in range(cfg.num_starts):
        var sc = _eval_loss_and_grad_cpu(
            starts[s], target_rgb, width, height, l.x, l.y, l.z, cfg.light_intensity, cfg.ambient, grad,
            cfg.sh9_ibl_weight, cfg.gram_loss_weight, uv_mask, cfg.has_scene_sh9, cfg.scene_sh9,
        )
        if sc < best_init_score:
            best_init_score = sc
            best_start = s

    var theta = starts[best_start].copy()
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
        theta, target_rgb, width, height, l.x, l.y, l.z, cfg.light_intensity, cfg.ambient, grad,
        cfg.sh9_ibl_weight, cfg.gram_loss_weight, uv_mask, cfg.has_scene_sh9, cfg.scene_sh9,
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
            theta, target_rgb, width, height, l.x, l.y, l.z, cfg.light_intensity, cfg.ambient, grad,
            cfg.sh9_ibl_weight, cfg.gram_loss_weight, uv_mask, cfg.has_scene_sh9, cfg.scene_sh9,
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
        False,
        False,
        0,
    )


def fit_material_from_image_file(
    path: String,
    cfg: MaterialFitConfig = MaterialFitConfig(num_starts=5, steps=35, lr=0.07, use_gpu=True),
    name: String = "photo_pbr",
    fit_size: Int = 32,
    shared_ctx: Optional[DeviceContext[]] = None,
) raises -> MaterialFitResult:
    """Load a real PNG or JPEG reference photo and fit a `<2 KB` `ProceduralMaterialRecipe`."""
    var w = 0
    var h = 0
    var rgb = load_image_rgb_linear(path, w, h, max_size=fit_size)
    return fit_material_from_rgb(rgb, w, h, cfg, name, shared_ctx=shared_ctx)


def eval_sh9_ibl(
    nx: Float32,
    ny: Float32,
    nz: Float32,
    sh_r: StaticTuple[Float32, 9],
    sh_g: StaticTuple[Float32, 9],
    sh_b: StaticTuple[Float32, 9],
) -> Vec3:
    """Evaluates 2nd-order 9-band Spherical Harmonics diffuse IBL irradiance for unit normal `(nx,ny,nz)`."""
    comptime C0: Float32 = 0.28209479
    comptime C1: Float32 = 0.48860251
    comptime C2: Float32 = 1.09254843
    comptime C3: Float32 = 0.31539157
    comptime C4: Float32 = 0.54627422
    var b0 = C0
    var b1 = C1 * ny
    var b2 = C1 * nz
    var b3 = C1 * nx
    var b4 = C2 * nx * ny
    var b5 = C2 * ny * nz
    var b6 = C3 * (Float32(3.0) * nz * nz - Float32(1.0))
    var b7 = C2 * nx * nz
    var b8 = C4 * (nx * nx - ny * ny)
    var r = max(Float32(0.0), sh_r[0]*b0 + sh_r[1]*b1 + sh_r[2]*b2 + sh_r[3]*b3 + sh_r[4]*b4 + sh_r[5]*b5 + sh_r[6]*b6 + sh_r[7]*b7 + sh_r[8]*b8)
    var g = max(Float32(0.0), sh_g[0]*b0 + sh_g[1]*b1 + sh_g[2]*b2 + sh_g[3]*b3 + sh_g[4]*b4 + sh_g[5]*b5 + sh_g[6]*b6 + sh_g[7]*b7 + sh_g[8]*b8)
    var b = max(Float32(0.0), sh_b[0]*b0 + sh_b[1]*b1 + sh_b[2]*b2 + sh_b[3]*b3 + sh_b[4]*b4 + sh_b[5]*b5 + sh_b[6]*b6 + sh_b[7]*b7 + sh_b[8]*b8)
    return Vec3(r, g, b)


def gram_texture_loss(
    pred_rgb: List[Float32],
    target_rgb: List[Float32],
    width: Int,
    height: Int,
) -> Float32:
    """Computes a translation-invariant 6-channel `[R, G, B, dL/dx, dL/dy, Laplacian]` Gram-matrix
    style texture loss between `pred_rgb` and `target_rgb` for stochastic PBR material fitting."""
    var n = width * height
    if n <= 0 or len(pred_rgb) < n * 3 or len(target_rgb) < n * 3:
        return Float32(0.0)
    var gp = List[Float32](length=36, fill=Float32(0.0))
    var gt = List[Float32](length=36, fill=Float32(0.0))
    var inv_n = Float32(1.0) / Float32(n)
    for y in range(height):
        var ym = max(0, y - 1)
        var yp = min(height - 1, y + 1)
        for x in range(width):
            var xm = max(0, x - 1)
            var xp = min(width - 1, x + 1)
            var i = (y * width + x) * 3
            var il = (y * width + xm) * 3
            var ir = (y * width + xp) * 3
            var iu = (ym * width + x) * 3
            var id_ = (yp * width + x) * 3
            var pl = Float32(0.299) * pred_rgb[i] + Float32(0.587) * pred_rgb[i + 1] + Float32(0.114) * pred_rgb[i + 2]
            var pl_l = Float32(0.299) * pred_rgb[il] + Float32(0.587) * pred_rgb[il + 1] + Float32(0.114) * pred_rgb[il + 2]
            var pl_r = Float32(0.299) * pred_rgb[ir] + Float32(0.587) * pred_rgb[ir + 1] + Float32(0.114) * pred_rgb[ir + 2]
            var pl_u = Float32(0.299) * pred_rgb[iu] + Float32(0.587) * pred_rgb[iu + 1] + Float32(0.114) * pred_rgb[iu + 2]
            var pl_d = Float32(0.299) * pred_rgb[id_] + Float32(0.587) * pred_rgb[id_ + 1] + Float32(0.114) * pred_rgb[id_ + 2]
            var fp = StaticTuple[Float32, 6](
                pred_rgb[i], pred_rgb[i + 1], pred_rgb[i + 2],
                pl_r - pl_l, pl_d - pl_u,
                Float32(4.0) * pl - pl_l - pl_r - pl_u - pl_d,
            )
            var tl = Float32(0.299) * target_rgb[i] + Float32(0.587) * target_rgb[i + 1] + Float32(0.114) * target_rgb[i + 2]
            var tl_l = Float32(0.299) * target_rgb[il] + Float32(0.587) * target_rgb[il + 1] + Float32(0.114) * target_rgb[il + 2]
            var tl_r = Float32(0.299) * target_rgb[ir] + Float32(0.587) * target_rgb[ir + 1] + Float32(0.114) * target_rgb[ir + 2]
            var tl_u = Float32(0.299) * target_rgb[iu] + Float32(0.587) * target_rgb[iu + 1] + Float32(0.114) * target_rgb[iu + 2]
            var tl_d = Float32(0.299) * target_rgb[id_] + Float32(0.587) * target_rgb[id_ + 1] + Float32(0.114) * target_rgb[id_ + 2]
            var ft = StaticTuple[Float32, 6](
                target_rgb[i], target_rgb[i + 1], target_rgb[i + 2],
                tl_r - tl_l, tl_d - tl_u,
                Float32(4.0) * tl - tl_l - tl_r - tl_u - tl_d,
            )
            for a in range(6):
                for b in range(6):
                    gp[a * 6 + b] += fp[a] * fp[b]
                    gt[a * 6 + b] += ft[a] * ft[b]
    var loss = Float32(0.0)
    for k in range(36):
        var d = (gp[k] - gt[k]) * inv_n
        loss += d * d
    return loss / Float32(36.0)
