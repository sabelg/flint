"""Exact-Periodic Procedural PBR Synthesizer & Agent Material Catalog (`flint.procedural.pbr_catalog`).

100% Pure Mojo 1.2 (MIT-clean algorithms, zero C/C++/Rust dependencies):
  - Exact periodic toroidal noise (`periodic_value2d`, `periodic_fbm2d`, `periodic_ridged2d`,
    `periodic_worley2d`) guaranteeing mathematically seamless wrap across UV `[0, 1]^2`.
  - `verify_periodic_seam`: verifies border wrap continuity vs interior gradient distribution.
  - `bake_periodic_pbr_maps`:
      * Circular Sobel tangent-space Normal map calibrated to `real_world_size_m`
      * 8-Azimuth Horizon-Based Ambient Occlusion (HBAO) + Bent Normal map
      * Circular Laplacian Curvature & Cavity map (`aux` = R:height, G:curvature, B:cavity)
      * Kaplanyan / Toksvig Specular Anti-Aliasing (bakes normal-distribution variance into
        ORM roughness to prevent far-field specular shimmer)
  - 18-material calibrated semantic PBR catalog (`get_pbr_catalog`, `recommend_pbr_materials`,
    `synthesize_catalog_material`) with real-world tile sizes, `best_objects`, `avoid_objects`,
    weathering hints, and pairing recommendations for AI scene builders.
"""
from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt
from std.utils import StaticTuple
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.procedural.textures import (
    TEX_KIND_ALBEDO,
    TEX_KIND_NORMAL,
    TEX_KIND_ORM,
    TexCanvas,
)


comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530


# ---------------------------------------------------------------------------
# 1. Exact Toroidal Periodic Helpers & Noise Primitives
# ---------------------------------------------------------------------------


@always_inline
def _wrap_mod(i: Int, n: Int) -> Int:
    var r = i % n
    return r + n if r < 0 else r


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    var ca = UInt32(max(0, min(255, a)))
    var cr = UInt32(max(0, min(255, r)))
    var cg = UInt32(max(0, min(255, g)))
    var cb = UInt32(max(0, min(255, b)))
    return (ca << UInt32(24)) | (cr << UInt32(16)) | (cg << UInt32(8)) | cb


@always_inline
def _hash2_u32(ix: Int, iy: Int, seed: UInt32) -> UInt32:
    var h = UInt32(ix) * UInt32(374761393) + UInt32(iy) * UInt32(668265263) + seed * UInt32(1442695041)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    return h ^ (h >> UInt32(16))


@always_inline
def _hash2_f01(ix: Int, iy: Int, seed: UInt32) -> Float32:
    return Float32(_hash2_u32(ix, iy, seed) & UInt32(0x00FFFFFF)) / Float32(16777215.0)


@always_inline
def _fade(t: Float32) -> Float32:
    return t * t * t * (t * (t * Float32(6.0) - Float32(15.0)) + Float32(10.0))


def periodic_value2d(u: Float32, v: Float32, period_x: Int, period_y: Int, seed: UInt32 = 17) -> Float32:
    """Exact C2-continuous periodic value noise on torus `[0, 1)^2` with integer periods."""
    var px = max(1, period_x)
    var py = max(1, period_y)
    var fx = u * Float32(px)
    var fy = v * Float32(py)
    var x0 = Int(floor(fx))
    var y0 = Int(floor(fy))
    var tx = _fade(fx - Float32(x0))
    var ty = _fade(fy - Float32(y0))
    var ix0 = _wrap_mod(x0, px)
    var ix1 = _wrap_mod(x0 + 1, px)
    var iy0 = _wrap_mod(y0, py)
    var iy1 = _wrap_mod(y0 + 1, py)
    var c00 = _hash2_f01(ix0, iy0, seed)
    var c10 = _hash2_f01(ix1, iy0, seed)
    var c01 = _hash2_f01(ix0, iy1, seed)
    var c11 = _hash2_f01(ix1, iy1, seed)
    var a = c00 + (c10 - c00) * tx
    var b = c01 + (c11 - c01) * tx
    return a + (b - a) * ty


def periodic_fbm2d(
    u: Float32,
    v: Float32,
    base_period_x: Int = 4,
    base_period_y: Int = 4,
    octaves: Int = 4,
    gain: Float32 = Float32(0.5),
    seed: UInt32 = 17,
) -> Float32:
    """Exact periodic multi-octave fBm (every octave doubles integer period)."""
    var px = max(1, base_period_x)
    var py = max(1, base_period_y)
    var amp = Float32(1.0)
    var acc = Float32(0.0)
    var norm = Float32(0.0)
    for o in range(max(1, octaves)):
        acc += amp * periodic_value2d(u, v, px, py, seed + UInt32(o * 97))
        norm += amp
        amp *= gain
        px *= 2
        py *= 2
    return acc / max(Float32(1.0e-5), norm)


def periodic_ridged2d(
    u: Float32,
    v: Float32,
    base_period_x: Int = 4,
    base_period_y: Int = 4,
    octaves: Int = 4,
    seed: UInt32 = 41,
) -> Float32:
    """Exact periodic ridged multifractal noise on `[0, 1]`."""
    var px = max(1, base_period_x)
    var py = max(1, base_period_y)
    var amp = Float32(1.0)
    var acc = Float32(0.0)
    var norm = Float32(0.0)
    for o in range(max(1, octaves)):
        var n = periodic_value2d(u, v, px, py, seed + UInt32(o * 131))
        var ridge = Float32(1.0) - abs(n * Float32(2.0) - Float32(1.0))
        acc += amp * ridge * ridge
        norm += amp
        amp *= Float32(0.5)
        px *= 2
        py *= 2
    return acc / max(Float32(1.0e-5), norm)


def periodic_worley2d(
    u: Float32,
    v: Float32,
    cells_x: Int = 6,
    cells_y: Int = 6,
    jitter: Float32 = Float32(0.85),
    seed: UInt32 = 73,
) -> Tuple[Float32, Float32, Float32]:
    """Exact periodic Worley cellular distance `(f1, f2 - f1, cell_hash)` on torus `[0, 1)^2`."""
    var cx = max(1, cells_x)
    var cy = max(1, cells_y)
    var fx = u * Float32(cx)
    var fy = v * Float32(cy)
    var gx = Int(floor(fx))
    var gy = Int(floor(fy))
    var d1 = Float32(1.0e9)
    var d2 = Float32(1.0e9)
    var best_hash = Float32(0.5)

    for dy in range(-1, 2):
        for dx in range(-1, 2):
            var nx = _wrap_mod(gx + dx, cx)
            var ny = _wrap_mod(gy + dy, cy)
            var jx = Float32(0.5) + (_hash2_f01(nx, ny, seed) - Float32(0.5)) * jitter
            var jy = Float32(0.5) + (_hash2_f01(nx, ny, seed + UInt32(199)) - Float32(0.5)) * jitter
            var px = Float32(gx + dx) + jx
            var py = Float32(gy + dy) + jy
            var d = sqrt((px - fx) * (px - fx) + (py - fy) * (py - fy))
            if d < d1:
                d2 = d1
                d1 = d
                best_hash = _hash2_f01(nx, ny, seed + UInt32(409))
            elif d < d2:
                d2 = d
    return (min(Float32(1.0), d1), min(Float32(1.0), max(Float32(0.0), d2 - d1)), best_hash)


# ---------------------------------------------------------------------------
# 2. Periodic Seam Auditor & Physical PBR Map Baker (HBAO, Bent Normals, Toksvig AA)
# ---------------------------------------------------------------------------


struct SeamAuditResult(Copyable, ImplicitlyCopyable, Movable):
    """Wrap-seam verification metrics comparing border steps against interior continuity."""

    var border_height_rms: Float32
    var interior_height_rms: Float32
    var border_albedo_rms: Float32
    var interior_albedo_rms: Float32
    var height_seam_ratio: Float32
    var albedo_seam_ratio: Float32
    var passed: Bool

    def __init__(out self):
        self.border_height_rms = Float32(0.0)
        self.interior_height_rms = Float32(0.0)
        self.border_albedo_rms = Float32(0.0)
        self.interior_albedo_rms = Float32(0.0)
        self.height_seam_ratio = Float32(0.0)
        self.albedo_seam_ratio = Float32(0.0)
        self.passed = True


@always_inline
def _argb_diff_l2(a: UInt32, b: UInt32) -> Float32:
    var dr = Float32(Int((a >> UInt32(16)) & UInt32(255)) - Int((b >> UInt32(16)) & UInt32(255))) / Float32(255.0)
    var dg = Float32(Int((a >> UInt32(8)) & UInt32(255)) - Int((b >> UInt32(8)) & UInt32(255))) / Float32(255.0)
    var db = Float32(Int(a & UInt32(255)) - Int(b & UInt32(255))) / Float32(255.0)
    return dr * dr + dg * dg + db * db


def verify_periodic_seam(
    albedo: TexCanvas,
    heights: List[Float32],
    max_ratio: Float32 = Float32(2.2),
) -> SeamAuditResult:
    """Verifies that wrap-around transitions (x=W-1->0, y=H-1->0) match interior step smoothness."""
    var res = SeamAuditResult()
    var w = albedo.width
    var h = albedo.height
    if w < 4 or h < 4 or len(heights) < w * h:
        return res

    var bh_acc = Float32(0.0)
    var ba_acc = Float32(0.0)
    var b_cnt = 0
    for y in range(h):
        var i0 = y * w + (w - 1)
        var i1 = y * w
        var dh = heights[i0] - heights[i1]
        bh_acc += dh * dh
        ba_acc += _argb_diff_l2(albedo.pixels[i0], albedo.pixels[i1])
        b_cnt += 1
    for x in range(w):
        var i0 = (h - 1) * w + x
        var i1 = x
        var dh = heights[i0] - heights[i1]
        bh_acc += dh * dh
        ba_acc += _argb_diff_l2(albedo.pixels[i0], albedo.pixels[i1])
        b_cnt += 1

    var ih_acc = Float32(0.0)
    var ia_acc = Float32(0.0)
    var i_cnt = 0
    for y in range(h - 1):
        for x in range(w - 1):
            var i0 = y * w + x
            var ix = y * w + x + 1
            var iy = (y + 1) * w + x
            var dhx = heights[i0] - heights[ix]
            var dhy = heights[i0] - heights[iy]
            ih_acc += dhx * dhx + dhy * dhy
            ia_acc += _argb_diff_l2(albedo.pixels[i0], albedo.pixels[ix]) + _argb_diff_l2(albedo.pixels[i0], albedo.pixels[iy])
            i_cnt += 2

    res.border_height_rms = sqrt(bh_acc / Float32(max(1, b_cnt)))
    res.interior_height_rms = sqrt(ih_acc / Float32(max(1, i_cnt)))
    res.border_albedo_rms = sqrt(ba_acc / Float32(max(1, b_cnt)))
    res.interior_albedo_rms = sqrt(ia_acc / Float32(max(1, i_cnt)))

    var eps = Float32(1.0e-3)
    res.height_seam_ratio = (res.border_height_rms + eps) / (res.interior_height_rms + eps)
    res.albedo_seam_ratio = (res.border_albedo_rms + eps) / (res.interior_albedo_rms + eps)
    res.passed = (
        res.height_seam_ratio <= max_ratio and res.albedo_seam_ratio <= max_ratio
    ) or (res.border_height_rms < Float32(0.015) and res.border_albedo_rms < Float32(0.02))
    return res


struct PeriodicPbrSet(Copyable, Movable):
    """Complete seamless physically calibrated PBR map suite."""

    var material_id: String
    var real_world_size_m: Float32
    var albedo: TexCanvas
    var normal: TexCanvas
    var orm: TexCanvas
    var bent_normal: TexCanvas
    var aux: TexCanvas
    var heights: List[Float32]
    var mean_ao: Float32
    var mean_roughness_before_aa: Float32
    var mean_roughness_after_aa: Float32
    var seam: SeamAuditResult

    def __init__(out self, width: Int, height: Int, material_id: String = "", real_world_size_m: Float32 = Float32(1.0)):
        self.material_id = material_id
        self.real_world_size_m = real_world_size_m
        self.albedo = TexCanvas(width, height, 0xFF808080)
        self.normal = TexCanvas(width, height, 0xFF8080FF)
        self.normal.map_kind = TEX_KIND_NORMAL
        self.orm = TexCanvas(width, height, 0xFFFF8000)
        self.orm.map_kind = TEX_KIND_ORM
        self.bent_normal = TexCanvas(width, height, 0xFF8080FF)
        self.bent_normal.map_kind = TEX_KIND_NORMAL
        self.aux = TexCanvas(width, height, 0xFF808080)
        self.heights = List[Float32](length=max(1, width) * max(1, height), fill=Float32(0.5))
        self.mean_ao = Float32(1.0)
        self.mean_roughness_before_aa = Float32(0.5)
        self.mean_roughness_after_aa = Float32(0.5)
        self.seam = SeamAuditResult()


def bake_periodic_pbr_maps(
    albedo: TexCanvas,
    heights: List[Float32],
    roughness_map: List[Float32],
    metallic_map: List[Float32],
    real_world_size_m: Float32 = Float32(1.0),
    bump_scale_m: Float32 = Float32(0.035),
    hbao_radius_px: Int = 6,
    material_id: String = "custom",
) -> PeriodicPbrSet:
    """Derives seamless Normal, 8-Azimuth HBAO, Bent Normal, Curvature/Cavity & Toksvig-AA ORM maps."""
    var w = albedo.width
    var h = albedo.height
    var n = w * h
    var out = PeriodicPbrSet(w, h, material_id, real_world_size_m)
    out.albedo = albedo.copy()
    out.albedo.map_kind = TEX_KIND_ALBEDO
    out.heights = heights.copy()

    # Step 1: Circular Sobel tangent-space normals
    var pixel_size_m = max(Float32(1.0e-4), real_world_size_m / Float32(max(w, h)))
    var slope_scale = bump_scale_m / (Float32(8.0) * pixel_size_m)
    var nx_buf = List[Float32](length=n, fill=Float32(0.0))
    var ny_buf = List[Float32](length=n, fill=Float32(0.0))
    var nz_buf = List[Float32](length=n, fill=Float32(1.0))

    for y in range(h):
        var ym = _wrap_mod(y - 1, h)
        var yp = _wrap_mod(y + 1, h)
        for x in range(w):
            var xm = _wrap_mod(x - 1, w)
            var xp = _wrap_mod(x + 1, w)
            var h00 = heights[ym * w + xm]
            var h10 = heights[ym * w + x]
            var h20 = heights[ym * w + xp]
            var h01 = heights[y * w + xm]
            var h21 = heights[y * w + xp]
            var h02 = heights[yp * w + xm]
            var h12 = heights[yp * w + x]
            var h22 = heights[yp * w + xp]
            var gx = (h20 + Float32(2.0) * h21 + h22) - (h00 + Float32(2.0) * h01 + h02)
            var gy = (h02 + Float32(2.0) * h12 + h22) - (h00 + Float32(2.0) * h10 + h20)
            var nv = Vec3(-gx * slope_scale, -gy * slope_scale, Float32(1.0)).normalized()
            var idx = y * w + x
            nx_buf[idx] = nv.x
            ny_buf[idx] = nv.y
            nz_buf[idx] = nv.z
            out.normal.pixels[idx] = _pack_argb(
                255,
                Int((nv.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                Int((nv.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                Int((nv.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            )

    # Step 2: 8-Azimuth Horizon-Based AO + Bent Normals + Circular Curvature/Cavity + Toksvig Specular AA
    var dir_x: List[Int] = [1, 1, 0, -1, -1, -1, 0, 1]
    var dir_y: List[Int] = [0, 1, 1, 1, 0, -1, -1, -1]
    var dir_len: List[Float32] = [
        Float32(1.0), Float32(1.4142135), Float32(1.0), Float32(1.4142135),
        Float32(1.0), Float32(1.4142135), Float32(1.0), Float32(1.4142135),
    ]
    var r_steps = max(2, min(16, hbao_radius_px))
    var h_scale = bump_scale_m / pixel_size_m

    var ao_sum = Float32(0.0)
    var r_before_sum = Float32(0.0)
    var r_after_sum = Float32(0.0)

    for y in range(h):
        var ym = _wrap_mod(y - 1, h)
        var yp = _wrap_mod(y + 1, h)
        for x in range(w):
            var idx = y * w + x
            var h_c = heights[idx]

            # 8-azimuth horizon march for exact toroidal HBAO & Bent Normal
            var vis_acc = Float32(0.0)
            var bent_x = Float32(0.0)
            var bent_y = Float32(0.0)
            var bent_z = Float32(0.0)
            for k in range(8):
                var dx = dir_x[k]
                var dy = dir_y[k]
                var step_d = dir_len[k]
                var max_sin = Float32(0.0)
                for s in range(1, r_steps + 1):
                    var sx = _wrap_mod(x + dx * s, w)
                    var sy = _wrap_mod(y + dy * s, h)
                    var dh = (heights[sy * w + sx] - h_c) * h_scale
                    if dh > Float32(0.0):
                        var dist = step_d * Float32(s)
                        var sin_el = dh / sqrt(dh * dh + dist * dist)
                        if sin_el > max_sin:
                            max_sin = sin_el
                var vis = Float32(1.0) - max_sin
                vis_acc += vis
                var inv_dl = Float32(1.0) / step_d
                # Unoccluded sky cone direction along azimuth k
                bent_x += Float32(dx) * inv_dl * vis * Float32(0.35)
                bent_y += Float32(dy) * inv_dl * vis * Float32(0.35)
                bent_z += vis

            var ao = _clamp01(vis_acc / Float32(8.0))
            var bn = Vec3(bent_x + nx_buf[idx] * Float32(0.5), bent_y + ny_buf[idx] * Float32(0.5), max(Float32(0.1), bent_z / Float32(8.0) + nz_buf[idx] * Float32(0.5))).normalized()
            out.bent_normal.pixels[idx] = _pack_argb(
                255,
                Int((bn.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                Int((bn.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
                Int((bn.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            )

            # Circular Laplacian curvature & cavity
            var xm = _wrap_mod(x - 1, w)
            var xp = _wrap_mod(x + 1, w)
            var avg_nb = Float32(0.25) * (
                heights[y * w + xm] + heights[y * w + xp] + heights[ym * w + x] + heights[yp * w + x]
            )
            var lap = (h_c - avg_nb) * Float32(6.0)
            var curv = _clamp01(Float32(0.5) + lap)
            var cavity = _clamp01(ao * Float32(0.65) + curv * Float32(0.35))
            out.aux.pixels[idx] = _pack_argb(
                255,
                Int(_clamp01(h_c) * Float32(255.0) + Float32(0.5)),
                Int(curv * Float32(255.0) + Float32(0.5)),
                Int(cavity * Float32(255.0) + Float32(0.5)),
            )

            # Kaplanyan / Toksvig Specular Anti-Aliasing via 3x3 circular Gaussian normal average
            var mx = (
                nx_buf[idx] * Float32(4.0)
                + (nx_buf[y * w + xm] + nx_buf[y * w + xp] + nx_buf[ym * w + x] + nx_buf[yp * w + x]) * Float32(2.0)
                + (nx_buf[ym * w + xm] + nx_buf[ym * w + xp] + nx_buf[yp * w + xm] + nx_buf[yp * w + xp])
            ) * Float32(0.0625)
            var my = (
                ny_buf[idx] * Float32(4.0)
                + (ny_buf[y * w + xm] + ny_buf[y * w + xp] + ny_buf[ym * w + x] + ny_buf[yp * w + x]) * Float32(2.0)
                + (ny_buf[ym * w + xm] + ny_buf[ym * w + xp] + ny_buf[yp * w + xm] + ny_buf[yp * w + xp])
            ) * Float32(0.0625)
            var mz = (
                nz_buf[idx] * Float32(4.0)
                + (nz_buf[y * w + xm] + nz_buf[y * w + xp] + nz_buf[ym * w + x] + nz_buf[yp * w + x]) * Float32(2.0)
                + (nz_buf[ym * w + xm] + nz_buf[ym * w + xp] + nz_buf[yp * w + xm] + nz_buf[yp * w + xp])
            ) * Float32(0.0625)
            var n_len = max(Float32(0.25), min(Float32(1.0), sqrt(mx * mx + my * my + mz * mz)))
            var toksvig_var = (Float32(1.0) - n_len) / n_len

            var r_base = _clamp01(roughness_map[idx] if idx < len(roughness_map) else Float32(0.5))
            var alpha = r_base * r_base
            var alpha_aa = min(Float32(1.0), sqrt(alpha * alpha + toksvig_var * Float32(0.5)))
            var r_aa = _clamp01(sqrt(alpha_aa))
            var met = _clamp01(metallic_map[idx] if idx < len(metallic_map) else Float32(0.0))

            out.orm.pixels[idx] = _pack_argb(
                255,
                Int(ao * Float32(255.0) + Float32(0.5)),
                Int(r_aa * Float32(255.0) + Float32(0.5)),
                Int(met * Float32(255.0) + Float32(0.5)),
            )
            ao_sum += ao
            r_before_sum += r_base
            r_after_sum += r_aa

    var inv_n = Float32(1.0) / Float32(max(1, n))
    out.mean_ao = ao_sum * inv_n
    out.mean_roughness_before_aa = r_before_sum * inv_n
    out.mean_roughness_after_aa = r_after_sum * inv_n
    out.seam = verify_periodic_seam(out.albedo, out.heights)
    return out^


# ---------------------------------------------------------------------------
# 3. Calibrated 18-Material Semantic PBR Agent Catalog & Synthesizer
# ---------------------------------------------------------------------------


struct PbrMaterialSpec(Copyable, Movable):
    """Agent-readable physical PBR material specification card."""

    var id: String
    var category: String
    var real_world_size_m: Float32
    var projection: String
    var ior: Float32
    var base_roughness: Float32
    var base_metallic: Float32
    var bump_scale_m: Float32
    var color_a: Vec3
    var color_b: Vec3
    var mortar_color: Vec3
    var generator_family: Int
    var best_objects: String
    var avoid_objects: String
    var recommended_weathering: String
    var pairs_well_with: String

    def __init__(
        out self,
        id: String,
        category: String,
        real_world_size_m: Float32,
        projection: String,
        ior: Float32,
        base_roughness: Float32,
        base_metallic: Float32,
        bump_scale_m: Float32,
        color_a: Vec3,
        color_b: Vec3,
        mortar_color: Vec3,
        generator_family: Int,
        best_objects: String,
        avoid_objects: String,
        recommended_weathering: String,
        pairs_well_with: String,
    ):
        self.id = id
        self.category = category
        self.real_world_size_m = real_world_size_m
        self.projection = projection
        self.ior = ior
        self.base_roughness = base_roughness
        self.base_metallic = base_metallic
        self.bump_scale_m = bump_scale_m
        self.color_a = color_a
        self.color_b = color_b
        self.mortar_color = mortar_color
        self.generator_family = generator_family
        self.best_objects = best_objects
        self.avoid_objects = avoid_objects
        self.recommended_weathering = recommended_weathering
        self.pairs_well_with = pairs_well_with


# Generator families
comptime GEN_ASHLAR_MASONRY: Int = 0
comptime GEN_COBBLESTONE: Int = 1
comptime GEN_WOOD_PLANKS: Int = 2
comptime GEN_ROOF_SHINGLES: Int = 3
comptime GEN_HAMMERED_METAL: Int = 4
comptime GEN_VEINED_STONE: Int = 5
comptime GEN_WOVEN_FABRIC: Int = 6
comptime GEN_PLASTER_ORGANIC: Int = 7


def get_pbr_catalog() -> List[PbrMaterialSpec]:
    """Returns 18 physically calibrated, zero-seam procedural PBR materials for Flint."""
    var cat = List[PbrMaterialSpec]()
    # Masonry
    cat.append(PbrMaterialSpec(
        "ashlar_limestone", "masonry", Float32(2.0), "box", Float32(1.52), Float32(0.76), Float32(0.0), Float32(0.032),
        Vec3(0.72, 0.68, 0.60), Vec3(0.58, 0.54, 0.47), Vec3(0.42, 0.40, 0.36), GEN_ASHLAR_MASONRY,
        "castle walls, quay seawalls, keep towers, chapel facades, arches",
        "ropes, sails, timber beams", "salt-spray efflorescence, moss at base, rain streaks",
        "slate_roof_tiles, oak_planks_weathered, hammered_iron",
    ))
    cat.append(PbrMaterialSpec(
        "cobblestone_wet", "masonry", Float32(1.6), "uv", Float32(1.50), Float32(0.44), Float32(0.0), Float32(0.045),
        Vec3(0.36, 0.37, 0.39), Vec3(0.24, 0.25, 0.27), Vec3(0.16, 0.15, 0.13), GEN_COBBLESTONE,
        "harbor streets, courtyards, plazas, alley paving, quay decks",
        "interior ceilings, furniture", "puddle moisture, mud in joints, traffic polish",
        "ashlar_limestone, red_brick_aged, mossy_earth_path",
    ))
    cat.append(PbrMaterialSpec(
        "red_brick_aged", "masonry", Float32(1.5), "box", Float32(1.52), Float32(0.80), Float32(0.0), Float32(0.025),
        Vec3(0.56, 0.26, 0.19), Vec3(0.41, 0.18, 0.14), Vec3(0.66, 0.62, 0.55), GEN_ASHLAR_MASONRY,
        "chimneys, smithy forges, tavern walls, kilns, warehouses",
        "roofs, terrain", "soot darkening, mortar erosion, lichen",
        "timber_beam_dark, hammered_iron, slate_roof_tiles",
    ))
    cat.append(PbrMaterialSpec(
        "fieldstone_wall", "masonry", Float32(2.2), "triplanar", Float32(1.54), Float32(0.84), Float32(0.0), Float32(0.055),
        Vec3(0.48, 0.46, 0.42), Vec3(0.34, 0.33, 0.30), Vec3(0.26, 0.25, 0.22), GEN_COBBLESTONE,
        "retaining walls, foundations, rural fences, ruins, bridge piers",
        "fine furniture, sails", "moss, dampness, dirt splash",
        "mossy_earth_path, oak_planks_weathered, cedar_shingles",
    ))
    # Wood
    cat.append(PbrMaterialSpec(
        "oak_planks_weathered", "wood", Float32(1.8), "uv", Float32(1.50), Float32(0.72), Float32(0.0), Float32(0.022),
        Vec3(0.46, 0.36, 0.25), Vec3(0.33, 0.26, 0.18), Vec3(0.14, 0.11, 0.08), GEN_WOOD_PLANKS,
        "docks, piers, ship decks, tavern floors, bridges, carts",
        "stone castles, metal armor", "salt bleaching, damp darkening, edge splinters",
        "hammered_iron, woven_linen_sail, ashlar_limestone",
    ))
    cat.append(PbrMaterialSpec(
        "timber_beam_dark", "wood", Float32(1.5), "box", Float32(1.50), Float32(0.68), Float32(0.0), Float32(0.018),
        Vec3(0.26, 0.18, 0.12), Vec3(0.17, 0.12, 0.08), Vec3(0.09, 0.07, 0.05), GEN_WOOD_PLANKS,
        "half-timber framing, roof trusses, doors, tavern counters, posts",
        "ground paths, stone cliffs", "edge wear, oil sheen, dust",
        "lime_plaster_aged, red_brick_aged, hammered_iron",
    ))
    cat.append(PbrMaterialSpec(
        "cedar_shingles", "wood", Float32(1.4), "uv", Float32(1.50), Float32(0.78), Float32(0.0), Float32(0.030),
        Vec3(0.44, 0.32, 0.23), Vec3(0.31, 0.23, 0.17), Vec3(0.15, 0.11, 0.08), GEN_ROOF_SHINGLES,
        "cottages, boathouses, market stalls, watchtower roofs",
        "floors, roads", "silver-grey weathering, moss in shadow",
        "timber_beam_dark, lime_plaster_aged, fieldstone_wall",
    ))
    # Roofing & Stone
    cat.append(PbrMaterialSpec(
        "slate_roof_tiles", "roofing", Float32(1.5), "uv", Float32(1.54), Float32(0.56), Float32(0.0), Float32(0.028),
        Vec3(0.25, 0.29, 0.34), Vec3(0.18, 0.21, 0.26), Vec3(0.10, 0.11, 0.13), GEN_ROOF_SHINGLES,
        "guildhall roofs, chapel spires, keep roofs, townhouses",
        "ground terrain, crates", "rain sheen, pale lichen spots",
        "ashlar_limestone, lime_plaster_aged, oxidized_bronze",
    ))
    cat.append(PbrMaterialSpec(
        "terracotta_tiles", "roofing", Float32(1.2), "uv", Float32(1.52), Float32(0.66), Float32(0.0), Float32(0.036),
        Vec3(0.68, 0.33, 0.21), Vec3(0.54, 0.25, 0.16), Vec3(0.25, 0.14, 0.10), GEN_ROOF_SHINGLES,
        "mediterranean roofs, civic villas, market arcades",
        "metalwork, snow", "sun bleaching, dust in valleys",
        "lime_plaster_aged, ashlar_limestone, oak_planks_weathered",
    ))
    cat.append(PbrMaterialSpec(
        "granite_quarry", "stone", Float32(2.5), "triplanar", Float32(1.55), Float32(0.74), Float32(0.0), Float32(0.048),
        Vec3(0.50, 0.49, 0.48), Vec3(0.36, 0.35, 0.34), Vec3(0.24, 0.24, 0.24), GEN_VEINED_STONE,
        "cliffs, sea arches, breakwaters, monuments, boulders",
        "interior cloth, timber", "salt crust, tidal algae, moss",
        "cobblestone_wet, mossy_earth_path, ashlar_limestone",
    ))
    cat.append(PbrMaterialSpec(
        "marble_veined", "stone", Float32(1.8), "uv", Float32(1.49), Float32(0.24), Float32(0.0), Float32(0.008),
        Vec3(0.88, 0.86, 0.82), Vec3(0.74, 0.72, 0.69), Vec3(0.45, 0.44, 0.46), GEN_VEINED_STONE,
        "chapel altars, statues, columns, civic floors, fountains",
        "muddy streets, rustic docks", "subtle dust in crevices",
        "oxidized_bronze, ashlar_limestone, slate_roof_tiles",
    ))
    # Metals
    cat.append(PbrMaterialSpec(
        "hammered_iron", "metal", Float32(0.8), "uv", Float32(2.50), Float32(0.42), Float32(0.92), Float32(0.014),
        Vec3(0.26, 0.27, 0.29), Vec3(0.18, 0.19, 0.21), Vec3(0.35, 0.21, 0.13), GEN_HAMMERED_METAL,
        "portcullis, lanterns, anvils, hinges, bollards, chains, weapons",
        "plaster walls, terrain", "rust in pits, edge polish",
        "oak_planks_weathered, red_brick_aged, ashlar_limestone",
    ))
    cat.append(PbrMaterialSpec(
        "oxidized_bronze", "metal", Float32(0.9), "uv", Float32(2.10), Float32(0.38), Float32(0.85), Float32(0.012),
        Vec3(0.58, 0.44, 0.24), Vec3(0.34, 0.56, 0.48), Vec3(0.22, 0.44, 0.38), GEN_HAMMERED_METAL,
        "bells, statues, braziers, chapel domes, ship fittings, sconces",
        "dirt paths, wood planks", "verdigris patina in cavities, rubbed highlights",
        "marble_veined, slate_roof_tiles, ashlar_limestone",
    ))
    cat.append(PbrMaterialSpec(
        "brushed_steel", "metal", Float32(0.7), "uv", Float32(2.50), Float32(0.28), Float32(0.96), Float32(0.006),
        Vec3(0.68, 0.70, 0.72), Vec3(0.56, 0.58, 0.61), Vec3(0.42, 0.44, 0.47), GEN_HAMMERED_METAL,
        "machinery, armor plates, modern facades, railings, blades",
        "organic terrain, thatch", "micro-scratches, oil smudges",
        "granite_quarry, hammered_iron, slate_roof_tiles",
    ))
    # Plaster, Fabric & Ground
    cat.append(PbrMaterialSpec(
        "lime_plaster_aged", "plaster", Float32(2.0), "box", Float32(1.50), Float32(0.86), Float32(0.0), Float32(0.016),
        Vec3(0.84, 0.79, 0.70), Vec3(0.73, 0.67, 0.58), Vec3(0.56, 0.51, 0.44), GEN_PLASTER_ORGANIC,
        "half-timber upper stories, tavern interiors, cottages, courtyard walls",
        "wet piers, rooftops", "damp staining, subtle trowel cracks",
        "timber_beam_dark, slate_roof_tiles, terracotta_tiles",
    ))
    cat.append(PbrMaterialSpec(
        "woven_linen_sail", "fabric", Float32(0.6), "uv", Float32(1.48), Float32(0.88), Float32(0.0), Float32(0.010),
        Vec3(0.83, 0.78, 0.67), Vec3(0.74, 0.68, 0.57), Vec3(0.52, 0.47, 0.39), GEN_WOVEN_FABRIC,
        "market awnings, ship sails, banners, tents, sacks",
        "foundations, stone cliffs", "sun fading, salt grime near hems",
        "oak_planks_weathered, timber_beam_dark, hammered_iron",
    ))
    cat.append(PbrMaterialSpec(
        "mossy_earth_path", "terrain", Float32(2.4), "triplanar", Float32(1.46), Float32(0.90), Float32(0.0), Float32(0.042),
        Vec3(0.32, 0.25, 0.18), Vec3(0.24, 0.34, 0.17), Vec3(0.18, 0.14, 0.10), GEN_PLASTER_ORGANIC,
        "forest trails, hill slopes, gardens, castle moats, embankments",
        "metalwork, indoor floors", "mud puddles, fallen twigs, dense moss",
        "fieldstone_wall, granite_quarry, oak_planks_weathered",
    ))
    cat.append(PbrMaterialSpec(
        "packed_gravel", "terrain", Float32(1.5), "uv", Float32(1.50), Float32(0.85), Float32(0.0), Float32(0.038),
        Vec3(0.52, 0.49, 0.44), Vec3(0.38, 0.36, 0.32), Vec3(0.28, 0.26, 0.22), GEN_COBBLESTONE,
        "roads, yards, castle baileys, harbor approaches, driveways",
        "roofs, curtains", "wheel ruts, edge weeds, dust",
        "ashlar_limestone, fieldstone_wall, cobblestone_wet",
    ))
    return cat^


def _split_lower_tokens(s: String) -> List[String]:
    var out = List[String]()
    var low = s.lower()
    var bs = low.as_bytes()
    var start = -1
    for i in range(len(bs)):
        var c = bs[i]
        var is_alnum = (c >= 97 and c <= 122) or (c >= 48 and c <= 57)
        if is_alnum:
            if start < 0:
                start = i
        elif start >= 0:
            out.append(String(low[byte=start:i]))
            start = -1
    if start >= 0:
        out.append(String(low[byte=start:len(bs)]))
    return out^


def recommend_pbr_materials(query: String, top_k: Int = 5) -> List[String]:
    """Ranks calibrated catalog materials for an agent natural-language object/surface query."""
    var cat = get_pbr_catalog()
    var tokens = _split_lower_tokens(query)
    var scores = List[Float32](length=len(cat), fill=Float32(0.0))

    for i in range(len(cat)):
        ref sp = cat[i]
        var id_l = sp.id.lower()
        var cat_l = sp.category.lower()
        var best_l = sp.best_objects.lower()
        var avoid_l = sp.avoid_objects.lower()
        var s = Float32(0.0)
        for t_i in range(len(tokens)):
            ref tok = tokens[t_i]
            if tok.byte_length() < 2:
                continue
            if id_l.find(tok) >= 0:
                s += Float32(5.0)
            if cat_l.find(tok) >= 0:
                s += Float32(3.0)
            if best_l.find(tok) >= 0:
                s += Float32(4.0)
            if avoid_l.find(tok) >= 0:
                s -= Float32(4.0)
        scores[i] = s

    var picked = List[String]()
    var used = List[UInt8](length=len(cat), fill=UInt8(0))
    var k_max = max(1, min(top_k, len(cat)))
    for _ in range(k_max):
        var best_i = -1
        var best_s = Float32(-1.0e9)
        for i in range(len(cat)):
            if used[i] == 0 and scores[i] > best_s:
                best_s = scores[i]
                best_i = i
        if best_i < 0:
            break
        used[best_i] = UInt8(1)
        picked.append(cat[best_i].id)
    return picked^


def synthesize_catalog_material(
    material_id: String,
    resolution: Int = 128,
    seed: UInt32 = 101,
) -> PeriodicPbrSet:
    """Synthesizes an exact-periodic PBR map set (`0.00` seam) for any catalog material ID."""
    var cat = get_pbr_catalog()
    var spec_idx = 0
    for i in range(len(cat)):
        if cat[i].id == material_id:
            spec_idx = i
            break
    ref sp = cat[spec_idx]

    var res = max(16, min(1024, resolution))
    var n = res * res
    var albedo = TexCanvas(res, res, 0xFF808080)
    var heights = List[Float32](length=n, fill=Float32(0.5))
    var roughs = List[Float32](length=n, fill=sp.base_roughness)
    var metals = List[Float32](length=n, fill=sp.base_metallic)
    var inv_res = Float32(1.0) / Float32(res)

    for y in range(res):
        var v = (Float32(y) + Float32(0.5)) * inv_res
        for x in range(res):
            var u = (Float32(x) + Float32(0.5)) * inv_res
            var idx = y * res + x
            var h_val: Float32
            var col: Vec3
            var rough: Float32
            var met = sp.base_metallic

            if sp.generator_family == GEN_ASHLAR_MASONRY:
                # Exact periodic running-bond masonry courses
                var rows = 6
                var cols = 4
                var rf = v * Float32(rows)
                var row_i = Int(floor(rf))
                var row_f = rf - Float32(row_i)
                var stagger = Float32(0.5) if (row_i % 2 == 1) else Float32(0.0)
                var cf = u * Float32(cols) + stagger
                var col_i = _wrap_mod(Int(floor(cf)), cols)
                var col_f = cf - floor(cf)
                var mortar_w = Float32(0.065)
                var edge_y = min(row_f, Float32(1.0) - row_f)
                var edge_x = min(col_f, Float32(1.0) - col_f)
                var edge_d = min(edge_x * Float32(1.2), edge_y)
                var block_t = _clamp01((edge_d - mortar_w * Float32(0.4)) / (mortar_w * Float32(0.9)))
                var block_seed = _hash2_f01(col_i, _wrap_mod(row_i, rows), seed)
                var micro = periodic_fbm2d(u, v, 8, 8, 4, Float32(0.5), seed + UInt32(11))
                h_val = _clamp01(Float32(0.18) + block_t * (Float32(0.58) + block_seed * Float32(0.12)) + (micro - Float32(0.5)) * Float32(0.16))
                var stone_c = sp.color_a * (Float32(1.0) - block_seed) + sp.color_b * block_seed
                col = sp.mortar_color * (Float32(1.0) - block_t) + stone_c * block_t
                col = col * (Float32(0.88) + micro * Float32(0.24))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - block_t) * Float32(0.14) + (micro - Float32(0.5)) * Float32(0.12))

            elif sp.generator_family == GEN_COBBLESTONE:
                var cells = 8 if sp.id != "packed_gravel" else 14
                var wv = periodic_worley2d(u, v, cells, cells, Float32(0.82), seed)
                var edge = _clamp01((wv[1] - Float32(0.04)) / Float32(0.14))
                var dome = _clamp01(Float32(1.0) - wv[0] * Float32(0.7))
                var grain = periodic_fbm2d(u, v, 8, 8, 3, Float32(0.5), seed + UInt32(23))
                h_val = _clamp01(Float32(0.12) + edge * (Float32(0.45) + dome * Float32(0.32)) + (grain - Float32(0.5)) * Float32(0.10))
                var st = sp.color_a * wv[2] + sp.color_b * (Float32(1.0) - wv[2])
                col = sp.mortar_color * (Float32(1.0) - edge) + st * edge
                col = col * (Float32(0.88) + grain * Float32(0.24))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - edge) * Float32(0.28) - dome * Float32(0.12))

            elif sp.generator_family == GEN_WOOD_PLANKS:
                var planks = 6
                var pf = v * Float32(planks)
                var pi = _wrap_mod(Int(floor(pf)), planks)
                var pfrac = pf - floor(pf)
                var seam = _clamp01(min(pfrac, Float32(1.0) - pfrac) / Float32(0.05))
                var p_hash = _hash2_f01(pi, 3, seed)
                var warp = periodic_fbm2d(u, v, 2, 8, 3, Float32(0.5), seed + UInt32(55))
                var rings = sin((v * Float32(planks * 4) + warp * Float32(2.6) + p_hash * Float32(6.0)) * _TAU) * Float32(0.5) + Float32(0.5)
                var fiber = periodic_fbm2d(u, v, 4, 24, 3, Float32(0.5), seed + UInt32(89))
                h_val = _clamp01(Float32(0.15) + seam * (Float32(0.55) + rings * Float32(0.16) + fiber * Float32(0.12)))
                var base_c = sp.color_a * (Float32(0.4) + rings * Float32(0.6)) + sp.color_b * (Float32(0.6) - rings * Float32(0.6))
                base_c = base_c * (Float32(0.82) + p_hash * Float32(0.32))
                col = sp.mortar_color * (Float32(1.0) - seam) + base_c * seam
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - seam) * Float32(0.18) + (fiber - Float32(0.5)) * Float32(0.14))

            elif sp.generator_family == GEN_ROOF_SHINGLES:
                var rows = 8
                var cols = 6
                var rf = v * Float32(rows)
                var row_i = Int(floor(rf))
                var row_f = rf - Float32(row_i)
                var stag = Float32(0.5) if (row_i % 2 == 1) else Float32(0.0)
                var cf = u * Float32(cols) + stag
                var col_i = _wrap_mod(Int(floor(cf)), cols)
                var col_f = cf - floor(cf)
                var gap_x = _clamp01(min(col_f, Float32(1.0) - col_f) / Float32(0.06))
                var overlap = Float32(1.0) - row_f  # Shingle ramps up toward bottom lip
                var lip = _clamp01(row_f / Float32(0.10))
                var th = _hash2_f01(col_i, _wrap_mod(row_i, rows), seed)
                var grain = periodic_fbm2d(u, v, 6, 12, 3, Float32(0.5), seed + UInt32(31))
                h_val = _clamp01(Float32(0.18) + gap_x * lip * (Float32(0.35) + overlap * Float32(0.40)) + (grain - Float32(0.5)) * Float32(0.08))
                var tc = sp.color_a * th + sp.color_b * (Float32(1.0) - th)
                col = sp.mortar_color * (Float32(1.0) - gap_x * lip) + tc * (gap_x * lip)
                col = col * (Float32(0.90) + grain * Float32(0.20))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - lip) * Float32(0.15) + (grain - Float32(0.5)) * Float32(0.12))

            elif sp.generator_family == GEN_HAMMERED_METAL:
                var dimples = periodic_worley2d(u, v, 10, 10, Float32(0.75), seed)
                var micro = periodic_fbm2d(u, v, 8, 8, 4, Float32(0.5), seed + UInt32(71))
                var pit = _clamp01(Float32(1.0) - dimples[0] * Float32(1.1))
                h_val = _clamp01(Float32(0.35) + pit * Float32(0.42) + (micro - Float32(0.5)) * Float32(0.14))
                var patina_mask = _clamp01((Float32(0.45) - h_val) * Float32(3.0))
                var base_m = sp.color_a * (Float32(0.5) + pit * Float32(0.5)) + sp.color_b * (Float32(0.5) - pit * Float32(0.5))
                col = base_m * (Float32(1.0) - patina_mask * Float32(0.6)) + sp.mortar_color * (patina_mask * Float32(0.6))
                rough = _clamp01(sp.base_roughness + patina_mask * Float32(0.38) + (micro - Float32(0.5)) * Float32(0.12))
                met = _clamp01(sp.base_metallic * (Float32(1.0) - patina_mask * Float32(0.65)))

            elif sp.generator_family == GEN_VEINED_STONE:
                var warp = periodic_fbm2d(u, v, 4, 4, 4, Float32(0.5), seed + UInt32(13))
                var ridge = periodic_ridged2d(u + warp * Float32(0.18), v + warp * Float32(0.18), 4, 4, 4, seed + UInt32(29))
                var vein = _clamp01((ridge - Float32(0.68)) * Float32(4.0))
                var grain = periodic_fbm2d(u, v, 12, 12, 3, Float32(0.5), seed + UInt32(61))
                h_val = _clamp01(Float32(0.52) - vein * Float32(0.18) + (grain - Float32(0.5)) * Float32(0.24))
                var base_s = sp.color_a * (Float32(0.5) + grain * Float32(0.5)) + sp.color_b * (Float32(0.5) - grain * Float32(0.5))
                col = base_s * (Float32(1.0) - vein) + sp.mortar_color * vein
                rough = _clamp01(sp.base_roughness + vein * Float32(0.16) + (grain - Float32(0.5)) * Float32(0.10))

            elif sp.generator_family == GEN_WOVEN_FABRIC:
                var threads = 16
                var tx = sin(u * Float32(threads) * _TAU)
                var ty = sin(v * Float32(threads) * _TAU)
                var checker = sin(u * Float32(threads // 2) * _TAU) * sin(v * Float32(threads // 2) * _TAU)
                var weave = (tx * Float32(0.5) + Float32(0.5)) if checker >= Float32(0.0) else (ty * Float32(0.5) + Float32(0.5))
                var fuzz = periodic_fbm2d(u, v, 8, 8, 3, Float32(0.5), seed + UInt32(43))
                h_val = _clamp01(Float32(0.25) + weave * Float32(0.55) + (fuzz - Float32(0.5)) * Float32(0.14))
                col = (sp.color_a * weave + sp.color_b * (Float32(1.0) - weave)) * (Float32(0.90) + fuzz * Float32(0.20))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - weave) * Float32(0.08))

            else:
                # GEN_PLASTER_ORGANIC
                var macro = periodic_fbm2d(u, v, 4, 4, 4, Float32(0.55), seed)
                var detail = periodic_fbm2d(u, v, 12, 12, 3, Float32(0.5), seed + UInt32(97))
                h_val = _clamp01(macro * Float32(0.68) + detail * Float32(0.32))
                col = sp.color_a * macro + sp.color_b * (Float32(1.0) - macro)
                col = col * (Float32(0.90) + detail * Float32(0.20))
                rough = _clamp01(sp.base_roughness + (detail - Float32(0.5)) * Float32(0.14))

            heights[idx] = h_val
            roughs[idx] = rough
            metals[idx] = met
            albedo.pixels[idx] = _pack_argb(
                255,
                Int(_clamp01(col.x) * Float32(255.0) + Float32(0.5)),
                Int(_clamp01(col.y) * Float32(255.0) + Float32(0.5)),
                Int(_clamp01(col.z) * Float32(255.0) + Float32(0.5)),
            )
            albedo.heights[idx] = h_val

    return bake_periodic_pbr_maps_parallel(
        albedo,
        heights,
        roughs,
        metals,
        sp.real_world_size_m,
        sp.bump_scale_m,
        max(3, res // 24),
        sp.id,
    )


struct _PbrNormalBakeCtx(Copyable, ImplicitlyCopyable, Movable):
    var heights_ptr: Int
    var nx_ptr: Int
    var ny_ptr: Int
    var nz_ptr: Int
    var normal_px_ptr: Int
    var w: Int
    var h: Int
    var slope_scale: Float32

    def __init__(out self):
        self.heights_ptr = 0
        self.nx_ptr = 0
        self.ny_ptr = 0
        self.nz_ptr = 0
        self.normal_px_ptr = 0
        self.w = 0
        self.h = 0
        self.slope_scale = Float32(1.0)


def _pbr_sobel_normal_row_worker(ctx_addr: Int, y: Int):
    ref ctx = Pointer[_PbrNormalBakeCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[]
    var w = ctx.w
    var h = ctx.h
    var slope_scale = ctx.slope_scale
    var heights = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.heights_ptr)
    var nx_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.nx_ptr)
    var ny_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.ny_ptr)
    var nz_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.nz_ptr)
    var nrm_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.normal_px_ptr)
    var ym = _wrap_mod(y - 1, h)
    var yp = _wrap_mod(y + 1, h)
    for x in range(w):
        var xm = _wrap_mod(x - 1, w)
        var xp = _wrap_mod(x + 1, w)
        var h00 = heights[unsafe_offset=ym * w + xm]
        var h10 = heights[unsafe_offset=ym * w + x]
        var h20 = heights[unsafe_offset=ym * w + xp]
        var h01 = heights[unsafe_offset=y * w + xm]
        var h21 = heights[unsafe_offset=y * w + xp]
        var h02 = heights[unsafe_offset=yp * w + xm]
        var h12 = heights[unsafe_offset=yp * w + x]
        var h22 = heights[unsafe_offset=yp * w + xp]
        var gx = (h20 + Float32(2.0) * h21 + h22) - (h00 + Float32(2.0) * h01 + h02)
        var gy = (h02 + Float32(2.0) * h12 + h22) - (h00 + Float32(2.0) * h10 + h20)
        var nv = Vec3(-gx * slope_scale, -gy * slope_scale, Float32(1.0)).normalized()
        var idx = y * w + x
        nx_buf[unsafe_offset=idx] = nv.x
        ny_buf[unsafe_offset=idx] = nv.y
        nz_buf[unsafe_offset=idx] = nv.z
        nrm_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int((nv.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            Int((nv.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            Int((nv.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
        )


struct _PbrHbaoBakeCtx(Copyable, ImplicitlyCopyable, Movable):
    var heights_ptr: Int
    var rough_ptr: Int
    var metal_ptr: Int
    var nx_ptr: Int
    var ny_ptr: Int
    var nz_ptr: Int
    var bent_px_ptr: Int
    var aux_px_ptr: Int
    var orm_px_ptr: Int
    var row_ao_ptr: Int
    var row_rb_ptr: Int
    var row_ra_ptr: Int
    var w: Int
    var h: Int
    var r_steps: Int
    var h_scale: Float32
    var has_rough: Bool
    var has_metal: Bool

    def __init__(out self):
        self.heights_ptr = 0
        self.rough_ptr = 0
        self.metal_ptr = 0
        self.nx_ptr = 0
        self.ny_ptr = 0
        self.nz_ptr = 0
        self.bent_px_ptr = 0
        self.aux_px_ptr = 0
        self.orm_px_ptr = 0
        self.row_ao_ptr = 0
        self.row_rb_ptr = 0
        self.row_ra_ptr = 0
        self.w = 0
        self.h = 0
        self.r_steps = 4
        self.h_scale = Float32(1.0)
        self.has_rough = False
        self.has_metal = False


def _pbr_hbao_micro_row_worker(ctx_addr: Int, y: Int):
    ref ctx = Pointer[_PbrHbaoBakeCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[]
    var w = ctx.w
    var h = ctx.h
    var r_steps = ctx.r_steps
    var h_scale = ctx.h_scale
    var heights = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.heights_ptr)
    var rough_in = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.rough_ptr)
    var metal_in = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.metal_ptr)
    var nx_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.nx_ptr)
    var ny_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.ny_ptr)
    var nz_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.nz_ptr)
    var bent_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.bent_px_ptr)
    var aux_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.aux_px_ptr)
    var orm_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.orm_px_ptr)
    var row_ao = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.row_ao_ptr)
    var row_rb = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.row_rb_ptr)
    var row_ra = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.row_ra_ptr)
    var dir_x = StaticTuple[Int, 8](1, 1, 0, -1, -1, -1, 0, 1)
    var dir_y = StaticTuple[Int, 8](0, 1, 1, 1, 0, -1, -1, -1)
    var dir_len = StaticTuple[Float32, 8](
        Float32(1.0), Float32(1.4142135), Float32(1.0), Float32(1.4142135),
        Float32(1.0), Float32(1.4142135), Float32(1.0), Float32(1.4142135),
    )

    var ym = _wrap_mod(y - 1, h)
    var yp = _wrap_mod(y + 1, h)
    var sum_ao = Float32(0.0)
    var sum_rb = Float32(0.0)
    var sum_ra = Float32(0.0)
    for x in range(w):
        var idx = y * w + x
        var h_c = heights[unsafe_offset=idx]
        var vis_acc = Float32(0.0)
        var bent_x = Float32(0.0)
        var bent_y = Float32(0.0)
        var bent_z = Float32(0.0)
        for k in range(8):
            var dx = dir_x[k]
            var dy = dir_y[k]
            var step_d = dir_len[k]
            var max_sin = Float32(0.0)
            for s in range(1, r_steps + 1):
                var sx = _wrap_mod(x + dx * s, w)
                var sy = _wrap_mod(y + dy * s, h)
                var dh = (heights[unsafe_offset=sy * w + sx] - h_c) * h_scale
                if dh > Float32(0.0):
                    var dist = step_d * Float32(s)
                    var sin_el = dh / sqrt(dh * dh + dist * dist)
                    if sin_el > max_sin:
                        max_sin = sin_el
            var vis = Float32(1.0) - max_sin
            vis_acc += vis
            var inv_dl = Float32(1.0) / step_d
            bent_x += Float32(dx) * inv_dl * vis * Float32(0.35)
            bent_y += Float32(dy) * inv_dl * vis * Float32(0.35)
            bent_z += vis

        var ao = _clamp01(vis_acc / Float32(8.0))
        var bn = Vec3(
            bent_x + nx_buf[unsafe_offset=idx] * Float32(0.5),
            bent_y + ny_buf[unsafe_offset=idx] * Float32(0.5),
            max(Float32(0.1), bent_z / Float32(8.0) + nz_buf[unsafe_offset=idx] * Float32(0.5)),
        ).normalized()
        bent_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int((bn.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            Int((bn.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            Int((bn.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
        )

        var xm = _wrap_mod(x - 1, w)
        var xp = _wrap_mod(x + 1, w)
        var avg_nb = Float32(0.25) * (
            heights[unsafe_offset=y * w + xm]
            + heights[unsafe_offset=y * w + xp]
            + heights[unsafe_offset=ym * w + x]
            + heights[unsafe_offset=yp * w + x]
        )
        var curv = _clamp01(Float32(0.5) + (h_c - avg_nb) * Float32(6.0))
        var cavity = _clamp01(ao * Float32(0.65) + curv * Float32(0.35))
        aux_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int(_clamp01(h_c) * Float32(255.0) + Float32(0.5)),
            Int(curv * Float32(255.0) + Float32(0.5)),
            Int(cavity * Float32(255.0) + Float32(0.5)),
        )

        var mx = (
            nx_buf[unsafe_offset=idx] * Float32(4.0)
            + (nx_buf[unsafe_offset=y * w + xm] + nx_buf[unsafe_offset=y * w + xp] + nx_buf[unsafe_offset=ym * w + x] + nx_buf[unsafe_offset=yp * w + x]) * Float32(2.0)
            + (nx_buf[unsafe_offset=ym * w + xm] + nx_buf[unsafe_offset=ym * w + xp] + nx_buf[unsafe_offset=yp * w + xm] + nx_buf[unsafe_offset=yp * w + xp])
        ) * Float32(0.0625)
        var my = (
            ny_buf[unsafe_offset=idx] * Float32(4.0)
            + (ny_buf[unsafe_offset=y * w + xm] + ny_buf[unsafe_offset=y * w + xp] + ny_buf[unsafe_offset=ym * w + x] + ny_buf[unsafe_offset=yp * w + x]) * Float32(2.0)
            + (ny_buf[unsafe_offset=ym * w + xm] + ny_buf[unsafe_offset=ym * w + xp] + ny_buf[unsafe_offset=yp * w + xm] + ny_buf[unsafe_offset=yp * w + xp])
        ) * Float32(0.0625)
        var mz = (
            nz_buf[unsafe_offset=idx] * Float32(4.0)
            + (nz_buf[unsafe_offset=y * w + xm] + nz_buf[unsafe_offset=y * w + xp] + nz_buf[unsafe_offset=ym * w + x] + nz_buf[unsafe_offset=yp * w + x]) * Float32(2.0)
            + (nz_buf[unsafe_offset=ym * w + xm] + nz_buf[unsafe_offset=ym * w + xp] + nz_buf[unsafe_offset=yp * w + xm] + nz_buf[unsafe_offset=yp * w + xp])
        ) * Float32(0.0625)
        var n_len = max(Float32(0.25), min(Float32(1.0), sqrt(mx * mx + my * my + mz * mz)))
        var toksvig_var = (Float32(1.0) - n_len) / n_len

        var r_base = _clamp01(rough_in[unsafe_offset=idx] if ctx.has_rough else Float32(0.5))
        var alpha = r_base * r_base
        var alpha_aa = min(Float32(1.0), sqrt(alpha * alpha + toksvig_var * Float32(0.5)))
        var r_aa = _clamp01(sqrt(alpha_aa))
        var met = _clamp01(metal_in[unsafe_offset=idx] if ctx.has_metal else Float32(0.0))

        orm_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int(ao * Float32(255.0) + Float32(0.5)),
            Int(r_aa * Float32(255.0) + Float32(0.5)),
            Int(met * Float32(255.0) + Float32(0.5)),
        )
        sum_ao += ao
        sum_rb += r_base
        sum_ra += r_aa
    row_ao[unsafe_offset=y] = sum_ao
    row_rb[unsafe_offset=y] = sum_rb
    row_ra[unsafe_offset=y] = sum_ra


def bake_periodic_pbr_maps_parallel(
    albedo: TexCanvas,
    heights: List[Float32],
    roughness_map: List[Float32],
    metallic_map: List[Float32],
    real_world_size_m: Float32 = Float32(1.0),
    bump_scale_m: Float32 = Float32(0.035),
    hbao_radius_px: Int = 6,
    material_id: String = "custom",
) -> PeriodicPbrSet:
    """JobPool scanline-parallelized Normal, 8-Azimuth HBAO, Bent Normal, Curvature/Cavity & Toksvig-AA ORM baker."""
    var w = albedo.width
    var h = albedo.height
    var n = w * h
    if w <= 0 or h <= 0 or len(heights) < n:
        return bake_periodic_pbr_maps(
            albedo, heights, roughness_map, metallic_map, real_world_size_m, bump_scale_m, hbao_radius_px, material_id
        )
    var out = PeriodicPbrSet(w, h, material_id, real_world_size_m)
    out.albedo = albedo.copy()
    out.albedo.map_kind = TEX_KIND_ALBEDO
    out.heights = heights.copy()

    var pixel_size_m = max(Float32(1.0e-4), real_world_size_m / Float32(max(w, h)))
    var slope_scale = bump_scale_m / (Float32(8.0) * pixel_size_m)
    var nx_buf = List[Float32](length=n, fill=Float32(0.0))
    var ny_buf = List[Float32](length=n, fill=Float32(0.0))
    var nz_buf = List[Float32](length=n, fill=Float32(1.0))

    var pool = JobPool()
    var n_ctx = _PbrNormalBakeCtx()
    n_ctx.heights_ptr = Int(out.heights.unsafe_ptr())
    n_ctx.nx_ptr = Int(nx_buf.unsafe_ptr())
    n_ctx.ny_ptr = Int(ny_buf.unsafe_ptr())
    n_ctx.nz_ptr = Int(nz_buf.unsafe_ptr())
    n_ctx.normal_px_ptr = Int(out.normal.pixels.unsafe_ptr())
    n_ctx.w = w
    n_ctx.h = h
    n_ctx.slope_scale = slope_scale
    run_parallel_ctx(pool, h, n_ctx, _pbr_sobel_normal_row_worker)

    var row_ao = List[Float32](length=h, fill=Float32(0.0))
    var row_rb = List[Float32](length=h, fill=Float32(0.0))
    var row_ra = List[Float32](length=h, fill=Float32(0.0))
    var rough_copy = roughness_map.copy()
    var metal_copy = metallic_map.copy()
    var h_ctx = _PbrHbaoBakeCtx()
    h_ctx.heights_ptr = Int(out.heights.unsafe_ptr())
    h_ctx.rough_ptr = Int(rough_copy.unsafe_ptr()) if len(rough_copy) >= n else 0
    h_ctx.metal_ptr = Int(metal_copy.unsafe_ptr()) if len(metal_copy) >= n else 0
    h_ctx.nx_ptr = Int(nx_buf.unsafe_ptr())
    h_ctx.ny_ptr = Int(ny_buf.unsafe_ptr())
    h_ctx.nz_ptr = Int(nz_buf.unsafe_ptr())
    h_ctx.bent_px_ptr = Int(out.bent_normal.pixels.unsafe_ptr())
    h_ctx.aux_px_ptr = Int(out.aux.pixels.unsafe_ptr())
    h_ctx.orm_px_ptr = Int(out.orm.pixels.unsafe_ptr())
    h_ctx.row_ao_ptr = Int(row_ao.unsafe_ptr())
    h_ctx.row_rb_ptr = Int(row_rb.unsafe_ptr())
    h_ctx.row_ra_ptr = Int(row_ra.unsafe_ptr())
    h_ctx.w = w
    h_ctx.h = h
    h_ctx.r_steps = max(2, min(16, hbao_radius_px))
    h_ctx.h_scale = bump_scale_m / pixel_size_m
    h_ctx.has_rough = len(rough_copy) >= n
    h_ctx.has_metal = len(metal_copy) >= n
    run_parallel_ctx(pool, h, h_ctx, _pbr_hbao_micro_row_worker)

    # Keep temporary buffers alive until JobPool scanlines finish
    _ = nx_buf^
    _ = ny_buf^
    _ = nz_buf^
    _ = rough_copy^
    _ = metal_copy^

    var ao_sum = Float32(0.0)
    var rb_sum = Float32(0.0)
    var ra_sum = Float32(0.0)
    for y in range(h):
        ao_sum += row_ao[y]
        rb_sum += row_rb[y]
        ra_sum += row_ra[y]
    var inv_n = Float32(1.0) / Float32(max(1, n))
    out.mean_ao = ao_sum * inv_n
    out.mean_roughness_before_aa = rb_sum * inv_n
    out.mean_roughness_after_aa = ra_sum * inv_n
    out.seam = verify_periodic_seam(out.albedo, out.heights)
    return out^
