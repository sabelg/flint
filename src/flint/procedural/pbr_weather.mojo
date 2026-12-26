"""Texture-Space 6-Channel Exact-Periodic Physical Weathering (`flint.procedural.pbr_weather`).

Applies zero-seam physical weathering (`wear`, `dirt`, `wet`, `moss`, `rust`, `dust`)
directly onto any `PeriodicPbrSet`, re-baking tangent normals, 8-azimuth HBAO,
bent normals, curvature/cavity, and Toksvig specular AA, and emitting a packed
`RGBA8` `weather_mask` (`R=wear, G=dirt/rust, B=wet, A=moss`).
"""
from std.collections import List
from std.math import max, min
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.procedural.pbr_catalog import (
    PeriodicPbrSet,
    bake_periodic_pbr_maps_parallel,
    periodic_fbm2d,
    periodic_ridged2d,
)
from flint.procedural.textures import TEX_KIND_ALBEDO, TexCanvas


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
def _unpack_rgb01(px: UInt32) -> Vec3:
    return Vec3(
        Float32((px >> UInt32(16)) & UInt32(0xFF)) / Float32(255.0),
        Float32((px >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0),
        Float32(px & UInt32(0xFF)) / Float32(255.0),
    )


@fieldwise_init
struct PbrWeatherParams(Copyable, Movable):
    """6-channel physical weathering controls in `[0, 1]`."""
    var wear: Float32
    var dirt: Float32
    var wet: Float32
    var moss: Float32
    var rust: Float32
    var dust: Float32
    var bump_scale_m: Float32
    var seed: UInt32

    @staticmethod
    def clean() -> Self:
        return Self(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.032, 307)


struct WeatheredPbrResult(Copyable, Movable):
    """Weathered seamless PBR set plus packed RGBA8 `weather_mask` (`R=wear,G=dirt/rust,B=wet,A=moss`).
    `cpu_weathered = True` marks that CPU `apply_pbr_weathering` already baked weathering into `pbr`,
    preventing double-applied GPU weathering in `make_stage_material_from_weathered_pbr` (#080)."""
    var pbr: PeriodicPbrSet
    var weather_mask: TexCanvas
    var mean_wear: Float32
    var mean_dirt_rust: Float32
    var mean_wet: Float32
    var mean_moss: Float32
    var cpu_weathered: Bool

    def __init__(out self, w: Int, h: Int, material_id: String, size_m: Float32):
        self.pbr = PeriodicPbrSet(w, h, material_id, size_m)
        self.weather_mask = TexCanvas(w, h, 0x00000000)
        self.mean_wear = Float32(0.0)
        self.mean_dirt_rust = Float32(0.0)
        self.mean_wet = Float32(0.0)
        self.mean_moss = Float32(0.0)
        self.cpu_weathered = True


def is_cpu_weathered_material_id(material_id: String) -> Bool:
    """Returns `True` when `material_id` carries the `_weathered` suffix produced by CPU `apply_pbr_weathering`."""
    comptime SUFFIX: String = "_weathered"
    var n = material_id.byte_length()
    var m = SUFFIX.byte_length()
    if n < m:
        return False
    for i in range(m):
        if material_id[byte=n - m + i] != SUFFIX[byte=i]:
            return False
    return True


def list_weather_presets() -> List[String]:
    """Returns the 7 calibrated physical weathering preset names."""
    var names = List[String]()
    names.append("aged")
    names.append("rain")
    names.append("mossy")
    names.append("rusty")
    names.append("dusty")
    names.append("coastal")
    names.append("abandoned")
    return names^


def pbr_weather_preset(name: String, seed: UInt32 = 307) -> PbrWeatherParams:
    """Returns calibrated 6-channel parameters for a named weathering preset."""
    if name == "aged":
        return PbrWeatherParams(0.45, 0.35, 0.05, 0.10, 0.12, 0.25, 0.032, seed)
    if name == "rain":
        return PbrWeatherParams(0.10, 0.18, 0.85, 0.08, 0.05, 0.0, 0.030, seed)
    if name == "mossy":
        return PbrWeatherParams(0.15, 0.30, 0.35, 0.82, 0.05, 0.05, 0.036, seed)
    if name == "rusty":
        return PbrWeatherParams(0.38, 0.25, 0.12, 0.05, 0.85, 0.10, 0.034, seed)
    if name == "dusty":
        return PbrWeatherParams(0.20, 0.22, 0.0, 0.0, 0.05, 0.82, 0.030, seed)
    if name == "coastal":
        return PbrWeatherParams(0.40, 0.20, 0.55, 0.28, 0.42, 0.18, 0.034, seed)
    if name == "abandoned":
        return PbrWeatherParams(0.55, 0.60, 0.25, 0.65, 0.48, 0.35, 0.038, seed)
    return PbrWeatherParams.clean()


struct _PbrWeatherCtx(Movable):
    var src_albedo: Int
    var src_heights: Int
    var src_orm: Int
    var src_aux: Int
    var out_albedo: Int
    var out_albedo_heights: Int
    var out_heights: Int
    var out_roughs: Int
    var out_metals: Int
    var out_mask: Int
    var row_stats: Int
    var w: Int
    var h: Int
    var w_wear: Float32
    var w_dirt: Float32
    var w_wet: Float32
    var w_moss: Float32
    var w_rust: Float32
    var w_dust: Float32
    var seed: UInt32

    def __init__(out self):
        self.src_albedo = 0
        self.src_heights = 0
        self.src_orm = 0
        self.src_aux = 0
        self.out_albedo = 0
        self.out_albedo_heights = 0
        self.out_heights = 0
        self.out_roughs = 0
        self.out_metals = 0
        self.out_mask = 0
        self.row_stats = 0
        self.w = 0
        self.h = 0
        self.w_wear = Float32(0.0)
        self.w_dirt = Float32(0.0)
        self.w_wet = Float32(0.0)
        self.w_moss = Float32(0.0)
        self.w_rust = Float32(0.0)
        self.w_dust = Float32(0.0)
        self.seed = UInt32(307)


def _pbr_weather_row_worker(ctx_addr: Int, y: Int):
    var ctx = Pointer[_PbrWeatherCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var w = ctx[].w
    var h = ctx[].h
    var w_wear = ctx[].w_wear
    var w_dirt = ctx[].w_dirt
    var w_wet = ctx[].w_wet
    var w_moss = ctx[].w_moss
    var w_rust = ctx[].w_rust
    var w_dust = ctx[].w_dust
    var seed = ctx[].seed

    var src_alb = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ctx[].src_albedo)
    var src_h = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx[].src_heights)
    var src_orm = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ctx[].src_orm)
    var src_aux = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ctx[].src_aux)

    var out_alb = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx[].out_albedo)
    var out_ah = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_albedo_heights)
    var out_h = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_heights)
    var out_r = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_roughs)
    var out_m = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_metals)
    var out_mask = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx[].out_mask)
    var rstats = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].row_stats)

    var inv_w = Float32(1.0) / Float32(max(1, w))
    var inv_h = Float32(1.0) / Float32(max(1, h))
    var dirt_col = Vec3(0.22, 0.18, 0.14)
    var rust_col_a = Vec3(0.46, 0.20, 0.09)
    var rust_col_b = Vec3(0.32, 0.14, 0.08)
    var dust_col = Vec3(0.68, 0.65, 0.59)
    var moss_col_a = Vec3(0.18, 0.31, 0.12)
    var moss_col_b = Vec3(0.26, 0.36, 0.15)

    var v = (Float32(y) + Float32(0.5)) * inv_h
    var r_wear = Float32(0.0)
    var r_dr = Float32(0.0)
    var r_wet = Float32(0.0)
    var r_moss = Float32(0.0)

    for x in range(w):
        var u = (Float32(x) + Float32(0.5)) * inv_w
        var idx = y * w + x

        var col = _unpack_rgb01(src_alb[unsafe_offset=idx])
        var h_val = src_h[unsafe_offset=idx]
        var orm_px = src_orm[unsafe_offset=idx]
        var rough = Float32((orm_px >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
        var met = Float32(orm_px & UInt32(0xFF)) / Float32(255.0)

        var aux_px = src_aux[unsafe_offset=idx]
        var curv = Float32((aux_px >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
        var cavity = Float32(aux_px & UInt32(0xFF)) / Float32(255.0)
        var convex = _clamp01((curv - Float32(0.5)) * Float32(3.6))
        var crevice = _clamp01(Float32(1.0) - cavity)

        var n_macro = periodic_fbm2d(u, v, 4, 4, 4, Float32(0.52), seed)
        var n_detail = periodic_fbm2d(u, v, 10, 10, 3, Float32(0.50), seed + UInt32(37))
        var n_ridge = periodic_ridged2d(u, v, 6, 6, 3, seed + UInt32(73))

        var m_wear = _clamp01(w_wear * (Float32(0.25) + convex * Float32(0.85)) * (Float32(0.55) + n_detail * Float32(0.65)))
        if m_wear > Float32(0.001):
            var worn_col = Vec3(
                min(Float32(0.92), col.x * Float32(1.18) + Float32(0.06)),
                min(Float32(0.92), col.y * Float32(1.16) + Float32(0.05)),
                min(Float32(0.92), col.z * Float32(1.14) + Float32(0.05)),
            )
            col = col * (Float32(1.0) - m_wear * Float32(0.65)) + worn_col * (m_wear * Float32(0.65))
            rough = _clamp01(rough * (Float32(1.0) - m_wear * Float32(0.32)))
            h_val = _clamp01(h_val - m_wear * convex * Float32(0.05))

        var m_dirt = _clamp01(w_dirt * (Float32(0.25) + crevice * Float32(0.85)) * (Float32(0.45) + n_macro * Float32(0.75)))
        if m_dirt > Float32(0.001):
            var dc = dirt_col * (Float32(0.82) + n_detail * Float32(0.36))
            col = col * (Float32(1.0) - m_dirt * Float32(0.75)) + dc * (m_dirt * Float32(0.75))
            rough = _clamp01(rough + (Float32(0.90) - rough) * m_dirt * Float32(0.80))
            met = _clamp01(met * (Float32(1.0) - m_dirt * Float32(0.85)))
            h_val = _clamp01(h_val + m_dirt * crevice * Float32(0.04))

        var metal_bias = Float32(0.55) + met * Float32(0.65)
        var m_rust = _clamp01(w_rust * metal_bias * (Float32(0.35) + crevice * Float32(0.55) + n_ridge * Float32(0.45)) * (Float32(0.4) + n_macro * Float32(0.8)))
        if m_rust > Float32(0.001):
            var rc = rust_col_a * n_detail + rust_col_b * (Float32(1.0) - n_detail)
            col = col * (Float32(1.0) - m_rust * Float32(0.85)) + rc * (m_rust * Float32(0.85))
            rough = _clamp01(rough + (Float32(0.84) - rough) * m_rust * Float32(0.88))
            met = _clamp01(met * (Float32(1.0) - m_rust * Float32(0.92)))
            h_val = _clamp01(h_val + (n_detail - Float32(0.45)) * m_rust * Float32(0.08))

        var m_dust = _clamp01(w_dust * (Float32(0.40) + cavity * Float32(0.45)) * (Float32(0.50) + n_macro * Float32(0.60)))
        if m_dust > Float32(0.001):
            col = col * (Float32(1.0) - m_dust * Float32(0.60)) + dust_col * (m_dust * Float32(0.60))
            rough = _clamp01(rough + (Float32(0.92) - rough) * m_dust * Float32(0.75))
            met = _clamp01(met * (Float32(1.0) - m_dust * Float32(0.70)))

        var m_moss = _clamp01(w_moss * (Float32(0.30) + crevice * Float32(0.85)) * _clamp01((n_macro - Float32(0.22)) * Float32(1.85)))
        if m_moss > Float32(0.001):
            var mc = moss_col_a * n_detail + moss_col_b * (Float32(1.0) - n_detail)
            col = col * (Float32(1.0) - m_moss * Float32(0.88)) + mc * (m_moss * Float32(0.88))
            rough = _clamp01(rough + (Float32(0.86) - rough) * m_moss * Float32(0.85))
            met = _clamp01(met * (Float32(1.0) - m_moss))
            h_val = _clamp01(h_val + m_moss * (Float32(0.06) + n_detail * Float32(0.08)))

        var puddle_bias = _clamp01((Float32(0.58) - h_val) * Float32(2.4))
        var m_wet = _clamp01(w_wet * (Float32(0.42) + puddle_bias * Float32(0.65) + n_macro * Float32(0.25)))
        if m_wet > Float32(0.001):
            var dark_k = Float32(1.0) - m_wet * (Float32(0.42) * (Float32(1.0) - met * Float32(0.75)))
            col = col * dark_k
            var puddle = _clamp01((m_wet - Float32(0.45)) * Float32(2.2))
            var target_r = Float32(0.08) if puddle > Float32(0.35) else Float32(0.18)
            rough = _clamp01(rough * (Float32(1.0) - m_wet * Float32(0.78)) + target_r * (m_wet * Float32(0.78)))
            h_val = h_val * (Float32(1.0) - puddle * Float32(0.55)) + Float32(0.42) * (puddle * Float32(0.55))

        out_alb[unsafe_offset=idx] = _pack_argb(
            255,
            Int(_clamp01(col.x) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(col.y) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(col.z) * Float32(255.0) + Float32(0.5)),
        )
        out_ah[unsafe_offset=idx] = h_val
        out_h[unsafe_offset=idx] = h_val
        out_r[unsafe_offset=idx] = rough
        out_m[unsafe_offset=idx] = met

        var dr = max(m_dirt, m_rust)
        out_mask[unsafe_offset=idx] = _pack_argb(
            Int(m_moss * Float32(255.0) + Float32(0.5)),
            Int(m_wear * Float32(255.0) + Float32(0.5)),
            Int(dr * Float32(255.0) + Float32(0.5)),
            Int(m_wet * Float32(255.0) + Float32(0.5)),
        )
        r_wear += m_wear
        r_dr += dr
        r_wet += m_wet
        r_moss += m_moss

    rstats[unsafe_offset=y * 4] = r_wear
    rstats[unsafe_offset=y * 4 + 1] = r_dr
    rstats[unsafe_offset=y * 4 + 2] = r_wet
    rstats[unsafe_offset=y * 4 + 3] = r_moss


def apply_pbr_weathering(src: PeriodicPbrSet, params: PbrWeatherParams) -> WeatheredPbrResult:
    """Applies exact-periodic 6-channel physical weathering (row-parallelized via `JobPool`) and re-bakes full PBR maps."""
    var w = src.albedo.width
    var h = src.albedo.height
    var n = w * h
    var res = WeatheredPbrResult(w, h, src.material_id + "_weathered", src.real_world_size_m)

    var new_albedo = TexCanvas(w, h, 0xFF808080)
    new_albedo.map_kind = TEX_KIND_ALBEDO
    var new_heights = List[Float32](length=n, fill=Float32(0.5))
    var new_roughs = List[Float32](length=n, fill=Float32(0.5))
    var new_metals = List[Float32](length=n, fill=Float32(0.0))
    var row_stats = List[Float32](length=max(1, h) * 4, fill=Float32(0.0))

    var ctx = _PbrWeatherCtx()
    ctx.src_albedo = Int(src.albedo.pixels.unsafe_ptr())
    ctx.src_heights = Int(src.heights.unsafe_ptr())
    ctx.src_orm = Int(src.orm.pixels.unsafe_ptr())
    ctx.src_aux = Int(src.aux.pixels.unsafe_ptr())
    ctx.out_albedo = Int(new_albedo.pixels.unsafe_ptr())
    ctx.out_albedo_heights = Int(new_albedo.heights.unsafe_ptr())
    ctx.out_heights = Int(new_heights.unsafe_ptr())
    ctx.out_roughs = Int(new_roughs.unsafe_ptr())
    ctx.out_metals = Int(new_metals.unsafe_ptr())
    ctx.out_mask = Int(res.weather_mask.pixels.unsafe_ptr())
    ctx.row_stats = Int(row_stats.unsafe_ptr())
    ctx.w = w
    ctx.h = h
    ctx.w_wear = _clamp01(params.wear)
    ctx.w_dirt = _clamp01(params.dirt)
    ctx.w_wet = _clamp01(params.wet)
    ctx.w_moss = _clamp01(params.moss)
    ctx.w_rust = _clamp01(params.rust)
    ctx.w_dust = _clamp01(params.dust)
    ctx.seed = params.seed

    var pool = JobPool()
    run_parallel_ctx(pool, h, ctx, _pbr_weather_row_worker)

    var acc_wear = Float32(0.0)
    var acc_dr = Float32(0.0)
    var acc_wet = Float32(0.0)
    var acc_moss = Float32(0.0)
    for y in range(h):
        acc_wear += row_stats[y * 4]
        acc_dr += row_stats[y * 4 + 1]
        acc_wet += row_stats[y * 4 + 2]
        acc_moss += row_stats[y * 4 + 3]
    _ = row_stats^

    var inv_n = Float32(1.0) / Float32(max(1, n))
    res.mean_wear = acc_wear * inv_n
    res.mean_dirt_rust = acc_dr * inv_n
    res.mean_wet = acc_wet * inv_n
    res.mean_moss = acc_moss * inv_n

    res.pbr = bake_periodic_pbr_maps_parallel(
        new_albedo,
        new_heights,
        new_roughs,
        new_metals,
        src.real_world_size_m,
        params.bump_scale_m,
        max(3, min(w, h) // 24),
        src.material_id + "_weathered",
    )
    return res^
