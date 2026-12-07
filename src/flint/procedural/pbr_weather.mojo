"""Texture-Space 6-Channel Exact-Periodic Physical Weathering (`flint.procedural.pbr_weather`).

Applies zero-seam physical weathering (`wear`, `dirt`, `wet`, `moss`, `rust`, `dust`)
directly onto any `PeriodicPbrSet`, re-baking tangent normals, 8-azimuth HBAO,
bent normals, curvature/cavity, and Toksvig specular AA, and emitting a packed
`RGBA8` `weather_mask` (`R=wear, G=dirt/rust, B=wet, A=moss`).
"""
from std.collections import List
from std.math import max, min
from flint.core.math import Vec3
from flint.procedural.pbr_catalog import (
    PeriodicPbrSet,
    bake_periodic_pbr_maps,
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
    """Weathered seamless PBR set plus packed RGBA8 `weather_mask` (`R=wear,G=dirt/rust,B=wet,A=moss`)."""
    var pbr: PeriodicPbrSet
    var weather_mask: TexCanvas
    var mean_wear: Float32
    var mean_dirt_rust: Float32
    var mean_wet: Float32
    var mean_moss: Float32

    def __init__(out self, w: Int, h: Int, material_id: String, size_m: Float32):
        self.pbr = PeriodicPbrSet(w, h, material_id, size_m)
        self.weather_mask = TexCanvas(w, h, 0x00000000)
        self.mean_wear = Float32(0.0)
        self.mean_dirt_rust = Float32(0.0)
        self.mean_wet = Float32(0.0)
        self.mean_moss = Float32(0.0)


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


def apply_pbr_weathering(src: PeriodicPbrSet, params: PbrWeatherParams) -> WeatheredPbrResult:
    """Applies exact-periodic 6-channel physical weathering and re-bakes full PBR maps."""
    var w = src.albedo.width
    var h = src.albedo.height
    var n = w * h
    var res = WeatheredPbrResult(w, h, src.material_id + "_weathered", src.real_world_size_m)

    var new_albedo = TexCanvas(w, h, 0xFF808080)
    new_albedo.map_kind = TEX_KIND_ALBEDO
    var new_heights = List[Float32](length=n, fill=Float32(0.5))
    var new_roughs = List[Float32](length=n, fill=Float32(0.5))
    var new_metals = List[Float32](length=n, fill=Float32(0.0))

    var w_wear = _clamp01(params.wear)
    var w_dirt = _clamp01(params.dirt)
    var w_wet = _clamp01(params.wet)
    var w_moss = _clamp01(params.moss)
    var w_rust = _clamp01(params.rust)
    var w_dust = _clamp01(params.dust)

    var inv_w = Float32(1.0) / Float32(max(1, w))
    var inv_h = Float32(1.0) / Float32(max(1, h))

    var acc_wear = Float32(0.0)
    var acc_dr = Float32(0.0)
    var acc_wet = Float32(0.0)
    var acc_moss = Float32(0.0)

    var dirt_col = Vec3(0.22, 0.18, 0.14)
    var rust_col_a = Vec3(0.46, 0.20, 0.09)
    var rust_col_b = Vec3(0.32, 0.14, 0.08)
    var dust_col = Vec3(0.68, 0.65, 0.59)
    var moss_col_a = Vec3(0.18, 0.31, 0.12)
    var moss_col_b = Vec3(0.26, 0.36, 0.15)

    for y in range(h):
        var v = (Float32(y) + Float32(0.5)) * inv_h
        for x in range(w):
            var u = (Float32(x) + Float32(0.5)) * inv_w
            var idx = y * w + x

            var col = _unpack_rgb01(src.albedo.pixels[idx])
            var h_val = src.heights[idx]
            var orm_px = src.orm.pixels[idx]
            var rough = Float32((orm_px >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
            var met = Float32(orm_px & UInt32(0xFF)) / Float32(255.0)

            # Extract curvature (aux G: >0.5 convex edge, <0.5 concave) and cavity (aux B: 0 deep, 1 open)
            var aux_px = src.aux.pixels[idx]
            var curv = Float32((aux_px >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
            var cavity = Float32(aux_px & UInt32(0xFF)) / Float32(255.0)
            var convex = _clamp01((curv - Float32(0.5)) * Float32(3.6))
            var crevice = _clamp01(Float32(1.0) - cavity)

            # Exact-periodic toroidal masks (zero wrap seam guaranteed)
            var n_macro = periodic_fbm2d(u, v, 4, 4, 4, Float32(0.52), params.seed)
            var n_detail = periodic_fbm2d(u, v, 10, 10, 3, Float32(0.50), params.seed + UInt32(37))
            var n_ridge = periodic_ridged2d(u, v, 6, 6, 3, params.seed + UInt32(73))

            # 1. Edge wear (convex ridges + scuff breakup)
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

            # 2. Dirt in crevices & low-lying bands
            var m_dirt = _clamp01(w_dirt * (Float32(0.25) + crevice * Float32(0.85)) * (Float32(0.45) + n_macro * Float32(0.75)))
            if m_dirt > Float32(0.001):
                var dc = dirt_col * (Float32(0.82) + n_detail * Float32(0.36))
                col = col * (Float32(1.0) - m_dirt * Float32(0.75)) + dc * (m_dirt * Float32(0.75))
                rough = _clamp01(rough + (Float32(0.90) - rough) * m_dirt * Float32(0.80))
                met = _clamp01(met * (Float32(1.0) - m_dirt * Float32(0.85)))
                h_val = _clamp01(h_val + m_dirt * crevice * Float32(0.04))

            # 3. Rust oxidation (strongest on metallic or pitted surfaces)
            var metal_bias = Float32(0.55) + met * Float32(0.65)
            var m_rust = _clamp01(w_rust * metal_bias * (Float32(0.35) + crevice * Float32(0.55) + n_ridge * Float32(0.45)) * (Float32(0.4) + n_macro * Float32(0.8)))
            if m_rust > Float32(0.001):
                var rc = rust_col_a * n_detail + rust_col_b * (Float32(1.0) - n_detail)
                col = col * (Float32(1.0) - m_rust * Float32(0.85)) + rc * (m_rust * Float32(0.85))
                rough = _clamp01(rough + (Float32(0.84) - rough) * m_rust * Float32(0.88))
                met = _clamp01(met * (Float32(1.0) - m_rust * Float32(0.92)))
                h_val = _clamp01(h_val + (n_detail - Float32(0.45)) * m_rust * Float32(0.08))

            # 4. Dust veil across open surfaces
            var m_dust = _clamp01(w_dust * (Float32(0.40) + cavity * Float32(0.45)) * (Float32(0.50) + n_macro * Float32(0.60)))
            if m_dust > Float32(0.001):
                col = col * (Float32(1.0) - m_dust * Float32(0.60)) + dust_col * (m_dust * Float32(0.60))
                rough = _clamp01(rough + (Float32(0.92) - rough) * m_dust * Float32(0.75))
                met = _clamp01(met * (Float32(1.0) - m_dust * Float32(0.70)))

            # 5. Organic moss growth in damp crevices
            var m_moss = _clamp01(w_moss * (Float32(0.30) + crevice * Float32(0.85)) * _clamp01((n_macro - Float32(0.22)) * Float32(1.85)))
            if m_moss > Float32(0.001):
                var mc = moss_col_a * n_detail + moss_col_b * (Float32(1.0) - n_detail)
                col = col * (Float32(1.0) - m_moss * Float32(0.88)) + mc * (m_moss * Float32(0.88))
                rough = _clamp01(rough + (Float32(0.86) - rough) * m_moss * Float32(0.85))
                met = _clamp01(met * (Float32(1.0) - m_moss))
                h_val = _clamp01(h_val + m_moss * (Float32(0.06) + n_detail * Float32(0.08)))

            # 6. Moisture / Rain puddles (porosity darkening + low-roughness water film)
            var puddle_bias = _clamp01((Float32(0.58) - h_val) * Float32(2.4))
            var m_wet = _clamp01(w_wet * (Float32(0.42) + puddle_bias * Float32(0.65) + n_macro * Float32(0.25)))
            if m_wet > Float32(0.001):
                # Porous darkening for dielectrics; subtle on metals
                var dark_k = Float32(1.0) - m_wet * (Float32(0.42) * (Float32(1.0) - met * Float32(0.75)))
                col = col * dark_k
                var puddle = _clamp01((m_wet - Float32(0.45)) * Float32(2.2))
                var target_r = Float32(0.08) if puddle > Float32(0.35) else Float32(0.18)
                rough = _clamp01(rough * (Float32(1.0) - m_wet * Float32(0.78)) + target_r * (m_wet * Float32(0.78)))
                # Standing water flattens micro-relief toward puddle water level
                h_val = h_val * (Float32(1.0) - puddle * Float32(0.55)) + Float32(0.42) * (puddle * Float32(0.55))

            new_albedo.pixels[idx] = _pack_argb(
                255,
                Int(_clamp01(col.x) * Float32(255.0) + Float32(0.5)),
                Int(_clamp01(col.y) * Float32(255.0) + Float32(0.5)),
                Int(_clamp01(col.z) * Float32(255.0) + Float32(0.5)),
            )
            new_albedo.heights[idx] = h_val
            new_heights[idx] = h_val
            new_roughs[idx] = rough
            new_metals[idx] = met

            var dr = max(m_dirt, m_rust)
            res.weather_mask.pixels[idx] = _pack_argb(
                Int(m_moss * Float32(255.0) + Float32(0.5)),
                Int(m_wear * Float32(255.0) + Float32(0.5)),
                Int(dr * Float32(255.0) + Float32(0.5)),
                Int(m_wet * Float32(255.0) + Float32(0.5)),
            )
            acc_wear += m_wear
            acc_dr += dr
            acc_wet += m_wet
            acc_moss += m_moss

    var inv_n = Float32(1.0) / Float32(max(1, n))
    res.mean_wear = acc_wear * inv_n
    res.mean_dirt_rust = acc_dr * inv_n
    res.mean_wet = acc_wet * inv_n
    res.mean_moss = acc_moss * inv_n

    res.pbr = bake_periodic_pbr_maps(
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
