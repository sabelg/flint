"""Physical HeightLerp, Cavity & Linear A×B PBR Material Blender (`flint.procedural.pbr_blend`).

Blends any two exact-periodic `PeriodicPbrSet` materials with Substance/Unreal-style
HeightLerp, crevice-infill Cavity blending, or linear interpolation, then re-bakes
tangent normals, 8-azimuth HBAO, bent normals, curvature, and Toksvig specular AA.
"""
from std.collections import List
from std.math import max, min
from flint.core.math import Vec3
from flint.procedural.pbr_catalog import PeriodicPbrSet, bake_periodic_pbr_maps
from flint.procedural.textures import TEX_KIND_ALBEDO, TexCanvas


comptime PBR_BLEND_HEIGHT: Int = 0
comptime PBR_BLEND_CAVITY: Int = 1
comptime PBR_BLEND_LINEAR: Int = 2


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


def parse_blend_mode(name: String) -> Int:
    """Converts `height`, `cavity`, or `linear` into blend mode enum."""
    if name == "cavity":
        return PBR_BLEND_CAVITY
    if name == "linear":
        return PBR_BLEND_LINEAR
    return PBR_BLEND_HEIGHT


def blend_mode_name(mode: Int) -> String:
    if mode == PBR_BLEND_CAVITY:
        return "cavity"
    if mode == PBR_BLEND_LINEAR:
        return "linear"
    return "height"


struct PbrBlendResult(Copyable, Movable):
    var pbr: PeriodicPbrSet
    var blend_mask: TexCanvas
    var mode: Int
    var mean_weight_b: Float32

    def __init__(out self, w: Int, h: Int, id_str: String, size_m: Float32, mode: Int):
        self.pbr = PeriodicPbrSet(w, h, id_str, size_m)
        self.blend_mask = TexCanvas(w, h, 0xFF000000)
        self.mode = mode
        self.mean_weight_b = Float32(0.0)


def blend_pbr_materials(
    a: PeriodicPbrSet,
    b: PeriodicPbrSet,
    mode: Int = PBR_BLEND_HEIGHT,
    factor: Float32 = Float32(0.5),
    contrast: Float32 = Float32(0.14),
    bump_scale_m: Float32 = Float32(0.035),
) -> PbrBlendResult:
    """Physically blends materials `a` and `b` using HeightLerp, Cavity, or Linear mode."""
    var w = a.albedo.width
    var h = a.albedo.height
    var bw = max(1, b.albedo.width)
    var bh = max(1, b.albedo.height)
    var n = w * h

    var f = _clamp01(factor)
    var c = max(Float32(0.02), min(Float32(0.80), contrast))
    var id_str = a.material_id + "_x_" + b.material_id
    var out_size = Float32(0.5) * (a.real_world_size_m + b.real_world_size_m)
    var res = PbrBlendResult(w, h, id_str, out_size, mode)

    var new_albedo = TexCanvas(w, h, 0xFF808080)
    new_albedo.map_kind = TEX_KIND_ALBEDO
    var new_heights = List[Float32](length=n, fill=Float32(0.5))
    var new_roughs = List[Float32](length=n, fill=Float32(0.5))
    var new_metals = List[Float32](length=n, fill=Float32(0.0))

    var acc_wb = Float32(0.0)

    for y in range(h):
        var by = (y * bh) // max(1, h)
        if by >= bh:
            by = bh - 1
        for x in range(w):
            var bx = (x * bw) // max(1, w)
            if bx >= bw:
                bx = bw - 1
            var ia = y * w + x
            var ib = by * bw + bx

            var col_a = _unpack_rgb01(a.albedo.pixels[ia])
            var col_b = _unpack_rgb01(b.albedo.pixels[ib])
            var ha = a.heights[ia]
            var hb = b.heights[ib]

            var orm_a = a.orm.pixels[ia]
            var orm_b = b.orm.pixels[ib]
            var ra = Float32((orm_a >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
            var rb = Float32((orm_b >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
            var ma = Float32(orm_a & UInt32(0xFF)) / Float32(255.0)
            var mb = Float32(orm_b & UInt32(0xFF)) / Float32(255.0)

            var wb: Float32
            if f <= Float32(1e-5):
                wb = Float32(0.0)
            elif f >= Float32(1.0 - 1e-5):
                wb = Float32(1.0)
            elif mode == PBR_BLEND_LINEAR:
                wb = f
            elif mode == PBR_BLEND_CAVITY:
                # Cavity infill: B fills low crevices of A first as factor rises.
                var cav_a = Float32(a.aux.pixels[ia] & UInt32(0xFF)) / Float32(255.0)
                var depth_score = (Float32(1.0) - cav_a) * Float32(0.65) + (Float32(1.0) - ha) * Float32(0.35)
                var thresh = Float32(1.0) - f
                wb = _clamp01((depth_score - thresh + c * Float32(0.5)) / c)
            else:
                # Unreal / Substance HeightLerp
                var s_a = ha + (Float32(1.0) - f)
                var s_b = hb + f
                var m_hi = max(s_a, s_b) - c
                var w_a = max(Float32(0.0), s_a - m_hi)
                var w_b = max(Float32(0.0), s_b - m_hi)
                wb = _clamp01(w_b / (w_a + w_b + Float32(1e-6)))

            var wa = Float32(1.0) - wb
            var col = col_a * wa + col_b * wb
            var h_out = ha * wa + hb * wb
            if mode == PBR_BLEND_HEIGHT:
                # HeightLerp preserves crisp protruding relief at the seam
                h_out = max(ha * wa, hb * wb) * Float32(0.35) + (ha * wa + hb * wb) * Float32(0.65)
            h_out = _clamp01(h_out)
            var r_out = _clamp01(ra * wa + rb * wb)
            var m_out = _clamp01(ma * wa + mb * wb)

            new_albedo.pixels[ia] = _pack_argb(
                255,
                Int(_clamp01(col.x) * Float32(255.0) + Float32(0.5)),
                Int(_clamp01(col.y) * Float32(255.0) + Float32(0.5)),
                Int(_clamp01(col.z) * Float32(255.0) + Float32(0.5)),
            )
            new_albedo.heights[ia] = h_out
            new_heights[ia] = h_out
            new_roughs[ia] = r_out
            new_metals[ia] = m_out

            var g = Int(wb * Float32(255.0) + Float32(0.5))
            res.blend_mask.pixels[ia] = _pack_argb(255, g, g, g)
            acc_wb += wb

    res.mean_weight_b = acc_wb / Float32(max(1, n))
    res.pbr = bake_periodic_pbr_maps(
        new_albedo,
        new_heights,
        new_roughs,
        new_metals,
        out_size,
        bump_scale_m,
        max(3, min(w, h) // 24),
        id_str,
    )
    return res^
