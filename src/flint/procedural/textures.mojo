"""Pure-Mojo 1.2 Procedural Canvas, PBR Map Baking, Bindless Upload & Material Presets (`flint.procedural.textures`).

Provides:
- `TexCanvas(w, h)` with synchronized `0xAARRGGBB` `pixels` and `[0, 1]` `heights`
- 11 deterministic noise & pattern generators (`simplex2d`, `simplex3d`, `fbm`, `ridged`,
  `voronoi`, `worley`, `checker`, `brick`, `wood_grain`, `marble`, `gradient`)
- Bounds-clamped 2D drawing (`fill_rect`, `fill_circle`, `stroke_line`, separable `O(w*h)` `blur`)
- Tangent-space normal & packed ORM PBR baking (`height_to_normal`, `bake_pbr_maps`)
- 1-call cached GPU upload (`upload`, `upload_albedo`, `upload_normal`, `upload_orm`)
- Expressive `mat_*` material constructors (`mat_pbr`, `mat_emissive`, `mat_glass`, `mat_toon`,
  `mat_subsurface`, `mat_iridescent`, `mat_clearcoat`, `mat_clay`) returning `StageMaterial`.
"""
from std.collections import List
from std.math import abs, floor, isfinite, max, min, sqrt
from flint.core.detmath import PI, det_cos, det_sin
from flint.core.math import Vec3
from flint.procedural.noise import (
    fbm2d,
    ridged2d,
    simplex2d as noise_simplex2d,
    simplex3d as noise_simplex3d,
    voronoi2d,
    worley2d,
)
from flint.render.material_graph import (
    BINDLESS_SLOT_NONE,
    MAT_DOMAIN_CLEARCOAT,
    MAT_DOMAIN_SUBSURFACE_SKIN,
    MAT_FLAG_ALPHA_BLEND,
    MAT_FLAG_CLEARCOAT,
    MAT_FLAG_EMISSIVE_BLOOM,
    MAT_FLAG_IRIDESCENCE,
    MAT_FLAG_SUBSURFACE,
    MaterialAsset,
)
from flint.render.stage_material import (
    StageMaterial,
    TextureUploadTarget,
)

comptime TEX_KIND_ALBEDO: Int = 0
comptime TEX_KIND_NORMAL: Int = 1
comptime TEX_KIND_ORM: Int = 2


@always_inline
def _clamp_u8(v: Int) -> Int:
    return max(0, min(255, v))


@always_inline
def _clamp01(v: Float32) -> Float32:
    if not isfinite(v):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _safe_f32(v: Float32, fallback: Float32) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    return (
        (UInt32(_clamp_u8(a)) << UInt32(24))
        | (UInt32(_clamp_u8(r)) << UInt32(16))
        | (UInt32(_clamp_u8(g)) << UInt32(8))
        | UInt32(_clamp_u8(b))
    )


@always_inline
def _unit01_to_argb(v01: Float32) -> UInt32:
    var c = _clamp_u8(Int(_clamp01(v01) * Float32(255.0) + Float32(0.5)))
    return _pack_argb(255, c, c, c)


@always_inline
def _argb_luma01(c: UInt32) -> Float32:
    var r = Float32((c >> UInt32(16)) & UInt32(0xFF)) / Float32(255.0)
    var g = Float32((c >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
    var b = Float32(c & UInt32(0xFF)) / Float32(255.0)
    return Float32(0.2126) * r + Float32(0.7152) * g + Float32(0.0722) * b


@always_inline
def _vec3_to_argb(c: Vec3) -> UInt32:
    var r = _clamp_u8(Int(_clamp01(c.x) * Float32(255.0) + Float32(0.5)))
    var g = _clamp_u8(Int(_clamp01(c.y) * Float32(255.0) + Float32(0.5)))
    var b = _clamp_u8(Int(_clamp01(c.z) * Float32(255.0) + Float32(0.5)))
    return _pack_argb(255, r, g, b)


@always_inline
def _lerp_argb(c0: UInt32, c1: UInt32, t: Float32) -> UInt32:
    var u = _clamp01(t)
    var inv = Float32(1.0) - u
    var a0 = Float32((c0 >> UInt32(24)) & UInt32(0xFF))
    var r0 = Float32((c0 >> UInt32(16)) & UInt32(0xFF))
    var g0 = Float32((c0 >> UInt32(8)) & UInt32(0xFF))
    var b0 = Float32(c0 & UInt32(0xFF))
    var a1 = Float32((c1 >> UInt32(24)) & UInt32(0xFF))
    var r1 = Float32((c1 >> UInt32(16)) & UInt32(0xFF))
    var g1 = Float32((c1 >> UInt32(8)) & UInt32(0xFF))
    var b1 = Float32(c1 & UInt32(0xFF))
    return _pack_argb(
        Int(a0 * inv + a1 * u + Float32(0.5)),
        Int(r0 * inv + r1 * u + Float32(0.5)),
        Int(g0 * inv + g1 * u + Float32(0.5)),
        Int(b0 * inv + b1 * u + Float32(0.5)),
    )


@always_inline
def _scale_argb_rgb(c: UInt32, factor: Float32) -> UInt32:
    var f = max(Float32(0.0), _safe_f32(factor, Float32(1.0)))
    var a = Int((c >> UInt32(24)) & UInt32(0xFF))
    var r = Int(Float32((c >> UInt32(16)) & UInt32(0xFF)) * f + Float32(0.5))
    var g = Int(Float32((c >> UInt32(8)) & UInt32(0xFF)) * f + Float32(0.5))
    var b = Int(Float32(c & UInt32(0xFF)) * f + Float32(0.5))
    return _pack_argb(a, r, g, b)


@always_inline
def _blend_over_argb(dst: UInt32, src: UInt32) -> UInt32:
    var sa = Int((src >> UInt32(24)) & UInt32(0xFF))
    if sa >= 255:
        return src
    if sa <= 0:
        return dst
    return _lerp_argb(dst, src | UInt32(0xFF000000), Float32(sa) / Float32(255.0))


@always_inline
def _safe_color_vec3(v: Vec3, fallback: Vec3, min_v: Float32 = 0.0, max_v: Float32 = 1.0) -> Vec3:
    var fx = _safe_f32(v.x, fallback.x)
    var fy = _safe_f32(v.y, fallback.y)
    var fz = _safe_f32(v.z, fallback.z)
    return Vec3(
        max(min_v, min(max_v, fx)),
        max(min_v, min(max_v, fy)),
        max(min_v, min(max_v, fz)),
    )


@always_inline
def _apply_slot_bounds(slot: Int) -> Int:
    return slot if (slot >= 0 and slot < 255) else -1


struct TexCanvas(Copyable, Movable):
    """Pure-Mojo 2D procedural texture canvas with synchronized `0xAARRGGBB` `pixels` and `[0, 1]` `heights`."""
    var width: Int
    var height: Int
    var pixels: List[UInt32]
    var heights: List[Float32]
    var map_kind: Int

    def __init__(out self, width: Int, height: Int, fill: UInt32 = 0xFF000000):
        var cw = max(1, min(16384, width))
        var ch = max(1, min(16384, height))
        if cw > 40_000_000 // ch:
            ch = max(1, 40_000_000 // cw)
        self.width = cw
        self.height = ch
        var n = cw * ch
        self.pixels = List[UInt32](length=n, fill=fill)
        self.heights = List[Float32](length=n, fill=_argb_luma01(fill))
        self.map_kind = TEX_KIND_ALBEDO

    @always_inline
    def _write_pixel(mut self, idx: Int, color: UInt32, h01: Float32, blend: Float32):
        var b = _clamp01(blend)
        var ch = _clamp01(h01)
        if b >= Float32(0.999):
            self.pixels[idx] = color
            self.heights[idx] = ch
        elif b > Float32(0.0):
            self.pixels[idx] = _lerp_argb(self.pixels[idx], color, b)
            self.heights[idx] = self.heights[idx] * (Float32(1.0) - b) + ch * b

    def _ensure_heights_sync(mut self):
        var n = self.width * self.height
        if len(self.heights) != n:
            self.heights = List[Float32](length=n, fill=Float32(0.0))
            for i in range(min(n, len(self.pixels))):
                self.heights[i] = _argb_luma01(self.pixels[i])

    # ------------------------------------------------------------------------
    # Pattern & Noise Generators
    # ------------------------------------------------------------------------

    def checker(
        mut self,
        cell_px: Int = 16,
        c0: UInt32 = 0xFFEAEAEA,
        c1: UInt32 = 0xFF282828,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var cs = max(1, cell_px)
        var w = self.width
        var h = self.height
        for y in range(h):
            var cy = y // cs
            var row_off = y * w
            for x in range(w):
                var bit = ((x // cs) + cy) & 1
                var col = c0 if bit == 0 else c1
                var hv = Float32(1.0) if bit == 0 else Float32(0.15)
                self._write_pixel(row_off + x, col, hv, blend)

    def brick(
        mut self,
        rows: Int = 6,
        cols: Int = 4,
        mortar: Float32 = 0.08,
        brick_color: UInt32 = 0xFFA84A38,
        mortar_color: UInt32 = 0xFF423F3C,
        seed: Int = 0,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var r_cnt = max(1, rows)
        var c_cnt = max(1, cols)
        var m = max(Float32(0.0), min(Float32(0.45), _safe_f32(mortar, Float32(0.08))))
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var vy = v * Float32(r_cnt)
            var ry = floor(vy)
            var fy = vy - ry
            var stagger = Float32(0.5) if (Int(ry) & 1) == 1 else Float32(0.0)
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var ux = u * Float32(c_cnt) + stagger
                var cx = floor(ux)
                var fx = ux - cx
                var is_mortar = (
                    fy < m
                    or fy > Float32(1.0) - m
                    or fx < m * Float32(0.5)
                    or fx > Float32(1.0) - m * Float32(0.5)
                )
                if is_mortar:
                    var micro = noise_simplex2d(u * Float32(28.0), v * Float32(28.0), seed + 91) * Float32(0.05)
                    self._write_pixel(
                        row_off + x,
                        _scale_argb_rgb(mortar_color, Float32(1.0) + micro),
                        Float32(0.12) + micro * Float32(0.5),
                        blend,
                    )
                else:
                    var cell_v = voronoi2d(cx + Float32(0.5), ry + Float32(0.5), seed=seed, jitter=Float32(0.0))
                    var micro = noise_simplex2d(u * Float32(22.0), v * Float32(22.0), seed + 17) * Float32(0.08)
                    var shade = Float32(0.84) + cell_v * Float32(0.30) + micro
                    var bh = Float32(0.74) + cell_v * Float32(0.18) + micro * Float32(0.5)
                    self._write_pixel(row_off + x, _scale_argb_rgb(brick_color, shade), bh, blend)

    def wood_grain(
        mut self,
        scale: Float32 = 6.0,
        rings: Float32 = 12.0,
        seed: Int = 0,
        color_light: UInt32 = 0xFFC28852,
        color_dark: UInt32 = 0xFF5A341A,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var s = _safe_f32(scale, Float32(6.0))
        if s <= Float32(0.0):
            s = Float32(6.0)
        var raw_rings = _safe_f32(rings, Float32(12.0))
        var eff_rings: Float32
        if raw_rings > Float32(0.0) and raw_rings < Float32(2.0):
            eff_rings = max(Float32(4.0), raw_rings * Float32(24.0))
        else:
            eff_rings = max(Float32(2.0), min(Float32(64.0), raw_rings))
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        var two_pi = Float32(2.0 * PI)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var warp = fbm2d(u * s * Float32(0.8), v * s * Float32(0.35), octaves=3, seed=seed)
                var fine = noise_simplex2d(u * s * Float32(16.0), v * s * Float32(1.2), seed + 31)
                var phase = (u - Float32(0.5)) * eff_rings + warp * Float32(0.65) + Float32(0.05) * det_sin(v * two_pi)
                var ring = Float32(0.5) + Float32(0.5) * det_sin(phase * two_pi)
                var smooth_ring = ring * ring * (Float32(3.0) - Float32(2.0) * ring)
                var grain = _clamp01(smooth_ring * Float32(0.85) + (fine * Float32(0.5) + Float32(0.5)) * Float32(0.15))
                var col = _lerp_argb(color_dark, color_light, grain)
                self._write_pixel(row_off + x, col, Float32(0.20) + Float32(0.80) * grain, blend)

    def marble(
        mut self,
        scale: Float32 = 5.0,
        octaves: Int = 4,
        seed: Int = 0,
        color_base: UInt32 = 0xFFE8E4DC,
        color_vein: UInt32 = 0xFF3E4552,
        turbulence: Float32 = 4.2,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var s = _safe_f32(scale, Float32(5.0))
        if s <= Float32(0.0):
            s = Float32(5.0)
        var oct = max(1, min(12, octaves))
        var turb_s = max(Float32(0.0), _safe_f32(turbulence, Float32(4.2)))
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        var pi_f = Float32(PI)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var turb = fbm2d(u * s, v * s, octaves=oct, seed=seed) * turb_s
                var s_wave = abs(det_sin((u * s + v * s * Float32(0.6) + turb) * pi_f))
                var vein = Float32(1.0) - s_wave
                var t = _clamp01(vein * vein * vein)
                var col = _lerp_argb(color_base, color_vein, t)
                self._write_pixel(row_off + x, col, Float32(1.0) - Float32(0.65) * t, blend)

    def gradient(
        mut self,
        color_a: UInt32 = 0xFF141820,
        color_b: UInt32 = 0xFFE8ECF4,
        vertical: Bool = True,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var w = self.width
        var h = self.height
        var ha = _argb_luma01(color_a)
        var hb = _argb_luma01(color_b)
        for y in range(h):
            var ty = Float32(y) / Float32(max(1, h - 1)) if h > 1 else Float32(0.5)
            var row_off = y * w
            for x in range(w):
                var tx = Float32(x) / Float32(max(1, w - 1)) if w > 1 else Float32(0.5)
                var t = ty if vertical else tx
                var col = _lerp_argb(color_a, color_b, t)
                var hv = ha * (Float32(1.0) - t) + hb * t
                self._write_pixel(row_off + x, col, hv, blend)

    def gradient(
        mut self,
        color_a: Vec3,
        color_b: Vec3,
        vertical: Bool = True,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var ca = _safe_color_vec3(color_a, Vec3(0.0, 0.0, 0.0))
        var cb = _safe_color_vec3(color_b, Vec3(1.0, 1.0, 1.0))
        var u_a = _vec3_to_argb(ca)
        var u_b = _vec3_to_argb(cb)
        var ha = Float32(0.2126) * ca.x + Float32(0.7152) * ca.y + Float32(0.0722) * ca.z
        var hb = Float32(0.2126) * cb.x + Float32(0.7152) * cb.y + Float32(0.0722) * cb.z
        var w = self.width
        var h = self.height
        for y in range(h):
            var ty = Float32(y) / Float32(max(1, h - 1)) if h > 1 else Float32(0.5)
            var row_off = y * w
            for x in range(w):
                var tx = Float32(x) / Float32(max(1, w - 1)) if w > 1 else Float32(0.5)
                var t = ty if vertical else tx
                var col = _lerp_argb(u_a, u_b, t)
                var hv = ha * (Float32(1.0) - t) + hb * t
                self._write_pixel(row_off + x, col, hv, blend)

    def simplex2d(
        mut self,
        scale: Float32 = 4.0,
        seed: Int = 0,
        offset_x: Float32 = 0.0,
        offset_y: Float32 = 0.0,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var s = _safe_f32(scale, Float32(4.0))
        if s <= Float32(0.0):
            s = Float32(4.0)
        var ox = _safe_f32(offset_x, Float32(0.0))
        var oy = _safe_f32(offset_y, Float32(0.0))
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var n = noise_simplex2d(u * s + ox, v * s + oy, seed) * Float32(0.5) + Float32(0.5)
                self._write_pixel(row_off + x, _unit01_to_argb(n), n, blend)

    def simplex3d(
        mut self,
        scale: Float32 = 4.0,
        z: Float32 = 0.5,
        seed: Int = 0,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var s = _safe_f32(scale, Float32(4.0))
        if s <= Float32(0.0):
            s = Float32(4.0)
        var sz = _safe_f32(z, Float32(0.5))
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var n = noise_simplex3d(u * s, v * s, sz, seed) * Float32(0.5) + Float32(0.5)
                self._write_pixel(row_off + x, _unit01_to_argb(n), n, blend)

    def fbm(
        mut self,
        scale: Float32 = 4.0,
        octaves: Int = 4,
        gain: Float32 = 0.5,
        lacunarity: Float32 = 2.0,
        seed: Int = 0,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var s = _safe_f32(scale, Float32(4.0))
        if s <= Float32(0.0):
            s = Float32(4.0)
        var oct = max(1, min(16, octaves))
        var g = max(Float32(0.0), min(Float32(1.0), _safe_f32(gain, Float32(0.5))))
        var lac = _safe_f32(lacunarity, Float32(2.0))
        if lac <= Float32(0.0):
            lac = Float32(2.0)
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var n = fbm2d(u * s, v * s, octaves=oct, lacunarity=lac, gain=g, seed=seed) * Float32(0.5) + Float32(0.5)
                self._write_pixel(row_off + x, _unit01_to_argb(n), n, blend)

    def ridged(
        mut self,
        scale: Float32 = 4.0,
        octaves: Int = 4,
        seed: Int = 0,
        lacunarity: Float32 = 2.0,
        gain: Float32 = 0.5,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var s = _safe_f32(scale, Float32(4.0))
        if s <= Float32(0.0):
            s = Float32(4.0)
        var oct = max(1, min(16, octaves))
        var lac = _safe_f32(lacunarity, Float32(2.0))
        if lac <= Float32(0.0):
            lac = Float32(2.0)
        var g = max(Float32(0.0), min(Float32(1.0), _safe_f32(gain, Float32(0.5))))
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var n = ridged2d(u * s, v * s, octaves=oct, lacunarity=lac, gain=g, seed=seed)
                self._write_pixel(row_off + x, _unit01_to_argb(n), n, blend)

    def voronoi(
        mut self,
        scale: Float32 = 6.0,
        seed: Int = 0,
        jitter: Float32 = 1.0,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var s = _safe_f32(scale, Float32(6.0))
        if s <= Float32(0.0):
            s = Float32(6.0)
        var jit = _clamp01(_safe_f32(jitter, Float32(1.0)))
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var n = voronoi2d(u * s, v * s, seed=seed, jitter=jit)
                self._write_pixel(row_off + x, _unit01_to_argb(n), n, blend)

    def worley(
        mut self,
        scale: Float32 = 6.0,
        seed: Int = 0,
        jitter: Float32 = 1.0,
        blend: Float32 = 1.0,
    ):
        self._ensure_heights_sync()
        self.map_kind = TEX_KIND_ALBEDO
        var s = _safe_f32(scale, Float32(6.0))
        if s <= Float32(0.0):
            s = Float32(6.0)
        var jit = _clamp01(_safe_f32(jitter, Float32(1.0)))
        var w = self.width
        var h = self.height
        var inv_w = Float32(1.0) / Float32(w)
        var inv_h = Float32(1.0) / Float32(h)
        for y in range(h):
            var v = (Float32(y) + Float32(0.5)) * inv_h
            var row_off = y * w
            for x in range(w):
                var u = (Float32(x) + Float32(0.5)) * inv_w
                var n = worley2d(u * s, v * s, seed=seed, jitter=jit)
                self._write_pixel(row_off + x, _unit01_to_argb(n), n, blend)

    # ------------------------------------------------------------------------
    # 2D Drawing & Separable O(w * h) Blur
    # ------------------------------------------------------------------------

    def fill_rect(mut self, x: Int, y: Int, w: Int, h: Int, color: UInt32):
        if w <= 0 or h <= 0:
            return
        self._ensure_heights_sync()
        var x0 = max(0, x)
        var y0 = max(0, y)
        var x1 = min(self.width, x + w)
        var y1 = min(self.height, y + h)
        if x0 >= x1 or y0 >= y1:
            return
        var cw = self.width
        var sa = Int((color >> UInt32(24)) & UInt32(0xFF))
        var h_src = _argb_luma01(color)
        var alpha = Float32(sa) / Float32(255.0)
        for py in range(y0, y1):
            var row_off = py * cw
            for px in range(x0, x1):
                var idx = row_off + px
                if sa >= 255:
                    self.pixels[idx] = color
                    self.heights[idx] = h_src
                elif sa > 0:
                    self.pixels[idx] = _blend_over_argb(self.pixels[idx], color)
                    self.heights[idx] = self.heights[idx] * (Float32(1.0) - alpha) + h_src * alpha

    def fill_circle(mut self, cx: Int, cy: Int, radius: Int, color: UInt32):
        if radius <= 0:
            return
        self._ensure_heights_sync()
        var x0 = max(0, cx - radius)
        var y0 = max(0, cy - radius)
        var x1 = min(self.width - 1, cx + radius)
        var y1 = min(self.height - 1, cy + radius)
        if x0 > x1 or y0 > y1:
            return
        var r2 = Int64(radius) * Int64(radius)
        var cw = self.width
        var sa = Int((color >> UInt32(24)) & UInt32(0xFF))
        var h_src = _argb_luma01(color)
        var alpha = Float32(sa) / Float32(255.0)
        for py in range(y0, y1 + 1):
            var dy = Int64(py - cy)
            var dy2 = dy * dy
            var row_off = py * cw
            for px in range(x0, x1 + 1):
                var dx = Int64(px - cx)
                if dx * dx + dy2 <= r2:
                    var idx = row_off + px
                    if sa >= 255:
                        self.pixels[idx] = color
                        self.heights[idx] = h_src
                    elif sa > 0:
                        self.pixels[idx] = _blend_over_argb(self.pixels[idx], color)
                        self.heights[idx] = self.heights[idx] * (Float32(1.0) - alpha) + h_src * alpha

    def stroke_line(
        mut self,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int,
        color: UInt32,
        width: Int = 1,
        thickness: Int = -1,
    ):
        var eff_w = thickness if thickness >= 0 else width
        if eff_w <= 0:
            return
        self._ensure_heights_sync()
        var r = Float32(max(1, eff_w)) * Float32(0.5)
        var r_ceil = Int(r) + 1
        var bx0 = max(0, min(x0, x1) - r_ceil)
        var by0 = max(0, min(y0, y1) - r_ceil)
        var bx1 = min(self.width - 1, max(x0, x1) + r_ceil)
        var by1 = min(self.height - 1, max(y0, y1) + r_ceil)
        if bx0 > bx1 or by0 > by1:
            return

        var ax = Float32(x0) + Float32(0.5)
        var ay = Float32(y0) + Float32(0.5)
        var vx = Float32(x1 - x0)
        var vy = Float32(y1 - y0)
        var seg_len2 = vx * vx + vy * vy
        var r2 = r * r
        var cw = self.width
        var sa = Int((color >> UInt32(24)) & UInt32(0xFF))
        var h_src = _argb_luma01(color)
        var alpha = Float32(sa) / Float32(255.0)
        for py in range(by0, by1 + 1):
            var ppy = Float32(py) + Float32(0.5)
            var row_off = py * cw
            for px in range(bx0, bx1 + 1):
                var ppx = Float32(px) + Float32(0.5)
                var dx = ppx - ax
                var dy = ppy - ay
                var t = Float32(0.0)
                if seg_len2 > Float32(1e-6):
                    t = max(Float32(0.0), min(Float32(1.0), (dx * vx + dy * vy) / seg_len2))
                var cx = dx - vx * t
                var cy = dy - vy * t
                if cx * cx + cy * cy <= r2:
                    var idx = row_off + px
                    if sa >= 255:
                        self.pixels[idx] = color
                        self.heights[idx] = h_src
                    elif sa > 0:
                        self.pixels[idx] = _blend_over_argb(self.pixels[idx], color)
                        self.heights[idx] = self.heights[idx] * (Float32(1.0) - alpha) + h_src * alpha

    def blur(mut self, radius: Int = 1):
        if radius <= 0 or (self.width <= 1 and self.height <= 1):
            return
        self._ensure_heights_sync()
        var w = self.width
        var h = self.height
        var rad = min(radius, max(w, h))
        var win = rad * 2 + 1
        var n = w * h

        var tmp_px = List[UInt32](length=n, fill=0)
        var tmp_h = List[Float32](length=n, fill=Float32(0.0))

        # Horizontal sliding-window O(w*h) pass
        for y in range(h):
            var row_off = y * w
            var sum_a = 0
            var sum_r = 0
            var sum_g = 0
            var sum_b = 0
            var sum_hv = Float32(0.0)
            for k in range(-rad, rad + 1):
                var sx = max(0, min(w - 1, k))
                var p = self.pixels[row_off + sx]
                sum_a += Int((p >> UInt32(24)) & UInt32(0xFF))
                sum_r += Int((p >> UInt32(16)) & UInt32(0xFF))
                sum_g += Int((p >> UInt32(8)) & UInt32(0xFF))
                sum_b += Int(p & UInt32(0xFF))
                sum_hv += self.heights[row_off + sx]
            for x in range(w):
                tmp_px[row_off + x] = _pack_argb(
                    (sum_a + rad) // win,
                    (sum_r + rad) // win,
                    (sum_g + rad) // win,
                    (sum_b + rad) // win,
                )
                tmp_h[row_off + x] = sum_hv / Float32(win)
                var x_rem = max(0, min(w - 1, x - rad))
                var x_add = max(0, min(w - 1, x + rad + 1))
                var p_rem = self.pixels[row_off + x_rem]
                var p_add = self.pixels[row_off + x_add]
                sum_a += Int((p_add >> UInt32(24)) & UInt32(0xFF)) - Int((p_rem >> UInt32(24)) & UInt32(0xFF))
                sum_r += Int((p_add >> UInt32(16)) & UInt32(0xFF)) - Int((p_rem >> UInt32(16)) & UInt32(0xFF))
                sum_g += Int((p_add >> UInt32(8)) & UInt32(0xFF)) - Int((p_rem >> UInt32(8)) & UInt32(0xFF))
                sum_b += Int(p_add & UInt32(0xFF)) - Int(p_rem & UInt32(0xFF))
                sum_hv += self.heights[row_off + x_add] - self.heights[row_off + x_rem]

        # Vertical sliding-window O(w*h) pass
        for x in range(w):
            var sum_a = 0
            var sum_r = 0
            var sum_g = 0
            var sum_b = 0
            var sum_hv = Float32(0.0)
            for k in range(-rad, rad + 1):
                var sy = max(0, min(h - 1, k))
                var idx = sy * w + x
                var p = tmp_px[idx]
                sum_a += Int((p >> UInt32(24)) & UInt32(0xFF))
                sum_r += Int((p >> UInt32(16)) & UInt32(0xFF))
                sum_g += Int((p >> UInt32(8)) & UInt32(0xFF))
                sum_b += Int(p & UInt32(0xFF))
                sum_hv += tmp_h[idx]
            for y in range(h):
                var dst_idx = y * w + x
                self.pixels[dst_idx] = _pack_argb(
                    (sum_a + rad) // win,
                    (sum_r + rad) // win,
                    (sum_g + rad) // win,
                    (sum_b + rad) // win,
                )
                self.heights[dst_idx] = _clamp01(sum_hv / Float32(win))
                var y_rem = max(0, min(h - 1, y - rad)) * w + x
                var y_add = max(0, min(h - 1, y + rad + 1)) * w + x
                var p_rem = tmp_px[y_rem]
                var p_add = tmp_px[y_add]
                sum_a += Int((p_add >> UInt32(24)) & UInt32(0xFF)) - Int((p_rem >> UInt32(24)) & UInt32(0xFF))
                sum_r += Int((p_add >> UInt32(16)) & UInt32(0xFF)) - Int((p_rem >> UInt32(16)) & UInt32(0xFF))
                sum_g += Int((p_add >> UInt32(8)) & UInt32(0xFF)) - Int((p_rem >> UInt32(8)) & UInt32(0xFF))
                sum_b += Int(p_add & UInt32(0xFF)) - Int(p_rem & UInt32(0xFF))
                sum_hv += tmp_h[y_add] - tmp_h[y_rem]

    # ------------------------------------------------------------------------
    # Normal & PBR Map Baking (Methods)
    # ------------------------------------------------------------------------

    def height_to_normal(self, strength: Float32 = 2.0) -> TexCanvas:
        return height_to_normal(self, strength=strength)

    def bake_pbr_maps(
        self,
        roughness_base: Float32 = 0.5,
        roughness_range: Float32 = 0.25,
        metallic: Float32 = 1.0,
        ao_strength: Float32 = 0.35,
        strength: Float32 = 2.0,
    ) -> TexCanvas:
        var baked = bake_pbr_maps(
            self,
            strength=strength,
            roughness_base=roughness_base,
            roughness_range=roughness_range,
            metallic=metallic,
            ao_strength=ao_strength,
        )
        return baked.orm.copy()

    # ------------------------------------------------------------------------
    # 1-Call Bindless GPU Upload (Immutable `self` + Target-Side Caching)
    # ------------------------------------------------------------------------

    def upload[T: TextureUploadTarget](
        self,
        mut target: T,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        var eff_srgb = srgb and (self.map_kind == TEX_KIND_ALBEDO)
        return target.upload_procedural_texture(
            self.pixels,
            self.width,
            self.height,
            self.map_kind,
            srgb=eff_srgb,
            generate_mips=generate_mips,
        )

    def upload_albedo[T: TextureUploadTarget](
        self,
        mut target: T,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        return target.upload_procedural_texture(
            self.pixels,
            self.width,
            self.height,
            TEX_KIND_ALBEDO,
            srgb=srgb,
            generate_mips=generate_mips,
        )

    def upload_normal[T: TextureUploadTarget](
        self,
        mut target: T,
        generate_mips: Bool = True,
    ) -> Int:
        return target.upload_procedural_texture(
            self.pixels,
            self.width,
            self.height,
            TEX_KIND_NORMAL,
            srgb=False,
            generate_mips=generate_mips,
        )

    def upload_orm[T: TextureUploadTarget](
        self,
        mut target: T,
        generate_mips: Bool = True,
    ) -> Int:
        return target.upload_procedural_texture(
            self.pixels,
            self.width,
            self.height,
            TEX_KIND_ORM,
            srgb=False,
            generate_mips=generate_mips,
        )


@fieldwise_init
struct BakedPbrMaps(Copyable, Movable):
    """Coupled tangent-space normal and packed ORM (`R=AO, G=Roughness, B=Metallic`) maps."""
    var normal: TexCanvas
    var roughness: TexCanvas
    var orm: TexCanvas

    def upload_normal[T: TextureUploadTarget](self, mut target: T) -> Int:
        return self.normal.upload_normal(target)

    def upload_orm[T: TextureUploadTarget](self, mut target: T) -> Int:
        return self.orm.upload_orm(target)


@always_inline
def _sample_height(src: TexCanvas, x: Int, y: Int, use_heights: Bool) -> Float32:
    var idx = y * src.width + x
    if use_heights:
        return _clamp01(src.heights[idx])
    return _argb_luma01(src.pixels[idx])


def height_to_normal(height_tex: TexCanvas, strength: Float32 = 2.0) -> TexCanvas:
    """Computes a tangent-space normal map (`0xFFRRGGBB`, `map_kind = 1`) from `height_tex`."""
    var w = max(1, height_tex.width)
    var h = max(1, height_tex.height)
    var out = TexCanvas(w, h, fill=UInt32(0xFF8080FF))
    out.map_kind = TEX_KIND_NORMAL
    var s = max(Float32(0.0), min(Float32(64.0), _safe_f32(strength, Float32(2.0))))
    if s <= Float32(0.0):
        return out^

    var use_heights = len(height_tex.heights) == w * h
    if not use_heights and len(height_tex.pixels) < w * h:
        return out^

    for y in range(h):
        var ym = (y + h - 1) % h
        var yp = (y + 1) % h
        var row_off = y * w
        for x in range(w):
            var xm = (x + w - 1) % w
            var xp = (x + 1) % w
            var h_xm = _sample_height(height_tex, xm, y, use_heights)
            var h_xp = _sample_height(height_tex, xp, y, use_heights)
            var h_ym = _sample_height(height_tex, x, ym, use_heights)
            var h_yp = _sample_height(height_tex, x, yp, use_heights)
            var dx = (h_xm - h_xp) * s
            var dy = (h_ym - h_yp) * s
            var n = Vec3(dx, dy, Float32(1.0)).normalized()
            var r = _clamp_u8(Int((n.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)))
            var g = _clamp_u8(Int((n.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)))
            var b = max(129, _clamp_u8(Int((n.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5))))
            var idx = row_off + x
            out.pixels[idx] = _pack_argb(255, r, g, b)
            out.heights[idx] = _sample_height(height_tex, x, y, use_heights)
    return out^


def bake_pbr_maps(
    height_tex: TexCanvas,
    strength: Float32 = 2.0,
    roughness_base: Float32 = 0.55,
    roughness_range: Float32 = 0.30,
    metallic: Float32 = 1.0,
    ao_strength: Float32 = 0.35,
) -> BakedPbrMaps:
    """Bakes tangent-space normal and packed ORM (`R=AO, G=Roughness, B=Metallic`) PBR maps from `height_tex`."""
    var nrm = height_to_normal(height_tex, strength=strength)
    var w = max(1, height_tex.width)
    var h = max(1, height_tex.height)
    var orm = TexCanvas(w, h, fill=UInt32(0xFFFFFFFF))
    orm.map_kind = TEX_KIND_ORM

    var r_base = max(Float32(0.04), min(Float32(1.0), _safe_f32(roughness_base, Float32(0.55))))
    var r_rng = max(Float32(-1.0), min(Float32(1.0), _safe_f32(roughness_range, Float32(0.30))))
    var met = _clamp01(_safe_f32(metallic, Float32(1.0)))
    var ao_s = max(Float32(0.0), min(Float32(1.0), _safe_f32(ao_strength, Float32(0.35))))
    var met_u8 = _clamp_u8(Int(met * Float32(255.0) + Float32(0.5)))
    var use_heights = len(height_tex.heights) == w * h
    var has_px = len(height_tex.pixels) >= w * h

    for y in range(h):
        var row_off = y * w
        for x in range(w):
            var hv = Float32(0.5)
            if use_heights or has_px:
                hv = _sample_height(height_tex, x, y, use_heights)
            var ao_f = max(Float32(0.20), min(Float32(1.0), Float32(1.0) - ao_s * (Float32(1.0) - hv)))
            var rgh_f = max(Float32(0.04), min(Float32(1.0), r_base + (Float32(0.5) - hv) * r_rng))
            var ao_u8 = _clamp_u8(Int(ao_f * Float32(255.0) + Float32(0.5)))
            var rgh_u8 = _clamp_u8(Int(rgh_f * Float32(255.0) + Float32(0.5)))
            var idx = row_off + x
            orm.pixels[idx] = _pack_argb(255, ao_u8, rgh_u8, met_u8)
            orm.heights[idx] = rgh_f

    return BakedPbrMaps(normal=nrm^, roughness=orm.copy(), orm=orm^)


# ----------------------------------------------------------------------------
# Expressive `mat_*` Presets Returning `StageMaterial`
# ----------------------------------------------------------------------------

def _build_mat_pbr_base(
    color: Vec3,
    roughness: Float32,
    metallic: Float32,
    albedo_slot: Int,
    normal_slot: Int,
    rough_slot: Int,
    orm_slot: Int,
    clearcoat: Float32,
    opacity: Float32,
) -> StageMaterial:
    var safe_col = _safe_color_vec3(color, Vec3(0.8, 0.8, 0.8), Float32(0.0), Float32(1.0))
    var safe_rgh = max(Float32(0.04), min(Float32(1.0), _safe_f32(roughness, Float32(0.45))))
    var safe_met = _clamp01(_safe_f32(metallic, Float32(0.0)))
    var out = StageMaterial.pbr(
        color=safe_col,
        roughness=safe_rgh,
        metallic=safe_met,
        clearcoat=clearcoat,
        opacity=opacity,
    )
    var eff_alb = _apply_slot_bounds(albedo_slot)
    var eff_nrm = _apply_slot_bounds(normal_slot)
    var eff_orm = _apply_slot_bounds(orm_slot)
    if eff_orm < 0:
        eff_orm = _apply_slot_bounds(rough_slot)
    if eff_alb >= 0:
        out.asset.set_albedo_slot(eff_alb)
    if eff_nrm >= 0:
        out.asset.set_normal_slot(eff_nrm)
    if eff_orm >= 0:
        out.asset.set_orm_slot(eff_orm)
    return out^


@always_inline
def _attach_pending_albedo(mut mat: StageMaterial, tex: TexCanvas):
    if tex.width > 0 and tex.height > 0 and len(tex.pixels) >= tex.width * tex.height:
        mat.pending_albedo_px = tex.pixels.copy()
        mat.pending_albedo_w = tex.width
        mat.pending_albedo_h = tex.height


@always_inline
def _attach_pending_normal(mut mat: StageMaterial, tex: TexCanvas):
    if tex.width > 0 and tex.height > 0 and len(tex.pixels) >= tex.width * tex.height:
        mat.pending_normal_px = tex.pixels.copy()
        mat.pending_normal_w = tex.width
        mat.pending_normal_h = tex.height


@always_inline
def _attach_pending_orm(mut mat: StageMaterial, tex: TexCanvas):
    if tex.width > 0 and tex.height > 0 and len(tex.pixels) >= tex.width * tex.height:
        mat.pending_orm_px = tex.pixels.copy()
        mat.pending_orm_w = tex.width
        mat.pending_orm_h = tex.height


def mat_pbr(
    color: Vec3 = Vec3(0.8, 0.8, 0.8),
    roughness: Float32 = 0.45,
    metallic: Float32 = 0.0,
    albedo_tex: Int = -1,
    normal_tex: Int = -1,
    rough_tex: Int = -1,
    orm_tex: Int = -1,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
) -> StageMaterial:
    return _build_mat_pbr_base(
        color, roughness, metallic, albedo_tex, normal_tex, rough_tex, orm_tex, clearcoat, opacity
    )


def mat_pbr(
    color: Vec3 = Vec3(0.8, 0.8, 0.8),
    roughness: Float32 = 0.45,
    metallic: Float32 = 0.0,
    *,
    albedo_tex: TexCanvas,
    normal_tex: Int = -1,
    rough_tex: Int = -1,
    orm_tex: Int = -1,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
) -> StageMaterial:
    var out = _build_mat_pbr_base(
        color, roughness, metallic, -1, normal_tex, rough_tex, orm_tex, clearcoat, opacity
    )
    _attach_pending_albedo(out, albedo_tex)
    return out^


def mat_pbr(
    color: Vec3 = Vec3(0.8, 0.8, 0.8),
    roughness: Float32 = 0.45,
    metallic: Float32 = 0.0,
    *,
    albedo_tex: Int = -1,
    normal_tex: TexCanvas,
    rough_tex: Int = -1,
    orm_tex: Int = -1,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
) -> StageMaterial:
    var out = _build_mat_pbr_base(
        color, roughness, metallic, albedo_tex, -1, rough_tex, orm_tex, clearcoat, opacity
    )
    _attach_pending_normal(out, normal_tex)
    return out^


def mat_pbr(
    color: Vec3 = Vec3(0.8, 0.8, 0.8),
    roughness: Float32 = 0.45,
    metallic: Float32 = 0.0,
    *,
    albedo_tex: Int = -1,
    normal_tex: Int = -1,
    rough_tex: TexCanvas,
    orm_tex: Int = -1,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
) -> StageMaterial:
    var out = _build_mat_pbr_base(
        color, roughness, metallic, albedo_tex, normal_tex, -1, orm_tex, clearcoat, opacity
    )
    _attach_pending_orm(out, rough_tex)
    return out^


def mat_pbr(
    color: Vec3 = Vec3(0.8, 0.8, 0.8),
    roughness: Float32 = 0.45,
    metallic: Float32 = 0.0,
    *,
    albedo_tex: TexCanvas,
    normal_tex: TexCanvas,
    rough_tex: Int = -1,
    orm_tex: Int = -1,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
) -> StageMaterial:
    var out = _build_mat_pbr_base(
        color, roughness, metallic, -1, -1, rough_tex, orm_tex, clearcoat, opacity
    )
    _attach_pending_albedo(out, albedo_tex)
    _attach_pending_normal(out, normal_tex)
    return out^


def mat_pbr(
    color: Vec3 = Vec3(0.8, 0.8, 0.8),
    roughness: Float32 = 0.45,
    metallic: Float32 = 0.0,
    *,
    albedo_tex: TexCanvas,
    normal_tex: Int = -1,
    rough_tex: TexCanvas,
    orm_tex: Int = -1,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
) -> StageMaterial:
    var out = _build_mat_pbr_base(
        color, roughness, metallic, -1, normal_tex, -1, orm_tex, clearcoat, opacity
    )
    _attach_pending_albedo(out, albedo_tex)
    _attach_pending_orm(out, rough_tex)
    return out^


def mat_pbr(
    color: Vec3 = Vec3(0.8, 0.8, 0.8),
    roughness: Float32 = 0.45,
    metallic: Float32 = 0.0,
    *,
    albedo_tex: Int = -1,
    normal_tex: TexCanvas,
    rough_tex: TexCanvas,
    orm_tex: Int = -1,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
) -> StageMaterial:
    var out = _build_mat_pbr_base(
        color, roughness, metallic, albedo_tex, -1, -1, orm_tex, clearcoat, opacity
    )
    _attach_pending_normal(out, normal_tex)
    _attach_pending_orm(out, rough_tex)
    return out^


def mat_pbr(
    color: Vec3 = Vec3(0.8, 0.8, 0.8),
    roughness: Float32 = 0.45,
    metallic: Float32 = 0.0,
    *,
    albedo_tex: TexCanvas,
    normal_tex: TexCanvas,
    rough_tex: TexCanvas,
    orm_tex: Int = -1,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
) -> StageMaterial:
    var out = _build_mat_pbr_base(
        color, roughness, metallic, -1, -1, -1, orm_tex, clearcoat, opacity
    )
    _attach_pending_albedo(out, albedo_tex)
    _attach_pending_normal(out, normal_tex)
    _attach_pending_orm(out, rough_tex)
    return out^


def mat_emissive(
    color: Vec3 = Vec3(1.0, 1.0, 1.0),
    intensity: Float32 = 4.0,
) -> StageMaterial:
    return StageMaterial.emissive(color=color, intensity=intensity)


def mat_glass(
    tint: Vec3 = Vec3(0.92, 0.98, 1.0),
    roughness: Float32 = 0.04,
    ior: Float32 = 1.5,
    thickness: Float32 = 0.35,
    opacity: Float32 = 0.08,
    emission: Vec3 = Vec3(),
    surface_tex: Int = -1,
) -> StageMaterial:
    """Refractive glass with optional linear RGB surface emission. The sRGB surface
    texture modulates diffuse surface color and emission at UV0. Transmission
    tint, opacity and index of refraction apply across the whole surface."""
    var safe_tint = _safe_color_vec3(tint, Vec3(0.92, 0.98, 1.0), Float32(0.0), Float32(1.0))
    var safe_rgh = max(Float32(0.02), min(Float32(1.0), _safe_f32(roughness, Float32(0.04))))
    var safe_ior = max(Float32(1.0), min(Float32(3.0), _safe_f32(ior, Float32(1.5))))
    var safe_thk = max(Float32(0.0), min(Float32(100.0), _safe_f32(thickness, Float32(0.35))))
    var safe_op = max(Float32(0.0), min(Float32(1.0), _safe_f32(opacity, Float32(0.08))))
    var out = StageMaterial.glass(
        tint=safe_tint,
        roughness=safe_rgh,
        ior=safe_ior,
        opacity=safe_op,
        density=safe_thk * Float32(1.8),
    )
    out.asset.emissive = _safe_color_vec3(emission, Vec3(), Float32(0), Float32(1e6))
    if out.asset.emissive.length_squared() > 0:
        out.asset.flags |= MAT_FLAG_EMISSIVE_BLOOM
    var slot = _apply_slot_bounds(surface_tex)
    if slot >= 0:
        out.asset.set_albedo_slot(slot)
    return out^


def mat_glass(
    tint: Vec3 = Vec3(0.92, 0.98, 1.0),
    roughness: Float32 = 0.04,
    ior: Float32 = 1.5,
    thickness: Float32 = 0.35,
    opacity: Float32 = 0.08,
    emission: Vec3 = Vec3(),
    *,
    surface_tex: TexCanvas,
) -> StageMaterial:
    """Defers upload of a painted surface map until the glass is registered."""
    var out = mat_glass(tint, roughness, ior, thickness, opacity, emission)
    _attach_pending_albedo(out, surface_tex)
    return out^


def mat_toon(
    color: Vec3 = Vec3(0.85, 0.35, 0.25),
    shadow_tint: Vec3 = Vec3(0.45, 0.32, 0.42),
    rim_color: Vec3 = Vec3(0.55, 0.65, 0.85),
    outline_px: Float32 = 2.0,
    outline_color: Vec3 = Vec3(0.018, 0.014, 0.020),
    roughness: Float32 = 0.55,
) -> StageMaterial:
    var safe_col = _safe_color_vec3(color, Vec3(0.85, 0.35, 0.25), Float32(0.0), Float32(1.0))
    var safe_sh = _safe_color_vec3(shadow_tint, Vec3(0.45, 0.32, 0.42), Float32(0.0), Float32(2.0))
    var safe_rim = _safe_color_vec3(rim_color, Vec3(0.55, 0.65, 0.85), Float32(0.0), Float32(4.0))
    var safe_out_col = _safe_color_vec3(outline_color, Vec3(0.018, 0.014, 0.020), Float32(0.0), Float32(1.0))
    var safe_px = max(Float32(0.0), min(Float32(24.0), _safe_f32(outline_px, Float32(2.0))))
    var safe_rgh = max(Float32(0.04), min(Float32(1.0), _safe_f32(roughness, Float32(0.55))))
    return StageMaterial.cel(
        color=safe_col,
        shadow_tint=safe_sh,
        rim_color=safe_rim,
        outline_px=safe_px,
        outline_color=safe_out_col,
        roughness=safe_rgh,
    )


def _build_mat_subsurface(
    color: Vec3,
    sss_color: Vec3,
    strength: Float32,
    roughness: Float32,
    albedo_slot: Int,
    normal_slot: Int,
    rough_slot: Int,
) -> StageMaterial:
    var safe_col = _safe_color_vec3(color, Vec3(0.88, 0.42, 0.36), Float32(0.0), Float32(1.0))
    var safe_sss = _safe_color_vec3(sss_color, Vec3(1.0, 0.28, 0.16), Float32(0.0), Float32(2.0))
    var safe_str = max(Float32(0.05), min(Float32(1.0), _safe_f32(strength, Float32(0.65))))
    var safe_rgh = max(Float32(0.04), min(Float32(1.0), _safe_f32(roughness, Float32(0.48))))
    var ma = MaterialAsset(
        base_color=safe_col,
        roughness=safe_rgh,
        metallic=0.0,
        domain=MAT_DOMAIN_SUBSURFACE_SKIN,
    )
    ma.subsurface_color = safe_sss
    ma.subsurface_amount = safe_str
    ma.flags |= MAT_FLAG_SUBSURFACE
    var eff_alb = _apply_slot_bounds(albedo_slot)
    var eff_nrm = _apply_slot_bounds(normal_slot)
    var eff_orm = _apply_slot_bounds(rough_slot)
    if eff_alb >= 0:
        ma.set_albedo_slot(eff_alb)
    if eff_nrm >= 0:
        ma.set_normal_slot(eff_nrm)
    if eff_orm >= 0:
        ma.set_orm_slot(eff_orm)
    return StageMaterial(ma)


def mat_subsurface(
    color: Vec3 = Vec3(0.88, 0.42, 0.36),
    sss_color: Vec3 = Vec3(1.0, 0.28, 0.16),
    strength: Float32 = 0.65,
    roughness: Float32 = 0.48,
    albedo_tex: Int = -1,
    normal_tex: Int = -1,
    rough_tex: Int = -1,
) -> StageMaterial:
    return _build_mat_subsurface(
        color, sss_color, strength, roughness, albedo_tex, normal_tex, rough_tex
    )


def mat_subsurface(
    color: Vec3 = Vec3(0.88, 0.42, 0.36),
    sss_color: Vec3 = Vec3(1.0, 0.28, 0.16),
    strength: Float32 = 0.65,
    roughness: Float32 = 0.48,
    *,
    albedo_tex: TexCanvas,
    normal_tex: Int = -1,
    rough_tex: Int = -1,
) -> StageMaterial:
    var out = _build_mat_subsurface(
        color, sss_color, strength, roughness, -1, normal_tex, rough_tex
    )
    _attach_pending_albedo(out, albedo_tex)
    return out^


def mat_iridescent(
    color: Vec3 = Vec3(0.22, 0.26, 0.34),
    roughness: Float32 = 0.18,
    strength: Float32 = 0.85,
    thickness_nm: Float32 = 380.0,
    ior: Float32 = 1.65,
    metallic: Float32 = 0.1,
) -> StageMaterial:
    var safe_col = _safe_color_vec3(color, Vec3(0.22, 0.26, 0.34), Float32(0.0), Float32(1.0))
    var safe_rgh = max(Float32(0.04), min(Float32(1.0), _safe_f32(roughness, Float32(0.18))))
    var safe_str = max(Float32(0.05), min(Float32(1.0), _safe_f32(strength, Float32(0.85))))
    var safe_thk = max(Float32(50.0), min(Float32(1200.0), _safe_f32(thickness_nm, Float32(380.0))))
    var safe_ior = max(Float32(1.0), min(Float32(3.0), _safe_f32(ior, Float32(1.65))))
    var safe_met = _clamp01(_safe_f32(metallic, Float32(0.1)))
    var ma = MaterialAsset(base_color=safe_col, roughness=safe_rgh, metallic=safe_met)
    ma.iridescence = safe_str
    ma.iridescence_thickness_nm = safe_thk
    ma.iridescence_ior = safe_ior
    ma.flags |= MAT_FLAG_IRIDESCENCE
    return StageMaterial(ma)


def mat_clearcoat(
    color: Vec3 = Vec3(0.14, 0.36, 0.85),
    roughness: Float32 = 0.28,
    clearcoat: Float32 = 1.0,
    clearcoat_roughness: Float32 = 0.06,
    metallic: Float32 = 0.0,
) -> StageMaterial:
    var safe_col = _safe_color_vec3(color, Vec3(0.14, 0.36, 0.85), Float32(0.0), Float32(1.0))
    var safe_rgh = max(Float32(0.04), min(Float32(1.0), _safe_f32(roughness, Float32(0.28))))
    var safe_cc = _clamp01(_safe_f32(clearcoat, Float32(1.0)))
    var safe_ccr = max(Float32(0.04), min(Float32(1.0), _safe_f32(clearcoat_roughness, Float32(0.06))))
    var safe_met = _clamp01(_safe_f32(metallic, Float32(0.0)))
    var ma = MaterialAsset(base_color=safe_col, roughness=safe_rgh, metallic=safe_met)
    ma.clearcoat = safe_cc
    ma.clearcoat_roughness = safe_ccr
    if safe_cc > Float32(0.001):
        ma.domain = MAT_DOMAIN_CLEARCOAT
        ma.flags |= MAT_FLAG_CLEARCOAT
    return StageMaterial(ma)


def mat_clay(
    color: Vec3 = Vec3(0.76, 0.72, 0.68),
    roughness: Float32 = 0.88,
) -> StageMaterial:
    var safe_col = _safe_color_vec3(color, Vec3(0.76, 0.72, 0.68), Float32(0.0), Float32(1.0))
    var safe_rgh = max(Float32(0.04), min(Float32(1.0), _safe_f32(roughness, Float32(0.88))))
    var ma = MaterialAsset(base_color=safe_col, roughness=safe_rgh, metallic=0.0)
    ma.specular_factor = Float32(0.35)
    return StageMaterial(ma)
