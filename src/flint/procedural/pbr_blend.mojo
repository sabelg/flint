"""Physical HeightLerp, Cavity & Linear A×B PBR Material Blender (`flint.procedural.pbr_blend`).

Blends any two exact-periodic `PeriodicPbrSet` materials with Substance/Unreal-style
HeightLerp, crevice-infill Cavity blending, or linear interpolation, then re-bakes
tangent normals, 8-azimuth HBAO, bent normals, curvature, and Toksvig specular AA.
"""
from std.collections import List
from std.math import max, min
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.procedural.pbr_catalog import PeriodicPbrSet, bake_periodic_pbr_maps_parallel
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


struct _PbrBlendCtx(Movable):
    var a_albedo: Int
    var a_heights: Int
    var a_orm: Int
    var a_aux: Int
    var b_albedo: Int
    var b_heights: Int
    var b_orm: Int
    var out_albedo: Int
    var out_albedo_heights: Int
    var out_heights: Int
    var out_roughs: Int
    var out_metals: Int
    var out_mask: Int
    var row_wb_sums: Int
    var w: Int
    var h: Int
    var bw: Int
    var bh: Int
    var mode: Int
    var f: Float32
    var c: Float32

    def __init__(out self):
        self.a_albedo = 0
        self.a_heights = 0
        self.a_orm = 0
        self.a_aux = 0
        self.b_albedo = 0
        self.b_heights = 0
        self.b_orm = 0
        self.out_albedo = 0
        self.out_albedo_heights = 0
        self.out_heights = 0
        self.out_roughs = 0
        self.out_metals = 0
        self.out_mask = 0
        self.row_wb_sums = 0
        self.w = 0
        self.h = 0
        self.bw = 1
        self.bh = 1
        self.mode = PBR_BLEND_HEIGHT
        self.f = Float32(0.5)
        self.c = Float32(0.14)


def _pbr_blend_row_worker(ctx_addr: Int, y: Int):
    var ctx = Pointer[_PbrBlendCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var w = ctx[].w
    var h = ctx[].h
    var bw = ctx[].bw
    var bh = ctx[].bh
    var mode = ctx[].mode
    var f = ctx[].f
    var c = ctx[].c

    var a_alb = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ctx[].a_albedo)
    var a_h = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx[].a_heights)
    var a_orm = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ctx[].a_orm)
    var a_aux = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ctx[].a_aux)
    var b_alb = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ctx[].b_albedo)
    var b_h = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ctx[].b_heights)
    var b_orm = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ctx[].b_orm)

    var out_alb = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx[].out_albedo)
    var out_ah = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_albedo_heights)
    var out_h = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_heights)
    var out_r = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_roughs)
    var out_m = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_metals)
    var out_mask = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx[].out_mask)
    var row_sums = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].row_wb_sums)

    var by = (y * bh) // max(1, h)
    if by >= bh:
        by = bh - 1
    var row_acc = Float32(0.0)
    for x in range(w):
        var bx = (x * bw) // max(1, w)
        if bx >= bw:
            bx = bw - 1
        var ia = y * w + x
        var ib = by * bw + bx

        var col_a = _unpack_rgb01(a_alb[unsafe_offset=ia])
        var col_b = _unpack_rgb01(b_alb[unsafe_offset=ib])
        var ha = a_h[unsafe_offset=ia]
        var hb = b_h[unsafe_offset=ib]

        var orm_a = a_orm[unsafe_offset=ia]
        var orm_b = b_orm[unsafe_offset=ib]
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
            var cav_a = Float32(a_aux[unsafe_offset=ia] & UInt32(0xFF)) / Float32(255.0)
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

        out_alb[unsafe_offset=ia] = _pack_argb(
            255,
            Int(_clamp01(col.x) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(col.y) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(col.z) * Float32(255.0) + Float32(0.5)),
        )
        out_ah[unsafe_offset=ia] = h_out
        out_h[unsafe_offset=ia] = h_out
        out_r[unsafe_offset=ia] = r_out
        out_m[unsafe_offset=ia] = m_out

        var g = Int(wb * Float32(255.0) + Float32(0.5))
        out_mask[unsafe_offset=ia] = _pack_argb(255, g, g, g)
        row_acc += wb
    row_sums[unsafe_offset=y] = row_acc


def blend_pbr_materials(
    a: PeriodicPbrSet,
    b: PeriodicPbrSet,
    mode: Int = PBR_BLEND_HEIGHT,
    factor: Float32 = Float32(0.5),
    contrast: Float32 = Float32(0.14),
    bump_scale_m: Float32 = Float32(0.035),
) -> PbrBlendResult:
    """Physically blends materials `a` and `b` using HeightLerp, Cavity, or Linear mode (row-parallelized via `JobPool`)."""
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
    var row_wb_sums = List[Float32](length=max(1, h), fill=Float32(0.0))

    var ctx = _PbrBlendCtx()
    ctx.a_albedo = Int(a.albedo.pixels.unsafe_ptr())
    ctx.a_heights = Int(a.heights.unsafe_ptr())
    ctx.a_orm = Int(a.orm.pixels.unsafe_ptr())
    ctx.a_aux = Int(a.aux.pixels.unsafe_ptr())
    ctx.b_albedo = Int(b.albedo.pixels.unsafe_ptr())
    ctx.b_heights = Int(b.heights.unsafe_ptr())
    ctx.b_orm = Int(b.orm.pixels.unsafe_ptr())
    ctx.out_albedo = Int(new_albedo.pixels.unsafe_ptr())
    ctx.out_albedo_heights = Int(new_albedo.heights.unsafe_ptr())
    ctx.out_heights = Int(new_heights.unsafe_ptr())
    ctx.out_roughs = Int(new_roughs.unsafe_ptr())
    ctx.out_metals = Int(new_metals.unsafe_ptr())
    ctx.out_mask = Int(res.blend_mask.pixels.unsafe_ptr())
    ctx.row_wb_sums = Int(row_wb_sums.unsafe_ptr())
    ctx.w = w
    ctx.h = h
    ctx.bw = bw
    ctx.bh = bh
    ctx.mode = mode
    ctx.f = f
    ctx.c = c

    var pool = JobPool()
    run_parallel_ctx(pool, h, ctx, _pbr_blend_row_worker)

    var acc_wb = Float32(0.0)
    for y in range(h):
        acc_wb += row_wb_sums[y]
    _ = row_wb_sums^

    res.mean_weight_b = acc_wb / Float32(max(1, n))
    res.pbr = bake_periodic_pbr_maps_parallel(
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
