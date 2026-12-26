"""Feature 15 (Flint v5): Tile-Binned GPU UI SDF Overlay Compute Pass (`ui_overlay.mojo`).

Features:
  - Exact `Flint 0xAARRGGBB` / `BGRA8` (`B=[0:7], G=[8:15], R=[16:23], A=[24:31]`) channel order
    with bit-exact SDR sRGB round-trip AND `A2B10G10R10` `HDR10 ST.2084 PQ` compositing at `203 nits`
    ITU-R BT.2408 UI paper-white (`disp_mode == 1`).
  - Chunked `256`-primitive outer tile loop in workgroup-uniform control flow: tiles with `>256`
    (up to `32,768+`) overlapping primitives never drop elements while preserving exact painter's order.
  - Full GPU analytical SDF evaluation across all `6` primitive kinds:
      `0` (`PRIM_SHAPE`): rounded-rect / circle SDF + border stroke + vertical gradient + soft drop shadow
      `1` (`PRIM_GLYPH`): bindless `R8_UNORM` SDF glyph + outer stroke outline + drop shadow
      `2` (`PRIM_NINE_SLICE`): piecewise 9-slice UV remapping sampling bindless UI atlas
      `3` (`PRIM_CONTROLLER_SYMBOL`): procedural GPU SDF controller button & icon glyphs
          (`A`, `B`, `X`, `Y`, `Cross`, `Circle`, `Triangle`, `Square`, `Play`, `Pause`, `Gizmo`)
      `4` (`PRIM_LINE`): analytical capsule segment & 12-chord quadratic Bézier curve SDF with AA feathering
      `5` (`PRIM_IMAGE`): textured rounded-rect quad sampling the bindless texture array (`tex_slot`)
"""
from std.collections import List
from std.math import max, min
from flint.ui.draw_list import (
    GpuUiPrim,
    PRIM_ARC,
    PRIM_CONTROLLER_SYMBOL,
    PRIM_GLASS_LENS,
    PRIM_GLYPH,
    PRIM_IMAGE,
    PRIM_LINE,
    PRIM_NINE_SLICE,
    PRIM_SHAPE,
    UI_FLAG_BORDER,
    UI_FLAG_CIRCLE,
    UI_FLAG_DASHED_FLOW,
    UI_FLAG_DROP_SHADOW,
    UI_FLAG_GLASS_DISPERSION,
    UI_FLAG_GLASS_SCRIM,
    UI_FLAG_GLASS_SMIN,
    UI_FLAG_HORIZ_GRADIENT,
    UI_FLAG_LINEAR_TEX,
    UI_FLAG_MSDF,
    UI_FLAG_MTSDF,
    UI_FLAG_OUTER_GLOW,
    UI_FLAG_PER_CORNER_RADII,
    UI_FLAG_QUAD_BEZIER,
    UI_FLAG_TOP_BEVEL,
    UI_FLAG_VERT_GRADIENT,
)
from flint.render.spirv import (
    AaaSpirvModule,
    IMAGE_FORMAT_UNKNOWN,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    OP_STORE,
    STORAGE_OUTPUT,
    emit,
)
from flint.render.aaa_visbuffer import (
    AAA_MAX_BINDLESS,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_HISTORY,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_SWAPCHAIN_IMG,
)

comptime AAA_POST_UI_PRIMS_BASE_OFFSET: Int = 1024
comptime TILE_PRIM_CAP: Int = 256  # prims composited per outer chunk (1 per invocation, zero drops across chunks)

comptime UI_FLAG_QUADRATIC_BEZIER: UInt32 = UI_FLAG_QUAD_BEZIER

# Procedural GPU SDF controller / HUD symbol IDs (`PRIM_CONTROLLER_SYMBOL`)
comptime UI_SYMBOL_A: Int = 0
comptime UI_SYMBOL_B: Int = 1
comptime UI_SYMBOL_X: Int = 2
comptime UI_SYMBOL_Y: Int = 3
comptime UI_SYMBOL_CROSS: Int = 4
comptime UI_SYMBOL_CIRCLE: Int = 5
comptime UI_SYMBOL_TRIANGLE: Int = 6
comptime UI_SYMBOL_SQUARE: Int = 7
comptime UI_SYMBOL_PLAY: Int = 8
comptime UI_SYMBOL_PAUSE: Int = 9
comptime UI_SYMBOL_GIZMO: Int = 10


def _glyph_distance_scale(mut s: AaaSpirvModule, scale: UInt32) -> UInt32:
    # Small values encode screen pixels per atlas byte. The shader samples UNORM.
    return s.select_f(s.flt(scale, s.float(0.5)), s.nmax(s.float(1.5), s.fmul(scale, s.float(255.0))), scale)


def make_ui_line_prim(
    ax: Float32,
    ay: Float32,
    bx: Float32,
    by: Float32,
    thickness_px: Float32,
    rgba8: UInt32,
    feather_px: Float32 = 1.0,
    clip_x0: UInt16 = 0,
    clip_y0: UInt16 = 0,
    clip_x1: UInt16 = 0xFFFF,
    clip_y1: UInt16 = 0xFFFF,
) -> GpuUiPrim:
    """Builds a 64-byte `PRIM_LINE` capsule segment matching `UiDrawList.add_line` (`param0 = half_t`, `param2 = softness`)."""
    var half_t = max(Float32(0.5), thickness_px * Float32(0.5))
    var soft = max(Float32(0.5), feather_px)
    var pad = half_t + soft + Float32(1.0)
    var x0 = min(ax, bx) - pad
    var y0 = min(ay, by) - pad
    var x1 = max(ax, bx) + pad
    var y1 = max(ay, by) + pad
    var hdr: UInt32 = PRIM_LINE & 0xF
    return GpuUiPrim(
        x0, y0, x1, y1,
        ax, ay, bx, by,
        UInt32(clip_x0) | (UInt32(clip_y0) << 16),
        UInt32(clip_x1) | (UInt32(clip_y1) << 16),
        rgba8, 0,
        half_t, 0.0, soft, hdr,
    )


def make_ui_bezier_prim(
    ax: Float32,
    ay: Float32,
    cx: Float32,
    cy: Float32,
    bx: Float32,
    by: Float32,
    thickness_px: Float32,
    rgba8: UInt32,
    clip_x0: UInt16 = 0,
    clip_y0: UInt16 = 0,
    clip_x1: UInt16 = 0xFFFF,
    clip_y1: UInt16 = 0xFFFF,
) -> GpuUiPrim:
    """Builds a 64-byte `PRIM_LINE` quadratic Bézier curve matching `UiDrawList.add_quad_bezier` (`param0=cx, param1=cy, param2=half_t`)."""
    var half_t = max(Float32(0.5), thickness_px * Float32(0.5))
    var pad = half_t + Float32(2.0)
    var x0 = min(ax, min(cx, bx)) - pad
    var y0 = min(ay, min(cy, by)) - pad
    var x1 = max(ax, max(cx, bx)) + pad
    var y1 = max(ay, max(cy, by)) + pad
    var hdr: UInt32 = (PRIM_LINE & 0xF) | (UI_FLAG_QUADRATIC_BEZIER << 16)
    return GpuUiPrim(
        x0, y0, x1, y1,
        ax, ay, bx, by,
        UInt32(clip_x0) | (UInt32(clip_y0) << 16),
        UInt32(clip_x1) | (UInt32(clip_y1) << 16),
        rgba8, 0,
        cx, cy, half_t, hdr,
    )


def make_ui_symbol_prim(
    symbol_id: Int,
    x: Float32,
    y: Float32,
    w: Float32,
    h: Float32,
    fg_rgba8: UInt32,
    badge_rgba8: UInt32 = 0,
    stroke_scale: Float32 = 0.11,
    clip_x0: UInt16 = 0,
    clip_y0: UInt16 = 0,
    clip_x1: UInt16 = 0xFFFF,
    clip_y1: UInt16 = 0xFFFF,
) -> GpuUiPrim:
    """Builds a 64-byte `PRIM_CONTROLLER_SYMBOL` procedural GPU SDF icon."""
    var sym_u = UInt32(max(0, symbol_id) & 0xFFF)
    var hdr: UInt32 = (PRIM_CONTROLLER_SYMBOL & 0xF) | (sym_u << 4)
    return GpuUiPrim(
        x, y, x + w, y + h,
        0.0, 0.0, 1.0, 1.0,
        UInt32(clip_x0) | (UInt32(clip_y0) << 16),
        UInt32(clip_x1) | (UInt32(clip_y1) << 16),
        fg_rgba8, badge_rgba8,
        Float32(max(0, symbol_id)), stroke_scale, 1.0, hdr,
    )


def make_ui_image_prim(
    tex_slot: Int,
    x: Float32,
    y: Float32,
    w: Float32,
    h: Float32,
    u0: Float32 = 0.0,
    v0: Float32 = 0.0,
    u1: Float32 = 1.0,
    v1: Float32 = 1.0,
    tint_rgba8: UInt32 = 0xFFFFFFFF,
    corner_radius: Float32 = 0.0,
    border_width: Float32 = 0.0,
    border_rgba8: UInt32 = 0,
    is_linear_tex: Bool = False,
    clip_x0: UInt16 = 0,
    clip_y0: UInt16 = 0,
    clip_x1: UInt16 = 0xFFFF,
    clip_y1: UInt16 = 0xFFFF,
) -> GpuUiPrim:
    """Builds a 64-byte `PRIM_IMAGE` bindless textured rounded-rect primitive."""
    var flags: UInt32 = (UI_FLAG_BORDER if border_width > 0.0 else UInt32(0)) | (
        UI_FLAG_LINEAR_TEX if is_linear_tex else UInt32(0)
    )
    var hdr: UInt32 = (PRIM_IMAGE & 0xF) | (UInt32(max(0, tex_slot) & 0xFFF) << 4) | (flags << 16)
    return GpuUiPrim(
        x, y, x + w, y + h,
        u0, v0, u1, v1,
        UInt32(clip_x0) | (UInt32(clip_y0) << 16),
        UInt32(clip_x1) | (UInt32(clip_y1) << 16),
        tint_rgba8, border_rgba8,
        corner_radius, border_width, 1.0, hdr,
    )


@always_inline
def _emit_unpack_flint_argb(
    mut s: AaaSpirvModule, packed: UInt32
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """Unpacks Flint `0xAARRGGBB` (`BGRA8` in little-endian memory: `B=[0:7], G=[8:15], R=[16:23], A=[24:31]`)
    into normalized `(r, g, b, a)` floats in `[0.0, 1.0]`."""
    var inv255 = s.float(1.0 / 255.0)
    var b = s.fmul(s.float_from_uint(s.bit_and(packed, s.uint(0xFF))), inv255)
    var g = s.fmul(s.float_from_uint(s.bit_and(s.shr(packed, s.uint(8)), s.uint(0xFF))), inv255)
    var r = s.fmul(s.float_from_uint(s.bit_and(s.shr(packed, s.uint(16)), s.uint(0xFF))), inv255)
    var a = s.fmul(s.float_from_uint(s.bit_and(s.shr(packed, s.uint(24)), s.uint(0xFF))), inv255)
    return (r, g, b, a)


@always_inline
def _emit_srgb_eotf(mut s: AaaSpirvModule, c_srgb: UInt32) -> UInt32:
    """IEC 61966-2-1 sRGB -> linear EOTF."""
    var c = s.nclamp(c_srgb, s.float(0.0), s.float(1.0))
    var lo = s.fmul(c, s.float(1.0 / 12.92))
    var hi = s.fpow(s.nmax(s.float(1e-7), s.fmul(s.fadd(c, s.float(0.055)), s.float(1.0 / 1.055))), s.float(2.4))
    return s.select_f(s.flt(c, s.float(0.04045)), lo, hi)


@always_inline
def _emit_srgb_oetf(mut s: AaaSpirvModule, c_lin: UInt32) -> UInt32:
    """IEC 61966-2-1 linear -> sRGB OETF."""
    var c = s.nclamp(c_lin, s.float(0.0), s.float(1.0))
    var lo = s.fmul(c, s.float(12.92))
    var hi = s.fsub(s.fmul(s.float(1.055), s.fpow(s.nmax(s.float(1e-7), c), s.float(1.0 / 2.4))), s.float(0.055))
    return s.select_f(s.flt(c, s.float(0.0031308)), lo, hi)


@always_inline
def _emit_pq_eotf_100nits(mut s: AaaSpirvModule, pq_val: UInt32) -> UInt32:
    """SMPTE ST.2084 Inverse PQ EOTF mapping `[0..1]` -> linear luminance where `1.0 = 100 nits`."""
    var n = s.nclamp(pq_val, s.float(0.0), s.float(1.0))
    var np = s.fpow(s.nmax(s.float(1e-9), n), s.float(0.0126833135))
    var num = s.nmax(s.float(0.0), s.fsub(np, s.float(0.8359375)))
    var den = s.nmax(s.float(1e-6), s.fma(s.float(-18.6875), np, s.float(18.8515625)))
    var y_10k = s.fpow(s.nmax(s.float(1e-12), s.fdiv(num, den)), s.float(6.27739464))
    return s.fmul(y_10k, s.float(100.0))


@always_inline
def _emit_pq_oetf_100nits(mut s: AaaSpirvModule, lin_100nits: UInt32) -> UInt32:
    """SMPTE ST.2084 PQ OETF mapping `1.0 = 100 nits` (`2.03 = 203 nits` paper-white) -> `[0..1]`."""
    var y = s.nclamp(s.fmul(lin_100nits, s.float(100.0 / 10000.0)), s.float(0.0), s.float(1.0))
    var ym1 = s.fpow(s.nmax(s.float(1e-9), y), s.float(0.1593017578))
    var num = s.fma(s.float(18.8515625), ym1, s.float(0.8359375))
    var den = s.fma(s.float(18.6875), ym1, s.float(1.0))
    return s.nclamp(s.fpow(s.fdiv(num, den), s.float(78.84375)), s.float(0.0), s.float(1.0))


@always_inline
def _emit_ui_srgb_to_working(
    mut s: AaaSpirvModule,
    is_hdr10: UInt32,
    is_scrgb: UInt32,
    pw_nits: UInt32,
    sr: UInt32,
    sg: UInt32,
    sb: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Converts `[0..1]` sRGB UI color into working composite space:
      - SDR (`disp_mode` neither 1 nor 3): stays in `[0..1]` sRGB (exact SDR UI blending & `0xAARRGGBB` output)
      - HDR10 PQ (`disp_mode == 1`): linearizes sRGB -> Rec.2020 scaled by `pw_nits / 100.0`
      - scRGB FP16 (`disp_mode == 3`): linearizes sRGB -> linear Rec.709 scaled by `pw_nits / 80.0`."""
    var wr = s.fvar(sr)
    var wg = s.fvar(sg)
    var wb = s.fvar(sb)
    s.begin_if(s.logical_or(is_hdr10, is_scrgb))
    var lr = _emit_srgb_eotf(s, sr)
    var lg = _emit_srgb_eotf(s, sg)
    var lb = _emit_srgb_eotf(s, sb)
    s.begin_if(is_hdr10)
    var pw100 = s.fdiv(pw_nits, s.float(100.0))
    var r2020 = s.fmul(pw100, s.fma(lr, s.float(0.627404), s.fma(lg, s.float(0.329283), s.fmul(lb, s.float(0.043313)))))
    var g2020 = s.fmul(pw100, s.fma(lr, s.float(0.069097), s.fma(lg, s.float(0.919540), s.fmul(lb, s.float(0.011362)))))
    var b2020 = s.fmul(pw100, s.fma(lr, s.float(0.016391), s.fma(lg, s.float(0.088013), s.fmul(lb, s.float(0.895595)))))
    s.store(wr, r2020)
    s.store(wg, g2020)
    s.store(wb, b2020)
    s.begin_else()
    var scrgb_pw = s.fdiv(pw_nits, s.float(80.0))
    s.store(wr, s.fmul(lr, scrgb_pw))
    s.store(wg, s.fmul(lg, scrgb_pw))
    s.store(wb, s.fmul(lb, scrgb_pw))
    s.end_if()
    s.end_if()
    return (s.load_f(wr), s.load_f(wg), s.load_f(wb))


@always_inline
def _emit_blend_over(
    mut s: AaaSpirvModule,
    accum_r: UInt32,
    accum_g: UInt32,
    accum_b: UInt32,
    src_r: UInt32,
    src_g: UInt32,
    src_b: UInt32,
    src_a: UInt32,
):
    var eff_a = s.nclamp(src_a, s.float(0.0), s.float(1.0))
    var inv_a = s.fsub(s.float(1.0), eff_a)
    s.store(accum_r, s.fma(src_r, eff_a, s.fmul(s.load_f(accum_r), inv_a)))
    s.store(accum_g, s.fma(src_g, eff_a, s.fmul(s.load_f(accum_g), inv_a)))
    s.store(accum_b, s.fma(src_b, eff_a, s.fmul(s.load_f(accum_b), inv_a)))


@always_inline
def _emit_seg_dist(
    mut s: AaaSpirvModule,
    px: UInt32,
    py: UInt32,
    ax: UInt32,
    ay: UInt32,
    bx: UInt32,
    by: UInt32,
) -> UInt32:
    """Unsigned Euclidean distance from `(px, py)` to line segment `(ax, ay) -> (bx, by)`."""
    var pax = s.fsub(px, ax)
    var pay = s.fsub(py, ay)
    var bax = s.fsub(bx, ax)
    var bay = s.fsub(by, ay)
    var ba_dot = s.nmax(s.float(1e-6), s.fma(bax, bax, s.fmul(bay, bay)))
    var h = s.nclamp(s.fdiv(s.fma(pax, bax, s.fmul(pay, bay)), ba_dot), s.float(0.0), s.float(1.0))
    var dx = s.fsub(pax, s.fmul(bax, h))
    var dy = s.fsub(pay, s.fmul(bay, h))
    return s.fsqrt(s.fma(dx, dx, s.fmul(dy, dy)))


@always_inline
def _emit_msdf_median(mut s: AaaSpirvModule, r: UInt32, g: UInt32, b: UInt32) -> UInt32:
    """Chlumsky 3-channel MSDF median `max(min(r, g), min(max(r, g), b))`."""
    return s.nmax(s.nmin(r, g), s.nmin(s.nmax(r, g), b))


@always_inline
def _emit_poly_smin(mut s: AaaSpirvModule, d_a: UInt32, d_b: UInt32, k: UInt32) -> UInt32:
    """IQ polynomial smooth-min `min(a, b) - h^2 * k * 0.25` for Liquid Glass droplet merging."""
    var safe_k = s.nmax(s.float(1e-4), k)
    var h = s.fdiv(s.nmax(s.fsub(safe_k, s.fabs(s.fsub(d_a, d_b))), s.float(0.0)), safe_k)
    return s.fsub(s.nmin(d_a, d_b), s.fmul(s.fmul(h, h), s.fmul(safe_k, s.float(0.25))))


@always_inline
def _emit_sample_ui_backdrop(
    mut s: AaaSpirvModule,
    direct_swapchain: Bool,
    swap_img: Tuple[UInt32, UInt32],
    b_hist: UInt32,
    out_ldr_off: UInt32,
    out_w: UInt32,
    out_h: UInt32,
    is_hdr10: UInt32,
    bg_lds_r: Tuple[UInt32, UInt32],
    bg_lds_g: Tuple[UInt32, UInt32],
    bg_lds_b: Tuple[UInt32, UInt32],
    tile_x0_u: UInt32,
    tile_y0_u: UInt32,
    gx_u: UInt32,
    gy_u: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Expanded backdrop sample: reads race-free 16x16 workgroup LDS inside the tile and falls back
    to direct `swap_img` / `b_hist` fetch outside the tile so Liquid Glass refraction has zero tile seams!"""
    var cx = s.umin(s.isub(out_w, s.uint(1)), gx_u)
    var cy = s.umin(s.isub(out_h, s.uint(1)), gy_u)
    var in_tile = s.logical_and(
        s.logical_and(s.uge(cx, tile_x0_u), s.ult(cx, s.iadd(tile_x0_u, s.uint(16)))),
        s.logical_and(s.uge(cy, tile_y0_u), s.ult(cy, s.iadd(tile_y0_u, s.uint(16)))),
    )
    var res_r = s.fvar(s.float(0.0))
    var res_g = s.fvar(s.float(0.0))
    var res_b = s.fvar(s.float(0.0))
    s.begin_if(in_tile)
    var l_off = s.iadd(s.imul(s.isub(cy, tile_y0_u), s.uint(16)), s.isub(cx, tile_x0_u))
    s.store(res_r, s.load_workgroup_f32(bg_lds_r[0], bg_lds_r[1], l_off))
    s.store(res_g, s.load_workgroup_f32(bg_lds_g[0], bg_lds_g[1], l_off))
    s.store(res_b, s.load_workgroup_f32(bg_lds_b[0], bg_lds_b[1], l_off))
    s.begin_else()
    if direct_swapchain:
        var v4 = s.image_read(swap_img, s.uvec2(cx, cy))
        var vx = s.extract_f(v4, 0)
        var vy = s.extract_f(v4, 1)
        var vz = s.extract_f(v4, 2)
        s.begin_if(is_hdr10)
        s.store(res_r, _emit_pq_eotf_100nits(s, vx))
        s.store(res_g, _emit_pq_eotf_100nits(s, vy))
        s.store(res_b, _emit_pq_eotf_100nits(s, vz))
        s.begin_else()
        s.store(res_r, vx)
        s.store(res_g, vy)
        s.store(res_b, vz)
        s.end_if()
    else:
        var raw = s.load_word(b_hist, s.iadd(out_ldr_off, s.iadd(s.imul(cy, out_w), cx)))
        s.begin_if(is_hdr10)
        var inv1023 = s.float(1.0 / 1023.0)
        var pqr = s.fmul(s.float_from_uint(s.bit_and(raw, s.uint(0x3FF))), inv1023)
        var pqg = s.fmul(s.float_from_uint(s.bit_and(s.shr(raw, s.uint(10)), s.uint(0x3FF))), inv1023)
        var pqb = s.fmul(s.float_from_uint(s.bit_and(s.shr(raw, s.uint(20)), s.uint(0x3FF))), inv1023)
        s.store(res_r, _emit_pq_eotf_100nits(s, pqr))
        s.store(res_g, _emit_pq_eotf_100nits(s, pqg))
        s.store(res_b, _emit_pq_eotf_100nits(s, pqb))
        s.begin_else()
        var rgba = _emit_unpack_flint_argb(s, raw)
        s.store(res_r, rgba[0])
        s.store(res_g, rgba[1])
        s.store(res_b, rgba[2])
        s.end_if()
    s.end_if()
    return (s.load_f(res_r), s.load_f(res_g), s.load_f(res_b))


@always_inline
def _emit_rounded_box_sdf(
    mut s: AaaSpirvModule,
    px: UInt32,
    py: UInt32,
    cx: UInt32,
    cy: UInt32,
    w_half: UInt32,
    h_half: UInt32,
    radius: UInt32,
) -> UInt32:
    var r_lim = s.nclamp(radius, s.float(0.0), s.nmin(w_half, h_half))
    var qx = s.fsub(s.fabs(s.fsub(px, cx)), s.fsub(w_half, r_lim))
    var qy = s.fsub(s.fabs(s.fsub(py, cy)), s.fsub(h_half, r_lim))
    var ox = s.nmax(qx, s.float(0.0))
    var oy = s.nmax(qy, s.float(0.0))
    return s.fsub(
        s.fadd(s.fsqrt(s.fma(ox, ox, s.fmul(oy, oy))), s.nmin(s.nmax(qx, qy), s.float(0.0))),
        r_lim,
    )


@always_inline
def _emit_nine_slice_axis(
    mut s: AaaSpirvModule,
    local_p: UInt32,
    span: UInt32,
    b_lo_in: UInt32,
    b_hi_in: UInt32,
    uv_lo: UInt32,
    uv_hi: UInt32,
) -> UInt32:
    """Piecewise 3-zone 9-slice axis UV remapping (`[0..b_lo] -> [0..uv_lo]`, middle stretch, `[span-b_hi..span] -> [1-uv_hi..1]`)."""
    var b_sum = s.fadd(b_lo_in, b_hi_in)
    var shrink = s.select_f(s.fgt(b_sum, span), s.fdiv(span, s.nmax(s.float(1e-4), b_sum)), s.float(1.0))
    var b_lo = s.fmul(b_lo_in, shrink)
    var b_hi = s.fmul(b_hi_in, shrink)
    var hi_start = s.fsub(span, b_hi)

    var out_uv = s.fvar(s.float(0.5))
    s.begin_if(s.flt(local_p, b_lo))
    s.store(out_uv, s.fmul(s.fdiv(local_p, s.nmax(s.float(1e-4), b_lo)), uv_lo))
    s.begin_else()
    s.begin_if(s.fgt(local_p, hi_start))
    var t_hi = s.fdiv(s.fsub(local_p, hi_start), s.nmax(s.float(1e-4), b_hi))
    s.store(out_uv, s.fma(t_hi, uv_hi, s.fsub(s.float(1.0), uv_hi)))
    s.begin_else()
    var mid_span = s.nmax(s.float(1e-4), s.fsub(hi_start, b_lo))
    var t_mid = s.fdiv(s.fsub(local_p, b_lo), mid_span)
    var uv_mid = s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fadd(uv_lo, uv_hi)))
    s.store(out_uv, s.fma(t_mid, uv_mid, uv_lo))
    s.end_if()
    s.end_if()
    return s.nclamp(s.load_f(out_uv), s.float(0.0), s.float(1.0))


def _emit_sample_kawase_bilinear(
    mut s: AaaSpirvModule,
    b_post: UInt32,
    mip_off: UInt32,
    mip_w: UInt32,
    mip_h: UInt32,
    fx: UInt32,
    fy: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Bilinear sample from a 4-float/pixel Dual-Kawase mip in `b_post` at half-res coords `(fx, fy)`."""
    var max_x = s.isub(mip_w, s.uint(1))
    var max_y = s.isub(mip_h, s.uint(1))
    var cx = s.nclamp(fx, s.float(0.0), s.float_from_uint(max_x))
    var cy = s.nclamp(fy, s.float(0.0), s.float_from_uint(max_y))
    var x0 = s.saturate_uint(s.ffloor(cx))
    var y0 = s.saturate_uint(s.ffloor(cy))
    var x1 = s.umin(max_x, s.iadd(x0, s.uint(1)))
    var y1 = s.umin(max_y, s.iadd(y0, s.uint(1)))
    var tx = s.fsub(cx, s.float_from_uint(x0))
    var ty = s.fsub(cy, s.float_from_uint(y0))
    var omx = s.fsub(s.float(1.0), tx)
    var omy = s.fsub(s.float(1.0), ty)
    var w00 = s.fmul(omx, omy)
    var w10 = s.fmul(tx, omy)
    var w01 = s.fmul(omx, ty)
    var w11 = s.fmul(tx, ty)

    var p00 = s.iadd(mip_off, s.imul(s.iadd(s.imul(y0, mip_w), x0), s.uint(4)))
    var p10 = s.iadd(mip_off, s.imul(s.iadd(s.imul(y0, mip_w), x1), s.uint(4)))
    var p01 = s.iadd(mip_off, s.imul(s.iadd(s.imul(y1, mip_w), x0), s.uint(4)))
    var p11 = s.iadd(mip_off, s.imul(s.iadd(s.imul(y1, mip_w), x1), s.uint(4)))

    var r = s.fma(s.load_float(b_post, p00), w00, s.fma(s.load_float(b_post, p10), w10, s.fma(s.load_float(b_post, p01), w01, s.fmul(s.load_float(b_post, p11), w11))))
    var g = s.fma(s.load_float(b_post, s.iadd(p00, s.uint(1))), w00, s.fma(s.load_float(b_post, s.iadd(p10, s.uint(1))), w10, s.fma(s.load_float(b_post, s.iadd(p01, s.uint(1))), w01, s.fmul(s.load_float(b_post, s.iadd(p11, s.uint(1))), w11))))
    var b = s.fma(s.load_float(b_post, s.iadd(p00, s.uint(2))), w00, s.fma(s.load_float(b_post, s.iadd(p10, s.uint(2))), w10, s.fma(s.load_float(b_post, s.iadd(p01, s.uint(2))), w01, s.fmul(s.load_float(b_post, s.iadd(p11, s.uint(2))), w11))))
    return (r, g, b)


def aaa_ui_overlay_shader(
    direct_swapchain: Bool = False,
    swapchain_binding: Int = BIND_AAA_SWAPCHAIN_IMG,
) -> List[UInt32]:
    """Tile-Binned GPU UI SDF Overlay Compute Shader (16x16 workgroups, chunked 256-prim LDS loop).
    Push[0] = out_w, Push[1] = out_h, Push[2] = prim_count,
    Push[3] = prims_word_offset (in BIND_AAA_POST_SCRATCH),
    Push[4] = out_ldr_off (in BIND_AAA_HISTORY),
    Push[5] = display_mode (0=AgX BGRA8 sRGB, 1=HDR10 ST.2084 PQ A2B10G10R10 @ 203 nits, 2=Linear->sRGB BGRA8),
    Push[9] = glass_kawase_mip_off (word offset in BIND_AAA_POST_SCRATCH of 2-mip Dual-Kawase half-res backdrop, or 0).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=16,
        group_height=16,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_storage_image_without_format=direct_swapchain,
    )
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var swap_img = (UInt32(0), UInt32(0))
    if direct_swapchain:
        swap_img = s.storage_image_2d(swapchain_binding, format=IMAGE_FORMAT_UNKNOWN)
    _ = b_hist

    var gx = s.invocation_axis(0)
    var gy = s.invocation_axis(1)
    var out_w = s.push_word(0)
    var out_h = s.push_word(1)
    var prim_cnt = s.push_word(2)
    var prims_off = s.push_word(3)
    var out_ldr_off = s.push_word(4)
    var disp_mode = s.push_word(5)
    var ui_time_sec = s.push_float(6)
    var ui_global_flags = s.push_word(8)
    var glass_mip_off = s.push_word(9)
    var raw_pw_nits = s.push_float(12)
    var pw_nits = s.select_f(s.fgt(raw_pw_nits, s.float(1.0)), raw_pw_nits, s.float(203.0))

    # Uniform early exit if draw list is empty
    s.return_if(s.ieq(prim_cnt, s.uint(0)))

    var is_hdr10 = s.ieq(disp_mode, s.uint(1))
    var is_scrgb = s.ieq(disp_mode, s.uint(3))
    var glass_enabled = s.ieq(s.bit_and(ui_global_flags, s.uint(1)), s.uint(0))
    var in_screen = s.logical_and(s.ult(gx, out_w), s.ult(gy, out_h))

    var wx = s.workgroup_axis(0)
    var wy = s.workgroup_axis(1)
    var lx = s.local_axis(0)
    var ly = s.local_axis(1)
    var local_idx = s.iadd(s.imul(ly, s.uint(16)), lx)

    # 16x16 Tile bounds in screen pixels
    var tile_x0_u = s.imul(wx, s.uint(16))
    var tile_y0_u = s.imul(wy, s.uint(16))
    var tile_x0 = s.float_from_uint(tile_x0_u)
    var tile_y0 = s.float_from_uint(tile_y0_u)
    var tile_x1 = s.fadd(tile_x0, s.float(16.0))
    var tile_y1 = s.fadd(tile_y0, s.float(16.0))

    # Workgroup Shared Memory for chunked 256-prim binning, ordered compaction & race-free glass backdrop LDS
    var shared_cnt = s.workgroup_array_u32(1)
    var hit_masks = s.workgroup_array_u32(TILE_PRIM_CAP // 32)
    var rect_color = s.workgroup_array_u32(TILE_PRIM_CAP)
    var rect_lo = s.workgroup_array_u32(TILE_PRIM_CAP)
    var rect_hi = s.workgroup_array_u32(TILE_PRIM_CAP)
    var ordered_prims = s.workgroup_array_u32(TILE_PRIM_CAP)
    var bg_lds_r = s.workgroup_array_f32(256)
    var bg_lds_g = s.workgroup_array_f32(256)
    var bg_lds_b = s.workgroup_array_f32(256)

    var fgx = s.fadd(s.float_from_uint(gx), s.float(0.5))
    var fgy = s.fadd(s.float_from_uint(gy), s.float(0.5))
    var pix_idx = s.iadd(out_ldr_off, s.iadd(s.imul(gy, out_w), gx))

    var bg_loaded = s.uvar(s.uint(0))
    var accum_r = s.fvar(s.float(0.0))
    var accum_g = s.fvar(s.float(0.0))
    var accum_b = s.fvar(s.float(0.0))

    # Outer Chunked Loop: processes `prim_cnt` in 256-primitive draw-ordered slices (zero drops!)
    var chunk_base_var = s.uvar(s.uint(0))
    s.begin_loop()
    var chunk_base = s.load_u(chunk_base_var)
    s.break_if(s.uge(chunk_base, prim_cnt))

    s.begin_if(s.ieq(local_idx, s.uint(0)))
    s.store_workgroup_u32(shared_cnt[0], shared_cnt[1], s.uint(0), s.uint(0))
    s.end_if()
    s.begin_if(s.ult(local_idx, s.uint(UInt32(TILE_PRIM_CAP // 32))))
    s.store_workgroup_u32(hit_masks[0], hit_masks[1], local_idx, s.uint(0))
    s.end_if()
    s.workgroup_barrier()

    var cand_p = s.iadd(chunk_base, local_idx)
    s.begin_if(s.ult(cand_p, prim_cnt))
    var base_w = s.iadd(prims_off, s.imul(cand_p, s.uint(16)))
    var rx0 = s.load_float(b_post, base_w)
    var ry0 = s.load_float(b_post, s.iadd(base_w, s.uint(1)))
    var rx1 = s.load_float(b_post, s.iadd(base_w, s.uint(2)))
    var ry1 = s.load_float(b_post, s.iadd(base_w, s.uint(3)))
    var c_cxy0 = s.load_word(b_post, s.iadd(base_w, s.uint(8)))
    var c_cxy1 = s.load_word(b_post, s.iadd(base_w, s.uint(9)))
    var c_hdr = s.load_word(b_post, s.iadd(base_w, s.uint(15)))
    var c_kind = s.bit_and(c_hdr, s.uint(0xF))
    var c_flags = s.shr(c_hdr, s.uint(16))
    var c_p0 = s.load_float(b_post, s.iadd(base_w, s.uint(12)))
    var c_p1 = s.load_float(b_post, s.iadd(base_w, s.uint(13)))
    var c_p2 = s.load_float(b_post, s.iadd(base_w, s.uint(14)))

    # Compute conservative screen AABB accounting for lines, arcs, stroke outlines, shadows & outer glows
    var pad_v = s.fvar(s.float(1.5))
    s.begin_if(s.ieq(c_kind, s.uint(4)))
    s.store(pad_v, s.fadd(s.fmul(s.nmax(c_p0, s.float(1.0)), s.float(0.5)), s.float(2.5)))
    s.begin_if(s.ine(s.bit_and(c_flags, s.uint(UI_FLAG_DASHED_FLOW)), s.uint(0)))
    s.store(pad_v, s.fadd(s.load_f(pad_v), s.nmax(s.float(4.0), s.fmul(s.nmax(c_p0, c_p2), s.float(3.0)))))
    s.end_if()
    s.end_if()
    s.begin_if(s.ieq(c_kind, s.uint(PRIM_ARC)))
    s.store(pad_v, s.fadd(s.fmul(s.nmax(c_p1, s.float(1.0)), s.float(0.5)), s.fadd(s.nclamp(c_p2, s.float(0.0), s.float(28.0)), s.float(2.5))))
    s.end_if()
    var has_sh = s.logical_or(
        s.ine(s.bit_and(c_flags, s.uint(1)), s.uint(0)),
        s.logical_and(s.ieq(c_kind, s.uint(1)), s.fgt(c_p2, s.float(0.01))),
    )
    s.begin_if(has_sh)
    s.store(pad_v, s.fadd(s.load_f(pad_v), s.fadd(s.nmax(c_p2, s.float(6.0)), s.float(4.0))))
    s.end_if()
    s.begin_if(s.ine(s.bit_and(c_flags, s.uint(UI_FLAG_OUTER_GLOW)), s.uint(0)))
    s.store(pad_v, s.fadd(s.load_f(pad_v), s.fadd(s.nclamp(c_p2, s.float(2.0), s.float(28.0)), s.float(2.0))))
    s.end_if()
    s.begin_if(s.fgt(c_p1, s.float(0.01)))
    s.store(pad_v, s.fadd(s.load_f(pad_v), s.nmin(c_p1, s.float(16.0))))
    s.end_if()
    s.begin_if(
        s.logical_and(
            s.ieq(c_kind, s.uint(PRIM_GLASS_LENS)),
            s.ine(s.bit_and(c_flags, s.uint(UI_FLAG_GLASS_SMIN)), s.uint(0)),
        )
    )
    var c_smin_k = s.nclamp(s.load_float(b_post, s.iadd(base_w, s.uint(7))), s.float(0.0), s.float(64.0))
    s.store(pad_v, s.fadd(s.load_f(pad_v), c_smin_k))
    s.end_if()

    var eff_pad = s.load_f(pad_v)
    var ccx0_f = s.float_from_uint(s.bit_and(c_cxy0, s.uint(0xFFFF)))
    var ccy0_f = s.float_from_uint(s.shr(c_cxy0, s.uint(16)))
    var ccx1_f = s.float_from_uint(s.bit_and(c_cxy1, s.uint(0xFFFF)))
    var ccy1_f = s.float_from_uint(s.shr(c_cxy1, s.uint(16)))
    var ax0 = s.nmax(s.fsub(s.nmin(rx0, rx1), eff_pad), ccx0_f)
    var ay0 = s.nmax(s.fsub(s.nmin(ry0, ry1), eff_pad), ccy0_f)
    var ax1 = s.nmin(s.fadd(s.nmax(rx0, rx1), eff_pad), ccx1_f)
    var ay1 = s.nmin(s.fadd(s.nmax(ry0, ry1), eff_pad), ccy1_f)

    var outside = s.logical_or(
        s.logical_or(
            s.logical_or(s.fge(tile_x0, ax1), s.fge(ax0, tile_x1)),
            s.logical_or(s.fge(tile_y0, ay1), s.fge(ay0, tile_y1)),
        ),
        s.logical_or(
            s.logical_or(s.fge(ax0, ax1), s.fge(ay0, ay1)),
            s.ieq(c_kind, s.uint(7)),  # PRIM_POLY_DATA: vertex storage of the polygon before it
        ),
    )
    s.begin_if(s.logical_not(outside))
    # Each invocation owns one unique bit. Atomic addition cannot carry
    # into another bit because a lane contributes at most once per chunk.
    var mask_word = s.shr(local_idx, s.uint(5))
    var mask_bit = s.shl(s.uint(1), s.bit_and(local_idx, s.uint(31)))
    _ = s.atomic_add_workgroup_u32(hit_masks[0], hit_masks[1], mask_word, mask_bit)
    _ = s.atomic_add_workgroup_u32(shared_cnt[0], shared_cnt[1], s.uint(0), s.uint(1))

    # Cache clipped integer rectangles once per tile. Pixel centers are at
    # least half a pixel from every edge, so SDF coverage is exactly 0 or 1.
    # Translucency, rounding, effects, fractional edges and HDR use the SDF.
    s.store_workgroup_u32(rect_color[0], rect_color[1], local_idx, s.uint(0))
    var plain = s.logical_and(s.ieq(c_hdr, s.uint(0)), s.ieq(s.bitcast_uint(c_p0), s.uint(0)))
    var sdr = s.logical_not(s.logical_or(is_hdr10, is_scrgb))
    s.begin_if(s.logical_and(plain, sdr))
    var rgba = s.load_word(b_post, s.iadd(base_w, s.uint(10)))
    var exact = s.ieq(s.shr(rgba, s.uint(24)), s.uint(255))
    var coords = (rx0, ry0, rx1, ry1)
    comptime for edge in range(4):
        var v = coords[edge]
        var integral = s.ieq(s.bitcast_uint(v), s.bitcast_uint(s.ffloor(v)))
        var fits = s.logical_and(s.fge(v, s.float(0.0)), s.fge(s.float(65535.0), v))
        exact = s.logical_and(exact, s.logical_and(integral, fits))
    var positive = s.logical_and(s.fgt(rx1, rx0), s.fgt(ry1, ry0))
    s.begin_if(s.logical_and(exact, positive))
    var lo_x = s.uint_from_float(s.nmax(rx0, ccx0_f))
    var lo_y = s.uint_from_float(s.nmax(ry0, ccy0_f))
    var hi_x = s.uint_from_float(s.nmin(rx1, ccx1_f))
    var hi_y = s.uint_from_float(s.nmin(ry1, ccy1_f))
    s.store_workgroup_u32(rect_lo[0], rect_lo[1], local_idx, s.bit_or(lo_x, s.shl(lo_y, s.uint(16))))
    s.store_workgroup_u32(rect_hi[0], rect_hi[1], local_idx, s.bit_or(hi_x, s.shl(hi_y, s.uint(16))))
    s.store_workgroup_u32(rect_color[0], rect_color[1], local_idx, rgba)
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()
    s.workgroup_barrier()

    var chunk_hits = s.load_workgroup_u32(shared_cnt[0], shared_cnt[1], s.uint(0))
    s.begin_if(s.ine(chunk_hits, s.uint(0)))

    # Lazy background fetch on first chunk touching this tile (avoids touching untouched 3D scene tiles!)
    s.begin_if(s.logical_and(in_screen, s.ieq(s.load_u(bg_loaded), s.uint(0))))
    if direct_swapchain:
        var bg_v4 = s.image_read(swap_img, s.uvec2(gx, gy))
        var bg_x = s.extract_f(bg_v4, 0)
        var bg_y = s.extract_f(bg_v4, 1)
        var bg_z = s.extract_f(bg_v4, 2)
        s.begin_if(is_hdr10)
        s.store(accum_r, _emit_pq_eotf_100nits(s, bg_x))
        s.store(accum_g, _emit_pq_eotf_100nits(s, bg_y))
        s.store(accum_b, _emit_pq_eotf_100nits(s, bg_z))
        s.begin_else()
        s.store(accum_r, bg_x)
        s.store(accum_g, bg_y)
        s.store(accum_b, bg_z)
        s.end_if()
    else:
        var bg_raw = s.load_word(b_hist, pix_idx)
        s.begin_if(is_hdr10)
        var inv1023 = s.float(1.0 / 1023.0)
        var pq_r = s.fmul(s.float_from_uint(s.bit_and(bg_raw, s.uint(0x3FF))), inv1023)
        var pq_g = s.fmul(s.float_from_uint(s.bit_and(s.shr(bg_raw, s.uint(10)), s.uint(0x3FF))), inv1023)
        var pq_b = s.fmul(s.float_from_uint(s.bit_and(s.shr(bg_raw, s.uint(20)), s.uint(0x3FF))), inv1023)
        s.store(accum_r, _emit_pq_eotf_100nits(s, pq_r))
        s.store(accum_g, _emit_pq_eotf_100nits(s, pq_g))
        s.store(accum_b, _emit_pq_eotf_100nits(s, pq_b))
        s.begin_else()
        var bg_rgba = _emit_unpack_flint_argb(s, bg_raw)
        s.store(accum_r, bg_rgba[0])
        s.store(accum_g, bg_rgba[1])
        s.store(accum_b, bg_rgba[2])
        s.end_if()
    s.store_workgroup_f32(bg_lds_r[0], bg_lds_r[1], local_idx, s.load_f(accum_r))
    s.store_workgroup_f32(bg_lds_g[0], bg_lds_g[1], local_idx, s.load_f(accum_g))
    s.store_workgroup_f32(bg_lds_b[0], bg_lds_b[1], local_idx, s.load_f(accum_b))
    s.store(bg_loaded, s.uint(1))
    s.end_if()

    # Stable prefix rank in eight words instead of scanning up to 256
    # neighbors for every hit. OpBitCount works without subgroup extensions.
    var word_idx = s.shr(local_idx, s.uint(5))
    var lane_bit = s.shl(s.uint(1), s.bit_and(local_idx, s.uint(31)))
    var own_mask = s.load_workgroup_u32(hit_masks[0], hit_masks[1], word_idx)
    s.begin_if(s.ine(s.bit_and(own_mask, lane_bit), s.uint(0)))
    comptime OP_BIT_COUNT: UInt32 = 205
    var rank = s.unary(OP_BIT_COUNT, s.type_uint, s.bit_and(own_mask, s.isub(lane_bit, s.uint(1))))
    comptime for wi in range(TILE_PRIM_CAP // 32 - 1):
        var word = s.load_workgroup_u32(hit_masks[0], hit_masks[1], s.uint(UInt32(wi)))
        var n = s.unary(OP_BIT_COUNT, s.type_uint, word)
        rank = s.iadd(rank, s.select_u(s.ult(s.uint(UInt32(wi)), word_idx), n, s.uint(0)))
    s.store_workgroup_u32(ordered_prims[0], ordered_prims[1], rank, cand_p)
    s.end_if()
    s.workgroup_barrier()

    s.begin_if(in_screen)
    var i_var = s.uvar(s.uint(0))
    s.begin_loop()
    var i = s.load_u(i_var)
    s.break_if(s.uge(i, chunk_hits))

    var prim_idx = s.load_workgroup_u32(ordered_prims[0], ordered_prims[1], i)
    # Chunks start on 256-entry boundaries. Keep even speculative SIMD loads
    # from inactive lanes within the local arrays on software Vulkan.
    var lane = s.bit_and(prim_idx, s.uint(UInt32(TILE_PRIM_CAP - 1)))
    var solid = s.load_workgroup_u32(rect_color[0], rect_color[1], lane)
    s.begin_if(s.ine(solid, s.uint(0)))
    var lo = s.load_workgroup_u32(rect_lo[0], rect_lo[1], lane)
    var hi = s.load_workgroup_u32(rect_hi[0], rect_hi[1], lane)
    var inside_x = s.logical_and(s.uge(gx, s.bit_and(lo, s.uint(65535))), s.ult(gx, s.bit_and(hi, s.uint(65535))))
    var inside_y = s.logical_and(s.uge(gy, s.shr(lo, s.uint(16))), s.ult(gy, s.shr(hi, s.uint(16))))
    s.begin_if(s.logical_and(inside_x, inside_y))
    var rgb = _emit_unpack_flint_argb(s, solid)
    s.store(accum_r, rgb[0])
    s.store(accum_g, rgb[1])
    s.store(accum_b, rgb[2])
    s.end_if()
    s.begin_else()
    var pb = s.iadd(prims_off, s.imul(prim_idx, s.uint(16)))

    # Scissor clip rect check
    var cxy0 = s.load_word(b_post, s.iadd(pb, s.uint(8)))
    var cxy1 = s.load_word(b_post, s.iadd(pb, s.uint(9)))
    var cx0 = s.bit_and(cxy0, s.uint(0xFFFF))
    var cy0 = s.shr(cxy0, s.uint(16))
    var cx1 = s.bit_and(cxy1, s.uint(0xFFFF))
    var cy1 = s.shr(cxy1, s.uint(16))

    var in_clip = s.logical_and(
        s.logical_and(s.uge(gx, cx0), s.ult(gx, cx1)),
        s.logical_and(s.uge(gy, cy0), s.ult(gy, cy1)),
    )
    s.begin_if(in_clip)

    var x0 = s.load_float(b_post, pb)
    var y0 = s.load_float(b_post, s.iadd(pb, s.uint(1)))
    var x1 = s.load_float(b_post, s.iadd(pb, s.uint(2)))
    var y1 = s.load_float(b_post, s.iadd(pb, s.uint(3)))
    var hdr = s.load_word(b_post, s.iadd(pb, s.uint(15)))
    var kind = s.bit_and(hdr, s.uint(0xF))
    var tex_slot = s.bit_and(s.shr(hdr, s.uint(4)), s.uint(0xFFF))
    var flags = s.shr(hdr, s.uint(16))
    var param0 = s.load_float(b_post, s.iadd(pb, s.uint(12)))
    var param1 = s.load_float(b_post, s.iadd(pb, s.uint(13)))
    var param2 = s.load_float(b_post, s.iadd(pb, s.uint(14)))

    # Expanded pixel AABB check (supports shadow / glow / arc / stroke / thick-line / flow boxes)
    var box_pad = s.fvar(s.float(0.5))
    s.begin_if(s.ieq(kind, s.uint(4)))
    s.store(box_pad, s.fadd(s.fmul(s.nmax(param0, s.float(1.0)), s.float(0.5)), s.float(2.5)))
    s.begin_if(s.ine(s.bit_and(flags, s.uint(UI_FLAG_DASHED_FLOW)), s.uint(0)))
    s.store(box_pad, s.fadd(s.load_f(box_pad), s.nmax(s.float(4.0), s.fmul(s.nmax(param0, param2), s.float(3.0)))))
    s.end_if()
    s.end_if()
    s.begin_if(s.ieq(kind, s.uint(PRIM_ARC)))
    s.store(box_pad, s.fadd(s.fmul(s.nmax(param1, s.float(1.0)), s.float(0.5)), s.fadd(s.nclamp(param2, s.float(0.0), s.float(28.0)), s.float(2.5))))
    s.end_if()
    var has_drop_shadow = s.ine(s.bit_and(flags, s.uint(1)), s.uint(0))
    var has_outer_glow = s.ine(s.bit_and(flags, s.uint(UI_FLAG_OUTER_GLOW)), s.uint(0))
    s.begin_if(s.logical_or(has_drop_shadow, s.logical_and(s.ieq(kind, s.uint(1)), s.fgt(param2, s.float(0.01)))))
    s.store(box_pad, s.fadd(s.load_f(box_pad), s.fadd(s.nmax(param2, s.float(6.0)), s.float(4.0))))
    s.end_if()
    s.begin_if(has_outer_glow)
    s.store(box_pad, s.fadd(s.load_f(box_pad), s.fadd(s.nclamp(param2, s.float(2.0), s.float(28.0)), s.float(2.0))))
    s.end_if()
    s.begin_if(s.fgt(param1, s.float(0.01)))
    s.store(box_pad, s.fadd(s.load_f(box_pad), s.nmin(param1, s.float(16.0))))
    s.end_if()
    s.begin_if(
        s.logical_and(
            s.ieq(kind, s.uint(PRIM_GLASS_LENS)),
            s.ine(s.bit_and(flags, s.uint(UI_FLAG_GLASS_SMIN)), s.uint(0)),
        )
    )
    var gl_smin_pad = s.nclamp(s.load_float(b_post, s.iadd(pb, s.uint(7))), s.float(0.0), s.float(64.0))
    s.store(box_pad, s.fadd(s.load_f(box_pad), gl_smin_pad))
    s.end_if()

    var bp_val = s.load_f(box_pad)
    var bx0 = s.fsub(s.nmin(x0, x1), bp_val)
    var by0 = s.fsub(s.nmin(y0, y1), bp_val)
    var bx1 = s.fadd(s.nmax(x0, x1), bp_val)
    var by1 = s.fadd(s.nmax(y0, y1), bp_val)

    var in_box = s.logical_and(
        s.logical_and(s.fge(fgx, bx0), s.fge(bx1, fgx)),
        s.logical_and(s.fge(fgy, by0), s.fge(by1, fgy)),
    )
    s.begin_if(in_box)

    var u0 = s.load_float(b_post, s.iadd(pb, s.uint(4)))
    var v0 = s.load_float(b_post, s.iadd(pb, s.uint(5)))
    var u1 = s.load_float(b_post, s.iadd(pb, s.uint(6)))
    var v1 = s.load_float(b_post, s.iadd(pb, s.uint(7)))

    var fill_raw = s.load_word(b_post, s.iadd(pb, s.uint(10)))
    var sec_raw = s.load_word(b_post, s.iadd(pb, s.uint(11)))
    var fill_rgba = _emit_unpack_flint_argb(s, fill_raw)
    var sec_rgba = _emit_unpack_flint_argb(s, sec_raw)
    var cr = fill_rgba[0]
    var cg = fill_rgba[1]
    var cb = fill_rgba[2]
    var ca = fill_rgba[3]
    var sr = sec_rgba[0]
    var sg = sec_rgba[1]
    var sb = sec_rgba[2]
    var sa = sec_rgba[3]

    # ------------------------------------------------------------------------
    # Kind 0 (`PRIM_SHAPE`): Rounded-Rect (uniform or 4-corner) / Circle SDF
    #   + Outer Drop Shadow + Outer Glow + LDS Glass Scrim + V/H/Diag Gradient
    #   + Border Stroke + 1px Top Specular Bevel
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(0)))
    var w_half = s.fmul(s.nmax(s.float(0.5), s.fsub(x1, x0)), s.float(0.5))
    var h_half = s.fmul(s.nmax(s.float(0.5), s.fsub(y1, y0)), s.float(0.5))
    var cx = s.fadd(x0, w_half)
    var cy = s.fadd(y0, h_half)
    var is_circle = s.ine(s.bit_and(flags, s.uint(4)), s.uint(0))
    var has_border = s.logical_and(s.ine(s.bit_and(flags, s.uint(2)), s.uint(0)), s.fgt(param1, s.float(0.01)))
    var has_vgrad = s.ine(s.bit_and(flags, s.uint(8)), s.uint(0))
    var has_hgrad = s.ine(s.bit_and(flags, s.uint(UI_FLAG_HORIZ_GRADIENT)), s.uint(0))
    var has_per_corner = s.ine(s.bit_and(flags, s.uint(UI_FLAG_PER_CORNER_RADII)), s.uint(0))
    var has_top_bevel = s.ine(s.bit_and(flags, s.uint(UI_FLAG_TOP_BEVEL)), s.uint(0))
    var has_glass_scrim = s.ine(s.bit_and(flags, s.uint(UI_FLAG_GLASS_SCRIM)), s.uint(0))

    # Resolve corner radius (uniform `param0` or IQ per-corner `(u0=TL, v0=TR, u1=BR, v1=BL)`)
    var r_top_sel = s.select_f(s.flt(fgx, cx), u0, v0)
    var r_bot_sel = s.select_f(s.flt(fgx, cx), v1, u1)
    var eff_r = s.select_f(has_per_corner, s.select_f(s.flt(fgy, cy), r_top_sel, r_bot_sel), param0)

    var dist_s = s.fvar(s.float(0.0))
    s.begin_if(is_circle)
    var dx = s.fsub(fgx, cx)
    var dy = s.fsub(fgy, cy)
    s.store(dist_s, s.fsub(s.fsqrt(s.fma(dx, dx, s.fmul(dy, dy))), param0))
    s.begin_else()
    s.store(dist_s, _emit_rounded_box_sdf(s, fgx, fgy, cx, cy, w_half, h_half, eff_r))
    s.end_if()

    var d_shape = s.load_f(dist_s)
    var cov_outer = s.nclamp(s.fsub(s.float(0.5), d_shape), s.float(0.0), s.float(1.0))

    # Optional soft drop shadow (`UI_FLAG_DROP_SHADOW`, outer-only for translucent fills)
    s.begin_if(has_drop_shadow)
    var sh_x = s.fsub(fgx, s.float(2.0))
    var sh_y = s.fsub(fgy, s.float(3.0))
    var dist_sh = s.fvar(s.float(0.0))
    s.begin_if(is_circle)
    var sdx = s.fsub(sh_x, cx)
    var sdy = s.fsub(sh_y, cy)
    s.store(dist_sh, s.fsub(s.fsqrt(s.fma(sdx, sdx, s.fmul(sdy, sdy))), param0))
    s.begin_else()
    var sh_r_top = s.select_f(s.flt(sh_x, cx), u0, v0)
    var sh_r_bot = s.select_f(s.flt(sh_x, cx), v1, u1)
    var sh_eff_r = s.select_f(has_per_corner, s.select_f(s.flt(sh_y, cy), sh_r_top, sh_r_bot), param0)
    s.store(dist_sh, _emit_rounded_box_sdf(s, sh_x, sh_y, cx, cy, w_half, h_half, sh_eff_r))
    s.end_if()
    var sh_soft = s.nmax(param2, s.float(5.0))
    var sh_t = s.nclamp(s.fsub(s.float(1.0), s.fdiv(s.nmax(s.load_f(dist_sh), s.float(0.0)), sh_soft)), s.float(0.0), s.float(1.0))
    var sh_outer_mask = s.select_f(s.flt(ca, s.float(0.995)), s.fsub(s.float(1.0), cov_outer), s.float(1.0))
    var sh_a = s.fmul(s.fmul(s.fmul(sh_t, sh_t), s.fmul(ca, s.float(0.45))), sh_outer_mask)
    _emit_blend_over(s, accum_r, accum_g, accum_b, s.float(0.0), s.float(0.0), s.float(0.0), sh_a)
    s.end_if()

    # Optional zero-offset analytical outer glow (`UI_FLAG_OUTER_GLOW`)
    s.begin_if(has_outer_glow)
    var g_soft = s.nclamp(param2, s.float(1.5), s.float(28.0))
    var g_u = s.fdiv(s.nmax(d_shape, s.float(0.0)), g_soft)
    var g_fall = s.fmul(s.exp2(s.fmul(s.float(-2.4), s.fmul(g_u, g_u))), s.fsub(s.float(1.0), cov_outer))
    var use_sec_glow = s.fgt(sa, s.float(0.001))
    var gr_c = s.select_f(use_sec_glow, sr, cr)
    var gg_c = s.select_f(use_sec_glow, sg, cg)
    var gb_c = s.select_f(use_sec_glow, sb, cb)
    var ga_c = s.select_f(use_sec_glow, sa, ca)
    var wg_col = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, gr_c, gg_c, gb_c)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wg_col[0], wg_col[1], wg_col[2], s.fmul(ga_c, g_fall))
    s.end_if()

    # Optional frosted-glass scrim blur (`UI_FLAG_GLASS_SCRIM`): uses Dual-Kawase mip when `glass_mip_off != 0`,
    # falling back to race-free 5-tap diamond workgroup LDS blur when Kawase is absent.
    s.begin_if(s.logical_and(s.logical_and(has_glass_scrim, glass_enabled), s.fgt(cov_outer, s.float(0.001))))
    var scrim_r_v = s.fvar(s.float(0.0))
    var scrim_g_v = s.fvar(s.float(0.0))
    var scrim_b_v = s.fvar(s.float(0.0))
    s.begin_if(s.ine(glass_mip_off, s.uint(0)))
    var sc_kw_w = s.umax(s.uint(1), s.shr(out_w, s.uint(1)))
    var sc_kw_h = s.umax(s.uint(1), s.shr(out_h, s.uint(1)))
    var sc_kw = _emit_sample_kawase_bilinear(
        s, b_post, glass_mip_off, sc_kw_w, sc_kw_h, s.fmul(fgx, s.float(0.5)), s.fmul(fgy, s.float(0.5))
    )
    s.store(scrim_r_v, sc_kw[0])
    s.store(scrim_g_v, sc_kw[1])
    s.store(scrim_b_v, sc_kw[2])
    s.begin_else()
    var r_blur = s.umin(s.uint(4), s.umax(s.uint(1), s.saturate_uint(s.fadd(param2, s.float(0.5)))))
    var max_lx = s.umin(s.uint(15), s.isub(s.isub(out_w, s.uint(1)), tile_x0_u))
    var max_ly = s.umin(s.uint(15), s.isub(s.isub(out_h, s.uint(1)), tile_y0_u))
    var lx_lo = s.select_u(s.uge(lx, r_blur), s.isub(lx, r_blur), s.uint(0))
    var lx_hi = s.umin(max_lx, s.iadd(lx, r_blur))
    var ly_lo = s.select_u(s.uge(ly, r_blur), s.isub(ly, r_blur), s.uint(0))
    var ly_hi = s.umin(max_ly, s.iadd(ly, r_blur))
    var idx0 = local_idx
    var idx1 = s.iadd(s.imul(ly_lo, s.uint(16)), lx_lo)
    var idx2 = s.iadd(s.imul(ly_lo, s.uint(16)), lx_hi)
    var idx3 = s.iadd(s.imul(ly_hi, s.uint(16)), lx_lo)
    var idx4 = s.iadd(s.imul(ly_hi, s.uint(16)), lx_hi)
    var br0 = s.load_workgroup_f32(bg_lds_r[0], bg_lds_r[1], idx0)
    var bg0 = s.load_workgroup_f32(bg_lds_g[0], bg_lds_g[1], idx0)
    var bb0 = s.load_workgroup_f32(bg_lds_b[0], bg_lds_b[1], idx0)
    var br_d = s.fadd(
        s.fadd(s.load_workgroup_f32(bg_lds_r[0], bg_lds_r[1], idx1), s.load_workgroup_f32(bg_lds_r[0], bg_lds_r[1], idx2)),
        s.fadd(s.load_workgroup_f32(bg_lds_r[0], bg_lds_r[1], idx3), s.load_workgroup_f32(bg_lds_r[0], bg_lds_r[1], idx4)),
    )
    var bg_d = s.fadd(
        s.fadd(s.load_workgroup_f32(bg_lds_g[0], bg_lds_g[1], idx1), s.load_workgroup_f32(bg_lds_g[0], bg_lds_g[1], idx2)),
        s.fadd(s.load_workgroup_f32(bg_lds_g[0], bg_lds_g[1], idx3), s.load_workgroup_f32(bg_lds_g[0], bg_lds_g[1], idx4)),
    )
    var bb_d = s.fadd(
        s.fadd(s.load_workgroup_f32(bg_lds_b[0], bg_lds_b[1], idx1), s.load_workgroup_f32(bg_lds_b[0], bg_lds_b[1], idx2)),
        s.fadd(s.load_workgroup_f32(bg_lds_b[0], bg_lds_b[1], idx3), s.load_workgroup_f32(bg_lds_b[0], bg_lds_b[1], idx4)),
    )
    s.store(scrim_r_v, s.fma(br0, s.float(0.28), s.fmul(br_d, s.float(0.18))))
    s.store(scrim_g_v, s.fma(bg0, s.float(0.28), s.fmul(bg_d, s.float(0.18))))
    s.store(scrim_b_v, s.fma(bb0, s.float(0.28), s.fmul(bb_d, s.float(0.18))))
    s.end_if()
    _emit_blend_over(s, accum_r, accum_g, accum_b, s.load_f(scrim_r_v), s.load_f(scrim_g_v), s.load_f(scrim_b_v), cov_outer)
    s.end_if()

    var fill_r_v = s.fvar(cr)
    var fill_g_v = s.fvar(cg)
    var fill_b_v = s.fvar(cb)
    var fill_a_v = s.fvar(ca)
    s.begin_if(s.logical_or(has_vgrad, has_hgrad))
    var ty = s.nclamp(s.fdiv(s.fsub(fgy, y0), s.nmax(s.float(1.0), s.fsub(y1, y0))), s.float(0.0), s.float(1.0))
    var tx = s.nclamp(s.fdiv(s.fsub(fgx, x0), s.nmax(s.float(1.0), s.fsub(x1, x0))), s.float(0.0), s.float(1.0))
    var t_grad = s.select_f(
        s.logical_and(has_vgrad, has_hgrad),
        s.fmul(s.fadd(tx, ty), s.float(0.5)),
        s.select_f(has_hgrad, tx, ty),
    )
    s.begin_if(s.logical_and(s.logical_not(has_border), s.fgt(sa, s.float(0.001))))
    s.store(fill_r_v, s.fma(s.fsub(sr, cr), t_grad, cr))
    s.store(fill_g_v, s.fma(s.fsub(sg, cg), t_grad, cg))
    s.store(fill_b_v, s.fma(s.fsub(sb, cb), t_grad, cb))
    s.store(fill_a_v, s.fma(s.fsub(sa, ca), t_grad, ca))
    s.begin_else()
    var shade_mul = s.fma(s.float(-0.32), t_grad, s.float(1.12))
    s.store(fill_r_v, s.nclamp(s.fmul(cr, shade_mul), s.float(0.0), s.float(1.0)))
    s.store(fill_g_v, s.nclamp(s.fmul(cg, shade_mul), s.float(0.0), s.float(1.0)))
    s.store(fill_b_v, s.nclamp(s.fmul(cb, shade_mul), s.float(0.0), s.float(1.0)))
    s.end_if()
    s.end_if()

    s.begin_if(has_border)
    var cov_inner = s.nclamp(s.fsub(s.float(0.5), s.fadd(d_shape, param1)), s.float(0.0), s.float(1.0))
    var wf = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, s.load_f(fill_r_v), s.load_f(fill_g_v), s.load_f(fill_b_v))
    _emit_blend_over(s, accum_r, accum_g, accum_b, wf[0], wf[1], wf[2], s.fmul(s.load_f(fill_a_v), cov_inner))
    var brd_cov = s.nmax(s.float(0.0), s.fsub(cov_outer, cov_inner))
    var wb = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, sr, sg, sb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wb[0], wb[1], wb[2], s.fmul(sa, brd_cov))
    s.begin_else()
    var wf2 = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, s.load_f(fill_r_v), s.load_f(fill_g_v), s.load_f(fill_b_v))
    _emit_blend_over(s, accum_r, accum_g, accum_b, wf2[0], wf2[1], wf2[2], s.fmul(s.load_f(fill_a_v), cov_outer))
    s.end_if()

    # Optional subtle 1px inner top specular highlight bevel (`UI_FLAG_TOP_BEVEL`)
    s.begin_if(has_top_bevel)
    var bev_inset = s.fadd(s.select_f(has_border, param1, s.float(0.0)), s.float(0.5))
    var inner_band = s.nclamp(s.fsub(s.float(0.5), s.fabs(s.fadd(d_shape, bev_inset))), s.float(0.0), s.float(1.0))
    var top_mask = s.nclamp(s.fsub(s.float(1.0), s.fdiv(s.fsub(fgy, y0), s.nmax(s.float(3.0), s.fadd(eff_r, s.float(2.0))))), s.float(0.0), s.float(1.0))
    var bev_a = s.fmul(s.float(0.09), s.fmul(inner_band, s.fmul(top_mask, s.fmul(cov_outer, ca))))
    var wbev = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, s.float(1.0), s.float(1.0), s.float(1.0))
    _emit_blend_over(s, accum_r, accum_g, accum_b, wbev[0], wbev[1], wbev[2], bev_a)
    s.end_if()
    s.end_if()

    # ------------------------------------------------------------------------
    # Kind 1 (`PRIM_GLYPH`): SDF / MSDF / MTSDF Font Glyph + Outer Stroke + Drop Shadow
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(1)))
    var distance_scale = _glyph_distance_scale(s, param0)
    var gw = s.nmax(s.float(1.0), s.fsub(x1, x0))
    var gh = s.nmax(s.float(1.0), s.fsub(y1, y0))
    var du = s.fsub(u1, u0)
    var dv = s.fsub(v1, v0)
    var tu = s.fadd(u0, s.fmul(s.fdiv(s.fsub(fgx, x0), gw), du))
    var tv = s.fadd(v0, s.fmul(s.fdiv(s.fsub(fgy, y0), gh), dv))
    var is_msdf = s.ine(s.bit_and(flags, s.uint(UI_FLAG_MSDF)), s.uint(0))
    var is_mtsdf = s.ine(s.bit_and(flags, s.uint(UI_FLAG_MTSDF)), s.uint(0))

    var has_glyph_sh = s.logical_or(has_drop_shadow, s.fgt(param2, s.float(0.01)))
    s.begin_if(has_glyph_sh)
    var sh_off_px = s.nmax(param2, s.float(1.5))
    var stu = s.nclamp(s.fsub(tu, s.fmul(s.fdiv(sh_off_px, gw), du)), s.float(0.0), s.float(1.0))
    var stv = s.nclamp(s.fsub(tv, s.fmul(s.fdiv(sh_off_px, gh), dv)), s.float(0.0), s.float(1.0))
    var sh_samp = s.sample_bindless_lod(bindless_arr, tex_slot, s.vec2(stu, stv), s.float(0.0))
    var sh_r = s.extract_f(sh_samp, 0)
    var sh_med = _emit_msdf_median(s, sh_r, s.extract_f(sh_samp, 1), s.extract_f(sh_samp, 2))
    var sh_d_raw = s.select_f(is_mtsdf, s.extract_f(sh_samp, 3), s.select_f(is_msdf, sh_med, sh_r))
    var sh_sd = s.fmul(s.fsub(sh_d_raw, s.float(0.5)), distance_scale)
    var sh_cov = s.nclamp(s.fadd(sh_sd, s.float(0.5)), s.float(0.0), s.float(1.0))
    _emit_blend_over(s, accum_r, accum_g, accum_b, s.float(0.0), s.float(0.0), s.float(0.0), s.fmul(ca, s.fmul(sh_cov, s.float(0.60))))
    s.end_if()

    var in_glyph_uv = s.logical_and(
        s.logical_and(s.fge(fgx, x0), s.fge(x1, fgx)),
        s.logical_and(s.fge(fgy, y0), s.fge(y1, fgy)),
    )
    s.begin_if(in_glyph_uv)
    var samp = s.sample_bindless_lod(bindless_arr, tex_slot, s.vec2(tu, tv), s.float(0.0))
    var g_r = s.extract_f(samp, 0)
    var g_med = _emit_msdf_median(s, g_r, s.extract_f(samp, 1), s.extract_f(samp, 2))
    var d_val = s.select_f(is_msdf, g_med, g_r)
    var sd = s.fmul(s.fsub(d_val, s.float(0.5)), distance_scale)
    var cov = s.nclamp(s.fadd(sd, s.float(0.5)), s.float(0.0), s.float(1.0))
    s.begin_if(s.logical_and(s.fgt(param1, s.float(0.01)), s.fgt(sa, s.float(0.001))))
    var sd_stroke_base = s.select_f(is_mtsdf, s.fmul(s.fsub(s.extract_f(samp, 3), s.float(0.5)), distance_scale), sd)
    var cov_out = s.nclamp(s.fadd(s.fadd(sd_stroke_base, param1), s.float(0.5)), s.float(0.0), s.float(1.0))
    var stroke_w = s.nmax(s.float(0.0), s.fsub(cov_out, cov))
    var wo = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, sr, sg, sb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wo[0], wo[1], wo[2], s.fmul(sa, stroke_w))
    s.end_if()
    var wg = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, cr, cg, cb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wg[0], wg[1], wg[2], s.fmul(ca, cov))
    s.end_if()
    s.end_if()

    # ------------------------------------------------------------------------
    # Kind 2 (`PRIM_NINE_SLICE`): Piecewise 9-Slice UV Remapping
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(2)))
    var nw = s.nmax(s.float(1.0), s.fsub(x1, x0))
    var nh = s.nmax(s.float(1.0), s.fsub(y1, y0))
    var nlx = s.nclamp(s.fsub(fgx, x0), s.float(0.0), nw)
    var nly = s.nclamp(s.fsub(fgy, y0), s.float(0.0), nh)

    var max_uv_b = s.nmax(s.nmax(u0, v0), s.nmax(u1, v1))
    var is_uv_frac = s.flt(max_uv_b, s.float(0.5001))
    var sc_ns = s.nmax(param2, s.float(0.25))
    var def_px = s.nmax(param0, s.float(16.0))
    var bl_px = s.select_f(is_uv_frac, s.fmul(u0, def_px), s.fmul(u0, sc_ns))
    var bt_px = s.select_f(is_uv_frac, s.fmul(v0, def_px), s.fmul(v0, sc_ns))
    var br_px = s.select_f(is_uv_frac, s.fmul(u1, def_px), s.fmul(u1, sc_ns))
    var bb_px = s.select_f(is_uv_frac, s.fmul(v1, def_px), s.fmul(v1, sc_ns))

    var has_custom_uv = s.logical_and(s.fgt(param0, s.float(0.02)), s.flt(param0, s.float(0.49)))
    var third_uv = s.select_f(has_custom_uv, param0, s.float(1.0 / 3.0))
    var uv_l = s.select_f(is_uv_frac, u0, third_uv)
    var uv_t = s.select_f(is_uv_frac, v0, third_uv)
    var uv_r = s.select_f(is_uv_frac, u1, third_uv)
    var uv_b = s.select_f(is_uv_frac, v1, third_uv)

    var ns_u = _emit_nine_slice_axis(s, nlx, nw, bl_px, br_px, uv_l, uv_r)
    var ns_v = _emit_nine_slice_axis(s, nly, nh, bt_px, bb_px, uv_t, uv_b)
    var ns_samp = s.sample_bindless_lod(bindless_arr, tex_slot, s.vec2(ns_u, ns_v), s.float(0.0))
    var is_lin_ns = s.ine(s.bit_and(flags, s.uint(32)), s.uint(0))
    var nsr_srgb = s.select_f(is_lin_ns, _emit_srgb_oetf(s, s.extract_f(ns_samp, 0)), s.extract_f(ns_samp, 0))
    var nsg_srgb = s.select_f(is_lin_ns, _emit_srgb_oetf(s, s.extract_f(ns_samp, 1)), s.extract_f(ns_samp, 1))
    var nsb_srgb = s.select_f(is_lin_ns, _emit_srgb_oetf(s, s.extract_f(ns_samp, 2)), s.extract_f(ns_samp, 2))
    var nsa = s.extract_f(ns_samp, 3)
    var wns = _emit_ui_srgb_to_working(
        s, is_hdr10, is_scrgb, pw_nits, s.fmul(cr, nsr_srgb), s.fmul(cg, nsg_srgb), s.fmul(cb, nsb_srgb)
    )
    _emit_blend_over(s, accum_r, accum_g, accum_b, wns[0], wns[1], wns[2], s.fmul(ca, nsa))
    s.end_if()

    # ------------------------------------------------------------------------
    # Kind 3 (`PRIM_CONTROLLER_SYMBOL`): Procedural GPU SDF Controller / Icon Glyphs
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(3)))
    var sw = s.nmax(s.float(2.0), s.fsub(x1, x0))
    var sh = s.nmax(s.float(2.0), s.fsub(y1, y0))
    var scx = s.fma(sw, s.float(0.5), x0)
    var scy = s.fma(sh, s.float(0.5), y0)
    var r_half = s.fmul(s.nmin(sw, sh), s.float(0.5))
    var nx = s.fdiv(s.fsub(fgx, scx), r_half)
    var ny = s.fdiv(s.fsub(fgy, scy), r_half)
    var sym_id = tex_slot
    var st_w = s.select_f(
        s.logical_and(s.fgt(param1, s.float(0.01)), s.flt(param1, s.float(0.45))),
        param1,
        s.float(0.11),
    )

    # Optional circular button badge in `secondary_rgba8`
    s.begin_if(s.fgt(sa, s.float(0.001)))
    var r_len = s.fsqrt(s.fma(nx, nx, s.fmul(ny, ny)))
    var badge_d = s.fmul(s.fsub(r_len, s.float(0.92)), r_half)
    var badge_cov = s.nclamp(s.fsub(s.float(0.5), badge_d), s.float(0.0), s.float(1.0))
    var wbadge = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, sr, sg, sb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wbadge[0], wbadge[1], wbadge[2], s.fmul(sa, badge_cov))
    s.end_if()

    var d_sym = s.fvar(s.float(10.0))

    # 0: 'A'
    s.begin_if(s.ieq(sym_id, s.uint(0)))
    var da0 = _emit_seg_dist(s, nx, ny, s.float(-0.36), s.float(0.44), s.float(0.0), s.float(-0.44))
    var da1 = _emit_seg_dist(s, nx, ny, s.float(0.0), s.float(-0.44), s.float(0.36), s.float(0.44))
    var da2 = _emit_seg_dist(s, nx, ny, s.float(-0.22), s.float(0.14), s.float(0.22), s.float(0.14))
    s.store(d_sym, s.fsub(s.nmin(da0, s.nmin(da1, da2)), st_w))
    s.end_if()

    # 1: 'B'
    s.begin_if(s.ieq(sym_id, s.uint(1)))
    var db_sp = _emit_seg_dist(s, nx, ny, s.float(-0.26), s.float(-0.44), s.float(-0.26), s.float(0.44))
    var db_t = _emit_seg_dist(s, nx, ny, s.float(-0.26), s.float(-0.44), s.float(0.06), s.float(-0.44))
    var db_m = _emit_seg_dist(s, nx, ny, s.float(-0.26), s.float(0.0), s.float(0.08), s.float(0.0))
    var db_b = _emit_seg_dist(s, nx, ny, s.float(-0.26), s.float(0.44), s.float(0.08), s.float(0.44))
    var lob_u = s.fabs(s.fsub(s.fsqrt(s.fma(s.fsub(nx, s.float(0.06)), s.fsub(nx, s.float(0.06)), s.fmul(s.fadd(ny, s.float(0.22)), s.fadd(ny, s.float(0.22))))), s.float(0.22)))
    var lob_l = s.fabs(s.fsub(s.fsqrt(s.fma(s.fsub(nx, s.float(0.08)), s.fsub(nx, s.float(0.08)), s.fmul(s.fsub(ny, s.float(0.22)), s.fsub(ny, s.float(0.22))))), s.float(0.22)))
    var lob_arc = s.select_f(s.fge(nx, s.float(0.04)), s.nmin(lob_u, lob_l), s.float(10.0))
    s.store(d_sym, s.fsub(s.nmin(s.nmin(db_sp, lob_arc), s.nmin(db_t, s.nmin(db_m, db_b))), st_w))
    s.end_if()

    # 2 ('X') or 4 ('Cross'): Diagonal cross
    s.begin_if(s.logical_or(s.ieq(sym_id, s.uint(2)), s.ieq(sym_id, s.uint(4))))
    var dx0 = _emit_seg_dist(s, nx, ny, s.float(-0.38), s.float(-0.38), s.float(0.38), s.float(0.38))
    var dx1 = _emit_seg_dist(s, nx, ny, s.float(-0.38), s.float(0.38), s.float(0.38), s.float(-0.38))
    s.store(d_sym, s.fsub(s.nmin(dx0, dx1), st_w))
    s.end_if()

    # 3: 'Y'
    s.begin_if(s.ieq(sym_id, s.uint(3)))
    var dy0 = _emit_seg_dist(s, nx, ny, s.float(-0.36), s.float(-0.42), s.float(0.0), s.float(0.02))
    var dy1 = _emit_seg_dist(s, nx, ny, s.float(0.36), s.float(-0.42), s.float(0.0), s.float(0.02))
    var dy2 = _emit_seg_dist(s, nx, ny, s.float(0.0), s.float(0.02), s.float(0.0), s.float(0.44))
    s.store(d_sym, s.fsub(s.nmin(dy0, s.nmin(dy1, dy2)), st_w))
    s.end_if()

    # 5: 'Circle'
    s.begin_if(s.ieq(sym_id, s.uint(5)))
    var r_c = s.fsqrt(s.fma(nx, nx, s.fmul(ny, ny)))
    s.store(d_sym, s.fsub(s.fabs(s.fsub(r_c, s.float(0.42))), st_w))
    s.end_if()

    # 6: 'Triangle'
    s.begin_if(s.ieq(sym_id, s.uint(6)))
    var dt0 = _emit_seg_dist(s, nx, ny, s.float(0.0), s.float(-0.44), s.float(0.40), s.float(0.30))
    var dt1 = _emit_seg_dist(s, nx, ny, s.float(0.40), s.float(0.30), s.float(-0.40), s.float(0.30))
    var dt2 = _emit_seg_dist(s, nx, ny, s.float(-0.40), s.float(0.30), s.float(0.0), s.float(-0.44))
    s.store(d_sym, s.fsub(s.nmin(dt0, s.nmin(dt1, dt2)), st_w))
    s.end_if()

    # 7: 'Square'
    s.begin_if(s.ieq(sym_id, s.uint(7)))
    var sq_d = s.fabs(s.fsub(s.nmax(s.fabs(nx), s.fabs(ny)), s.float(0.38)))
    s.store(d_sym, s.fsub(sq_d, st_w))
    s.end_if()

    # 8: 'Play' (filled right-pointing triangle `(-0.30, -0.42), (-0.30, 0.42), (0.42, 0.0)`)
    s.begin_if(s.ieq(sym_id, s.uint(8)))
    var e_left = s.fsub(s.float(-0.30), nx)
    var e_top = s.fmul(s.fma(s.float(0.42), nx, s.fma(s.float(0.72), ny, s.float(-0.1764))), s.float(1.1997))
    var e_bot = s.fmul(s.fma(s.float(0.42), nx, s.fma(s.float(-0.72), ny, s.float(-0.1764))), s.float(1.1997))
    var in_play = s.nmax(e_left, s.nmax(e_top, e_bot))
    var dp0 = _emit_seg_dist(s, nx, ny, s.float(-0.30), s.float(-0.42), s.float(-0.30), s.float(0.42))
    var dp1 = _emit_seg_dist(s, nx, ny, s.float(-0.30), s.float(-0.42), s.float(0.42), s.float(0.0))
    var dp2 = _emit_seg_dist(s, nx, ny, s.float(-0.30), s.float(0.42), s.float(0.42), s.float(0.0))
    var edge_play = s.nmin(dp0, s.nmin(dp1, dp2))
    s.store(d_sym, s.select_f(s.flt(in_play, s.float(0.0)), s.fneg(edge_play), edge_play))
    s.end_if()

    # 9: 'Pause' (two vertical rounded bars)
    s.begin_if(s.ieq(sym_id, s.uint(9)))
    var bar_x = s.fabs(s.fsub(s.fabs(nx), s.float(0.22)))
    var bar_d = _emit_rounded_box_sdf(
        s, bar_x, s.fabs(ny), s.float(0.0), s.float(0.0), s.float(0.10), s.float(0.40), s.float(0.04)
    )
    s.store(d_sym, bar_d)
    s.end_if()

    # 10+: 'Gizmo' (crosshair ring + 4 cardinal ticks + center dot)
    s.begin_if(s.uge(sym_id, s.uint(10)))
    var rg = s.fsqrt(s.fma(nx, nx, s.fmul(ny, ny)))
    var d_ring = s.fsub(s.fabs(s.fsub(rg, s.float(0.36))), st_w)
    var d_h = _emit_seg_dist(s, s.fabs(nx), ny, s.float(0.22), s.float(0.0), s.float(0.56), s.float(0.0))
    var d_v = _emit_seg_dist(s, nx, s.fabs(ny), s.float(0.0), s.float(0.22), s.float(0.0), s.float(0.56))
    var d_dot = s.fsub(rg, st_w)
    s.store(d_sym, s.nmin(d_ring, s.nmin(d_dot, s.fsub(s.nmin(d_h, d_v), s.fmul(st_w, s.float(0.85))))))
    s.end_if()

    var cov_sym = s.nclamp(s.fsub(s.float(0.5), s.fmul(s.load_f(d_sym), r_half)), s.float(0.0), s.float(1.0))
    var wsym = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, cr, cg, cb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wsym[0], wsym[1], wsym[2], s.fmul(ca, cov_sym))
    s.end_if()

    # ------------------------------------------------------------------------
    # Kind 4 (`PRIM_LINE`): Analytical Capsule Segment & Quadratic Bézier SDF + Dashed Flow
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(4)))
    var is_bez = s.ine(s.bit_and(flags, s.uint(16)), s.uint(0))
    var is_flow = s.ine(s.bit_and(flags, s.uint(UI_FLAG_DASHED_FLOW)), s.uint(0))
    var uv_is_default = s.logical_and(
        s.logical_and(s.flt(s.fabs(u0), s.float(1e-5)), s.flt(s.fabs(v0), s.float(1e-5))),
        s.logical_and(s.flt(s.fabs(s.fsub(u1, s.float(1.0))), s.float(1e-5)), s.flt(s.fabs(s.fsub(v1, s.float(1.0))), s.float(1e-5))),
    )
    var half_thick = s.select_f(is_bez, s.nmax(param2, s.float(0.5)), s.nmax(param0, s.float(0.5)))
    var d_line = s.fvar(s.float(1e6))
    var s_along = s.fvar(s.float(0.0))

    s.begin_if(is_bez)
    var p0x = u0
    var p0y = v0
    var p1x = param0
    var p1y = param1
    var p2x = u1
    var p2y = v1

    var prev_bx = s.fvar(p0x)
    var prev_by = s.fvar(p0y)
    var cum_len = s.fvar(s.float(0.0))
    var seg_i = s.uvar(s.uint(1))
    s.begin_loop()
    var si = s.load_u(seg_i)
    s.break_if(s.uge(si, s.uint(13)))
    var t_b = s.fmul(s.float_from_uint(si), s.float(1.0 / 12.0))
    var omt = s.fsub(s.float(1.0), t_b)
    var w0_b = s.fmul(omt, omt)
    var w1_b = s.fmul(s.float(2.0), s.fmul(omt, t_b))
    var w2_b = s.fmul(t_b, t_b)
    var cur_bx = s.fma(w0_b, p0x, s.fma(w1_b, p1x, s.fmul(w2_b, p2x)))
    var cur_by = s.fma(w0_b, p0y, s.fma(w1_b, p1y, s.fmul(w2_b, p2y)))
    var pbx = s.load_f(prev_bx)
    var pby = s.load_f(prev_by)
    var d_ch = _emit_seg_dist(s, fgx, fgy, pbx, pby, cur_bx, cur_by)
    var ch_dx = s.fsub(cur_bx, pbx)
    var ch_dy = s.fsub(cur_by, pby)
    var ch_len = s.fsqrt(s.fma(ch_dx, ch_dx, s.fmul(ch_dy, ch_dy)))
    s.begin_if(s.flt(d_ch, s.load_f(d_line)))
    s.store(d_line, d_ch)
    s.begin_if(is_flow)
    var c_dot = s.nmax(s.float(1e-6), s.fma(ch_dx, ch_dx, s.fmul(ch_dy, ch_dy)))
    var c_h = s.nclamp(s.fdiv(s.fma(s.fsub(fgx, pbx), ch_dx, s.fmul(s.fsub(fgy, pby), ch_dy)), c_dot), s.float(0.0), s.float(1.0))
    s.store(s_along, s.fma(c_h, ch_len, s.load_f(cum_len)))
    s.end_if()
    s.end_if()
    s.store(cum_len, s.fadd(s.load_f(cum_len), ch_len))
    s.store(prev_bx, cur_bx)
    s.store(prev_by, cur_by)
    s.store(seg_i, s.iadd(si, s.uint(1)))
    s.end_loop()
    s.begin_else()
    var lax = s.select_f(uv_is_default, x0, u0)
    var lay = s.select_f(uv_is_default, y0, v0)
    var lbx = s.select_f(uv_is_default, x1, u1)
    var lby = s.select_f(uv_is_default, y1, v1)
    s.store(d_line, _emit_seg_dist(s, fgx, fgy, lax, lay, lbx, lby))
    s.begin_if(is_flow)
    var ldx = s.fsub(lbx, lax)
    var ldy = s.fsub(lby, lay)
    var l_sq = s.nmax(s.float(1e-6), s.fma(ldx, ldx, s.fmul(ldy, ldy)))
    var l_len = s.fsqrt(l_sq)
    var l_h = s.nclamp(s.fdiv(s.fma(s.fsub(fgx, lax), ldx, s.fmul(s.fsub(fgy, lay), ldy)), l_sq), s.float(0.0), s.float(1.0))
    s.store(s_along, s.fmul(l_h, l_len))
    s.end_if()
    s.end_if()

    var feather = s.select_f(is_bez, s.float(1.0), s.nmax(param2, s.float(0.5)))
    var sd_line = s.fsub(s.load_f(d_line), half_thick)
    var cov_line = s.nclamp(s.fsub(s.float(0.5), s.fdiv(sd_line, feather)), s.float(0.0), s.float(1.0))
    var wln = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, cr, cg, cb)
    s.begin_if(is_flow)
    var f_dash = s.nmax(s.float(2.0), s.float_from_uint(s.bit_and(sec_raw, s.uint(0xFF))))
    var f_gap = s.float_from_uint(s.bit_and(s.shr(sec_raw, s.uint(8)), s.uint(0xFF)))
    var f_spd = s.fmul(s.float_from_uint(s.bit_and(s.shr(sec_raw, s.uint(16)), s.uint(0xFF))), s.float(4.0))
    var f_glw = s.fmul(s.float_from_uint(s.bit_and(s.shr(sec_raw, s.uint(24)), s.uint(0xFF))), s.float(1.0 / 255.0))
    var f_per = s.nmax(s.float(2.0), s.fadd(f_dash, f_gap))
    var f_cyc = s.fdiv(s.fsub(s.load_f(s_along), s.fmul(ui_time_sec, f_spd)), f_per)
    var f_ph = s.fmul(s.fsub(f_cyc, s.ffloor(f_cyc)), f_per)
    var f_mask = s.select_f(
        s.fgt(f_gap, s.float(0.5)),
        s.nclamp(s.fadd(s.nmin(f_ph, s.fsub(f_dash, f_ph)), s.float(0.5)), s.float(0.0), s.float(1.0)),
        s.float(1.0),
    )
    s.begin_if(s.fgt(f_glw, s.float(0.01)))
    var lg_r = s.nmax(s.float(2.0), s.fmul(half_thick, s.float(2.5)))
    var lg_u = s.fdiv(s.nmax(sd_line, s.float(0.0)), lg_r)
    var lg_a = s.fmul(
        s.exp2(s.fmul(s.float(-1.8), s.fmul(lg_u, lg_u))),
        s.fmul(f_glw, s.fmul(ca, s.fma(f_mask, s.float(0.65), s.float(0.35)))),
    )
    _emit_blend_over(s, accum_r, accum_g, accum_b, wln[0], wln[1], wln[2], lg_a)
    s.end_if()
    _emit_blend_over(s, accum_r, accum_g, accum_b, wln[0], wln[1], wln[2], s.fmul(ca, s.fmul(cov_line, f_mask)))
    s.begin_else()
    _emit_blend_over(s, accum_r, accum_g, accum_b, wln[0], wln[1], wln[2], s.fmul(ca, cov_line))
    s.end_if()
    s.end_if()

    # ------------------------------------------------------------------------
    # Kind 8 (`PRIM_ARC`): Analytical SDF Ring / Rounded-Cap Arc / Progress / Spinner
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(PRIM_ARC)))
    var arc_cx = u0
    var arc_cy = v0
    var arc_start_raw = u1
    var arc_sweep = v1
    var arc_r = s.nmax(s.float(0.5), param0)
    var arc_half = s.fmul(s.nmax(s.float(0.5), param1), s.float(0.5))
    var adx = s.fsub(fgx, arc_cx)
    var ady = s.fsub(fgy, arc_cy)
    var dist_c = s.fsqrt(s.fma(adx, adx, s.fmul(ady, ady)))
    var d_arc_ring = s.fsub(s.fabs(s.fsub(dist_c, arc_r)), arc_half)

    var has_arc_track = s.logical_and(s.ine(s.bit_and(flags, s.uint(UI_FLAG_BORDER)), s.uint(0)), s.fgt(sa, s.float(0.001)))
    s.begin_if(has_arc_track)
    var cov_tr = s.nclamp(s.fsub(s.float(0.5), d_arc_ring), s.float(0.0), s.float(1.0))
    var wtr = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, sr, sg, sb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wtr[0], wtr[1], wtr[2], s.fmul(sa, cov_tr))
    s.end_if()

    var sw_abs = s.fabs(arc_sweep)
    s.begin_if(s.fgt(sw_abs, s.float(1e-4)))
    var has_arc_spin = s.ine(s.bit_and(flags, s.uint(UI_FLAG_DASHED_FLOW)), s.uint(0))
    var eff_start = s.fadd(arc_start_raw, s.select_f(has_arc_spin, s.fmul(ui_time_sec, s.float(3.0)), s.float(0.0)))
    var d_arc = s.fvar(d_arc_ring)
    s.begin_if(s.flt(sw_abs, s.float(6.27)))
    var st_ang = s.select_f(s.fge(arc_sweep, s.float(0.0)), eff_start, s.fadd(eff_start, arc_sweep))
    var ang = s.fatan2(ady, adx)
    var two_pi = s.float(6.2831853)
    var rel_raw = s.fsub(ang, st_ang)
    var rel = s.fsub(rel_raw, s.fmul(two_pi, s.ffloor(s.fdiv(rel_raw, two_pi))))
    var sx0 = s.fma(arc_r, s.fcos(st_ang), arc_cx)
    var sy0 = s.fma(arc_r, s.fsin(st_ang), arc_cy)
    var end_ang = s.fadd(st_ang, sw_abs)
    var sx1 = s.fma(arc_r, s.fcos(end_ang), arc_cx)
    var sy1 = s.fma(arc_r, s.fsin(end_ang), arc_cy)
    var d0x = s.fsub(fgx, sx0)
    var d0y = s.fsub(fgy, sy0)
    var d1x = s.fsub(fgx, sx1)
    var d1y = s.fsub(fgy, sy1)
    var dc0 = s.fsqrt(s.fma(d0x, d0x, s.fmul(d0y, d0y)))
    var dc1 = s.fsqrt(s.fma(d1x, d1x, s.fmul(d1y, d1y)))
    var d_cap = s.fsub(s.nmin(dc0, dc1), arc_half)
    s.store(d_arc, s.select_f(s.fle(rel, sw_abs), d_arc_ring, d_cap))
    s.end_if()
    var da_val = s.load_f(d_arc)
    var cov_arc = s.nclamp(s.fsub(s.float(0.5), da_val), s.float(0.0), s.float(1.0))
    var warc = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, cr, cg, cb)
    s.begin_if(s.logical_and(has_outer_glow, s.fgt(param2, s.float(0.01))))
    var ag_soft = s.nclamp(param2, s.float(1.5), s.float(28.0))
    var ag_u = s.fdiv(s.nmax(da_val, s.float(0.0)), ag_soft)
    var ag_a = s.fmul(s.exp2(s.fmul(s.float(-2.4), s.fmul(ag_u, ag_u))), s.fmul(s.fsub(s.float(1.0), cov_arc), s.fmul(ca, s.float(0.65))))
    _emit_blend_over(s, accum_r, accum_g, accum_b, warc[0], warc[1], warc[2], ag_a)
    s.end_if()
    _emit_blend_over(s, accum_r, accum_g, accum_b, warc[0], warc[1], warc[2], s.fmul(ca, cov_arc))
    s.end_if()
    s.end_if()

    # ------------------------------------------------------------------------
    # Kind 6 (`PRIM_POLYGON`): Nonzero-Winding Polygon (several outlines, holes, unions)
    # u0 = vertex count; the vertices follow in PRIM_POLY_DATA prims (7 per prim, words
    # 0..13), outlines closed and separated by a vertex with x > 1e37. Pass 1: the winding
    # number at the pixel. Pass 2: the distance to the nearest *boundary* edge (one whose
    # far side flips inside/outside), so internal edges of unions leave no seams.
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(6)))
    var pg_first = s.iadd(prim_idx, s.uint(1))
    var pg_avail = s.imul(s.isub(s.umax(prim_cnt, pg_first), pg_first), s.uint(7))
    var pg_n = s.umin(s.uint_from_float(s.nmax(u0, s.float(0.0))), pg_avail)
    var pg_base = s.iadd(prims_off, s.imul(pg_first, s.uint(16)))
    # Inside/outside and edge sides are judged at a point nudged off the pixel centre, so a
    # centre lying exactly on an edge (axis-aligned edges at .5) has a definite side.
    var pg_px = s.fadd(fgx, s.float(1.3e-3))
    var pg_py = s.fadd(fgy, s.float(0.7e-3))
    var pg_wn = s.fvar(s.float(0.0))
    var pg_dmin = s.fvar(s.float(1e6))
    var pg_pass = s.uvar(s.uint(0))
    s.begin_loop()
    var pass_i = s.load_u(pg_pass)
    s.break_if(s.uge(pass_i, s.uint(2)))
    var wn_final = s.load_f(pg_wn)
    var pg_ax = s.fvar(s.load_float(b_post, pg_base))
    var pg_ay = s.fvar(s.load_float(b_post, s.iadd(pg_base, s.uint(1))))
    var pg_k = s.uvar(s.uint(1))
    s.begin_loop()
    var vk = s.load_u(pg_k)
    s.break_if(s.uge(vk, pg_n))
    var vw = s.iadd(pg_base, s.iadd(s.imul(s.udiv(vk, s.uint(7)), s.uint(16)), s.imul(s.umod(vk, s.uint(7)), s.uint(2))))
    var ebx = s.load_float(b_post, vw)
    var eby = s.load_float(b_post, s.iadd(vw, s.uint(1)))
    var eax = s.load_f(pg_ax)
    var eay = s.load_f(pg_ay)
    s.begin_if(s.logical_and(s.flt(eax, s.float(1e37)), s.flt(ebx, s.float(1e37))))
    var is_left = s.fsub(s.fmul(s.fsub(ebx, eax), s.fsub(pg_py, eay)), s.fmul(s.fsub(pg_px, eax), s.fsub(eby, eay)))
    s.begin_if(s.ieq(pass_i, s.uint(0)))
    var e_up = s.logical_and(s.logical_and(s.fle(eay, pg_py), s.fgt(eby, pg_py)), s.fgt(is_left, s.float(0.0)))
    var e_dn = s.logical_and(s.logical_and(s.fgt(eay, pg_py), s.fle(eby, pg_py)), s.flt(is_left, s.float(0.0)))
    s.store(pg_wn, s.fadd(s.load_f(pg_wn), s.fsub(s.select_f(e_up, s.float(1.0), s.float(0.0)), s.select_f(e_dn, s.float(1.0), s.float(0.0)))))
    s.begin_else()
    # The winding one step across this edge: one less on its left side, one more on its right.
    var wn_other = s.fadd(wn_final, s.select_f(s.fgt(is_left, s.float(0.0)), s.float(-1.0), s.float(1.0)))
    var in_here = s.fgt(s.fabs(wn_final), s.float(0.5))
    var in_there = s.fgt(s.fabs(wn_other), s.float(0.5))
    s.begin_if(s.logical_or(s.logical_and(in_here, s.logical_not(in_there)), s.logical_and(in_there, s.logical_not(in_here))))
    s.store(pg_dmin, s.nmin(s.load_f(pg_dmin), _emit_seg_dist(s, fgx, fgy, eax, eay, ebx, eby)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.store(pg_ax, ebx)
    s.store(pg_ay, eby)
    s.store(pg_k, s.iadd(vk, s.uint(1)))
    s.end_loop()
    s.store(pg_pass, s.iadd(pass_i, s.uint(1)))
    s.end_loop()
    var pg_inside = s.fgt(s.fabs(s.load_f(pg_wn)), s.float(0.5))
    var pg_sd = s.select_f(pg_inside, s.fneg(s.load_f(pg_dmin)), s.load_f(pg_dmin))
    var cov_pg = s.nclamp(s.fsub(s.float(0.5), pg_sd), s.float(0.0), s.float(1.0))
    var wpg = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, cr, cg, cb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wpg[0], wpg[1], wpg[2], s.fmul(ca, cov_pg))
    s.end_if()

    # ------------------------------------------------------------------------
    # Kind 5 (`PRIM_IMAGE`): Bindless Textured Rounded-Rect Quad
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(5)))
    var iw = s.nmax(s.float(1.0), s.fsub(x1, x0))
    var ih = s.nmax(s.float(1.0), s.fsub(y1, y0))
    var iw_half = s.fmul(iw, s.float(0.5))
    var ih_half = s.fmul(ih, s.float(0.5))
    var icx = s.fadd(x0, iw_half)
    var icy = s.fadd(y0, ih_half)
    var d_img = _emit_rounded_box_sdf(s, fgx, fgy, icx, icy, iw_half, ih_half, param0)
    var cov_img = s.nclamp(s.fsub(s.float(0.5), d_img), s.float(0.0), s.float(1.0))

    var itu = s.nclamp(s.fadd(u0, s.fmul(s.fdiv(s.fsub(fgx, x0), iw), s.fsub(u1, u0))), s.float(0.0), s.float(1.0))
    var itv = s.nclamp(s.fadd(v0, s.fmul(s.fdiv(s.fsub(fgy, y0), ih), s.fsub(v1, v0))), s.float(0.0), s.float(1.0))
    var img_samp = s.sample_bindless_lod(bindless_arr, tex_slot, s.vec2(itu, itv), s.float(0.0))
    var is_lin_img = s.ine(s.bit_and(flags, s.uint(32)), s.uint(0))
    var ir_srgb = s.select_f(is_lin_img, _emit_srgb_oetf(s, s.extract_f(img_samp, 0)), s.extract_f(img_samp, 0))
    var ig_srgb = s.select_f(is_lin_img, _emit_srgb_oetf(s, s.extract_f(img_samp, 1)), s.extract_f(img_samp, 1))
    var ib_srgb = s.select_f(is_lin_img, _emit_srgb_oetf(s, s.extract_f(img_samp, 2)), s.extract_f(img_samp, 2))
    var ia = s.extract_f(img_samp, 3)

    var has_img_border = s.logical_and(s.ine(s.bit_and(flags, s.uint(2)), s.uint(0)), s.fgt(param1, s.float(0.01)))
    s.begin_if(has_img_border)
    var cov_img_in = s.nclamp(s.fsub(s.float(0.5), s.fadd(d_img, param1)), s.float(0.0), s.float(1.0))
    var wim = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, s.fmul(cr, ir_srgb), s.fmul(cg, ig_srgb), s.fmul(cb, ib_srgb))
    _emit_blend_over(s, accum_r, accum_g, accum_b, wim[0], wim[1], wim[2], s.fmul(s.fmul(ca, ia), cov_img_in))
    var wb_im = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, sr, sg, sb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wb_im[0], wb_im[1], wb_im[2], s.fmul(sa, s.nmax(s.float(0.0), s.fsub(cov_img, cov_img_in))))
    s.begin_else()
    var wim2 = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, s.fmul(cr, ir_srgb), s.fmul(cg, ig_srgb), s.fmul(cb, ib_srgb))
    _emit_blend_over(s, accum_r, accum_g, accum_b, wim2[0], wim2[1], wim2[2], s.fmul(s.fmul(ca, ia), cov_img))
    s.end_if()
    s.end_if()

    # ------------------------------------------------------------------------
    # Kind 9 (`PRIM_GLASS_LENS`): Refracting / Frosted Liquid Glass Lens SDF
    #   u0=ior, v0=dispersion, u1=blur_radius, v1=smin_k (`UI_FLAG_GLASS_SMIN`),
    #   param0=corner_radius, param1=bevel_px, param2=fresnel_strength,
    #   fill_rgba=tint, sec_rgba=rim
    # ------------------------------------------------------------------------
    s.begin_if(s.ieq(kind, s.uint(PRIM_GLASS_LENS)))
    var gl_w_half = s.fmul(s.nmax(s.float(0.5), s.fsub(x1, x0)), s.float(0.5))
    var gl_h_half = s.fmul(s.nmax(s.float(0.5), s.fsub(y1, y0)), s.float(0.5))
    var gl_cx = s.fadd(x0, gl_w_half)
    var gl_cy = s.fadd(y0, gl_h_half)
    var gl_rad = s.nclamp(param0, s.float(0.0), s.nmin(gl_w_half, gl_h_half))
    var d_gl_v = s.fvar(_emit_rounded_box_sdf(s, fgx, fgy, gl_cx, gl_cy, gl_w_half, gl_h_half, gl_rad))
    var d_gl_dx_v = s.fvar(_emit_rounded_box_sdf(s, s.fadd(fgx, s.float(1.0)), fgy, gl_cx, gl_cy, gl_w_half, gl_h_half, gl_rad))
    var d_gl_dy_v = s.fvar(_emit_rounded_box_sdf(s, fgx, s.fadd(fgy, s.float(1.0)), gl_cx, gl_cy, gl_w_half, gl_h_half, gl_rad))
    var smin_deferred = s.uvar(s.uint(0))
    var has_glass_smin = s.logical_and(
        s.ine(s.bit_and(flags, s.uint(UI_FLAG_GLASS_SMIN)), s.uint(0)),
        s.fgt(v1, s.float(0.01)),
    )
    s.begin_if(has_glass_smin)
    var smin_k = s.nclamp(v1, s.float(1.0), s.float(64.0))
    var sj_v = s.uvar(s.uint(0))
    s.begin_loop()
    var sj = s.load_u(sj_v)
    s.break_if(s.uge(sj, chunk_hits))
    s.begin_if(s.ine(sj, i))
    var o_pidx = s.load_workgroup_u32(ordered_prims[0], ordered_prims[1], sj)
    var o_pb = s.iadd(prims_off, s.imul(o_pidx, s.uint(16)))
    var o_hdr = s.load_word(b_post, s.iadd(o_pb, s.uint(15)))
    var o_kind = s.bit_and(o_hdr, s.uint(0xF))
    var o_flags = s.shr(o_hdr, s.uint(16))
    s.begin_if(
        s.logical_and(
            s.ieq(o_kind, s.uint(PRIM_GLASS_LENS)),
            s.ine(s.bit_and(o_flags, s.uint(UI_FLAG_GLASS_SMIN)), s.uint(0)),
        )
    )
    var ox0 = s.load_float(b_post, o_pb)
    var oy0 = s.load_float(b_post, s.iadd(o_pb, s.uint(1)))
    var ox1 = s.load_float(b_post, s.iadd(o_pb, s.uint(2)))
    var oy1 = s.load_float(b_post, s.iadd(o_pb, s.uint(3)))
    var o_k = s.nclamp(s.load_float(b_post, s.iadd(o_pb, s.uint(7))), s.float(1.0), s.float(64.0))
    var o_p0 = s.load_float(b_post, s.iadd(o_pb, s.uint(12)))
    var o_wh = s.fmul(s.nmax(s.float(0.5), s.fsub(ox1, ox0)), s.float(0.5))
    var o_hh = s.fmul(s.nmax(s.float(0.5), s.fsub(oy1, oy0)), s.float(0.5))
    var o_cx = s.fadd(ox0, o_wh)
    var o_cy = s.fadd(oy0, o_hh)
    var o_rad = s.nclamp(o_p0, s.float(0.0), s.nmin(o_wh, o_hh))
    var eff_k = s.nmax(smin_k, o_k)
    var o_in_box = s.logical_and(
        s.logical_and(s.fge(fgx, s.fsub(s.nmin(ox0, ox1), eff_k)), s.fge(s.fadd(s.nmax(ox0, ox1), eff_k), fgx)),
        s.logical_and(s.fge(fgy, s.fsub(s.nmin(oy0, oy1), eff_k)), s.fge(s.fadd(s.nmax(oy0, oy1), eff_k), fgy)),
    )
    s.begin_if(s.logical_and(s.ult(i, sj), o_in_box))
    s.store(smin_deferred, s.uint(1))
    s.end_if()
    var od = _emit_rounded_box_sdf(s, fgx, fgy, o_cx, o_cy, o_wh, o_hh, o_rad)
    var od_x = _emit_rounded_box_sdf(s, s.fadd(fgx, s.float(1.0)), fgy, o_cx, o_cy, o_wh, o_hh, o_rad)
    var od_y = _emit_rounded_box_sdf(s, fgx, s.fadd(fgy, s.float(1.0)), o_cx, o_cy, o_wh, o_hh, o_rad)
    s.store(d_gl_v, _emit_poly_smin(s, s.load_f(d_gl_v), od, eff_k))
    s.store(d_gl_dx_v, _emit_poly_smin(s, s.load_f(d_gl_dx_v), od_x, eff_k))
    s.store(d_gl_dy_v, _emit_poly_smin(s, s.load_f(d_gl_dy_v), od_y, eff_k))
    s.end_if()
    s.end_if()
    s.store(sj_v, s.iadd(sj, s.uint(1)))
    s.end_loop()
    s.end_if()

    s.begin_if(s.ieq(s.load_u(smin_deferred), s.uint(0)))
    var d_gl = s.load_f(d_gl_v)
    var cov_gl = s.nclamp(s.fsub(s.float(0.5), d_gl), s.float(0.0), s.float(1.0))

    # Optional outer drop shadow under the lens
    s.begin_if(has_drop_shadow)
    var gsh_d = _emit_rounded_box_sdf(
        s,
        s.fsub(fgx, s.float(2.0)),
        s.fsub(fgy, s.float(4.0)),
        gl_cx,
        gl_cy,
        gl_w_half,
        gl_h_half,
        gl_rad,
    )
    var gsh_t = s.nclamp(s.fsub(s.float(1.0), s.fdiv(s.nmax(gsh_d, s.float(0.0)), s.float(10.0))), s.float(0.0), s.float(1.0))
    var gsh_a = s.fmul(s.fmul(gsh_t, gsh_t), s.fmul(s.float(0.32), s.fsub(s.float(1.0), cov_gl)))
    _emit_blend_over(s, accum_r, accum_g, accum_b, s.float(0.0), s.float(0.0), s.float(0.0), gsh_a)
    s.end_if()

    s.begin_if(s.fgt(cov_gl, s.float(0.001)))
    var gl_ior = s.nclamp(u0, s.float(1.0), s.float(2.5))
    var gl_bevel = s.nmax(s.float(1.5), param1)
    var gl_fres_str = s.nclamp(param2, s.float(0.0), s.float(2.0))
    var gl_disp = s.select_f(
        s.ine(s.bit_and(flags, s.uint(UI_FLAG_GLASS_DISPERSION)), s.uint(0)),
        s.nclamp(v0, s.float(0.0), s.float(0.5)),
        s.float(0.0),
    )

    # Analytical inward bezel normal (or smooth-min SDF gradient when `UI_FLAG_GLASS_SMIN` merges droplets!)
    var gl_qx = s.fsub(fgx, gl_cx)
    var gl_qy = s.fsub(fgy, gl_cy)
    var gl_ex = s.nmax(s.float(0.0), s.fsub(gl_w_half, gl_rad))
    var gl_ey = s.nmax(s.float(0.0), s.fsub(gl_h_half, gl_rad))
    var gl_vx_a = s.fsub(gl_qx, s.nclamp(gl_qx, s.fneg(gl_ex), gl_ex))
    var gl_vy_a = s.fsub(gl_qy, s.nclamp(gl_qy, s.fneg(gl_ey), gl_ey))
    var gl_vx = s.select_f(has_glass_smin, s.fsub(s.load_f(d_gl_dx_v), d_gl), gl_vx_a)
    var gl_vy = s.select_f(has_glass_smin, s.fsub(s.load_f(d_gl_dy_v), d_gl), gl_vy_a)
    var gl_vlen = s.fsqrt(s.fadd(s.fma(gl_vx, gl_vx, s.fmul(gl_vy, gl_vy)), s.float(1e-4)))
    var gl_nx = s.fdiv(gl_vx, gl_vlen)
    var gl_ny = s.fdiv(gl_vy, gl_vlen)
    var gl_edge_t = s.nclamp(s.fdiv(s.fneg(d_gl), gl_bevel), s.float(0.0), s.float(1.0))
    var gl_sin_th = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(gl_edge_t, gl_edge_t))))
    var gl_nz = s.nmax(s.float(0.05), gl_edge_t)

    # Refracted + chromatically dispersed frosted backdrop with expanded full-screen sampling (zero 16x16 seams!)
    s.begin_if(glass_enabled)
    var gl_max_gx = s.isub(out_w, s.uint(1))
    var gl_max_gy = s.isub(out_h, s.uint(1))
    var gl_max_gxf = s.float_from_uint(gl_max_gx)
    var gl_max_gyf = s.float_from_uint(gl_max_gy)
    var gl_gxf = s.float_from_uint(gx)
    var gl_gyf = s.float_from_uint(gy)
    var gl_refr_mag = s.fmul(s.fmul(s.fsub(gl_ior, s.float(1.0)), gl_bevel), s.fmul(gl_sin_th, s.float(0.55)))
    var gl_dx_g = s.fmul(gl_nx, gl_refr_mag)
    var gl_dy_g = s.fmul(gl_ny, gl_refr_mag)
    var gl_disp_p = s.fadd(s.float(1.0), gl_disp)
    var gl_disp_m = s.nmax(s.float(0.5), s.fsub(s.float(1.0), gl_disp))
    var gl_rblur = s.umin(s.uint(4), s.umax(s.uint(1), s.saturate_uint(s.fadd(s.fmul(u1, s.float(0.5)), s.float(0.5)))))

    var rx_f = s.nclamp(s.fsub(gl_gxf, s.fmul(gl_dx_g, gl_disp_p)), s.float(0.0), gl_max_gxf)
    var ry_f = s.nclamp(s.fsub(gl_gyf, s.fmul(gl_dy_g, gl_disp_p)), s.float(0.0), gl_max_gyf)
    var gx_f = s.nclamp(s.fsub(gl_gxf, gl_dx_g), s.float(0.0), gl_max_gxf)
    var gy_f = s.nclamp(s.fsub(gl_gyf, gl_dy_g), s.float(0.0), gl_max_gyf)
    var bx_f = s.nclamp(s.fsub(gl_gxf, s.fmul(gl_dx_g, gl_disp_m)), s.float(0.0), gl_max_gxf)
    var by_f = s.nclamp(s.fsub(gl_gyf, s.fmul(gl_dy_g, gl_disp_m)), s.float(0.0), gl_max_gyf)

    var rx_c = s.saturate_uint(rx_f)
    var ry_c = s.saturate_uint(ry_f)
    var gx_c = s.saturate_uint(gx_f)
    var gy_c = s.saturate_uint(gy_f)
    var bx_c = s.saturate_uint(bx_f)
    var by_c = s.saturate_uint(by_f)

    var gl_ref_r_v = s.fvar(s.float(0.0))
    var gl_ref_g_v = s.fvar(s.float(0.0))
    var gl_ref_b_v = s.fvar(s.float(0.0))
    s.begin_if(s.ine(glass_mip_off, s.uint(0)))
    # Fast 2-mip half/quarter-res Dual-Kawase frosted backdrop (bilinear chroma-dispersed lookup + sharp blend)
    var kw_w = s.umax(s.uint(1), s.shr(out_w, s.uint(1)))
    var kw_h = s.umax(s.uint(1), s.shr(out_h, s.uint(1)))
    var kw_r = _emit_sample_kawase_bilinear(s, b_post, glass_mip_off, kw_w, kw_h, s.fmul(rx_f, s.float(0.5)), s.fmul(ry_f, s.float(0.5)))[0]
    var kw_g = _emit_sample_kawase_bilinear(s, b_post, glass_mip_off, kw_w, kw_h, s.fmul(gx_f, s.float(0.5)), s.fmul(gy_f, s.float(0.5)))[1]
    var kw_b = _emit_sample_kawase_bilinear(s, b_post, glass_mip_off, kw_w, kw_h, s.fmul(bx_f, s.float(0.5)), s.fmul(by_f, s.float(0.5)))[2]
    var sharp_r = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, rx_c, ry_c)[0]
    var sharp_g = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, gx_c, gy_c)[1]
    var sharp_b = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, bx_c, by_c)[2]
    var kw_t = s.nclamp(s.fmul(u1, s.float(1.0 / 6.0)), s.float(0.0), s.float(1.0))
    var om_kw = s.fsub(s.float(1.0), kw_t)
    s.store(gl_ref_r_v, s.fma(kw_r, kw_t, s.fmul(sharp_r, om_kw)))
    s.store(gl_ref_g_v, s.fma(kw_g, kw_t, s.fmul(sharp_g, om_kw)))
    s.store(gl_ref_b_v, s.fma(kw_b, kw_t, s.fmul(sharp_b, om_kw)))
    s.begin_else()
    var rx_lo = s.select_u(s.uge(rx_c, gl_rblur), s.isub(rx_c, gl_rblur), s.uint(0))
    var rx_hi = s.umin(gl_max_gx, s.iadd(rx_c, gl_rblur))
    var ry_lo = s.select_u(s.uge(ry_c, gl_rblur), s.isub(ry_c, gl_rblur), s.uint(0))
    var ry_hi = s.umin(gl_max_gy, s.iadd(ry_c, gl_rblur))
    var lr0 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, rx_c, ry_c)[0]
    var lr1 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, rx_lo, ry_lo)[0]
    var lr2 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, rx_hi, ry_lo)[0]
    var lr3 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, rx_lo, ry_hi)[0]
    var lr4 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, rx_hi, ry_hi)[0]
    s.store(gl_ref_r_v, s.fma(lr0, s.float(0.32), s.fmul(s.fadd(s.fadd(lr1, lr2), s.fadd(lr3, lr4)), s.float(0.17))))

    var gx_lo = s.select_u(s.uge(gx_c, gl_rblur), s.isub(gx_c, gl_rblur), s.uint(0))
    var gx_hi = s.umin(gl_max_gx, s.iadd(gx_c, gl_rblur))
    var gy_lo = s.select_u(s.uge(gy_c, gl_rblur), s.isub(gy_c, gl_rblur), s.uint(0))
    var gy_hi = s.umin(gl_max_gy, s.iadd(gy_c, gl_rblur))
    var lg0 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, gx_c, gy_c)[1]
    var lg1 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, gx_lo, gy_lo)[1]
    var lg2 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, gx_hi, gy_lo)[1]
    var lg3 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, gx_lo, gy_hi)[1]
    var lg4 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, gx_hi, gy_hi)[1]
    s.store(gl_ref_g_v, s.fma(lg0, s.float(0.32), s.fmul(s.fadd(s.fadd(lg1, lg2), s.fadd(lg3, lg4)), s.float(0.17))))

    var bx_lo = s.select_u(s.uge(bx_c, gl_rblur), s.isub(bx_c, gl_rblur), s.uint(0))
    var bx_hi = s.umin(gl_max_gx, s.iadd(bx_c, gl_rblur))
    var by_lo = s.select_u(s.uge(by_c, gl_rblur), s.isub(by_c, gl_rblur), s.uint(0))
    var by_hi = s.umin(gl_max_gy, s.iadd(by_c, gl_rblur))
    var lb0 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, bx_c, by_c)[2]
    var lb1 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, bx_lo, by_lo)[2]
    var lb2 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, bx_hi, by_lo)[2]
    var lb3 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, bx_lo, by_hi)[2]
    var lb4 = _emit_sample_ui_backdrop(s, direct_swapchain, swap_img, b_hist, out_ldr_off, out_w, out_h, is_hdr10, bg_lds_r, bg_lds_g, bg_lds_b, tile_x0_u, tile_y0_u, bx_hi, by_hi)[2]
    s.store(gl_ref_b_v, s.fma(lb0, s.float(0.32), s.fmul(s.fadd(s.fadd(lb1, lb2), s.fadd(lb3, lb4)), s.float(0.17))))
    s.end_if()
    _emit_blend_over(s, accum_r, accum_g, accum_b, s.load_f(gl_ref_r_v), s.load_f(gl_ref_g_v), s.load_f(gl_ref_b_v), cov_gl)
    s.end_if()

    # Glass body tint (already linearized + paper-white scaled for both HDR10 & scRGB by `_emit_ui_srgb_to_working`)
    var wgl_t = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, cr, cg, cb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wgl_t[0], wgl_t[1], wgl_t[2], s.fmul(ca, cov_gl))

    # Schlick Fresnel rim + bevel specular highlight
    var f0_ratio = s.fdiv(s.fsub(gl_ior, s.float(1.0)), s.fadd(gl_ior, s.float(1.0)))
    var f0 = s.fmul(f0_ratio, f0_ratio)
    var om_nz = s.fsub(s.float(1.0), gl_nz)
    var om2 = s.fmul(om_nz, om_nz)
    var om5 = s.fmul(s.fmul(om2, om2), om_nz)
    var gl_fres = s.nclamp(s.fmul(s.fma(s.fsub(s.float(1.0), f0), om5, f0), gl_fres_str), s.float(0.0), s.float(1.0))
    var gl_rim_band = s.nclamp(s.fsub(s.float(1.5), s.fabs(s.fadd(d_gl, s.float(0.75)))), s.float(0.0), s.float(1.0))
    var gl_rim_a = s.fmul(s.fmul(sa, s.nclamp(s.fma(gl_fres, s.float(0.65), s.fmul(gl_rim_band, s.float(0.45))), s.float(0.0), s.float(1.0))), cov_gl)
    var wgl_r = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, sr, sg, sb)
    _emit_blend_over(s, accum_r, accum_g, accum_b, wgl_r[0], wgl_r[1], wgl_r[2], gl_rim_a)

    var gl_spec_dir = s.nmax(s.float(0.0), s.fma(gl_nx, s.float(-0.55), s.fmul(gl_ny, s.float(-0.83))))
    var gl_spec_a = s.fmul(s.fmul(s.fmul(gl_spec_dir, gl_sin_th), s.float(0.35)), cov_gl)
    var wgl_sp = _emit_ui_srgb_to_working(s, is_hdr10, is_scrgb, pw_nits, s.float(1.0), s.float(1.0), s.float(1.0))
    _emit_blend_over(s, accum_r, accum_g, accum_b, wgl_sp[0], wgl_sp[1], wgl_sp[2], gl_spec_a)
    s.end_if()
    s.end_if()  # smin_deferred == 0
    s.end_if()

    s.end_if()  # in_box
    s.end_if()  # in_clip
    s.end_if()  # cached solid rectangle or general SDF

    s.store(i_var, s.iadd(i, s.uint(1)))
    s.end_loop()
    s.end_if()  # in_screen

    s.end_if()  # chunk_hits != 0
    # Even an empty tile must finish reading the count before lane zero resets it.
    s.workgroup_barrier()

    s.store(chunk_base_var, s.iadd(chunk_base, s.uint(UInt32(TILE_PRIM_CAP))))
    s.end_loop()

    # Write final composited pixel back to swapchain image or `b_hist` if any UI chunk touched this tile
    s.begin_if(s.logical_and(in_screen, s.ine(s.load_u(bg_loaded), s.uint(0))))
    if direct_swapchain:
        var out_r = s.fvar(s.float(0.0))
        var out_g = s.fvar(s.float(0.0))
        var out_b = s.fvar(s.float(0.0))
        s.begin_if(is_hdr10)
        s.store(out_r, _emit_pq_oetf_100nits(s, s.load_f(accum_r)))
        s.store(out_g, _emit_pq_oetf_100nits(s, s.load_f(accum_g)))
        s.store(out_b, _emit_pq_oetf_100nits(s, s.load_f(accum_b)))
        s.begin_else()
        s.begin_if(is_scrgb)
        # Extended Linear scRGB FP16: preserve unclamped HDR linear values (`>= 0.0`)
        s.store(out_r, s.nmax(s.float(0.0), s.load_f(accum_r)))
        s.store(out_g, s.nmax(s.float(0.0), s.load_f(accum_g)))
        s.store(out_b, s.nmax(s.float(0.0), s.load_f(accum_b)))
        s.begin_else()
        s.store(out_r, s.nclamp(s.load_f(accum_r), s.float(0.0), s.float(1.0)))
        s.store(out_g, s.nclamp(s.load_f(accum_g), s.float(0.0), s.float(1.0)))
        s.store(out_b, s.nclamp(s.load_f(accum_b), s.float(0.0), s.float(1.0)))
        s.end_if()
        s.end_if()
        s.image_write(swap_img, s.uvec2(gx, gy), s.vec4(s.load_f(out_r), s.load_f(out_g), s.load_f(out_b), s.float(1.0)))
    else:
        var packed_out = s.uvar(s.uint(0xFF000000))
        s.begin_if(is_hdr10)
        var pqr_o = s.umin(s.uint(1023), s.saturate_uint(s.fma(_emit_pq_oetf_100nits(s, s.load_f(accum_r)), s.float(1023.0), s.float(0.5))))
        var pqg_o = s.umin(s.uint(1023), s.saturate_uint(s.fma(_emit_pq_oetf_100nits(s, s.load_f(accum_g)), s.float(1023.0), s.float(0.5))))
        var pqb_o = s.umin(s.uint(1023), s.saturate_uint(s.fma(_emit_pq_oetf_100nits(s, s.load_f(accum_b)), s.float(1023.0), s.float(0.5))))
        s.store(
            packed_out,
            s.bit_or(s.uint(0xC0000000), s.bit_or(s.shl(pqb_o, s.uint(20)), s.bit_or(s.shl(pqg_o, s.uint(10)), pqr_o))),
        )
        s.begin_else()
        var final_r = s.umin(s.uint(255), s.saturate_uint(s.fma(s.nclamp(s.load_f(accum_r), s.float(0.0), s.float(1.0)), s.float(255.0), s.float(0.5))))
        var final_g = s.umin(s.uint(255), s.saturate_uint(s.fma(s.nclamp(s.load_f(accum_g), s.float(0.0), s.float(1.0)), s.float(255.0), s.float(0.5))))
        var final_b = s.umin(s.uint(255), s.saturate_uint(s.fma(s.nclamp(s.load_f(accum_b), s.float(0.0), s.float(1.0)), s.float(255.0), s.float(0.5))))
        s.store(
            packed_out,
            s.bit_or(
                s.uint(0xFF000000),
                s.bit_or(s.shl(final_r, s.uint(16)), s.bit_or(s.shl(final_g, s.uint(8)), final_b)),
            ),
        )
        s.end_if()
        s.store_word(b_hist, pix_idx, s.load_u(packed_out))
    s.end_if()

    return s.finish()


def aaa_ui_overlay_direct_shader(swapchain_binding: Int = BIND_AAA_SWAPCHAIN_IMG) -> List[UInt32]:
    """Direct-to-Swapchain GPU UI SDF Overlay Compute Pass (`storage image2D`)."""
    return aaa_ui_overlay_shader(direct_swapchain=True, swapchain_binding=swapchain_binding)


def aaa_ui_present_fragment_shader() -> List[UInt32]:
    """Fullscreen `VK_KHR_dynamic_rendering` alpha-blended UI SDF fragment pass for non-storage swapchains.
    Reads `glass_mip_off` from `Push[9]` for Dual-Kawase Liquid Glass (`PRIM_GLASS_LENS` & `UI_FLAG_GLASS_SCRIM`)
    and `has_hdr10_bg` from `Push[13]`. When `is_hdr10_rt` and `Push[13] != 0`, decodes the tonemapped scene from
    `BIND_AAA_HISTORY[Push[4]]`, blends UI in LINEAR Rec.2020 100-nit space, and PQ-encodes once (`alpha=1.0`)."""
    var s = AaaSpirvModule(MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS, enable_bindless=True, early_depth=False)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var out_col = s.add_stage_io(STORAGE_OUTPUT, s.type_vec4, location=0, flat=False)

    var fc = s.frag_coord()
    var fgx = s.extract_f(fc, 0)
    var fgy = s.extract_f(fc, 1)
    var gx = s.saturate_uint(s.ffloor(fgx))
    var gy = s.saturate_uint(s.ffloor(fgy))
    var out_w_f = s.push_word(0)
    var out_h_f = s.push_word(1)
    var prim_cnt = s.push_word(2)
    var prims_off = s.push_word(3)
    var out_ldr_off_f = s.push_word(4)
    var disp_mode_f = s.push_word(5)
    var ui_time_sec = s.push_float(6)
    var glass_mip_off_f = s.push_word(9)
    var is_srgb_rt = s.ine(s.push_word(10), s.uint(0))
    var is_hdr10_rt = s.ieq(disp_mode_f, s.uint(1))
    var is_scrgb_rt = s.ieq(disp_mode_f, s.uint(3))
    var raw_pw_f = s.push_float(12)
    var pw_nits_f = s.select_f(s.fgt(raw_pw_f, s.float(1.0)), raw_pw_f, s.float(203.0))
    var has_hdr10_bg = s.ine(s.push_word(13), s.uint(0))
    var kw_w_f = s.umax(s.uint(1), s.shr(out_w_f, s.uint(1)))
    var kw_h_f = s.umax(s.uint(1), s.shr(out_h_f, s.uint(1)))

    var acc_r = s.fvar(s.float(0.0))
    var acc_g = s.fvar(s.float(0.0))
    var acc_b = s.fvar(s.float(0.0))
    var acc_a = s.fvar(s.float(0.0))

    var i_v = s.uvar(s.uint(0))
    s.begin_loop()
    var i = s.load_u(i_v)
    s.break_if(s.uge(i, prim_cnt))
    var pb = s.iadd(prims_off, s.imul(i, s.uint(16)))
    var hdr = s.load_word(b_post, s.iadd(pb, s.uint(15)))
    var kind = s.bit_and(hdr, s.uint(0xF))
    var tex_slot = s.bit_and(s.shr(hdr, s.uint(4)), s.uint(0xFFF))
    var flags = s.shr(hdr, s.uint(16))
    s.begin_if(s.ine(kind, s.uint(7)))  # Skip PRIM_POLY_DATA raw vertex storage
    var cxy0 = s.load_word(b_post, s.iadd(pb, s.uint(8)))
    var cxy1 = s.load_word(b_post, s.iadd(pb, s.uint(9)))
    var cx0 = s.bit_and(cxy0, s.uint(0xFFFF))
    var cy0 = s.shr(cxy0, s.uint(16))
    var cx1 = s.bit_and(cxy1, s.uint(0xFFFF))
    var cy1 = s.shr(cxy1, s.uint(16))
    var in_clip = s.logical_and(
        s.logical_and(s.uge(gx, cx0), s.ult(gx, cx1)),
        s.logical_and(s.uge(gy, cy0), s.ult(gy, cy1)),
    )
    s.begin_if(in_clip)
    var x0 = s.load_float(b_post, pb)
    var y0 = s.load_float(b_post, s.iadd(pb, s.uint(1)))
    var x1 = s.load_float(b_post, s.iadd(pb, s.uint(2)))
    var y1 = s.load_float(b_post, s.iadd(pb, s.uint(3)))
    var param0 = s.load_float(b_post, s.iadd(pb, s.uint(12)))
    var param1 = s.load_float(b_post, s.iadd(pb, s.uint(13)))
    var param2 = s.load_float(b_post, s.iadd(pb, s.uint(14)))
    var pad_v = s.fvar(s.nmax(s.float(1.0), s.nmax(param0, param1)))
    s.begin_if(
        s.logical_and(
            s.ieq(kind, s.uint(PRIM_SHAPE)),
            s.ine(s.bit_and(flags, s.uint(UI_FLAG_DROP_SHADOW | UI_FLAG_OUTER_GLOW)), s.uint(0)),
        )
    )
    s.store(pad_v, s.nmax(s.load_f(pad_v), s.fadd(s.nclamp(param2, s.float(5.0), s.float(28.0)), s.float(4.0))))
    s.end_if()
    s.begin_if(s.ieq(kind, s.uint(PRIM_ARC)))
    s.store(
        pad_v,
        s.fadd(
            s.fmul(s.nmax(param1, s.float(1.0)), s.float(0.5)),
            s.fadd(s.nclamp(param2, s.float(0.0), s.float(28.0)), s.float(2.5)),
        ),
    )
    s.end_if()
    s.begin_if(
        s.logical_and(
            s.ieq(kind, s.uint(PRIM_GLASS_LENS)),
            s.ine(s.bit_and(flags, s.uint(UI_FLAG_GLASS_SMIN)), s.uint(0)),
        )
    )
    s.store(pad_v, s.fadd(s.load_f(pad_v), s.nclamp(s.load_float(b_post, s.iadd(pb, s.uint(7))), s.float(0.0), s.float(64.0))))
    s.end_if()
    var pad = s.load_f(pad_v)
    var in_box = s.logical_and(
        s.logical_and(s.fge(fgx, s.fsub(s.nmin(x0, x1), pad)), s.fge(s.fadd(s.nmax(x0, x1), pad), fgx)),
        s.logical_and(s.fge(fgy, s.fsub(s.nmin(y0, y1), pad)), s.fge(s.fadd(s.nmax(y0, y1), pad), fgy)),
    )
    s.begin_if(in_box)
    var rgba = _emit_unpack_flint_argb(s, s.load_word(b_post, s.iadd(pb, s.uint(10))))
    var sec_rgba = _emit_unpack_flint_argb(s, s.load_word(b_post, s.iadd(pb, s.uint(11))))
    # Linearize UI sRGB colors before compositing so blending is physically linear across SDR/sRGB/scRGB/HDR10 PQ!
    var lin_fill = (
        _emit_srgb_eotf(s, rgba[0]),
        _emit_srgb_eotf(s, rgba[1]),
        _emit_srgb_eotf(s, rgba[2]),
    )
    var lin_sec = (
        _emit_srgb_eotf(s, sec_rgba[0]),
        _emit_srgb_eotf(s, sec_rgba[1]),
        _emit_srgb_eotf(s, sec_rgba[2]),
    )
    var cov_v = s.fvar(s.float(0.0))
    var sr_v = s.fvar(lin_fill[0])
    var sg_v = s.fvar(lin_fill[1])
    var sb_v = s.fvar(lin_fill[2])
    var sa_v = s.fvar(rgba[3])
    s.begin_if(s.ieq(kind, s.uint(PRIM_SHAPE)))
    var sh_u0 = s.load_float(b_post, s.iadd(pb, s.uint(4)))
    var sh_v0 = s.load_float(b_post, s.iadd(pb, s.uint(5)))
    var sh_u1 = s.load_float(b_post, s.iadd(pb, s.uint(6)))
    var sh_v1 = s.load_float(b_post, s.iadd(pb, s.uint(7)))
    var hw = s.fmul(s.nmax(s.float(0.5), s.fsub(x1, x0)), s.float(0.5))
    var hh = s.fmul(s.nmax(s.float(0.5), s.fsub(y1, y0)), s.float(0.5))
    var cx_s = s.fadd(x0, hw)
    var cy_s = s.fadd(y0, hh)
    var is_circle = s.ine(s.bit_and(flags, s.uint(UI_FLAG_CIRCLE)), s.uint(0))
    var has_per_corner_f = s.ine(s.bit_and(flags, s.uint(UI_FLAG_PER_CORNER_RADII)), s.uint(0))
    var has_drop_sh_f = s.ine(s.bit_and(flags, s.uint(UI_FLAG_DROP_SHADOW)), s.uint(0))
    var has_outer_gl_f = s.ine(s.bit_and(flags, s.uint(UI_FLAG_OUTER_GLOW)), s.uint(0))
    var has_vgrad_f = s.ine(s.bit_and(flags, s.uint(UI_FLAG_VERT_GRADIENT)), s.uint(0))
    var has_hgrad_f = s.ine(s.bit_and(flags, s.uint(UI_FLAG_HORIZ_GRADIENT)), s.uint(0))
    var has_top_bevel_f = s.ine(s.bit_and(flags, s.uint(UI_FLAG_TOP_BEVEL)), s.uint(0))
    var r_top_f = s.select_f(s.flt(fgx, cx_s), sh_u0, sh_v0)
    var r_bot_f = s.select_f(s.flt(fgx, cx_s), sh_v1, sh_u1)
    var eff_r_f = s.select_f(has_per_corner_f, s.select_f(s.flt(fgy, cy_s), r_top_f, r_bot_f), param0)
    var d_s_v = s.fvar(s.float(0.0))
    s.begin_if(is_circle)
    var cdx = s.fsub(fgx, cx_s)
    var cdy = s.fsub(fgy, cy_s)
    s.store(d_s_v, s.fsub(s.fsqrt(s.fma(cdx, cdx, s.fmul(cdy, cdy))), param0))
    s.begin_else()
    s.store(d_s_v, _emit_rounded_box_sdf(s, fgx, fgy, cx_s, cy_s, hw, hh, eff_r_f))
    s.end_if()
    var d_s = s.load_f(d_s_v)
    var cov_outer = s.nclamp(s.fsub(s.float(0.5), d_s), s.float(0.0), s.float(1.0))

    # Drop-shadow parity with compute `aaa_ui_overlay_shader`
    s.begin_if(has_drop_sh_f)
    var sh_x_f = s.fsub(fgx, s.float(2.0))
    var sh_y_f = s.fsub(fgy, s.float(3.0))
    var d_sh_f = s.fvar(s.float(0.0))
    s.begin_if(is_circle)
    var sdx_f = s.fsub(sh_x_f, cx_s)
    var sdy_f = s.fsub(sh_y_f, cy_s)
    s.store(d_sh_f, s.fsub(s.fsqrt(s.fma(sdx_f, sdx_f, s.fmul(sdy_f, sdy_f))), param0))
    s.begin_else()
    var srt_f = s.select_f(s.flt(sh_x_f, cx_s), sh_u0, sh_v0)
    var srb_f = s.select_f(s.flt(sh_x_f, cx_s), sh_v1, sh_u1)
    var sr_eff_f = s.select_f(has_per_corner_f, s.select_f(s.flt(sh_y_f, cy_s), srt_f, srb_f), param0)
    s.store(d_sh_f, _emit_rounded_box_sdf(s, sh_x_f, sh_y_f, cx_s, cy_s, hw, hh, sr_eff_f))
    s.end_if()
    var sh_soft_f = s.nmax(param2, s.float(5.0))
    var sh_t_f = s.nclamp(s.fsub(s.float(1.0), s.fdiv(s.nmax(s.load_f(d_sh_f), s.float(0.0)), sh_soft_f)), s.float(0.0), s.float(1.0))
    var sh_mask_f = s.select_f(s.flt(rgba[3], s.float(0.995)), s.fsub(s.float(1.0), cov_outer), s.float(1.0))
    var sh_a_f = s.fmul(s.fmul(s.fmul(sh_t_f, sh_t_f), s.fmul(rgba[3], s.float(0.45))), sh_mask_f)
    var sh_oma_f = s.fsub(s.float(1.0), sh_a_f)
    s.store(acc_r, s.fmul(s.load_f(acc_r), sh_oma_f))
    s.store(acc_g, s.fmul(s.load_f(acc_g), sh_oma_f))
    s.store(acc_b, s.fmul(s.load_f(acc_b), sh_oma_f))
    s.store(acc_a, s.fma(s.load_f(acc_a), sh_oma_f, sh_a_f))
    s.end_if()

    # Outer glow parity with compute `aaa_ui_overlay_shader`
    s.begin_if(has_outer_gl_f)
    var gl_soft_f = s.nclamp(param2, s.float(1.5), s.float(28.0))
    var gl_u_f = s.fdiv(s.nmax(d_s, s.float(0.0)), gl_soft_f)
    var gl_fall_f = s.fmul(s.exp2(s.fmul(s.float(-2.4), s.fmul(gl_u_f, gl_u_f))), s.fsub(s.float(1.0), cov_outer))
    var use_sec_gl_f = s.fgt(sec_rgba[3], s.float(0.001))
    var gl_r_f = s.select_f(use_sec_gl_f, lin_sec[0], lin_fill[0])
    var gl_g_f = s.select_f(use_sec_gl_f, lin_sec[1], lin_fill[1])
    var gl_b_f = s.select_f(use_sec_gl_f, lin_sec[2], lin_fill[2])
    var gl_a_f = s.fmul(s.select_f(use_sec_gl_f, sec_rgba[3], rgba[3]), gl_fall_f)
    var gl_oma_f = s.fsub(s.float(1.0), gl_a_f)
    s.store(acc_r, s.fma(s.load_f(acc_r), gl_oma_f, s.fmul(gl_r_f, gl_a_f)))
    s.store(acc_g, s.fma(s.load_f(acc_g), gl_oma_f, s.fmul(gl_g_f, gl_a_f)))
    s.store(acc_b, s.fma(s.load_f(acc_b), gl_oma_f, s.fmul(gl_b_f, gl_a_f)))
    s.store(acc_a, s.fma(s.load_f(acc_a), gl_oma_f, gl_a_f))
    s.end_if()

    # Frosted-glass scrim: composite over prior accumulated UI rather than erasing it!
    var has_scrim_f = s.logical_and(
        s.ine(s.bit_and(flags, s.uint(UI_FLAG_GLASS_SCRIM)), s.uint(0)),
        s.logical_and(s.ine(glass_mip_off_f, s.uint(0)), s.fgt(cov_outer, s.float(0.001))),
    )
    s.begin_if(has_scrim_f)
    var sc_f = _emit_sample_kawase_bilinear(
        s, b_post, glass_mip_off_f, kw_w_f, kw_h_f, s.fmul(fgx, s.float(0.5)), s.fmul(fgy, s.float(0.5))
    )
    var sc_lr = s.select_f(is_hdr10_rt, sc_f[0], _emit_srgb_eotf(s, sc_f[0]))
    var sc_lg = s.select_f(is_hdr10_rt, sc_f[1], _emit_srgb_eotf(s, sc_f[1]))
    var sc_lb = s.select_f(is_hdr10_rt, sc_f[2], _emit_srgb_eotf(s, sc_f[2]))
    var prior_a_f = s.load_f(acc_a)
    var sc_a_eff = s.select_f(s.fgt(prior_a_f, s.float(0.001)), s.fmul(cov_outer, s.float(0.55)), cov_outer)
    var sc_oma = s.fsub(s.float(1.0), sc_a_eff)
    s.store(acc_r, s.fma(s.load_f(acc_r), sc_oma, s.fmul(sc_lr, sc_a_eff)))
    s.store(acc_g, s.fma(s.load_f(acc_g), sc_oma, s.fmul(sc_lg, sc_a_eff)))
    s.store(acc_b, s.fma(s.load_f(acc_b), sc_oma, s.fmul(sc_lb, sc_a_eff)))
    s.store(acc_a, s.fma(prior_a_f, sc_oma, sc_a_eff))
    s.end_if()

    # Vertical / horizontal / diagonal gradient parity with compute `aaa_ui_overlay_shader`
    var fill_r_v = s.fvar(lin_fill[0])
    var fill_g_v = s.fvar(lin_fill[1])
    var fill_b_v = s.fvar(lin_fill[2])
    var fill_a_v = s.fvar(rgba[3])
    var has_border = s.logical_and(
        s.ine(s.bit_and(flags, s.uint(UI_FLAG_BORDER)), s.uint(0)),
        s.fgt(param1, s.float(0.01)),
    )
    s.begin_if(s.logical_or(has_vgrad_f, has_hgrad_f))
    var grad_ty = s.nclamp(s.fdiv(s.fsub(fgy, y0), s.nmax(s.float(1.0), s.fsub(y1, y0))), s.float(0.0), s.float(1.0))
    var grad_tx = s.nclamp(s.fdiv(s.fsub(fgx, x0), s.nmax(s.float(1.0), s.fsub(x1, x0))), s.float(0.0), s.float(1.0))
    var grad_t = s.select_f(
        s.logical_and(has_vgrad_f, has_hgrad_f),
        s.fmul(s.fadd(grad_tx, grad_ty), s.float(0.5)),
        s.select_f(has_hgrad_f, grad_tx, grad_ty),
    )
    var use_sec_grad = s.logical_and(s.logical_not(has_border), s.fgt(sec_rgba[3], s.float(0.001)))
    s.begin_if(use_sec_grad)
    var omt_g = s.fsub(s.float(1.0), grad_t)
    s.store(fill_r_v, s.fma(lin_fill[0], omt_g, s.fmul(lin_sec[0], grad_t)))
    s.store(fill_g_v, s.fma(lin_fill[1], omt_g, s.fmul(lin_sec[1], grad_t)))
    s.store(fill_b_v, s.fma(lin_fill[2], omt_g, s.fmul(lin_sec[2], grad_t)))
    s.store(fill_a_v, s.fma(rgba[3], omt_g, s.fmul(sec_rgba[3], grad_t)))
    s.begin_else()
    var shade_m = s.fsub(s.float(1.12), s.fmul(grad_t, s.float(0.32)))
    s.store(fill_r_v, s.nclamp(s.fmul(lin_fill[0], shade_m), s.float(0.0), s.float(1.0)))
    s.store(fill_g_v, s.nclamp(s.fmul(lin_fill[1], shade_m), s.float(0.0), s.float(1.0)))
    s.store(fill_b_v, s.nclamp(s.fmul(lin_fill[2], shade_m), s.float(0.0), s.float(1.0)))
    s.end_if()
    s.end_if()

    var fl_r = s.load_f(fill_r_v)
    var fl_g = s.load_f(fill_g_v)
    var fl_b = s.load_f(fill_b_v)
    var fl_a = s.load_f(fill_a_v)
    s.begin_if(has_border)
    var cov_in = s.nclamp(s.fsub(s.float(0.5), s.fadd(d_s, param1)), s.float(0.0), s.float(1.0))
    var fill_a = s.fmul(fl_a, cov_in)
    var fill_oma = s.fsub(s.float(1.0), fill_a)
    s.store(acc_r, s.fma(s.load_f(acc_r), fill_oma, s.fmul(fl_r, fill_a)))
    s.store(acc_g, s.fma(s.load_f(acc_g), fill_oma, s.fmul(fl_g, fill_a)))
    s.store(acc_b, s.fma(s.load_f(acc_b), fill_oma, s.fmul(fl_b, fill_a)))
    s.store(acc_a, s.fma(s.load_f(acc_a), fill_oma, fill_a))
    s.store(sr_v, lin_sec[0])
    s.store(sg_v, lin_sec[1])
    s.store(sb_v, lin_sec[2])
    s.store(sa_v, sec_rgba[3])
    s.store(cov_v, s.nmax(s.float(0.0), s.fsub(cov_outer, cov_in)))
    s.begin_else()
    s.store(sr_v, fl_r)
    s.store(sg_v, fl_g)
    s.store(sb_v, fl_b)
    s.store(sa_v, fl_a)
    s.store(cov_v, cov_outer)
    s.end_if()

    # 1px top specular bevel highlight parity (`UI_FLAG_TOP_BEVEL`)
    s.begin_if(s.logical_and(has_top_bevel_f, s.fgt(cov_outer, s.float(0.001))))
    var bev_y = s.nclamp(s.fsub(s.float(1.5), s.fabs(s.fsub(fgy, s.fadd(y0, s.float(1.0))))), s.float(0.0), s.float(1.0))
    var bev_a = s.fmul(s.fmul(bev_y, cov_outer), s.float(0.18))
    var bev_oma = s.fsub(s.float(1.0), bev_a)
    s.store(acc_r, s.fma(s.load_f(acc_r), bev_oma, bev_a))
    s.store(acc_g, s.fma(s.load_f(acc_g), bev_oma, bev_a))
    s.store(acc_b, s.fma(s.load_f(acc_b), bev_oma, bev_a))
    s.store(acc_a, s.fma(s.load_f(acc_a), bev_oma, bev_a))
    s.end_if()
    s.begin_else()
    var u0 = s.load_float(b_post, s.iadd(pb, s.uint(4)))
    var v0 = s.load_float(b_post, s.iadd(pb, s.uint(5)))
    var u1 = s.load_float(b_post, s.iadd(pb, s.uint(6)))
    var v1 = s.load_float(b_post, s.iadd(pb, s.uint(7)))
    s.begin_if(s.ieq(kind, s.uint(PRIM_LINE)))
    var uv_is_default = s.logical_and(
        s.logical_and(s.flt(s.fabs(u0), s.float(1e-5)), s.flt(s.fabs(v0), s.float(1e-5))),
        s.logical_and(s.flt(s.fabs(s.fsub(u1, s.float(1.0))), s.float(1e-5)), s.flt(s.fabs(s.fsub(v1, s.float(1.0))), s.float(1e-5))),
    )
    var lax = s.select_f(uv_is_default, x0, u0)
    var lay = s.select_f(uv_is_default, y0, v0)
    var lbx = s.select_f(uv_is_default, x1, u1)
    var lby = s.select_f(uv_is_default, y1, v1)
    var dl = _emit_seg_dist(s, fgx, fgy, lax, lay, lbx, lby)
    var half_t = s.nmax(param0, s.float(0.5))
    s.store(cov_v, s.nclamp(s.fsub(s.float(0.5), s.fsub(dl, half_t)), s.float(0.0), s.float(1.0)))
    s.begin_else()
    s.begin_if(s.ieq(kind, s.uint(PRIM_ARC)))
    var arc_cx = u0
    var arc_cy = v0
    var arc_start_raw = u1
    var arc_sweep = v1
    var arc_r = s.nmax(s.float(0.5), param0)
    var arc_half = s.fmul(s.nmax(s.float(0.5), param1), s.float(0.5))
    var adx = s.fsub(fgx, arc_cx)
    var ady = s.fsub(fgy, arc_cy)
    var dist_c = s.fsqrt(s.fma(adx, adx, s.fmul(ady, ady)))
    var d_arc_ring = s.fsub(s.fabs(s.fsub(dist_c, arc_r)), arc_half)
    var has_arc_track = s.logical_and(
        s.ine(s.bit_and(flags, s.uint(UI_FLAG_BORDER)), s.uint(0)),
        s.fgt(sec_rgba[3], s.float(0.001)),
    )
    s.begin_if(has_arc_track)
    var cov_tr = s.nclamp(s.fsub(s.float(0.5), d_arc_ring), s.float(0.0), s.float(1.0))
    var tr_a = s.fmul(sec_rgba[3], cov_tr)
    var tr_oma = s.fsub(s.float(1.0), tr_a)
    s.store(acc_r, s.fma(s.load_f(acc_r), tr_oma, s.fmul(lin_sec[0], tr_a)))
    s.store(acc_g, s.fma(s.load_f(acc_g), tr_oma, s.fmul(lin_sec[1], tr_a)))
    s.store(acc_b, s.fma(s.load_f(acc_b), tr_oma, s.fmul(lin_sec[2], tr_a)))
    s.store(acc_a, s.fma(s.load_f(acc_a), tr_oma, tr_a))
    s.end_if()
    var sw_abs = s.fabs(arc_sweep)
    s.begin_if(s.fgt(sw_abs, s.float(1e-4)))
    var has_arc_spin = s.ine(s.bit_and(flags, s.uint(UI_FLAG_DASHED_FLOW)), s.uint(0))
    var eff_start = s.fadd(arc_start_raw, s.select_f(has_arc_spin, s.fmul(ui_time_sec, s.float(3.0)), s.float(0.0)))
    var d_arc = s.fvar(d_arc_ring)
    s.begin_if(s.flt(sw_abs, s.float(6.27)))
    var st_ang = s.select_f(s.fge(arc_sweep, s.float(0.0)), eff_start, s.fadd(eff_start, arc_sweep))
    var ang = s.fatan2(ady, adx)
    var two_pi = s.float(6.2831853)
    var rel_raw = s.fsub(ang, st_ang)
    var rel = s.fsub(rel_raw, s.fmul(two_pi, s.ffloor(s.fdiv(rel_raw, two_pi))))
    var sx0 = s.fma(arc_r, s.fcos(st_ang), arc_cx)
    var sy0 = s.fma(arc_r, s.fsin(st_ang), arc_cy)
    var end_ang = s.fadd(st_ang, sw_abs)
    var sx1 = s.fma(arc_r, s.fcos(end_ang), arc_cx)
    var sy1 = s.fma(arc_r, s.fsin(end_ang), arc_cy)
    var d0x = s.fsub(fgx, sx0)
    var d0y = s.fsub(fgy, sy0)
    var d1x = s.fsub(fgx, sx1)
    var d1y = s.fsub(fgy, sy1)
    var dc0 = s.fsqrt(s.fma(d0x, d0x, s.fmul(d0y, d0y)))
    var dc1 = s.fsqrt(s.fma(d1x, d1x, s.fmul(d1y, d1y)))
    var d_cap = s.fsub(s.nmin(dc0, dc1), arc_half)
    s.store(d_arc, s.select_f(s.fle(rel, sw_abs), d_arc_ring, d_cap))
    s.end_if()
    s.store(cov_v, s.nclamp(s.fsub(s.float(0.5), s.load_f(d_arc)), s.float(0.0), s.float(1.0)))
    s.end_if()
    s.begin_else()
    s.begin_if(s.ieq(kind, s.uint(PRIM_GLASS_LENS)))
    # Dedicated `PRIM_GLASS_LENS` (`kind == 9`) shading: rounded-box SDF + `UI_FLAG_GLASS_SMIN` droplet merge + Fresnel rim + specular bevel
    var gl_hw = s.fmul(s.nmax(s.float(0.5), s.fsub(x1, x0)), s.float(0.5))
    var gl_hh = s.fmul(s.nmax(s.float(0.5), s.fsub(y1, y0)), s.float(0.5))
    var gl_cx = s.fadd(x0, gl_hw)
    var gl_cy = s.fadd(y0, gl_hh)
    var gl_r = s.nclamp(param0, s.float(0.0), s.nmin(gl_hw, gl_hh))
    var gl_d_v = s.fvar(_emit_rounded_box_sdf(s, fgx, fgy, gl_cx, gl_cy, gl_hw, gl_hh, gl_r))
    var gl_dx_v = s.fvar(_emit_rounded_box_sdf(s, s.fadd(fgx, s.float(1.0)), fgy, gl_cx, gl_cy, gl_hw, gl_hh, gl_r))
    var gl_dy_v = s.fvar(_emit_rounded_box_sdf(s, fgx, s.fadd(fgy, s.float(1.0)), gl_cx, gl_cy, gl_hw, gl_hh, gl_r))
    var gl_smin_def = s.uvar(s.uint(0))
    var gl_has_smin = s.logical_and(
        s.ine(s.bit_and(flags, s.uint(UI_FLAG_GLASS_SMIN)), s.uint(0)),
        s.fgt(v1, s.float(0.01)),
    )
    s.begin_if(gl_has_smin)
    var gl_k = s.nclamp(v1, s.float(1.0), s.float(64.0))
    var gj_v = s.uvar(s.uint(0))
    s.begin_loop()
    var gj = s.load_u(gj_v)
    s.break_if(s.uge(gj, prim_cnt))
    s.begin_if(s.ine(gj, i))
    var g_pb = s.iadd(prims_off, s.imul(gj, s.uint(16)))
    var g_hdr = s.load_word(b_post, s.iadd(g_pb, s.uint(15)))
    s.begin_if(
        s.logical_and(
            s.ieq(s.bit_and(g_hdr, s.uint(0xF)), s.uint(PRIM_GLASS_LENS)),
            s.ine(s.bit_and(s.shr(g_hdr, s.uint(16)), s.uint(UI_FLAG_GLASS_SMIN)), s.uint(0)),
        )
    )
    var gox0 = s.load_float(b_post, g_pb)
    var goy0 = s.load_float(b_post, s.iadd(g_pb, s.uint(1)))
    var gox1 = s.load_float(b_post, s.iadd(g_pb, s.uint(2)))
    var goy1 = s.load_float(b_post, s.iadd(g_pb, s.uint(3)))
    var gok = s.nmax(gl_k, s.nclamp(s.load_float(b_post, s.iadd(g_pb, s.uint(7))), s.float(1.0), s.float(64.0)))
    var gowh = s.fmul(s.nmax(s.float(0.5), s.fsub(gox1, gox0)), s.float(0.5))
    var gohh = s.fmul(s.nmax(s.float(0.5), s.fsub(goy1, goy0)), s.float(0.5))
    var gocx = s.fadd(gox0, gowh)
    var gocy = s.fadd(goy0, gohh)
    var gor = s.nclamp(s.load_float(b_post, s.iadd(g_pb, s.uint(12))), s.float(0.0), s.nmin(gowh, gohh))
    var g_in = s.logical_and(
        s.logical_and(s.fge(fgx, s.fsub(s.nmin(gox0, gox1), gok)), s.fge(s.fadd(s.nmax(gox0, gox1), gok), fgx)),
        s.logical_and(s.fge(fgy, s.fsub(s.nmin(goy0, goy1), gok)), s.fge(s.fadd(s.nmax(goy0, goy1), gok), fgy)),
    )
    s.begin_if(s.logical_and(s.ult(i, gj), g_in))
    s.store(gl_smin_def, s.uint(1))
    s.end_if()
    s.store(gl_d_v, _emit_poly_smin(s, s.load_f(gl_d_v), _emit_rounded_box_sdf(s, fgx, fgy, gocx, gocy, gowh, gohh, gor), gok))
    s.store(gl_dx_v, _emit_poly_smin(s, s.load_f(gl_dx_v), _emit_rounded_box_sdf(s, s.fadd(fgx, s.float(1.0)), fgy, gocx, gocy, gowh, gohh, gor), gok))
    s.store(gl_dy_v, _emit_poly_smin(s, s.load_f(gl_dy_v), _emit_rounded_box_sdf(s, fgx, s.fadd(fgy, s.float(1.0)), gocx, gocy, gowh, gohh, gor), gok))
    s.end_if()
    s.end_if()
    s.store(gj_v, s.iadd(gj, s.uint(1)))
    s.end_loop()
    s.end_if()

    s.begin_if(s.ieq(s.load_u(gl_smin_def), s.uint(0)))
    var gl_d = s.load_f(gl_d_v)
    var gl_cov = s.nclamp(s.fsub(s.float(0.5), gl_d), s.float(0.0), s.float(1.0))
    var gl_bev = s.nmax(s.float(1.5), param1)
    var gl_et = s.nclamp(s.fdiv(s.fneg(gl_d), gl_bev), s.float(0.0), s.float(1.0))
    var gl_sin = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(gl_et, gl_et))))
    var gl_om = s.fsub(s.float(1.0), s.nmax(s.float(0.05), gl_et))
    var gl_om2 = s.fmul(gl_om, gl_om)
    var gl_fres = s.nclamp(s.fmul(s.fma(s.float(0.96), s.fmul(s.fmul(gl_om2, gl_om2), gl_om), s.float(0.04)), s.nclamp(param2, s.float(0.0), s.float(2.0))), s.float(0.0), s.float(1.0))
    var gl_rim = s.nclamp(s.fsub(s.float(1.5), s.fabs(s.fadd(gl_d, s.float(0.75)))), s.float(0.0), s.float(1.0))
    var gl_qx = s.fsub(fgx, gl_cx)
    var gl_qy = s.fsub(fgy, gl_cy)
    var gl_ex = s.nmax(s.float(0.0), s.fsub(gl_hw, gl_r))
    var gl_ey = s.nmax(s.float(0.0), s.fsub(gl_hh, gl_r))
    var gl_vx_f = s.select_f(gl_has_smin, s.fsub(s.load_f(gl_dx_v), gl_d), s.fsub(gl_qx, s.nclamp(gl_qx, s.fneg(gl_ex), gl_ex)))
    var gl_vy_f = s.select_f(gl_has_smin, s.fsub(s.load_f(gl_dy_v), gl_d), s.fsub(gl_qy, s.nclamp(gl_qy, s.fneg(gl_ey), gl_ey)))
    var gl_vl = s.fsqrt(s.fadd(s.fma(gl_vx_f, gl_vx_f, s.fmul(gl_vy_f, gl_vy_f)), s.float(1e-4)))
    var gl_nx_f = s.fdiv(gl_vx_f, gl_vl)
    var gl_ny_f = s.fdiv(gl_vy_f, gl_vl)
    var gl_sp = s.fmul(s.nmax(s.float(0.0), s.fma(gl_nx_f, s.float(-0.55), s.fmul(gl_ny_f, s.float(-0.83)))), s.fmul(gl_sin, s.float(0.35)))
    s.begin_if(s.logical_and(s.ine(glass_mip_off_f, s.uint(0)), s.fgt(gl_cov, s.float(0.001))))
    var gl_ior_f = s.nclamp(u0, s.float(1.0), s.float(2.5))
    var gl_disp_f = s.select_f(
        s.ine(s.bit_and(flags, s.uint(UI_FLAG_GLASS_DISPERSION)), s.uint(0)),
        s.nclamp(v0, s.float(0.0), s.float(0.5)),
        s.float(0.0),
    )
    var gl_rmag_f = s.fmul(s.fmul(s.fsub(gl_ior_f, s.float(1.0)), gl_bev), s.fmul(gl_sin, s.float(0.55)))
    var gl_dxg_f = s.fmul(gl_nx_f, gl_rmag_f)
    var gl_dyg_f = s.fmul(gl_ny_f, gl_rmag_f)
    var gl_dp_f = s.fadd(s.float(1.0), gl_disp_f)
    var gl_dm_f = s.nmax(s.float(0.5), s.fsub(s.float(1.0), gl_disp_f))
    var gl_kr = _emit_sample_kawase_bilinear(
        s, b_post, glass_mip_off_f, kw_w_f, kw_h_f,
        s.fmul(s.fsub(fgx, s.fmul(gl_dxg_f, gl_dp_f)), s.float(0.5)),
        s.fmul(s.fsub(fgy, s.fmul(gl_dyg_f, gl_dp_f)), s.float(0.5)),
    )[0]
    var gl_kg = _emit_sample_kawase_bilinear(
        s, b_post, glass_mip_off_f, kw_w_f, kw_h_f,
        s.fmul(s.fsub(fgx, gl_dxg_f), s.float(0.5)),
        s.fmul(s.fsub(fgy, gl_dyg_f), s.float(0.5)),
    )[1]
    var gl_kb = _emit_sample_kawase_bilinear(
        s, b_post, glass_mip_off_f, kw_w_f, kw_h_f,
        s.fmul(s.fsub(fgx, s.fmul(gl_dxg_f, gl_dm_f)), s.float(0.5)),
        s.fmul(s.fsub(fgy, s.fmul(gl_dyg_f, gl_dm_f)), s.float(0.5)),
    )[2]
    var gl_klr = s.select_f(is_hdr10_rt, gl_kr, _emit_srgb_eotf(s, gl_kr))
    var gl_klg = s.select_f(is_hdr10_rt, gl_kg, _emit_srgb_eotf(s, gl_kg))
    var gl_klb = s.select_f(is_hdr10_rt, gl_kb, _emit_srgb_eotf(s, gl_kb))
    var gl_koma = s.fsub(s.float(1.0), gl_cov)
    s.store(acc_r, s.fma(s.load_f(acc_r), gl_koma, s.fmul(gl_klr, gl_cov)))
    s.store(acc_g, s.fma(s.load_f(acc_g), gl_koma, s.fmul(gl_klg, gl_cov)))
    s.store(acc_b, s.fma(s.load_f(acc_b), gl_koma, s.fmul(gl_klb, gl_cov)))
    s.store(acc_a, s.fma(s.load_f(acc_a), gl_koma, gl_cov))
    s.end_if()
    var gl_body_a = s.fmul(rgba[3], gl_cov)
    var gl_body_oma = s.fsub(s.float(1.0), gl_body_a)
    s.store(acc_r, s.fma(s.load_f(acc_r), gl_body_oma, s.fmul(lin_fill[0], gl_body_a)))
    s.store(acc_g, s.fma(s.load_f(acc_g), gl_body_oma, s.fmul(lin_fill[1], gl_body_a)))
    s.store(acc_b, s.fma(s.load_f(acc_b), gl_body_oma, s.fmul(lin_fill[2], gl_body_a)))
    s.store(acc_a, s.fma(s.load_f(acc_a), gl_body_oma, gl_body_a))
    var gl_rim_w = s.nclamp(s.fma(gl_fres, s.float(0.65), s.fmul(gl_rim, s.float(0.45))), s.float(0.0), s.float(1.0))
    s.store(sr_v, s.nclamp(s.fadd(lin_sec[0], gl_sp), s.float(0.0), s.float(1.0)))
    s.store(sg_v, s.nclamp(s.fadd(lin_sec[1], gl_sp), s.float(0.0), s.float(1.0)))
    s.store(sb_v, s.nclamp(s.fadd(lin_sec[2], gl_sp), s.float(0.0), s.float(1.0)))
    s.store(sa_v, s.nclamp(s.fadd(s.fmul(sec_rgba[3], gl_rim_w), gl_sp), s.float(0.0), s.float(1.0)))
    s.store(cov_v, gl_cov)
    s.end_if()
    s.begin_else()
    var tu = s.nclamp(s.fadd(u0, s.fmul(s.fdiv(s.fsub(fgx, x0), s.nmax(s.float(0.5), s.fsub(x1, x0))), s.fsub(u1, u0))), s.float(0.0), s.float(1.0))
    var tv = s.nclamp(s.fadd(v0, s.fmul(s.fdiv(s.fsub(fgy, y0), s.nmax(s.float(0.5), s.fsub(y1, y0))), s.fsub(v1, v0))), s.float(0.0), s.float(1.0))
    var ts = s.sample_bindless_lod(bindless_arr, tex_slot, s.vec2(tu, tv), s.float(0.0))
    s.begin_if(s.ieq(kind, s.uint(PRIM_GLYPH)))
    var dist_g = s.extract_f(ts, 0)
    var glyph_sd = s.fmul(s.fsub(dist_g, s.float(0.5)), _glyph_distance_scale(s, param0))
    s.store(cov_v, s.nclamp(s.fadd(glyph_sd, s.float(0.5)), s.float(0), s.float(1)))
    s.begin_else()
    var q_hw = s.fmul(s.nmax(s.float(0.5), s.fsub(x1, x0)), s.float(0.5))
    var q_hh = s.fmul(s.nmax(s.float(0.5), s.fsub(y1, y0)), s.float(0.5))
    var q_rad = s.select_f(s.ieq(kind, s.uint(PRIM_IMAGE)), param0, s.float(0.0))
    var d_q = _emit_rounded_box_sdf(s, fgx, fgy, s.fadd(x0, q_hw), s.fadd(y0, q_hh), q_hw, q_hh, q_rad)
    var is_lin_tex = s.ine(s.bit_and(flags, s.uint(UI_FLAG_LINEAR_TEX)), s.uint(0))
    var tr_lin = s.select_f(is_lin_tex, s.extract_f(ts, 0), _emit_srgb_eotf(s, s.extract_f(ts, 0)))
    var tg_lin = s.select_f(is_lin_tex, s.extract_f(ts, 1), _emit_srgb_eotf(s, s.extract_f(ts, 1)))
    var tb_lin = s.select_f(is_lin_tex, s.extract_f(ts, 2), _emit_srgb_eotf(s, s.extract_f(ts, 2)))
    s.store(sr_v, s.fmul(lin_fill[0], tr_lin))
    s.store(sg_v, s.fmul(lin_fill[1], tg_lin))
    s.store(sb_v, s.fmul(lin_fill[2], tb_lin))
    s.store(sa_v, s.fmul(rgba[3], s.extract_f(ts, 3)))
    s.store(cov_v, s.nclamp(s.fsub(s.float(0.5), d_q), s.float(0.0), s.float(1.0)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()
    var eff_a = s.fmul(s.load_f(sa_v), s.load_f(cov_v))
    var oma = s.fsub(s.float(1.0), eff_a)
    s.store(acc_r, s.fma(s.load_f(acc_r), oma, s.fmul(s.load_f(sr_v), eff_a)))
    s.store(acc_g, s.fma(s.load_f(acc_g), oma, s.fmul(s.load_f(sg_v), eff_a)))
    s.store(acc_b, s.fma(s.load_f(acc_b), oma, s.fmul(s.load_f(sb_v), eff_a)))
    s.store(acc_a, s.fma(s.load_f(acc_a), oma, eff_a))
    s.end_if()
    s.end_if()
    s.end_if()
    s.store(i_v, s.iadd(i, s.uint(1)))
    s.end_loop()

    # Un-premultiply linear UI color and encode to HDR10 ST.2084 PQ, scRGB FP16, sRGB RT, or UNORM sRGB!
    var fa = s.nclamp(s.load_f(acc_a), s.float(0.0), s.float(1.0))
    var inv_a = s.select_f(s.fgt(fa, s.float(1e-5)), s.fdiv(s.float(1.0), fa), s.float(0.0))
    var lr_o = s.nclamp(s.fmul(s.load_f(acc_r), inv_a), s.float(0.0), s.float(1.0))
    var lg_o = s.nclamp(s.fmul(s.load_f(acc_g), inv_a), s.float(0.0), s.float(1.0))
    var lb_o = s.nclamp(s.fmul(s.load_f(acc_b), inv_a), s.float(0.0), s.float(1.0))

    var fr_v = s.fvar(lr_o)
    var fg_v = s.fvar(lg_o)
    var fb_v = s.fvar(lb_o)
    var fa_v = s.fvar(fa)
    s.begin_if(is_hdr10_rt)
    var pw100_f = s.fdiv(pw_nits_f, s.float(100.0))
    s.begin_if(s.logical_and(has_hdr10_bg, s.fgt(fa, s.float(1e-5))))
    # Blend HDR10 UI in LINEAR Rec.2020 100-nit space over decoded scene BEFORE ST.2084 PQ encoding!
    var bg_raw = s.load_word(b_hist, s.iadd(out_ldr_off_f, s.iadd(s.imul(gy, out_w_f), gx)))
    var inv1023_f = s.float(1.0 / 1023.0)
    var bg_pqr = s.fmul(s.float_from_uint(s.bit_and(bg_raw, s.uint(0x3FF))), inv1023_f)
    var bg_pqg = s.fmul(s.float_from_uint(s.bit_and(s.shr(bg_raw, s.uint(10)), s.uint(0x3FF))), inv1023_f)
    var bg_pqb = s.fmul(s.float_from_uint(s.bit_and(s.shr(bg_raw, s.uint(20)), s.uint(0x3FF))), inv1023_f)
    var bg_r2020 = _emit_pq_eotf_100nits(s, bg_pqr)
    var bg_g2020 = _emit_pq_eotf_100nits(s, bg_pqg)
    var bg_b2020 = _emit_pq_eotf_100nits(s, bg_pqb)
    var ar_p = s.load_f(acc_r)
    var ag_p = s.load_f(acc_g)
    var ab_p = s.load_f(acc_b)
    var ui_r2020 = s.fmul(pw100_f, s.fma(ar_p, s.float(0.627404), s.fma(ag_p, s.float(0.329283), s.fmul(ab_p, s.float(0.043313)))))
    var ui_g2020 = s.fmul(pw100_f, s.fma(ar_p, s.float(0.069097), s.fma(ag_p, s.float(0.919540), s.fmul(ab_p, s.float(0.011362)))))
    var ui_b2020 = s.fmul(pw100_f, s.fma(ar_p, s.float(0.016391), s.fma(ag_p, s.float(0.088013), s.fmul(ab_p, s.float(0.895595)))))
    var om_fa = s.fsub(s.float(1.0), fa)
    s.store(fr_v, _emit_pq_oetf_100nits(s, s.fma(bg_r2020, om_fa, ui_r2020)))
    s.store(fg_v, _emit_pq_oetf_100nits(s, s.fma(bg_g2020, om_fa, ui_g2020)))
    s.store(fb_v, _emit_pq_oetf_100nits(s, s.fma(bg_b2020, om_fa, ui_b2020)))
    s.store(fa_v, s.float(1.0))
    s.begin_else()
    var r2020_f = s.fmul(pw100_f, s.fma(lr_o, s.float(0.627404), s.fma(lg_o, s.float(0.329283), s.fmul(lb_o, s.float(0.043313)))))
    var g2020_f = s.fmul(pw100_f, s.fma(lr_o, s.float(0.069097), s.fma(lg_o, s.float(0.919540), s.fmul(lb_o, s.float(0.011362)))))
    var b2020_f = s.fmul(pw100_f, s.fma(lr_o, s.float(0.016391), s.fma(lg_o, s.float(0.088013), s.fmul(lb_o, s.float(0.895595)))))
    s.store(fr_v, _emit_pq_oetf_100nits(s, r2020_f))
    s.store(fg_v, _emit_pq_oetf_100nits(s, g2020_f))
    s.store(fb_v, _emit_pq_oetf_100nits(s, b2020_f))
    s.end_if()
    s.begin_else()
    s.begin_if(is_scrgb_rt)
    var scrgb_pw_f = s.fdiv(pw_nits_f, s.float(80.0))
    s.store(fr_v, s.fmul(lr_o, scrgb_pw_f))
    s.store(fg_v, s.fmul(lg_o, scrgb_pw_f))
    s.store(fb_v, s.fmul(lb_o, scrgb_pw_f))
    s.begin_else()
    s.begin_if(s.logical_not(is_srgb_rt))
    s.store(fr_v, _emit_srgb_oetf(s, lr_o))
    s.store(fg_v, _emit_srgb_oetf(s, lg_o))
    s.store(fb_v, _emit_srgb_oetf(s, lb_o))
    s.end_if()
    s.end_if()
    s.end_if()
    emit(s.code, OP_STORE, out_col[1], s.vec4(s.load_f(fr_v), s.load_f(fg_v), s.load_f(fb_v), s.load_f(fa_v)))
    return s.finish()


def _emit_kawase_fetch_full_pixel(
    mut s: AaaSpirvModule,
    direct_swapchain: Bool,
    swap_img: Tuple[UInt32, UInt32],
    b_hist: UInt32,
    src_off: UInt32,
    src_w: UInt32,
    is_hdr10: UInt32,
    px: UInt32,
    py: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Decode one full-res tonemapped backdrop pixel into UI overlay working space."""
    var rr = s.fvar(s.float(0.0))
    var rg = s.fvar(s.float(0.0))
    var rb = s.fvar(s.float(0.0))
    if direct_swapchain:
        var v4 = s.image_read(swap_img, s.uvec2(px, py))
        var vx = s.extract_f(v4, 0)
        var vy = s.extract_f(v4, 1)
        var vz = s.extract_f(v4, 2)
        s.begin_if(is_hdr10)
        s.store(rr, _emit_pq_eotf_100nits(s, vx))
        s.store(rg, _emit_pq_eotf_100nits(s, vy))
        s.store(rb, _emit_pq_eotf_100nits(s, vz))
        s.begin_else()
        s.store(rr, vx)
        s.store(rg, vy)
        s.store(rb, vz)
        s.end_if()
    else:
        var raw = s.load_word(b_hist, s.iadd(src_off, s.iadd(s.imul(py, src_w), px)))
        s.begin_if(is_hdr10)
        var inv1023 = s.float(1.0 / 1023.0)
        s.store(rr, _emit_pq_eotf_100nits(s, s.fmul(s.float_from_uint(s.bit_and(raw, s.uint(0x3FF))), inv1023)))
        s.store(rg, _emit_pq_eotf_100nits(s, s.fmul(s.float_from_uint(s.bit_and(s.shr(raw, s.uint(10)), s.uint(0x3FF))), inv1023)))
        s.store(rb, _emit_pq_eotf_100nits(s, s.fmul(s.float_from_uint(s.bit_and(s.shr(raw, s.uint(20)), s.uint(0x3FF))), inv1023)))
        s.begin_else()
        var inv255 = s.float(1.0 / 255.0)
        s.store(rr, s.fmul(s.float_from_uint(s.bit_and(s.shr(raw, s.uint(16)), s.uint(0xFF))), inv255))
        s.store(rg, s.fmul(s.float_from_uint(s.bit_and(s.shr(raw, s.uint(8)), s.uint(0xFF))), inv255))
        s.store(rb, s.fmul(s.float_from_uint(s.bit_and(raw, s.uint(0xFF))), inv255))
        s.end_if()
    return (s.load_f(rr), s.load_f(rg), s.load_f(rb))


def _emit_kawase_fetch_mip_pixel(
    mut s: AaaSpirvModule,
    b_post: UInt32,
    src_off: UInt32,
    src_w: UInt32,
    px: UInt32,
    py: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    var base = s.iadd(src_off, s.imul(s.iadd(s.imul(py, src_w), px), s.uint(4)))
    return (
        s.load_float(b_post, base),
        s.load_float(b_post, s.iadd(base, s.uint(1))),
        s.load_float(b_post, s.iadd(base, s.uint(2))),
    )


def aaa_ui_glass_kawase_shader(
    direct_swapchain: Bool = False,
    swapchain_binding: Int = BIND_AAA_SWAPCHAIN_IMG,
) -> List[UInt32]:
    """2-Mip Half/Quarter-Res Dual-Kawase Compute Liquid Glass Backdrop Filter (`group = 8 x 8`).

    Push[0]=dst_w, Push[1]=dst_h, Push[2]=src_w, Push[3]=src_h,
    Push[4]=src_off (full-res `b_hist` word offset for stage 0, or `b_post` mip offset for stages 1/2),
    Push[5]=dst_off (`b_post` RGBA32F mip word offset),
    Push[6]=stage (0=full->half Dual-Kawase downsample, 1=half->quarter downsample, 2=quarter->half Dual-Kawase 8-tap upsample),
    Push[7]=disp_mode (1=HDR10 ST.2084 PQ decoded to linear Rec.2020 100-nit space before filtering).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_storage_image_without_format=direct_swapchain,
    )
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var swap_img = (UInt32(0), UInt32(0))
    if direct_swapchain:
        swap_img = s.storage_image_2d(swapchain_binding, format=IMAGE_FORMAT_UNKNOWN)

    var gx = s.invocation_axis(0)
    var gy = s.invocation_axis(1)
    var dst_w = s.push_word(0)
    var dst_h = s.push_word(1)
    var src_w = s.umax(s.uint(1), s.push_word(2))
    var src_h = s.umax(s.uint(1), s.push_word(3))
    var src_off = s.push_word(4)
    var dst_off = s.push_word(5)
    var stage = s.push_word(6)
    var disp_mode = s.push_word(7)
    s.return_if(s.logical_or(s.uge(gx, dst_w), s.uge(gy, dst_h)))

    var is_hdr10 = s.ieq(disp_mode, s.uint(1))
    var max_sx = s.isub(src_w, s.uint(1))
    var max_sy = s.isub(src_h, s.uint(1))
    var out_r = s.fvar(s.float(0.0))
    var out_g = s.fvar(s.float(0.0))
    var out_b = s.fvar(s.float(0.0))

    s.begin_if(s.ieq(stage, s.uint(0)))
    # Stage 0: Full -> Half-Res 5-tap Dual-Kawase downsample (center 0.5 + 4 diagonal corners 0.125)
    var cx0 = s.umin(max_sx, s.shl(gx, s.uint(1)))
    var cy0 = s.umin(max_sy, s.shl(gy, s.uint(1)))
    var lx0 = s.select_u(s.ine(cx0, s.uint(0)), s.isub(cx0, s.uint(1)), s.uint(0))
    var rx0 = s.umin(max_sx, s.iadd(cx0, s.uint(1)))
    var ty0 = s.select_u(s.ine(cy0, s.uint(0)), s.isub(cy0, s.uint(1)), s.uint(0))
    var by0 = s.umin(max_sy, s.iadd(cy0, s.uint(1)))
    var c0 = _emit_kawase_fetch_full_pixel(s, direct_swapchain, swap_img, b_hist, src_off, src_w, is_hdr10, cx0, cy0)
    var c1 = _emit_kawase_fetch_full_pixel(s, direct_swapchain, swap_img, b_hist, src_off, src_w, is_hdr10, lx0, ty0)
    var c2 = _emit_kawase_fetch_full_pixel(s, direct_swapchain, swap_img, b_hist, src_off, src_w, is_hdr10, rx0, ty0)
    var c3 = _emit_kawase_fetch_full_pixel(s, direct_swapchain, swap_img, b_hist, src_off, src_w, is_hdr10, lx0, by0)
    var c4 = _emit_kawase_fetch_full_pixel(s, direct_swapchain, swap_img, b_hist, src_off, src_w, is_hdr10, rx0, by0)
    s.store(out_r, s.fma(c0[0], s.float(0.5), s.fmul(s.fadd(s.fadd(c1[0], c2[0]), s.fadd(c3[0], c4[0])), s.float(0.125))))
    s.store(out_g, s.fma(c0[1], s.float(0.5), s.fmul(s.fadd(s.fadd(c1[1], c2[1]), s.fadd(c3[1], c4[1])), s.float(0.125))))
    s.store(out_b, s.fma(c0[2], s.float(0.5), s.fmul(s.fadd(s.fadd(c1[2], c2[2]), s.fadd(c3[2], c4[2])), s.float(0.125))))
    s.begin_else()
    s.begin_if(s.ieq(stage, s.uint(1)))
    # Stage 1: Half -> Quarter-Res 5-tap Dual-Kawase downsample
    var cx1 = s.umin(max_sx, s.shl(gx, s.uint(1)))
    var cy1 = s.umin(max_sy, s.shl(gy, s.uint(1)))
    var lx1 = s.select_u(s.ine(cx1, s.uint(0)), s.isub(cx1, s.uint(1)), s.uint(0))
    var rx1 = s.umin(max_sx, s.iadd(cx1, s.uint(1)))
    var ty1 = s.select_u(s.ine(cy1, s.uint(0)), s.isub(cy1, s.uint(1)), s.uint(0))
    var by1 = s.umin(max_sy, s.iadd(cy1, s.uint(1)))
    var d0 = _emit_kawase_fetch_mip_pixel(s, b_post, src_off, src_w, cx1, cy1)
    var d1 = _emit_kawase_fetch_mip_pixel(s, b_post, src_off, src_w, lx1, ty1)
    var d2 = _emit_kawase_fetch_mip_pixel(s, b_post, src_off, src_w, rx1, ty1)
    var d3 = _emit_kawase_fetch_mip_pixel(s, b_post, src_off, src_w, lx1, by1)
    var d4 = _emit_kawase_fetch_mip_pixel(s, b_post, src_off, src_w, rx1, by1)
    s.store(out_r, s.fma(d0[0], s.float(0.5), s.fmul(s.fadd(s.fadd(d1[0], d2[0]), s.fadd(d3[0], d4[0])), s.float(0.125))))
    s.store(out_g, s.fma(d0[1], s.float(0.5), s.fmul(s.fadd(s.fadd(d1[1], d2[1]), s.fadd(d3[1], d4[1])), s.float(0.125))))
    s.store(out_b, s.fma(d0[2], s.float(0.5), s.fmul(s.fadd(s.fadd(d1[2], d2[2]), s.fadd(d3[2], d4[2])), s.float(0.125))))
    s.begin_else()
    # Stage 2: Quarter -> Half-Res 8-tap Dual-Kawase tent upsample (4 cardinal * 1/6 + 4 diagonal * 1/12)
    var ux = s.fmul(s.fadd(s.float_from_uint(gx), s.float(0.5)), s.float(0.5))
    var uy = s.fmul(s.fadd(s.float_from_uint(gy), s.float(0.5)), s.float(0.5))
    var u_l = _emit_sample_kawase_bilinear(s, b_post, src_off, src_w, src_h, s.fsub(ux, s.float(1.0)), uy)
    var u_r = _emit_sample_kawase_bilinear(s, b_post, src_off, src_w, src_h, s.fadd(ux, s.float(1.0)), uy)
    var u_t = _emit_sample_kawase_bilinear(s, b_post, src_off, src_w, src_h, ux, s.fsub(uy, s.float(1.0)))
    var u_b = _emit_sample_kawase_bilinear(s, b_post, src_off, src_w, src_h, ux, s.fadd(uy, s.float(1.0)))
    var u_tl = _emit_sample_kawase_bilinear(s, b_post, src_off, src_w, src_h, s.fsub(ux, s.float(0.5)), s.fsub(uy, s.float(0.5)))
    var u_tr = _emit_sample_kawase_bilinear(s, b_post, src_off, src_w, src_h, s.fadd(ux, s.float(0.5)), s.fsub(uy, s.float(0.5)))
    var u_bl = _emit_sample_kawase_bilinear(s, b_post, src_off, src_w, src_h, s.fsub(ux, s.float(0.5)), s.fadd(uy, s.float(0.5)))
    var u_br = _emit_sample_kawase_bilinear(s, b_post, src_off, src_w, src_h, s.fadd(ux, s.float(0.5)), s.fadd(uy, s.float(0.5)))
    var w_card = s.float(1.0 / 6.0)
    var w_diag = s.float(1.0 / 12.0)
    s.store(
        out_r,
        s.fma(
            s.fadd(s.fadd(u_l[0], u_r[0]), s.fadd(u_t[0], u_b[0])),
            w_card,
            s.fmul(s.fadd(s.fadd(u_tl[0], u_tr[0]), s.fadd(u_bl[0], u_br[0])), w_diag),
        ),
    )
    s.store(
        out_g,
        s.fma(
            s.fadd(s.fadd(u_l[1], u_r[1]), s.fadd(u_t[1], u_b[1])),
            w_card,
            s.fmul(s.fadd(s.fadd(u_tl[1], u_tr[1]), s.fadd(u_bl[1], u_br[1])), w_diag),
        ),
    )
    s.store(
        out_b,
        s.fma(
            s.fadd(s.fadd(u_l[2], u_r[2]), s.fadd(u_t[2], u_b[2])),
            w_card,
            s.fmul(s.fadd(s.fadd(u_tl[2], u_tr[2]), s.fadd(u_bl[2], u_br[2])), w_diag),
        ),
    )
    s.end_if()
    s.end_if()

    var dst_base = s.iadd(dst_off, s.imul(s.iadd(s.imul(gy, dst_w), gx), s.uint(4)))
    s.store_float(b_post, dst_base, s.load_f(out_r))
    s.store_float(b_post, s.iadd(dst_base, s.uint(1)), s.load_f(out_g))
    s.store_float(b_post, s.iadd(dst_base, s.uint(2)), s.load_f(out_b))
    s.store_float(b_post, s.iadd(dst_base, s.uint(3)), s.float(1.0))
    return s.finish()


def aaa_ui_glass_kawase_direct_shader(swapchain_binding: Int = BIND_AAA_SWAPCHAIN_IMG) -> List[UInt32]:
    """Direct-to-Swapchain 2-Mip Dual-Kawase Liquid Glass Backdrop Filter (`storage image2D`)."""
    return aaa_ui_glass_kawase_shader(direct_swapchain=True, swapchain_binding=swapchain_binding)
