"""Milestone 2 (`V13`): `16,384 x 16,384` Demand-Paged Virtual Shadow Maps (`VSM`) + `PCSS`.

Architecture:
  - Virtual Resolution: `16,384 x 16,384` (`128 x 128` virtual pages of `128 x 128` texels).
  - Physical Page Pool: `2,048 x 2,048` `VK_FORMAT_D32_SFLOAT` (`16 x 16 = 256` physical pages).
  - Static Page Caching: `VsmPageManager` caches clean virtual pages across frames so static
    architecture/terrain shadows cost `0` draw calls after frame 0, rasterizing only newly
    uncovered or dirty pages via `VK_KHR_dynamic_rendering` per-tile `renderArea`.
  - Contact-Hardening `PCSS`: 8-tap Vogel-disk blocker search + 12-tap variable-penumbra PCF.
"""
from std.math import abs, cos, floor, isfinite, isnan, max, min, sin, sqrt
from flint.core.math import Vec3
from flint.render.spirv import (
    AaaSpirvModule,
    DECORATION_NON_WRITABLE,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_DECORATE,
    OP_LOAD,
    OP_STORE,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    emit,
)
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS
from flint.render.aaa_visbuffer import (
    AAA_CAMERA_FAR_WORD, AAA_ORTHO_HEIGHT_WORD, emit_projection_scale,
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_DEPTH_TEX,
    BIND_AAA_DRAW_PAIRS,
    BIND_AAA_GLOBALS,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_MESHLETS,
    BIND_AAA_VERTICES,
    BIND_AAA_VSM_TABLE,
    emit_alpha_cutoff,
    emit_mat4_mul_point,
)

comptime VSM_VIRTUAL_PAGES_DIM: Int = 128         # 128 x 128 = 16,384 virtual pages
comptime VSM_VIRTUAL_PAGE_COUNT: Int = 16384
comptime VSM_PAGE_TEXELS: Int = 128               # 128 x 128 texels/page -> 16,384 x 16,384 virtual shadow map!
comptime VSM_VIRTUAL_RES: Int = 16384
comptime VSM_PHYS_TILES_DIM: Int = 32             # 32 x 32 = 1,024 physical pages
comptime VSM_PHYS_TILE_COUNT: Int = 1024
comptime VSM_PHYS_ATLAS_RES: Int = 4096           # 32 * 128 = 4096 x 4096 physical D32_SFLOAT image
comptime VSM_TABLE_WORDS: Int = 32768             # [0..16383] = page entries, [16384..32767] = request flags

comptime VSM_CASCADE_COUNT: Int = 4
comptime VSM_CASCADE_PAGES_DIM: Int = 64
comptime VSM_CASCADE_PAGE_COUNT: Int = 4096       # 64 x 64
comptime VSM_TOTAL_CLIPMAP_PAGES: Int = 16384     # 4 * 4096 = exactly VSM_VIRTUAL_PAGE_COUNT!

# Half-extents for the 4 concentric cascades (±16m, ±64m, ±256m, ±1024m):
comptime VSM_CASCADE_0_EXTENT: Float32 = 16.0     # Near fine detail (±16m)
comptime VSM_CASCADE_1_EXTENT: Float32 = 64.0     # Mid-range (±64m)
comptime VSM_CASCADE_2_EXTENT: Float32 = 256.0    # Far environment (±256m)
comptime VSM_CASCADE_3_EXTENT: Float32 = 1024.0   # Horizon / mountains (±1024m)

# `b_globals` word offsets for 4-Cascade VSM (`0..166` untouched; Cascade 0 stays at `56..71`):
comptime VSM_GLOBALS_CASCADE_FLAG_WORD: Int = 167
comptime VSM_GLOBALS_CASCADE_1_WORD: Int = 168    # 16 floats: [168..183]
comptime VSM_GLOBALS_CASCADE_2_WORD: Int = 184    # 16 floats: [184..199]
comptime VSM_GLOBALS_CASCADE_3_WORD: Int = 200    # 16 floats: [200..215]

# --- sota:shadow hook --- Area G `b_globals` words (in the 216..255 gap after the cascades; 236..243 is Area G's so
# other areas can take 216..235): 236 toroidal flag, 237..240 per-cascade toroidal slot offsets `ox | oy << 8`,
# 241..243 contact shadows (length m, thickness m, steps; 0 steps = off). See `sota_shadow_vsm.mojo`.
comptime SOTA_SHADOW_GLOBALS_TOROIDAL_WORD: Int = 236
comptime SOTA_SHADOW_GLOBALS_TOROIDAL_OFFSETS_WORD: Int = 237
comptime SOTA_SHADOW_GLOBALS_CONTACT_WORD: Int = 241
# r3 (taken from the shared 216..235 range): 234 flags (bit 0 coarse fallback: samplers use the finest *resident*
# cascade; bit 1 froxel fog requests its own pages; bit 2 soft fog taps; bit 3 parent pages are requested and the pool
# allocates coarse-first, only while it is oversubscribed),
# 235 fog shadow footprint scale (float, fog cascade = finest whose texel >= scale x froxel width).
comptime SOTA_SHADOW_GLOBALS_FLAGS_WORD: Int = 234
comptime SOTA_SHADOW_GLOBALS_FOG_WORD: Int = 235
comptime SOTA_SHADOW_FLAG_COARSE_FALLBACK: Int = 1
comptime SOTA_SHADOW_FLAG_FOG_REQUESTS: Int = 2
comptime SOTA_SHADOW_FLAG_FOG_SOFT: Int = 4
comptime SOTA_SHADOW_FLAG_PARENT_MARKS: Int = 8  # set only while the pool is oversubscribed (see SotaShadowState)
comptime SOTA_SHADOW_FLAG_TIGHT_MARKS: Int = 16  # neighbour pages only when the PCSS kernel reaches them


def emit_sota_shadow_neighbour_needs(
    mut s: AaaSpirvModule, b_globals: UInt32, casc: UInt32, lu: UInt32, lv: UInt32
) -> List[UInt32]:
    """Bools (left, right, up, down): does the PCSS kernel of a pixel at window coords (lu, lv) in cascade `casc` reach
    that neighbour page? v5 requests all four for every pixel. With the flag the kernel reach is
    max(search = clamp(sun radius, 0.00025, 0.012), filter <= 0.010) x 4^-cascade window uv (`emit_vsm_pcss_shadow`
    scales its filter cap by the cascade too while the flag is on), + 0.06 page for the normal offset and texel
    snapping. All true when flag bit 4 is off."""
    var on = emit_sota_shadow_flag(s, b_globals, SOTA_SHADOW_FLAG_TIGHT_MARKS)
    var sc = s.select_f(
        s.ieq(casc, s.uint(0)),
        s.float(1.0),
        s.select_f(s.ieq(casc, s.uint(1)), s.float(0.25), s.select_f(s.ieq(casc, s.uint(2)), s.float(0.0625), s.float(0.015625))),
    )
    var search = s.nclamp(s.load_float(b_globals, s.uint(51)), s.float(0.00025), s.float(0.012))
    var m = s.fma(s.fmul(s.nmax(search, s.float(0.010)), sc), s.float(64.0), s.float(0.06))
    var fx = s.fract(s.fmul(lu, s.float(64.0)))
    var fy = s.fract(s.fmul(lv, s.float(64.0)))
    var off = s.logical_not(on)
    var out = List[UInt32]()
    out.append(s.logical_or(off, s.flt(fx, m)))
    out.append(s.logical_or(off, s.fgt(fx, s.fsub(s.float(1.0), m))))
    out.append(s.logical_or(off, s.flt(fy, m)))
    out.append(s.logical_or(off, s.fgt(fy, s.fsub(s.float(1.0), m))))
    return out^


def emit_sota_shadow_flag(mut s: AaaSpirvModule, b_globals: UInt32, flag: Int) -> UInt32:
    """Bool SSA: Area G flag `flag` is set in `b_globals[234]`."""
    var w = s.load_word(b_globals, s.uint(UInt32(SOTA_SHADOW_GLOBALS_FLAGS_WORD)))
    return s.ine(s.bit_and(w, s.uint(UInt32(flag))), s.uint(0))


def emit_sota_shadow_page_slot(
    mut s: AaaSpirvModule, b_globals: UInt32, cascade: UInt32, lu: UInt32, lv: UInt32
) -> UInt32:
    """Table index (0..16383, toroidal slot) of the page holding cascade-local window coords (lu, lv) in [0, 1]."""
    var lx = s.umin(s.uint(63), s.saturate_uint(s.fmul(lu, s.float(64.0))))
    var ly = s.umin(s.uint(63), s.saturate_uint(s.fmul(lv, s.float(64.0))))
    var qx = s.imul(s.bit_and(cascade, s.uint(1)), s.uint(64))
    var qy = s.imul(s.shr(cascade, s.uint(1)), s.uint(64))
    var slot = emit_sota_shadow_toroidal_remap(s, b_globals, s.iadd(qx, lx), s.iadd(qy, ly))
    return s.iadd(s.imul(slot[1], s.uint(128)), slot[0])


def emit_sota_shadow_select_resident_cascade(
    mut s: AaaSpirvModule, b_globals: UInt32, b_vsm: UInt32, wx: UInt32, wy: UInt32, wz: UInt32, min_casc: UInt32 = 0
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    """`_emit_select_vsm_cascade` that skips cascades whose page at the point is not resident (pool oversubscribed,
    or a point no visible surface requested, e.g. fog) when the coarse fallback flag is on: the finest cascade that
    fits *and* is mapped wins; with none mapped (or the flag off) it is v5's finest fitting cascade.
    `min_casc` (SSA uint, 0 = none) prefers cascades at least that coarse (the fog's footprint-matched cascade)."""
    var r = emit_sota_shadow_select_resident_cascade_ex(s, b_globals, b_vsm, wx, wy, wz, min_casc)
    return (r[0], r[1], r[2], r[3], r[4], r[5], r[6])


@always_inline
def _vsm_mark_readonly_ssbo(mut s: AaaSpirvModule, buf_id: UInt32):
    """Emits `OpDecorate <buf_id> NonWritable` (24) so Blackwell routes read-only SSBOs via constant/RO cache."""
    emit(s.decorations, OP_DECORATE, buf_id, DECORATION_NON_WRITABLE)


def _emit_toroidal_slot_with_offset(
    mut s: AaaSpirvModule,
    tor_on: UInt32,
    tor_ox: UInt32,
    tor_oy: UInt32,
    vx: UInt32,
    vy: UInt32,
) -> Tuple[UInt32, UInt32]:
    """Applies pre-hoisted per-cascade toroidal offset `(tor_ox, tor_oy)` with ZERO `b_globals` loads."""
    var hx = s.bit_and(vx, s.uint(64))
    var hy = s.bit_and(vy, s.uint(64))
    var sx = s.bit_or(hx, s.bit_and(s.iadd(s.bit_and(vx, s.uint(63)), tor_ox), s.uint(63)))
    var sy = s.bit_or(hy, s.bit_and(s.iadd(s.bit_and(vy, s.uint(63)), tor_oy), s.uint(63)))
    return (s.select_u(tor_on, sx, vx), s.select_u(tor_on, sy, vy))


def emit_sota_shadow_select_resident_cascade_ex(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    b_vsm: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    min_casc: UInt32 = 0,
    nx: UInt32 = 0,
    ny: UInt32 = 0,
    nz: UInt32 = 0,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    """As `emit_sota_shadow_select_resident_cascade`, plus [7] = Bool: some cascade has a resident page at the point.
    Order: the finest resident cascade >= `min_casc`; else the coarsest resident one below it; else v5's finest
    fitting cascade >= `min_casc` (unmapped: reads lit).

    v37 Short-Circuit Optimization: tests Cascade 0 first and skips Cascades 1..3 completely when Cascade 0
    is accepted (>95% of pixels!), skips `b_vsm` page-table loads on non-fitting cascades or when coarse
    fallback is off, and optionally applies per-cascade normal bias `(nx, ny, nz)` inline so `emit_vsm_pcss_shadow`
    reuses `lclip` directly without a 5th `emit_mat4_mul_point`!"""
    var mats = List[UInt32]()
    mats.append(s.uint(56))
    mats.append(s.uint(UInt32(VSM_GLOBALS_CASCADE_1_WORD)))
    mats.append(s.uint(UInt32(VSM_GLOBALS_CASCADE_2_WORD)))
    mats.append(s.uint(UInt32(VSM_GLOBALS_CASCADE_3_WORD)))
    var biases = List[Float32]()
    biases.append(0.012)
    biases.append(0.036)
    biases.append(0.11)
    biases.append(0.35)
    var fb_on = emit_sota_shadow_flag(s, b_globals, SOTA_SHADOW_FLAG_COARSE_FALLBACK)
    var tor_on = s.ine(s.load_word(b_globals, s.uint(UInt32(SOTA_SHADOW_GLOBALS_TOROIDAL_WORD))), s.uint(0))

    var found_ok = s.uvar(s.uint(0))
    var found_fit = s.uvar(s.uint(0))
    var found_res = s.uvar(s.uint(0))

    var res_casc = s.uvar(s.uint(3))
    var res_mat = s.uvar(mats[3])
    var res_lcx = s.fvar(s.float(0.0))
    var res_lcy = s.fvar(s.float(0.0))
    var res_lcz = s.fvar(s.float(0.0))
    var res_nb = s.fvar(s.float(biases[3]))

    var fb_res_casc = s.uvar(s.uint(4))
    var fb_res_mat = s.uvar(mats[3])
    var fb_res_lcx = s.fvar(s.float(0.0))
    var fb_res_lcy = s.fvar(s.float(0.0))
    var fb_res_lcz = s.fvar(s.float(0.0))
    var fb_res_nb = s.fvar(s.float(biases[3]))

    var fb_fit_casc = s.uvar(s.uint(4))
    var fb_fit_mat = s.uvar(mats[3])
    var fb_fit_lcx = s.fvar(s.float(0.0))
    var fb_fit_lcy = s.fvar(s.float(0.0))
    var fb_fit_lcz = s.fvar(s.float(0.0))
    var fb_fit_nb = s.fvar(s.float(biases[3]))

    var apply_nbias = nx != 0
    for k in range(4):
        if k > 0:
            s.begin_if(s.ieq(s.load_u(found_ok), s.uint(0)))
        var px_k = wx
        var py_k = wy
        var pz_k = wz
        if apply_nbias:
            var b_k = s.float(biases[k])
            px_k = s.fma(nx, b_k, wx)
            py_k = s.fma(ny, b_k, wy)
            pz_k = s.fma(nz, b_k, wz)
        var lc = emit_mat4_mul_point(s, b_globals, mats[k], px_k, py_k, pz_k)
        var f_any = _emit_cascade_fits(s, lc, Float32(0.99) if k == 3 else Float32(0.95))
        var f = f_any
        if min_casc != 0:
            f = s.logical_and(f_any, s.uge(s.uint(UInt32(k)), min_casc))
        var mapped_v = s.uvar(s.uint(0))
        s.begin_if(s.logical_and(f_any, fb_on))
        var lu = s.fma(lc[0], s.float(0.5), s.float(0.5))
        var lv = s.fma(s.fneg(lc[1]), s.float(0.5), s.float(0.5))
        var lx_u = s.umin(s.uint(63), s.saturate_uint(s.fmul(lu, s.float(64.0))))
        var ly_u = s.umin(s.uint(63), s.saturate_uint(s.fmul(lv, s.float(64.0))))
        var qx_k = s.uint(UInt32((k & 1) * 64))
        var qy_k = s.uint(UInt32((k >> 1) * 64))
        var offw_k = s.load_word(b_globals, s.uint(UInt32(SOTA_SHADOW_GLOBALS_TOROIDAL_OFFSETS_WORD + k)))
        var tox_k = s.bit_and(offw_k, s.uint(63))
        var toy_k = s.bit_and(s.shr(offw_k, s.uint(8)), s.uint(63))
        var slot_k = _emit_toroidal_slot_with_offset(s, tor_on, tox_k, toy_k, s.iadd(qx_k, lx_u), s.iadd(qy_k, ly_u))
        var e = s.load_word(b_vsm, s.iadd(s.imul(slot_k[1], s.uint(128)), slot_k[0]))
        s.store(mapped_v, s.select_u(s.ine(s.bit_and(e, s.uint(0x10000)), s.uint(0)), s.uint(1), s.uint(0)))
        s.end_if()
        var mapped = s.ine(s.load_u(mapped_v), s.uint(0))
        var is_ok = s.logical_and(f, s.logical_or(s.logical_not(fb_on), mapped))
        var is_res = s.logical_and(fb_on, s.logical_and(f_any, mapped))

        s.begin_if(is_ok)
        s.store(found_ok, s.uint(1))
        s.store(res_casc, s.uint(UInt32(k)))
        s.store(res_mat, mats[k])
        s.store(res_lcx, lc[0])
        s.store(res_lcy, lc[1])
        s.store(res_lcz, lc[2])
        s.store(res_nb, s.float(biases[k]))
        s.begin_if(is_res)
        s.store(found_res, s.uint(1))
        s.end_if()
        s.begin_else()
        s.begin_if(is_res)
        s.store(found_res, s.uint(1))
        s.store(fb_res_casc, s.uint(UInt32(k)))
        s.store(fb_res_mat, mats[k])
        s.store(fb_res_lcx, lc[0])
        s.store(fb_res_lcy, lc[1])
        s.store(fb_res_lcz, lc[2])
        s.store(fb_res_nb, s.float(biases[k]))
        s.end_if()
        s.begin_if(s.logical_and(f, s.ieq(s.load_u(found_fit), s.uint(0))))
        s.store(found_fit, s.uint(1))
        s.store(fb_fit_casc, s.uint(UInt32(k)))
        s.store(fb_fit_mat, mats[k])
        s.store(fb_fit_lcx, lc[0])
        s.store(fb_fit_lcy, lc[1])
        s.store(fb_fit_lcz, lc[2])
        s.store(fb_fit_nb, s.float(biases[k]))
        s.end_if()
        if k == 3:
            s.begin_if(s.ieq(s.load_u(found_fit), s.uint(0)))
            s.store(fb_fit_casc, s.uint(3))
            s.store(fb_fit_mat, mats[3])
            s.store(fb_fit_lcx, lc[0])
            s.store(fb_fit_lcy, lc[1])
            s.store(fb_fit_lcz, lc[2])
            s.store(fb_fit_nb, s.float(biases[3]))
            s.end_if()
        s.end_if()
        if k > 0:
            s.end_if()

    s.begin_if(s.ieq(s.load_u(found_ok), s.uint(0)))
    var has_fb_res = s.ult(s.load_u(fb_res_casc), s.uint(4))
    s.store(res_casc, s.select_u(has_fb_res, s.load_u(fb_res_casc), s.load_u(fb_fit_casc)))
    s.store(res_mat, s.select_u(has_fb_res, s.load_u(fb_res_mat), s.load_u(fb_fit_mat)))
    s.store(res_lcx, s.select_f(has_fb_res, s.load_f(fb_res_lcx), s.load_f(fb_fit_lcx)))
    s.store(res_lcy, s.select_f(has_fb_res, s.load_f(fb_res_lcy), s.load_f(fb_fit_lcy)))
    s.store(res_lcz, s.select_f(has_fb_res, s.load_f(fb_res_lcz), s.load_f(fb_fit_lcz)))
    s.store(res_nb, s.select_f(has_fb_res, s.load_f(fb_res_nb), s.load_f(fb_fit_nb)))
    s.end_if()

    var any_res = s.ine(s.load_u(found_res), s.uint(0))
    var any_fit = s.logical_or(
        s.logical_or(s.ine(s.load_u(found_ok), s.uint(0)), s.ine(s.load_u(found_fit), s.uint(0))),
        any_res,
    )
    return (
        any_fit,
        s.load_u(res_casc),
        s.load_u(res_mat),
        s.load_f(res_lcx),
        s.load_f(res_lcy),
        s.load_f(res_lcz),
        s.load_f(res_nb),
        any_res,
    )


def emit_sota_shadow_mark_parents(
    mut s: AaaSpirvModule, b_globals: UInt32, b_vsm: UInt32, casc: UInt32, wx: UInt32, wy: UInt32, wz: UInt32
):
    """Coarse fallback marking (only while the pool is oversubscribed): also request the page under the point in every
    coarser cascade (a parent page covers 4 x 4 pages of the next finer cascade: ~7 % more requests, but coarse pages
    are the expensive ones to raster, +60 pages cost Forest ~75 ms) so a dropped fine page has a resident parent."""
    s.begin_if(emit_sota_shadow_flag(s, b_globals, SOTA_SHADOW_FLAG_PARENT_MARKS))
    for k in range(1, 4):
        s.begin_if(s.ult(casc, s.uint(UInt32(k))))
        var lc = emit_mat4_mul_point(s, b_globals, s.uint(UInt32(vsm_cascade_globals_word_offset(k))), wx, wy, wz)
        var lu = s.fma(lc[0], s.float(0.5), s.float(0.5))
        var lv = s.fma(s.fneg(lc[1]), s.float(0.5), s.float(0.5))
        var idx = emit_sota_shadow_page_slot(s, b_globals, s.uint(UInt32(k)), lu, lv)
        s.store_word(b_vsm, s.iadd(s.uint(16384), idx), s.uint(1))
        s.end_if()
    s.end_if()


def emit_sota_shadow_toroidal_remap(
    mut s: AaaSpirvModule, b_globals: UInt32, vx: UInt32, vy: UInt32
) -> Tuple[UInt32, UInt32]:
    """Table page (vx, vy) in 0..127 -> toroidal slot page when `b_globals[236] != 0` (cascade mode only):
    slot = (window-local page + cascade offset) mod 64 inside the cascade's quadrant."""
    var on = s.ine(s.load_word(b_globals, s.uint(UInt32(SOTA_SHADOW_GLOBALS_TOROIDAL_WORD))), s.uint(0))
    var hx = s.bit_and(vx, s.uint(64))
    var hy = s.bit_and(vy, s.uint(64))
    var c = s.iadd(s.shr(hx, s.uint(6)), s.shr(hy, s.uint(5)))
    var offw = s.load_word(b_globals, s.iadd(s.uint(UInt32(SOTA_SHADOW_GLOBALS_TOROIDAL_OFFSETS_WORD)), c))
    var sx = s.bit_or(hx, s.bit_and(s.iadd(s.bit_and(vx, s.uint(63)), s.bit_and(offw, s.uint(63))), s.uint(63)))
    var sy = s.bit_or(hy, s.bit_and(s.iadd(s.bit_and(vy, s.uint(63)), s.bit_and(s.shr(offw, s.uint(8)), s.uint(63))), s.uint(63)))
    return (s.select_u(on, sx, vx), s.select_u(on, sy, vy))
# --- end sota:shadow hook ---



@always_inline
def vsm_cascade_quadrant_origin(cascade: Int) -> Tuple[Int, Int]:
    """Returns `(quad_x, quad_y)` (`0` or `64`) for cascade `0..3` inside the `128x128` VSM Page Table."""
    var c = max(0, min(VSM_CASCADE_COUNT - 1, cascade))
    return ((c & 1) * VSM_CASCADE_PAGES_DIM, (c >> 1) * VSM_CASCADE_PAGES_DIM)


@always_inline
def vsm_cascade_from_virtual_page(vx: Int, vy: Int) -> Int:
    """Returns cascade `0..3` owning virtual page `(vx, vy)` in `0..127`."""
    var qx = 1 if vx >= VSM_CASCADE_PAGES_DIM else 0
    var qy = 1 if vy >= VSM_CASCADE_PAGES_DIM else 0
    return qy * 2 + qx


@always_inline
def vsm_cascade_globals_word_offset(cascade: Int) -> Int:
    """Returns the `b_globals` float/word offset of cascade `0..3`'s `light_view_proj` matrix."""
    if cascade <= 0:
        return 56
    if cascade == 1:
        return VSM_GLOBALS_CASCADE_1_WORD
    if cascade == 2:
        return VSM_GLOBALS_CASCADE_2_WORD
    return VSM_GLOBALS_CASCADE_3_WORD


def get_vsm_cascade_index(dist: Float32) -> Int:
    """Selects clipmap cascade 0..3 based on receiver distance from camera."""
    if isnan(dist):
        return 0
    if dist <= VSM_CASCADE_0_EXTENT:
        return 0
    elif dist <= VSM_CASCADE_1_EXTENT:
        return 1
    elif dist <= VSM_CASCADE_2_EXTENT:
        return 2
    return 3


def compute_toroidal_page_index(cascade: Int, vx: Int, vy: Int) -> Int:
    """Maps toroidal `(vx mod 64, vy mod 64)` into linear cascade slot `cascade * 4096 + ty * 64 + tx`."""
    var c = max(0, min(VSM_CASCADE_COUNT - 1, cascade))
    var tx = (vx % VSM_CASCADE_PAGES_DIM + VSM_CASCADE_PAGES_DIM) % VSM_CASCADE_PAGES_DIM
    var ty = (vy % VSM_CASCADE_PAGES_DIM + VSM_CASCADE_PAGES_DIM) % VSM_CASCADE_PAGES_DIM
    return c * VSM_CASCADE_PAGE_COUNT + ty * VSM_CASCADE_PAGES_DIM + tx


def compute_quadrant_page_index(cascade: Int, vx: Int, vy: Int) -> Int:
    """Maps toroidal `(vx mod 64, vy mod 64)` into cascade `cascade`'s `64x64` quadrant of the `128x128` VSM Page Table!"""
    var tx = (vx % VSM_CASCADE_PAGES_DIM + VSM_CASCADE_PAGES_DIM) % VSM_CASCADE_PAGES_DIM
    var ty = (vy % VSM_CASCADE_PAGES_DIM + VSM_CASCADE_PAGES_DIM) % VSM_CASCADE_PAGES_DIM
    var q = vsm_cascade_quadrant_origin(cascade)
    return (q[1] + ty) * VSM_VIRTUAL_PAGES_DIM + (q[0] + tx)



struct VsmPageAllocation(Copyable, Movable):
    var vx: Int
    var vy: Int
    var px: Int
    var py: Int

    def __init__(out self, vx: Int, vy: Int, px: Int, py: Int):
        self.vx = vx
        self.vy = vy
        self.px = px
        self.py = py


struct VsmPageManager(Movable):
    """Demand-paged `16k x 16k` Virtual Shadow Map allocator with cross-frame static tile caching."""
    var virtual_to_phys: List[Int]    # -1 if unmapped, else 0..255
    var virtual_valid: List[Bool]     # True if physical tile holds up-to-date depth
    var phys_to_virtual: List[Int]    # -1 if free, else 0..16383
    var phys_last_used: List[Int]
    var current_epoch: Int
    var cached_hits_last_frame: Int
    var newly_rendered_pages_last_frame: Int

    def __init__(out self):
        self.virtual_to_phys = List[Int](length=VSM_VIRTUAL_PAGE_COUNT, fill=-1)
        self.virtual_valid = List[Bool](length=VSM_VIRTUAL_PAGE_COUNT, fill=False)
        self.phys_to_virtual = List[Int](length=VSM_PHYS_TILE_COUNT, fill=-1)
        self.phys_last_used = List[Int](length=VSM_PHYS_TILE_COUNT, fill=0)
        self.current_epoch = 1
        self.cached_hits_last_frame = 0
        self.newly_rendered_pages_last_frame = 0

    def invalidate_all(mut self):
        for i in range(VSM_VIRTUAL_PAGE_COUNT):
            self.virtual_valid[i] = False

    def invalidate_cascade(mut self, cascade: Int):
        """Invalidates only cascade `cascade`'s `64x64` quadrant inside the `128x128` VSM Page Table."""
        var q = vsm_cascade_quadrant_origin(cascade)
        for ly in range(VSM_CASCADE_PAGES_DIM):
            var row = (q[1] + ly) * VSM_VIRTUAL_PAGES_DIM + q[0]
            for lx in range(VSM_CASCADE_PAGES_DIM):
                self.virtual_valid[row + lx] = False

    def invalidate_region(mut self, min_uv_x: Float32, min_uv_y: Float32, max_uv_x: Float32, max_uv_y: Float32):
        if isnan(min_uv_x) or isnan(min_uv_y) or isnan(max_uv_x) or isnan(max_uv_y):
            return
        var ux0 = max(Float32(0.0), min(Float32(1.0), min_uv_x))
        var uy0 = max(Float32(0.0), min(Float32(1.0), min_uv_y))
        var ux1 = max(Float32(0.0), min(Float32(1.0), max_uv_x))
        var uy1 = max(Float32(0.0), min(Float32(1.0), max_uv_y))
        if not (isfinite(ux0) and isfinite(uy0) and isfinite(ux1) and isfinite(uy1)):
            return
        var x0 = max(0, min(VSM_VIRTUAL_PAGES_DIM - 1, Int(ux0 * Float32(VSM_VIRTUAL_PAGES_DIM))))
        var y0 = max(0, min(VSM_VIRTUAL_PAGES_DIM - 1, Int(uy0 * Float32(VSM_VIRTUAL_PAGES_DIM))))
        var x1 = max(0, min(VSM_VIRTUAL_PAGES_DIM - 1, Int(ux1 * Float32(VSM_VIRTUAL_PAGES_DIM))))
        var y1 = max(0, min(VSM_VIRTUAL_PAGES_DIM - 1, Int(uy1 * Float32(VSM_VIRTUAL_PAGES_DIM))))
        for vy in range(y0, y1 + 1):
            for vx in range(x0, x1 + 1):
                self.virtual_valid[vy * VSM_VIRTUAL_PAGES_DIM + vx] = False

    def invalidate_world_aabb(
        mut self,
        world_min: Vec3,
        world_max: Vec3,
        cascade_matrices: List[List[Float32]],
        use_cascades: Bool,
        toroidal_offsets: List[Tuple[Int, Int]] = List[Tuple[Int, Int]](),
    ) -> Int:
        """Invalidates ONLY the VSM virtual pages overlapped by world-space `[world_min, world_max]`
        across active cascades (+1 page border for PCSS), applying toroidal cascade slot wrap
        `((lx + ox) & 63, (ly + oy) & 63)` when `toroidal_offsets` is supplied.
        Returns the number of virtual pages invalidated."""
        if len(cascade_matrices) == 0:
            self.invalidate_all()
            return VSM_VIRTUAL_PAGE_COUNT
        var n_casc = min(VSM_CASCADE_COUNT, len(cascade_matrices)) if use_cascades else 1
        var invalidated = 0
        for ci in range(n_casc):
            ref m = cascade_matrices[ci]
            if len(m) < 16:
                continue
            var min_u = Float32(1.0e9)
            var min_v = Float32(1.0e9)
            var max_u = Float32(-1.0e9)
            var max_v = Float32(-1.0e9)
            for bx in range(2):
                var px = world_min.x if bx == 0 else world_max.x
                for by in range(2):
                    var py = world_min.y if by == 0 else world_max.y
                    for bz in range(2):
                        var pz = world_min.z if bz == 0 else world_max.z
                        var cx = m[0] * px + m[4] * py + m[8] * pz + m[12]
                        var cy = m[1] * px + m[5] * py + m[9] * pz + m[13]
                        var cw = m[3] * px + m[7] * py + m[11] * pz + m[15]
                        var inv_w = Float32(1.0) / cw if abs(cw) > Float32(1.0e-6) else Float32(1.0)
                        var u = cx * inv_w * Float32(0.5) + Float32(0.5)
                        var v = -cy * inv_w * Float32(0.5) + Float32(0.5)
                        if u < min_u: min_u = u
                        if v < min_v: min_v = v
                        if u > max_u: max_u = u
                        if v > max_v: max_v = v
            if max_u < Float32(0.0) or min_u > Float32(1.0) or max_v < Float32(0.0) or min_v > Float32(1.0):
                continue
            var u0 = max(Float32(0.0), min(Float32(1.0), min_u))
            var v0 = max(Float32(0.0), min(Float32(1.0), min_v))
            var u1 = max(Float32(0.0), min(Float32(1.0), max_u))
            var v1 = max(Float32(0.0), min(Float32(1.0), max_v))
            if use_cascades:
                var q = vsm_cascade_quadrant_origin(ci)
                var ox = (toroidal_offsets[ci][0] & 63) if ci < len(toroidal_offsets) else 0
                var oy = (toroidal_offsets[ci][1] & 63) if ci < len(toroidal_offsets) else 0
                var lx0 = max(0, min(VSM_CASCADE_PAGES_DIM - 1, Int(u0 * Float32(VSM_CASCADE_PAGES_DIM)) - 1))
                var ly0 = max(0, min(VSM_CASCADE_PAGES_DIM - 1, Int(v0 * Float32(VSM_CASCADE_PAGES_DIM)) - 1))
                var lx1 = max(0, min(VSM_CASCADE_PAGES_DIM - 1, Int(u1 * Float32(VSM_CASCADE_PAGES_DIM)) + 1))
                var ly1 = max(0, min(VSM_CASCADE_PAGES_DIM - 1, Int(v1 * Float32(VSM_CASCADE_PAGES_DIM)) + 1))
                for ly in range(ly0, ly1 + 1):
                    var ty = (ly + oy) & 63
                    var row = (q[1] + ty) * VSM_VIRTUAL_PAGES_DIM + q[0]
                    for lx in range(lx0, lx1 + 1):
                        var tx = (lx + ox) & 63
                        if self.virtual_valid[row + tx]:
                            invalidated += 1
                        self.virtual_valid[row + tx] = False
            else:
                var x0 = max(0, min(VSM_VIRTUAL_PAGES_DIM - 1, Int(u0 * Float32(VSM_VIRTUAL_PAGES_DIM)) - 1))
                var y0 = max(0, min(VSM_VIRTUAL_PAGES_DIM - 1, Int(v0 * Float32(VSM_VIRTUAL_PAGES_DIM)) - 1))
                var x1 = max(0, min(VSM_VIRTUAL_PAGES_DIM - 1, Int(u1 * Float32(VSM_VIRTUAL_PAGES_DIM)) + 1))
                var y1 = max(0, min(VSM_VIRTUAL_PAGES_DIM - 1, Int(v1 * Float32(VSM_VIRTUAL_PAGES_DIM)) + 1))
                for vy in range(y0, y1 + 1):
                    for vx in range(x0, x1 + 1):
                        if self.virtual_valid[vy * VSM_VIRTUAL_PAGES_DIM + vx]:
                            invalidated += 1
                        self.virtual_valid[vy * VSM_VIRTUAL_PAGES_DIM + vx] = False
        return invalidated

    def process_requests(
        mut self,
        mut table_words: List[UInt32],
    ) -> List[VsmPageAllocation]:
        """Consumes GPU request flags in `table_words[16384..32767]`, preserves cached valid pages,
        and returns only the newly allocated / invalidated pages that need hardware depth rasterization!"""
        if len(table_words) < 2 * VSM_VIRTUAL_PAGE_COUNT:
            self.cached_hits_last_frame = 0
            self.newly_rendered_pages_last_frame = 0
            return List[VsmPageAllocation]()
        self.current_epoch += 1
        self.cached_hits_last_frame = 0
        var to_render = List[VsmPageAllocation]()
        # Once a scan finds no free / evictable tile, every tile has been touched this epoch and stays so for the
        # rest of this call, so later scans would fail too: skip them (identical output, O(1) per extra request
        # instead of O(VSM_PHYS_TILE_COUNT) when more pages are requested than the physical atlas holds).
        var phys_exhausted = False

        for v_idx in range(VSM_VIRTUAL_PAGE_COUNT):
            var req = table_words[VSM_VIRTUAL_PAGE_COUNT + v_idx]
            table_words[VSM_VIRTUAL_PAGE_COUNT + v_idx] = 0
            if req == 0:
                continue

            var vx = v_idx & 127
            var vy = v_idx >> 7
            var existing_p = self.virtual_to_phys[v_idx]
            if existing_p >= 0 and self.virtual_valid[v_idx]:
                self.phys_last_used[existing_p] = self.current_epoch
                self.cached_hits_last_frame += 1
                var px = existing_p & 31
                var py = existing_p >> 5
                table_words[v_idx] = UInt32(0x10000 | (py << 8) | px)
                continue

            var chosen_p = existing_p
            if chosen_p < 0:
                if phys_exhausted:
                    table_words[v_idx] = 0
                    continue
                # Find free physical tile or LRU tile not touched this frame
                var oldest_ep = self.current_epoch
                var best_slot = -1
                for pi in range(VSM_PHYS_TILE_COUNT):
                    if self.phys_to_virtual[pi] < 0:
                        best_slot = pi
                        break
                    if self.phys_last_used[pi] < oldest_ep:
                        oldest_ep = self.phys_last_used[pi]
                        best_slot = pi
                if best_slot < 0:
                    phys_exhausted = True
                    table_words[v_idx] = 0
                    continue
                chosen_p = best_slot
                var evicted_v = self.phys_to_virtual[chosen_p]
                if evicted_v >= 0:
                    self.virtual_to_phys[evicted_v] = -1
                    self.virtual_valid[evicted_v] = False
                    table_words[evicted_v] = 0
                self.phys_to_virtual[chosen_p] = v_idx
                self.virtual_to_phys[v_idx] = chosen_p

            self.virtual_valid[v_idx] = True
            self.phys_last_used[chosen_p] = self.current_epoch
            var px = chosen_p & 31
            var py = chosen_p >> 5
            table_words[v_idx] = UInt32(0x10000 | (py << 8) | px)
            to_render.append(VsmPageAllocation(vx, vy, px, py))

        self.newly_rendered_pages_last_frame = len(to_render)
        return to_render^


def make_ortho_directional_light_vp(
    light_dir_toward_sun: Vec3,
    scene_center: Vec3,
    ortho_half_extent: Float32,
    depth_half_range: Float32 = 120.0,
) -> List[Float32]:
    """Builds a column-major `[0..1]` Z orthographic `light_view_proj` matrix for `16k` VSM."""
    var fwd = (Vec3(0.0, 0.0, 0.0) - light_dir_toward_sun).normalized()  # light propagation direction
    var up_ref = Vec3(0.0, 0.0, 1.0) if abs(fwd.y) > Float32(0.92) else Vec3(0.0, 1.0, 0.0)
    var right = up_ref.cross(fwd).normalized()
    var up = fwd.cross(right).normalized()
    var eye = scene_center - fwd * depth_half_range

    var sx = Float32(1.0) / max(Float32(0.01), ortho_half_extent)
    var sy = Float32(1.0) / max(Float32(0.01), ortho_half_extent)
    var sz = Float32(1.0) / max(Float32(0.01), depth_half_range * Float32(2.0))

    var tx = -right.dot(eye) * sx
    var ty = -up.dot(eye) * sy
    var tz = -fwd.dot(eye) * sz

    var m = List[Float32](length=16, fill=0.0)
    # Column 0
    m[0] = right.x * sx; m[1] = up.x * sy; m[2] = fwd.x * sz; m[3] = Float32(0.0)
    # Column 1
    m[4] = right.y * sx; m[5] = up.y * sy; m[6] = fwd.y * sz; m[7] = Float32(0.0)
    # Column 2
    m[8] = right.z * sx; m[9] = up.z * sy; m[10] = fwd.z * sz; m[11] = Float32(0.0)
    # Column 3
    m[12] = tx;          m[13] = ty;       m[14] = tz;         m[15] = Float32(1.0)
    return m^


def compute_vsm_cascade_page_origins(
    light_dir_toward_sun: Vec3,
    camera_pos: Vec3,
    base_half_extent: Float32 = 16.0,
) -> List[Tuple[Int, Int]]:
    """Computes integer light-space page origins `(page_x, page_y)` for each of the 4 toroidal VSM cascades
    (`±16m, ±64m, ±256m, ±1024m`) so camera translation snaps cleanly to `128x128`-texel page boundaries!"""
    var origins = List[Tuple[Int, Int]](capacity=VSM_CASCADE_COUNT)
    if not (
        isfinite(light_dir_toward_sun.x)
        and isfinite(light_dir_toward_sun.y)
        and isfinite(light_dir_toward_sun.z)
        and isfinite(camera_pos.x)
        and isfinite(camera_pos.y)
        and isfinite(camera_pos.z)
        and isfinite(base_half_extent)
    ):
        for _ in range(VSM_CASCADE_COUNT):
            origins.append((0, 0))
        return origins^
    var fwd = (Vec3(0.0, 0.0, 0.0) - light_dir_toward_sun).normalized()
    var up_ref = Vec3(0.0, 0.0, 1.0) if abs(fwd.y) > Float32(0.92) else Vec3(0.0, 1.0, 0.0)
    var right = up_ref.cross(fwd).normalized()
    var up = fwd.cross(right).normalized()
    var cam_lx = Float64(right.x) * Float64(camera_pos.x) + Float64(right.y) * Float64(camera_pos.y) + Float64(right.z) * Float64(camera_pos.z)
    var cam_ly = Float64(up.x) * Float64(camera_pos.x) + Float64(up.y) * Float64(camera_pos.y) + Float64(up.z) * Float64(camera_pos.z)

    comptime VSM_PAGE_COORD_LIM: Float64 = 1.0e15
    for c in range(VSM_CASCADE_COUNT):
        var half_ext = max(1.0, Float64(base_half_extent)) * Float64(1 << (2 * c))
        var page_world = (2.0 * half_ext) / Float64(VSM_CASCADE_PAGES_DIM)
        var qx = floor(cam_lx / page_world + 0.5)
        var qy = floor(cam_ly / page_world + 0.5)
        var px = Int(max(-VSM_PAGE_COORD_LIM, min(VSM_PAGE_COORD_LIM, qx))) if isfinite(qx) else 0
        var py = Int(max(-VSM_PAGE_COORD_LIM, min(VSM_PAGE_COORD_LIM, qy))) if isfinite(qy) else 0
        origins.append((px, py))
    return origins^


def compute_vsm_cascade_matrices(
    light_dir_toward_sun: Vec3,
    camera_pos: Vec3,
    base_half_extent: Float32 = 16.0,
    min_depth_half_range: Float32 = 160.0,
) -> List[List[Float32]]:
    """Builds 4 concentric page-snapped column-major `[0..1]` Z orthographic `light_view_proj` matrices
    covering `±16m, ±64m, ±256m, ±1024m` (`base_half_extent * 4^c`) around `camera_pos`."""
    var fwd = (Vec3(0.0, 0.0, 0.0) - light_dir_toward_sun).normalized()
    var up_ref = Vec3(0.0, 0.0, 1.0) if abs(fwd.y) > Float32(0.92) else Vec3(0.0, 1.0, 0.0)
    var right = up_ref.cross(fwd).normalized()
    var up = fwd.cross(right).normalized()
    var cam_lx = right.dot(camera_pos)
    var cam_ly = up.dot(camera_pos)
    var cam_lz = fwd.dot(camera_pos)
    var snap_lz = floor(cam_lz / Float32(32.0) + Float32(0.5)) * Float32(32.0)

    var mats = List[List[Float32]](capacity=VSM_CASCADE_COUNT)
    for c in range(VSM_CASCADE_COUNT):
        var half_ext = max(Float32(1.0), base_half_extent) * Float32(1 << (2 * c))
        var page_world = (Float32(2.0) * half_ext) / Float32(VSM_CASCADE_PAGES_DIM)
        var snap_lx = floor(cam_lx / page_world + Float32(0.5)) * page_world
        var snap_ly = floor(cam_ly / page_world + Float32(0.5)) * page_world
        var snapped_center = right * snap_lx + up * snap_ly + fwd * snap_lz
        var depth_half = max(min_depth_half_range, half_ext * Float32(1.5))
        mats.append(make_ortho_directional_light_vp(light_dir_toward_sun, snapped_center, half_ext, depth_half))
    return mats^


def mark_toroidal_cascade_pages(
    mut vsm: VsmPageManager,
    mut table_words: List[UInt32],
    prev_origins: List[Tuple[Int, Int]],
    new_origins: List[Tuple[Int, Int]],
    active_radius_pages: Int = 2,
) -> Int:
    """Invalidates only newly scrolled toroidal ring strips on camera translation and marks active
    toroidal clipmap pages in `table_words[16384..32767]`, returning the number of marked pages."""
    if len(table_words) < VSM_TABLE_WORDS or len(new_origins) < VSM_CASCADE_COUNT:
        return 0
    var half_dim = VSM_CASCADE_PAGES_DIM // 2
    var has_prev = len(prev_origins) >= VSM_CASCADE_COUNT
    var marked = 0
    var rad = max(0, min(half_dim - 1, active_radius_pages))

    for c in range(VSM_CASCADE_COUNT):
        var nx = new_origins[c][0]
        var ny = new_origins[c][1]
        if has_prev:
            var ox = prev_origins[c][0]
            var oy = prev_origins[c][1]
            var dx = nx - ox
            var dy = ny - oy
            if abs(dx) >= VSM_CASCADE_PAGES_DIM or abs(dy) >= VSM_CASCADE_PAGES_DIM:
                vsm.invalidate_cascade(c)
            else:
                if dx > 0:
                    for gx in range(ox + half_dim, nx + half_dim):
                        for gy in range(ny - half_dim, ny + half_dim):
                            vsm.virtual_valid[compute_quadrant_page_index(c, gx, gy)] = False
                elif dx < 0:
                    for gx in range(nx - half_dim, ox - half_dim):
                        for gy in range(ny - half_dim, ny + half_dim):
                            vsm.virtual_valid[compute_quadrant_page_index(c, gx, gy)] = False
                if dy > 0:
                    for gy in range(oy + half_dim, ny + half_dim):
                        for gx in range(nx - half_dim, nx + half_dim):
                            vsm.virtual_valid[compute_quadrant_page_index(c, gx, gy)] = False
                elif dy < 0:
                    for gy in range(ny - half_dim, oy - half_dim):
                        for gx in range(nx - half_dim, nx + half_dim):
                            vsm.virtual_valid[compute_quadrant_page_index(c, gx, gy)] = False

        for oy_loc in range(-rad, rad + 1):
            for ox_loc in range(-rad, rad + 1):
                var t_idx = compute_quadrant_page_index(c, nx + ox_loc, ny + oy_loc)
                table_words[VSM_VIRTUAL_PAGE_COUNT + t_idx] = 1
                marked += 1

    return marked


def _emit_cascade_fits(
    mut s: AaaSpirvModule,
    lc: Tuple[UInt32, UInt32, UInt32, UInt32],
    xy_limit: Float32 = 0.95,
) -> UInt32:
    """Returns `Bool` SSA true iff orthographic light-clip point `lc` lies inside `[-xy_limit..+xy_limit]^2 x [0.001..0.999]`."""
    var in_xy = s.logical_and(
        s.flt(s.fabs(lc[0]), s.float(xy_limit)),
        s.flt(s.fabs(lc[1]), s.float(xy_limit)),
    )
    var in_z = s.logical_and(
        s.fgt(lc[2], s.float(0.001)),
        s.flt(lc[2], s.float(0.999)),
    )
    return s.logical_and(in_xy, in_z)


def _emit_select_vsm_cascade(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Projects `(wx, wy, wz)` across Cascades `0..3` (`±16m, ±64m, ±256m, ±1024m`) and selects the finest fitting cascade!
    v37 Cascade-0 Short-Circuit: evaluates Cascade 0 first and skips Cascades 1..3 completely on >95% of pixels!
    Returns `(valid_bool, casc_u32, mat_off_u32, lc_x, lc_y, lc_z, n_bias_f32)`.
    """
    var c0 = emit_mat4_mul_point(s, b_globals, s.uint(56), wx, wy, wz)
    var fit0 = _emit_cascade_fits(s, c0, 0.95)
    var any_fit_v = s.uvar(s.select_u(fit0, s.uint(1), s.uint(0)))
    var casc_v = s.uvar(s.uint(0))
    var mat_v = s.uvar(s.uint(56))
    var lcx_v = s.fvar(c0[0])
    var lcy_v = s.fvar(c0[1])
    var lcz_v = s.fvar(c0[2])
    var nb_v = s.fvar(s.float(0.012))

    s.begin_if(s.logical_not(fit0))
    var c1 = emit_mat4_mul_point(s, b_globals, s.uint(UInt32(VSM_GLOBALS_CASCADE_1_WORD)), wx, wy, wz)
    var fit1 = _emit_cascade_fits(s, c1, 0.95)
    s.begin_if(fit1)
    s.store(any_fit_v, s.uint(1))
    s.store(casc_v, s.uint(1))
    s.store(mat_v, s.uint(UInt32(VSM_GLOBALS_CASCADE_1_WORD)))
    s.store(lcx_v, c1[0])
    s.store(lcy_v, c1[1])
    s.store(lcz_v, c1[2])
    s.store(nb_v, s.float(0.036))
    s.begin_else()
    var c2 = emit_mat4_mul_point(s, b_globals, s.uint(UInt32(VSM_GLOBALS_CASCADE_2_WORD)), wx, wy, wz)
    var fit2 = _emit_cascade_fits(s, c2, 0.95)
    s.begin_if(fit2)
    s.store(any_fit_v, s.uint(1))
    s.store(casc_v, s.uint(2))
    s.store(mat_v, s.uint(UInt32(VSM_GLOBALS_CASCADE_2_WORD)))
    s.store(lcx_v, c2[0])
    s.store(lcy_v, c2[1])
    s.store(lcz_v, c2[2])
    s.store(nb_v, s.float(0.11))
    s.begin_else()
    var c3 = emit_mat4_mul_point(s, b_globals, s.uint(UInt32(VSM_GLOBALS_CASCADE_3_WORD)), wx, wy, wz)
    var fit3 = _emit_cascade_fits(s, c3, 0.99)
    s.store(any_fit_v, s.select_u(fit3, s.uint(1), s.uint(0)))
    s.store(casc_v, s.uint(3))
    s.store(mat_v, s.uint(UInt32(VSM_GLOBALS_CASCADE_3_WORD)))
    s.store(lcx_v, c3[0])
    s.store(lcy_v, c3[1])
    s.store(lcz_v, c3[2])
    s.store(nb_v, s.float(0.35))
    s.end_if()
    s.end_if()
    s.end_if()

    return (
        s.ine(s.load_u(any_fit_v), s.uint(0)),
        s.load_u(casc_v),
        s.load_u(mat_v),
        s.load_f(lcx_v),
        s.load_f(lcy_v),
        s.load_f(lcz_v),
        s.load_f(nb_v),
    )


def vsm_mark_pages_shader(enable_subgroups: Bool = True) -> List[UInt32]:
    """Compute Pass: Reads Reverse-Z screen depth (ZERO `vis_img` fetch — 3x less input bandwidth!),
    reconstructs world position, projects into `16,384 x 16,384` Virtual Shadow Map space with
    Cascade-0 short-circuit, and marks visible `(vx, vy)` pages (+1 quadrant-clamped border)
    using subgroup-uniform fast-path deduplication (`subgroup_broadcast_first` / `subgroup_elect`)
    + an O(1) 64-entry Workgroup LDS hash table for lossless page-ID deduplication.
    Push[0] = width, Push[1] = height.
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=enable_subgroups,
    )
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    _vsm_mark_readonly_ssbo(s, b_globals)
    var b_vsm = s.buffer(BIND_AAA_VSM_TABLE)
    var depth_samp = s.sampled_image_2d(BIND_AAA_DEPTH_TEX)
    var lds_dedup = s.workgroup_array_u32(64)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var lx = s.local_axis(0)
    var ly = s.local_axis(1)
    var ltid = s.iadd(s.imul(ly, s.uint(8)), lx)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var sentinel = s.uint(0xFFFFFFFF)

    # Phase 1: Uniform LDS hash-table clear across all 64 workgroup lanes
    s.store_workgroup_u32(lds_dedup[0], lds_dedup[1], ltid, sentinel)
    s.workgroup_barrier()

    var my_page = s.uvar(sentinel)
    var nb0_page = s.uvar(sentinel)
    var nb1_page = s.uvar(sentinel)
    var nb2_page = s.uvar(sentinel)
    var nb3_page = s.uvar(sentinel)

    var in_bounds_px = s.logical_and(s.ult(px, w_u), s.ult(py, h_u))
    s.begin_if(in_bounds_px)
    var coord = s.uvec2(px, py)
    # Gate sky purely on Reverse-Z `rev_z >= 1e-6` (eliminates 7.37 MB `vis_img` fetch = 3x less BW!)
    var rev_z = s.extract_f(s.texel_fetch_f2d(depth_samp, coord, s.uint(0)), 0)
    var active = s.fge(rev_z, s.float(1e-6))
    s.begin_if(active)

    var near_z = s.load_float(b_globals, s.uint(35))
    var ortho = s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0))
    var far_z = s.load_float(b_globals, s.uint(UInt32(AAA_CAMERA_FAR_WORD)))
    var z_view = s.select_f(ortho, s.fma(rev_z, s.fsub(near_z, far_z), far_z), s.fdiv(near_z, rev_z))
    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var ndc_x = s.fsub(s.fmul(s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh), s.float(2.0)))

    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var tan_x = s.load_float(b_globals, s.uint(39))
    var rgt_x = s.load_float(b_globals, s.uint(40))
    var rgt_y = s.load_float(b_globals, s.uint(41))
    var rgt_z = s.load_float(b_globals, s.uint(42))
    var tan_y = s.load_float(b_globals, s.uint(43))
    var up_x = s.load_float(b_globals, s.uint(44))
    var up_y = s.load_float(b_globals, s.uint(45))
    var up_z = s.load_float(b_globals, s.uint(46))

    var proj_sc = emit_projection_scale(s, b_globals, z_view)
    var vx_s = s.fmul(s.fmul(ndc_x, tan_x), proj_sc)
    var vy_s = s.fmul(s.fmul(ndc_y, tan_y), proj_sc)
    var wx = s.fma(rgt_x, vx_s, s.fma(up_x, vy_s, s.fma(fwd_x, z_view, cam_x)))
    var wy = s.fma(rgt_y, vx_s, s.fma(up_y, vy_s, s.fma(fwd_y, z_view, cam_y)))
    var wz = s.fma(rgt_z, vx_s, s.fma(up_z, vy_s, s.fma(fwd_z, z_view, cam_z)))

    var casc_flag = s.load_word(b_globals, s.uint(UInt32(VSM_GLOBALS_CASCADE_FLAG_WORD)))
    var is_casc = s.ine(casc_flag, s.uint(0))

    s.begin_if(is_casc)
    var sel = _emit_select_vsm_cascade(s, b_globals, wx, wy, wz)
    s.begin_if(sel[0])
    var casc = sel[1]
    var lu_c = s.fma(sel[3], s.float(0.5), s.float(0.5))
    var lv_c = s.fma(s.fneg(sel[4]), s.float(0.5), s.float(0.5))
    var qx = s.imul(s.bit_and(casc, s.uint(1)), s.uint(64))
    var qy = s.imul(s.shr(casc, s.uint(1)), s.uint(64))
    var lx_u = s.umin(s.uint(63), s.saturate_uint(s.fmul(lu_c, s.float(64.0))))
    var ly_u = s.umin(s.uint(63), s.saturate_uint(s.fmul(lv_c, s.float(64.0))))
    var pvx_c = s.iadd(qx, lx_u)
    var pvy_c = s.iadd(qy, ly_u)
    var lx_l = s.select_u(s.ieq(lx_u, s.uint(0)), s.uint(0), s.isub(lx_u, s.uint(1)))
    var lx_r = s.umin(s.uint(63), s.iadd(lx_u, s.uint(1)))
    var ly_u0 = s.select_u(s.ieq(ly_u, s.uint(0)), s.uint(0), s.isub(ly_u, s.uint(1)))
    var ly_d0 = s.umin(s.uint(63), s.iadd(ly_u, s.uint(1)))
    # Hoist toroidal offset ONCE for `casc` (eliminates 8 redundant b_globals reloads across center + 4 neighbors!)
    var tor_on_m = s.ine(s.load_word(b_globals, s.uint(UInt32(SOTA_SHADOW_GLOBALS_TOROIDAL_WORD))), s.uint(0))
    var offw_m = s.load_word(b_globals, s.iadd(s.uint(UInt32(SOTA_SHADOW_GLOBALS_TOROIDAL_OFFSETS_WORD)), casc))
    var tox_m = s.bit_and(offw_m, s.uint(63))
    var toy_m = s.bit_and(s.shr(offw_m, s.uint(8)), s.uint(63))
    var tc_c = _emit_toroidal_slot_with_offset(s, tor_on_m, tox_m, toy_m, pvx_c, pvy_c)
    var p_c = s.iadd(s.imul(tc_c[1], s.uint(128)), tc_c[0])
    s.store(my_page, p_c)
    var nb = emit_sota_shadow_neighbour_needs(s, b_globals, casc, lu_c, lv_c)
    s.begin_if(nb[0])
    var tc_l = _emit_toroidal_slot_with_offset(s, tor_on_m, tox_m, toy_m, s.iadd(qx, lx_l), pvy_c)
    s.store(nb0_page, s.iadd(s.imul(tc_l[1], s.uint(128)), tc_l[0]))
    s.end_if()
    s.begin_if(nb[1])
    var tc_r = _emit_toroidal_slot_with_offset(s, tor_on_m, tox_m, toy_m, s.iadd(qx, lx_r), pvy_c)
    s.store(nb1_page, s.iadd(s.imul(tc_r[1], s.uint(128)), tc_r[0]))
    s.end_if()
    s.begin_if(nb[2])
    var tc_u = _emit_toroidal_slot_with_offset(s, tor_on_m, tox_m, toy_m, pvx_c, s.iadd(qy, ly_u0))
    s.store(nb2_page, s.iadd(s.imul(tc_u[1], s.uint(128)), tc_u[0]))
    s.end_if()
    s.begin_if(nb[3])
    var tc_d = _emit_toroidal_slot_with_offset(s, tor_on_m, tox_m, toy_m, pvx_c, s.iadd(qy, ly_d0))
    s.store(nb3_page, s.iadd(s.imul(tc_d[1], s.uint(128)), tc_d[0]))
    s.end_if()
    emit_sota_shadow_mark_parents(s, b_globals, b_vsm, casc, wx, wy, wz)
    s.end_if()
    s.begin_else()
    var lclip = emit_mat4_mul_point(s, b_globals, s.uint(56), wx, wy, wz)
    var lu = s.fma(lclip[0], s.float(0.5), s.float(0.5))
    var lv = s.fma(s.fneg(lclip[1]), s.float(0.5), s.float(0.5))
    var in_bounds = s.logical_and(
        s.logical_and(s.fge(lu, s.float(0.0)), s.flt(lu, s.float(1.0))),
        s.logical_and(s.fge(lv, s.float(0.0)), s.flt(lv, s.float(1.0))),
    )
    s.begin_if(in_bounds)
    var pvx = s.umin(s.uint(127), s.saturate_uint(s.fmul(lu, s.float(128.0))))
    var pvy = s.umin(s.uint(127), s.saturate_uint(s.fmul(lv, s.float(128.0))))
    var p_nc = s.iadd(s.imul(pvy, s.uint(128)), pvx)
    s.store(my_page, p_nc)
    var pvx_l = s.select_u(s.ieq(pvx, s.uint(0)), s.uint(0), s.isub(pvx, s.uint(1)))
    var pvx_r = s.umin(s.uint(127), s.iadd(pvx, s.uint(1)))
    var pvy_u = s.select_u(s.ieq(pvy, s.uint(0)), s.uint(0), s.isub(pvy, s.uint(1)))
    var pvy_d = s.umin(s.uint(127), s.iadd(pvy, s.uint(1)))
    s.store(nb0_page, s.iadd(s.imul(pvy, s.uint(128)), pvx_l))
    s.store(nb1_page, s.iadd(s.imul(pvy, s.uint(128)), pvx_r))
    s.store(nb2_page, s.iadd(s.imul(pvy_u, s.uint(128)), pvx))
    s.store(nb3_page, s.iadd(s.imul(pvy_d, s.uint(128)), pvx))
    s.end_if()
    s.end_if()

    s.end_if()  # active
    s.end_if()  # in_bounds_px

    # Phase 1.5: Converged Subgroup Uniform Fast-Path Deduplication (`subgroup_broadcast_first` + `subgroup_elect`)
    # When all lanes in a wave share the same `my_page` (>80% of 8x8 tiles!), ONLY the elected lane hits LDS/Phase 3!
    if enable_subgroups:
        var p_self = s.load_u(my_page)
        var first_p = s.subgroup_broadcast_first(p_self)
        var diff_b = s.subgroup_ballot(s.ine(p_self, first_p))
        var diff_lo = s.bit_or(s.extract_u(diff_b, 0), s.extract_u(diff_b, 1))
        var sg_uniform = s.ieq(diff_lo, s.uint(0))
        var sg_elected = s.subgroup_elect()
        s.begin_if(sg_uniform)
        s.begin_if(s.logical_and(sg_elected, s.ine(first_p, sentinel)))
        s.store_workgroup_u32(
            lds_dedup[0], lds_dedup[1], s.bit_and(s.bit_xor(first_p, s.shr(first_p, s.uint(6))), s.uint(63)), first_p
        )
        s.begin_else()
        # Non-elected lanes hold the exact same `first_p` already handled by elected lane; clear to skip Phase 3!
        s.store(my_page, sentinel)
        s.end_if()
        s.begin_else()
        s.begin_if(s.ine(p_self, sentinel))
        s.store_workgroup_u32(
            lds_dedup[0], lds_dedup[1], s.bit_and(s.bit_xor(p_self, s.shr(p_self, s.uint(6))), s.uint(63)), p_self
        )
        s.end_if()
        s.end_if()

        # Skip all 4 neighbor LDS writes when no lane in the subgroup needs any neighbor page (`TIGHT_MARKS` fast path!)
        var nb_any_lane = s.select_u(
            s.logical_or(
                s.logical_or(s.ine(s.load_u(nb0_page), sentinel), s.ine(s.load_u(nb1_page), sentinel)),
                s.logical_or(s.ine(s.load_u(nb2_page), sentinel), s.ine(s.load_u(nb3_page), sentinel)),
            ),
            s.uint(1),
            s.uint(0),
        )
        var sg_has_nb = s.ine(s.subgroup_bitwise_or(nb_any_lane), s.uint(0))
        s.begin_if(sg_has_nb)
        var nb_vars = [nb0_page, nb1_page, nb2_page, nb3_page]
        for nb_v in nb_vars:
            var np = s.load_u(nb_v)
            s.begin_if(s.ine(np, sentinel))
            s.store_workgroup_u32(
                lds_dedup[0], lds_dedup[1], s.bit_and(s.bit_xor(np, s.shr(np, s.uint(6))), s.uint(63)), np
            )
            s.end_if()
        s.end_if()
    else:
        var all_vars = [my_page, nb0_page, nb1_page, nb2_page, nb3_page]
        for p_v in all_vars:
            var pv = s.load_u(p_v)
            s.begin_if(s.ine(pv, sentinel))
            s.store_workgroup_u32(
                lds_dedup[0], lds_dedup[1], s.bit_and(s.bit_xor(pv, s.shr(pv, s.uint(6))), s.uint(63)), pv
            )
            s.end_if()

    # Phase 2: Uniform workgroup barrier + deduplicated single global write per unique LDS slot
    s.workgroup_barrier()
    var slot_p = s.load_workgroup_u32(lds_dedup[0], lds_dedup[1], ltid)
    s.begin_if(s.ine(slot_p, sentinel))
    s.store_word(b_vsm, s.iadd(s.uint(16384), slot_p), s.uint(1))
    s.end_if()

    # Phase 3: Lossless collision fallback (zero dropped pages even if two distinct IDs hash to same slot)
    var page_vars = [my_page, nb0_page, nb1_page, nb2_page, nb3_page]
    for p_v in page_vars:
        var pv = s.load_u(p_v)
        s.begin_if(s.ine(pv, sentinel))
        var hv = s.bit_and(s.bit_xor(pv, s.shr(pv, s.uint(6))), s.uint(63))
        var won = s.load_workgroup_u32(lds_dedup[0], lds_dedup[1], hv)
        s.begin_if(s.ine(won, pv))
        s.store_word(b_vsm, s.iadd(s.uint(16384), pv), s.uint(1))
        s.end_if()
        s.end_if()

    return s.finish()


def vsm_page_vertex_shader() -> List[UInt32]:
    """Depth-only Hardware Vertex Shader rasterizing shadow geometry into a `128x128` VSM physical tile!
    Push[0] = scale_x (128.0), Push[1] = scale_y (128.0), Push[2] = bias_x, Push[3] = bias_y.
    """
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_draw_pairs = s.buffer(BIND_AAA_DRAW_PAIRS)

    var v_idx = s.vertex_index()
    var draw_slot = s.instance_index()
    var dp_off = s.imul(draw_slot, s.uint(2))
    var inst_id = s.load_word(b_draw_pairs, dp_off)
    var ml_id = s.load_word(b_draw_pairs, s.iadd(dp_off, s.uint(1)))

    var local_prim = s.udiv(v_idx, s.uint(3))
    var corner = s.umod(v_idx, s.uint(3))
    var ml_base = s.imul(ml_id, s.uint(12))
    var first_tri = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(8)))
    var global_tri = s.iadd(first_tri, local_prim)
    var real_vtx = s.load_word(b_indices, s.iadd(s.imul(global_tri, s.uint(3)), corner))
    var v_base = s.imul(real_vtx, s.uint(12))

    var lpx = s.load_float(b_verts, v_base)
    var lpy = s.load_float(b_verts, s.iadd(v_base, s.uint(1)))
    var lpz = s.load_float(b_verts, s.iadd(v_base, s.uint(2)))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var wp = emit_mat4_mul_point(s, b_instances, inst_base, lpx, lpy, lpz)
    var raw_mat_off = s.push_word(4)
    var mat_off = s.select_u(s.ieq(raw_mat_off, s.uint(0)), s.uint(56), raw_mat_off)
    var lclip = emit_mat4_mul_point(s, b_globals, mat_off, wp[0], wp[1], wp[2])

    # Zoom virtual page `(vx, vy)` into clip `[-1 .. +1]^2`
    var sc_x = s.push_float(0)
    var sc_y = s.push_float(1)
    var bi_x = s.push_float(2)
    var bi_y = s.push_float(3)
    var page_cx = s.fma(lclip[0], sc_x, bi_x)
    var page_cy = s.fma(lclip[1], sc_y, bi_y)
    var page_cz = s.nclamp(lclip[2], s.float(0.0), s.float(1.0))
    s.write_clip_position(page_cx, page_cy, page_cz, s.float(1.0))

    return s.finish()


def emit_sample_vsm_depth(
    mut s: AaaSpirvModule,
    b_vsm: UInt32,
    vsm_samp: Tuple[UInt32, UInt32],
    lu: UInt32,
    lv: UInt32,
    b_globals: UInt32 = 0,
) -> UInt32:
    """Translates virtual `(lu, lv) in [0..1]^2` through the `128x128` VSM Page Table (with toroidal
    clipmap slot remapping when `b_globals != 0` and `b_globals[236] != 0`) into the `2048x2048` Physical Atlas."""
    var u_cl = s.nclamp(lu, s.float(0.00005), s.float(0.99995))
    var v_cl = s.nclamp(lv, s.float(0.00005), s.float(0.99995))
    var sx = s.fmul(u_cl, s.float(128.0))
    var sy = s.fmul(v_cl, s.float(128.0))
    var vx_raw = s.umin(s.uint(127), s.saturate_uint(sx))
    var vy_raw = s.umin(s.uint(127), s.saturate_uint(sy))
    var vx = vx_raw
    var vy = vy_raw
    if b_globals != 0:
        var tor = emit_sota_shadow_toroidal_remap(s, b_globals, vx_raw, vy_raw)
        vx = tor[0]
        vy = tor[1]
    var entry = s.load_word(b_vsm, s.iadd(s.imul(vy, s.uint(128)), vx))

    var out_z = s.fvar(s.float(1.0))
    s.begin_if(s.ine(s.bit_and(entry, s.uint(0x10000)), s.uint(0)))
    var px = s.float_from_uint(s.bit_and(entry, s.uint(0xFF)))
    var py = s.float_from_uint(s.bit_and(s.shr(entry, s.uint(8)), s.uint(0xFF)))
    # Clamp intra-page fractional UV by half a texel so bilinear/point never bleeds across neighbor physical tiles!
    var fu = s.nclamp(s.fract(sx), s.float(0.004), s.float(0.996))
    var fv = s.nclamp(s.fract(sy), s.float(0.004), s.float(0.996))
    var phys_u = s.fmul(s.fadd(px, fu), s.float(0.03125))  # / 32.0
    var phys_v = s.fmul(s.fadd(py, fv), s.float(0.03125))
    var d_val = s.extract_f(s.sample_2d_lod(vsm_samp, s.vec2(phys_u, phys_v), s.float(0.0)), 0)
    s.store(out_z, d_val)
    s.end_if()
    return s.load_f(out_z)


def _emit_sample_vsm_depth_cached(
    mut s: AaaSpirvModule,
    b_vsm: UInt32,
    vsm_samp: Tuple[UInt32, UInt32],
    lu: UInt32,
    lv: UInt32,
    tor_on: UInt32,
    tor_ox: UInt32,
    tor_oy: UInt32,
    vx0_raw: UInt32,
    vy0_raw: UInt32,
    px0: UInt32,
    py0: UInt32,
    valid0_u: UInt32,
) -> UInt32:
    """Fast cached VSM depth tap:
    - ZERO `b_globals` loads (uses pre-hoisted `tor_on, tor_ox, tor_oy`).
    - Skips the `b_vsm` page-table SSBO load whenever `(vx_raw, vy_raw) == (vx0_raw, vy0_raw)` (~85% of taps!)."""
    var u_cl = s.nclamp(lu, s.float(0.00005), s.float(0.99995))
    var v_cl = s.nclamp(lv, s.float(0.00005), s.float(0.99995))
    var sx = s.fmul(u_cl, s.float(128.0))
    var sy = s.fmul(v_cl, s.float(128.0))
    var vx_raw = s.umin(s.uint(127), s.saturate_uint(sx))
    var vy_raw = s.umin(s.uint(127), s.saturate_uint(sy))

    var out_z = s.fvar(s.float(1.0))
    var tap_px = s.fvar(px0)
    var tap_py = s.fvar(py0)
    var tap_valid = s.uvar(valid0_u)
    var same_page = s.logical_and(s.ieq(vx_raw, vx0_raw), s.ieq(vy_raw, vy0_raw))
    s.begin_if(s.logical_not(same_page))
    var slot = _emit_toroidal_slot_with_offset(s, tor_on, tor_ox, tor_oy, vx_raw, vy_raw)
    var entry = s.load_word(b_vsm, s.iadd(s.imul(slot[1], s.uint(128)), slot[0]))
    var v_ok = s.ine(s.bit_and(entry, s.uint(0x10000)), s.uint(0))
    s.store(tap_valid, s.select_u(v_ok, s.uint(1), s.uint(0)))
    s.store(tap_px, s.float_from_uint(s.bit_and(entry, s.uint(0xFF))))
    s.store(tap_py, s.float_from_uint(s.bit_and(s.shr(entry, s.uint(8)), s.uint(0xFF))))
    s.end_if()

    s.begin_if(s.ine(s.load_u(tap_valid), s.uint(0)))
    var fu = s.nclamp(s.fract(sx), s.float(0.004), s.float(0.996))
    var fv = s.nclamp(s.fract(sy), s.float(0.004), s.float(0.996))
    var phys_u = s.fmul(s.fadd(s.load_f(tap_px), fu), s.float(0.03125))
    var phys_v = s.fmul(s.fadd(s.load_f(tap_py), fv), s.float(0.03125))
    var d_val = s.extract_f(s.sample_2d_lod(vsm_samp, s.vec2(phys_u, phys_v), s.float(0.0)), 0)
    s.store(out_z, d_val)
    s.end_if()
    return s.load_f(out_z)


def emit_vsm_pcss_shadow(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    b_vsm: UInt32,
    vsm_samp: Tuple[UInt32, UInt32],
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    sun_radius_uv: UInt32,
    px: UInt32 = 0,
    py: UInt32 = 0,
    frame_idx: UInt32 = 0,
) -> UInt32:
    """Blocker-Search `PCSS` over `16,384 x 16,384` Virtual Shadow Map across all 4 Clipmap Cascades (`±16m..±1024m`)!
    v37 Overhaul:
      - Cascade-0 short-circuit + inline normal-bias reuse (eliminates 48 mat4 loads + 5th mat4 mul!).
      - Single hoisted toroidal offset `(tor_ox, tor_oy)` per pixel (eliminates 40 `b_globals` loads!).
      - Center-page `(vx0, vy0) -> (px0, py0, valid0)` fast cache (skips ~85% of `b_vsm` page-table loads!).
      - Dual early-out: `bcnt == 0 -> 1.0` AND `bcnt == 4 -> 0.0` (skips PCF in full umbra!).
      - IGN-rotated (`frame_idx`-jittered) compact 4-blocker + 6-PCF Vogel disk (2x-5x fewer taps!).
    """
    var casc_flag = s.load_word(b_globals, s.uint(UInt32(VSM_GLOBALS_CASCADE_FLAG_WORD)))
    var is_casc = s.ine(casc_flag, s.uint(0))

    var casc_u_v = s.uvar(s.uint(0))
    var casc_ok_v = s.uvar(s.uint(1))
    var lcx_v = s.fvar(s.float(0.0))
    var lcy_v = s.fvar(s.float(0.0))
    var lcz_v = s.fvar(s.float(0.0))

    s.begin_if(is_casc)
    # Reuse selected cascade's normal-biased `lclip` directly — ZERO 5th `emit_mat4_mul_point`!
    var sel = emit_sota_shadow_select_resident_cascade_ex(s, b_globals, b_vsm, wx, wy, wz, 0, nx, ny, nz)
    s.store(casc_ok_v, s.select_u(sel[0], s.uint(1), s.uint(0)))
    s.store(casc_u_v, sel[1])
    s.store(lcx_v, sel[3])
    s.store(lcy_v, sel[4])
    s.store(lcz_v, sel[5])
    s.begin_else()
    var bx0 = s.fma(nx, s.float(0.012), wx)
    var by0 = s.fma(ny, s.float(0.012), wy)
    var bz0 = s.fma(nz, s.float(0.012), wz)
    var lc0 = emit_mat4_mul_point(s, b_globals, s.uint(56), bx0, by0, bz0)
    s.store(lcx_v, lc0[0])
    s.store(lcy_v, lc0[1])
    s.store(lcz_v, lc0[2])
    s.end_if()

    var casc_u = s.load_u(casc_u_v)
    var casc_ok = s.ine(s.load_u(casc_ok_v), s.uint(0))
    var lu = s.fma(s.load_f(lcx_v), s.float(0.5), s.float(0.5))
    var lv = s.fma(s.fneg(s.load_f(lcy_v)), s.float(0.5), s.float(0.5))
    var z_rec = s.load_f(lcz_v)

    var q_xf = s.select_f(is_casc, s.float_from_uint(s.bit_and(casc_u, s.uint(1))), s.float(0.0))
    var q_yf = s.select_f(is_casc, s.float_from_uint(s.shr(casc_u, s.uint(1))), s.float(0.0))
    var atlas_sc = s.select_f(is_casc, s.float(0.5), s.float(1.0))

    var casc_uv_sc = s.select_f(
        s.ieq(casc_u, s.uint(0)),
        s.float(1.0),
        s.select_f(
            s.ieq(casc_u, s.uint(1)),
            s.float(0.25),
            s.select_f(s.ieq(casc_u, s.uint(2)), s.float(0.0625), s.float(0.015625)),
        ),
    )

    var shadow_vis = s.fvar(s.float(1.0))
    var in_map = s.logical_and(
        s.logical_and(s.fgt(lu, s.float(0.002)), s.flt(lu, s.float(0.998))),
        s.logical_and(s.fgt(lv, s.float(0.002)), s.flt(lv, s.float(0.998))),
    )
    var valid_rec = s.logical_and(
        casc_ok,
        s.logical_and(in_map, s.logical_and(s.fgt(z_rec, s.float(0.001)), s.flt(z_rec, s.float(0.999)))),
    )
    s.begin_if(valid_rec)
    var z_bias = s.float(0.0015)

    # Hoist toroidal offset `(tor_on, tor_ox, tor_oy)` ONCE per pixel for `casc_u`!
    var tor_on = s.ine(s.load_word(b_globals, s.uint(UInt32(SOTA_SHADOW_GLOBALS_TOROIDAL_WORD))), s.uint(0))
    var tor_offw = s.load_word(b_globals, s.iadd(s.uint(UInt32(SOTA_SHADOW_GLOBALS_TOROIDAL_OFFSETS_WORD)), casc_u))
    var tor_ox = s.bit_and(tor_offw, s.uint(63))
    var tor_oy = s.bit_and(s.shr(tor_offw, s.uint(8)), s.uint(63))

    # Center-page fast cache: load `(vx0, vy0) -> (px0, py0, valid0)` ONCE and reuse across all ~85% in-page taps!
    var c_tu = s.nclamp(s.fmul(s.fadd(q_xf, lu), atlas_sc), s.float(0.00005), s.float(0.99995))
    var c_tv = s.nclamp(s.fmul(s.fadd(q_yf, lv), atlas_sc), s.float(0.00005), s.float(0.99995))
    var vx0_raw = s.umin(s.uint(127), s.saturate_uint(s.fmul(c_tu, s.float(128.0))))
    var vy0_raw = s.umin(s.uint(127), s.saturate_uint(s.fmul(c_tv, s.float(128.0))))
    var slot0 = _emit_toroidal_slot_with_offset(s, tor_on, tor_ox, tor_oy, vx0_raw, vy0_raw)
    var entry0 = s.load_word(b_vsm, s.iadd(s.imul(slot0[1], s.uint(128)), slot0[0]))
    var valid0_u = s.select_u(s.ine(s.bit_and(entry0, s.uint(0x10000)), s.uint(0)), s.uint(1), s.uint(0))
    var px0 = s.float_from_uint(s.bit_and(entry0, s.uint(0xFF)))
    var py0 = s.float_from_uint(s.bit_and(s.shr(entry0, s.uint(8)), s.uint(0xFF)))

    # Per-pixel Interleaved Gradient Noise (`frame_idx`-jittered for TSR) rotation `(rot_c, rot_s)`!
    var f_px: UInt32
    var f_py: UInt32
    if px != 0 and py != 0:
        f_px = s.float_from_uint(px)
        f_py = s.float_from_uint(py)
    elif s.exec_model == MODEL_GL_COMPUTE:
        f_px = s.float_from_uint(s.invocation_axis(0))
        f_py = s.float_from_uint(s.invocation_axis(1))
    else:
        var fc = s.frag_coord()
        f_px = s.extract_f(fc, 0)
        f_py = s.extract_f(fc, 1)
    var fr_u = frame_idx if frame_idx != 0 else s.load_word(b_globals, s.uint(100))
    var f_fr = s.float_from_uint(s.bit_and(fr_u, s.uint(63)))
    var ign_base = s.fract(s.fmul(s.float(52.9829189), s.fract(s.fma(f_px, s.float(0.06711056), s.fmul(f_py, s.float(0.00583715))))))
    var phi = s.fmul(s.fract(s.fma(f_fr, s.float(0.6180339887), ign_base)), s.float(6.28318530718))
    var rot_c = s.fcos(phi)
    var rot_s = s.fsin(phi)

    # 1. Compact 4-Tap IGN-Rotated Vogel-Disk Blocker Search
    var blk_sum = s.fvar(s.float(0.0))
    var blk_cnt = s.fvar(s.float(0.0))
    var base_search_r = s.nclamp(sun_radius_uv, s.float(0.00025), s.float(0.012))
    var search_r = s.nmax(s.float(0.00015), s.fmul(base_search_r, casc_uv_sc))
    var z_cmp = s.fsub(z_rec, z_bias)

    for tap in range(4):
        var r_norm = sqrt((Float32(tap) + Float32(0.5)) / Float32(4.0))
        var theta = Float32(tap) * Float32(2.39996323)
        var dx_c = s.float(r_norm * cos(theta))
        var dy_c = s.float(r_norm * sin(theta))
        var rx_t = s.fsub(s.fmul(dx_c, rot_c), s.fmul(dy_c, rot_s))
        var ry_t = s.fma(dx_c, rot_s, s.fmul(dy_c, rot_c))
        var ox = s.fmul(search_r, rx_t)
        var oy = s.fmul(search_r, ry_t)
        var tu = s.fmul(s.fadd(q_xf, s.nclamp(s.fadd(lu, ox), s.float(0.0002), s.float(0.9998))), atlas_sc)
        var tv = s.fmul(s.fadd(q_yf, s.nclamp(s.fadd(lv, oy), s.float(0.0002), s.float(0.9998))), atlas_sc)
        var dz = _emit_sample_vsm_depth_cached(
            s, b_vsm, vsm_samp, tu, tv, tor_on, tor_ox, tor_oy, vx0_raw, vy0_raw, px0, py0, valid0_u
        )
        s.begin_if(s.flt(dz, z_cmp))
        s.store(blk_sum, s.fadd(s.load_f(blk_sum), dz))
        s.store(blk_cnt, s.fadd(s.load_f(blk_cnt), s.float(1.0)))
        s.end_if()

    var bcnt = s.load_f(blk_cnt)
    # Dual early-out: `bcnt == 4 -> 0.0` (deep umbra) AND `bcnt == 0 -> 1.0` (fully lit)!
    s.begin_if(s.fge(bcnt, s.float(3.5)))
    s.store(shadow_vis, s.float(0.0))
    s.begin_else()
    s.begin_if(s.fgt(bcnt, s.float(0.5)))
    var avg_blk = s.fdiv(s.load_f(blk_sum), bcnt)
    var penumbra_ratio = s.fdiv(s.nmax(s.float(0.0), s.fsub(z_rec, avg_blk)), s.nmax(s.float(0.04), avg_blk))
    var min_flt = s.select_f(is_casc, s.float(0.00015), s.float(0.000076))
    var filter_r = s.nclamp(s.fmul(penumbra_ratio, search_r), min_flt, s.float(0.010))

    # 2. Compact 6-Tap IGN-Rotated Golden-Angle Vogel-Disk PCF
    var lit_sum = s.fvar(s.float(0.0))
    for p_tap in range(6):
        var pr = sqrt((Float32(p_tap) + Float32(0.5)) / Float32(6.0))
        var pth = Float32(p_tap) * Float32(2.39996323) + Float32(0.62)
        var pdx_c = s.float(pr * cos(pth))
        var pdy_c = s.float(pr * sin(pth))
        var prx = s.fsub(s.fmul(pdx_c, rot_c), s.fmul(pdy_c, rot_s))
        var pry = s.fma(pdx_c, rot_s, s.fmul(pdy_c, rot_c))
        var pox = s.fmul(filter_r, prx)
        var poy = s.fmul(filter_r, pry)
        var ptu = s.fmul(s.fadd(q_xf, s.nclamp(s.fadd(lu, pox), s.float(0.0002), s.float(0.9998))), atlas_sc)
        var ptv = s.fmul(s.fadd(q_yf, s.nclamp(s.fadd(lv, poy), s.float(0.0002), s.float(0.9998))), atlas_sc)
        var pz = _emit_sample_vsm_depth_cached(
            s, b_vsm, vsm_samp, ptu, ptv, tor_on, tor_ox, tor_oy, vx0_raw, vy0_raw, px0, py0, valid0_u
        )
        var is_lit = s.select_f(s.flt(pz, z_cmp), s.float(0.0), s.float(1.0))
        s.store(lit_sum, s.fadd(s.load_f(lit_sum), is_lit))

    s.store(shadow_vis, s.fmul(s.load_f(lit_sum), s.float(1.0 / 6.0)))
    s.end_if()
    s.end_if()
    s.end_if()

    return s.load_f(shadow_vis)


def vsm_alphamask_vertex_shader_16bit() -> List[UInt32]:
    """Two-Bucket Alpha-Masked VSM Page Vertex Shader using 16-bit bindless `t_alb` (`AAA_MATERIAL_WORDS = 28`, word `[24]`)."""
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_draw_pairs = s.buffer(BIND_AAA_DRAW_PAIRS)

    var out_uv = s.add_stage_io(STORAGE_OUTPUT, s.type_vec2, location=0, flat=False)
    var out_talb = s.add_stage_io(STORAGE_OUTPUT, s.type_uint, location=1, flat=True)

    var v_idx = s.vertex_index()
    var draw_slot = s.instance_index()
    var dp_off = s.imul(draw_slot, s.uint(2))
    var inst_id = s.load_word(b_draw_pairs, dp_off)
    var ml_id = s.load_word(b_draw_pairs, s.iadd(dp_off, s.uint(1)))

    var local_prim = s.udiv(v_idx, s.uint(3))
    var corner = s.umod(v_idx, s.uint(3))
    var ml_base = s.imul(ml_id, s.uint(12))
    var first_tri = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(8)))
    var ml_mat = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(11)))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var mat_flags = s.load_word(b_instances, s.iadd(inst_base, s.uint(34)))
    var mat_ov = s.bit_and(mat_flags, s.uint(0xFFFF))
    var final_mat = s.select_u(s.ieq(mat_ov, s.uint(0xFFFF)), ml_mat, mat_ov)
    var m_base = s.imul(final_mat, s.uint(UInt32(AAA_MATERIAL_WORDS)))
    var t_alb = s.bit_and(s.load_word(b_materials, s.iadd(m_base, s.uint(24))), s.uint(0xFFFF))

    var global_tri = s.iadd(first_tri, local_prim)
    var real_vtx = s.load_word(b_indices, s.iadd(s.imul(global_tri, s.uint(3)), corner))
    var v_base = s.imul(real_vtx, s.uint(12))

    var lpx = s.load_float(b_verts, v_base)
    var lpy = s.load_float(b_verts, s.iadd(v_base, s.uint(1)))
    var lpz = s.load_float(b_verts, s.iadd(v_base, s.uint(2)))
    var uv_u = s.load_float(b_verts, s.iadd(v_base, s.uint(9)))
    var uv_v = s.load_float(b_verts, s.iadd(v_base, s.uint(10)))

    var wp = emit_mat4_mul_point(s, b_instances, inst_base, lpx, lpy, lpz)
    var raw_mat_off = s.push_word(4)
    var mat_off = s.select_u(s.ieq(raw_mat_off, s.uint(0)), s.uint(56), raw_mat_off)
    var lclip = emit_mat4_mul_point(s, b_globals, mat_off, wp[0], wp[1], wp[2])

    var sc_x = s.push_float(0)
    var sc_y = s.push_float(1)
    var bi_x = s.push_float(2)
    var bi_y = s.push_float(3)
    var page_cx = s.fma(lclip[0], sc_x, bi_x)
    var page_cy = s.fma(lclip[1], sc_y, bi_y)
    var page_cz = s.nclamp(lclip[2], s.float(0.0), s.float(1.0))
    s.write_clip_position(page_cx, page_cy, page_cz, s.float(1.0))
    emit(s.code, OP_STORE, out_uv[1], s.vec2(uv_u, uv_v))
    emit(s.code, OP_STORE, out_talb[1], s.bit_or(t_alb, s.bit_and(mat_flags, s.uint(0xFFF80000))))
    return s.finish()


def vsm_alphamask_fragment_shader_16bit() -> List[UInt32]:
    """Depth-only Alpha-Cutout VSM Fragment Shader supporting full 16-bit bindless `t_alb` (`0..4095`)."""
    var s = AaaSpirvModule(
        MODEL_FRAGMENT,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        early_depth=False,
    )
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var in_uv = s.add_stage_io(STORAGE_INPUT, s.type_vec2, location=0, flat=False)
    var in_talb = s.add_stage_io(STORAGE_INPUT, s.type_uint, location=1, flat=True)

    var uv_val = s.fresh()
    emit(s.code, OP_LOAD, s.type_vec2, uv_val, in_uv[1])
    var uv_x = s.extract_f(uv_val, 0)
    var uv_y = s.extract_f(uv_val, 1)

    var ddx_u = s.dpdx(uv_x)
    var ddx_v = s.dpdx(uv_y)
    var ddy_u = s.dpdy(uv_x)
    var ddy_v = s.dpdy(uv_y)
    var gx2 = s.fma(ddx_u, ddx_u, s.fmul(ddx_v, ddx_v))
    var gy2 = s.fma(ddy_u, ddy_u, s.fmul(ddy_v, ddy_v))
    var px_foot = s.fmul(s.fsqrt(s.nmax(s.float(1e-8), s.nmax(gx2, gy2))), s.float(512.0))
    var mip_est = s.nclamp(s.log2(s.nmax(s.float(1.0), px_foot)), s.float(0.0), s.float(6.0))

    var packed = s.fresh()
    emit(s.code, OP_LOAD, s.type_uint, packed, in_talb[1])
    var t_alb = s.bit_and(packed, s.uint(0xFFFF))
    var alpha_v = s.fvar(s.float(1.0))
    s.begin_if(s.ult(t_alb, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var rgba = s.sample_bindless_grad(
        bindless_arr,
        t_alb,
        uv_val,
        s.vec2(ddx_u, ddx_v),
        s.vec2(ddy_u, ddy_v),
    )
    var raw_a = s.extract_f(rgba, 3)
    s.store(alpha_v, s.fmul(raw_a, s.fma(mip_est, s.float(0.18), s.float(1.0))))
    s.end_if()

    s.discard_if(s.flt(s.nmin(s.float(1.0), s.load_f(alpha_v)), emit_alpha_cutoff(s, packed)))
    return s.finish()


def vsm_alphamask_vertex_shader() -> List[UInt32]:
    """Single-path 16-bit bindless VSM alpha-mask vertex shader (legacy 8-bit path deleted in v15 #006)."""
    return vsm_alphamask_vertex_shader_16bit()


def vsm_alphamask_fragment_shader() -> List[UInt32]:
    """Single-path 16-bit bindless VSM alpha-mask fragment shader (legacy 8-bit path deleted in v15 #006)."""
    return vsm_alphamask_fragment_shader_16bit()
