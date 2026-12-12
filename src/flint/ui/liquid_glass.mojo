"""Physically-Based Refracting Liquid Glass UI Kit (`flint.ui.liquid_glass`).

100% Pure Mojo 1.2 UI optics & verb-named spring-physics controls adapted from
*bilalgursen/liquid-glass* (MIT License) directly onto Flint's analytical
`UiSpring` (`flint.ui.animator`), GPU SDF `UiDrawList`, and `StudioTheme`:
  - Snell's Law convex-bevel lens refraction, per-channel R/G/B chromatic
    dispersion, Schlick Fresnel grazing specular rim, and polynomial `smin`
    gooey droplet merging.
  - Verb-named controls:
      * Press: `GlassButton`
      * Merge: `GlassActionButton` (trailing droplet melts into pill via `smin`)
      * Travel: `GlassTabs` (velocity-stretched refracting selection lens)
      * Drag: `GlassSlideToConfirm` (threshold lock + spring-back)
      * Flip: `GlassSwitch` (swelling clear glass knob)
      * Slide: `GlassRangeSlider` (expanding lens pill while held)
      * Hold: `GlassCard` (frosted rim-bending backdrop card)
      * Arrive: `GlassToaster` (spring-arriving swipeable glass toast stack)
  - `GlassStage`: single-context dirty scheduler that pauses rendering at rest
    and honors `UI_ANIM_NORMAL`, `UI_ANIM_REDUCED`, and `UI_ANIM_INSTANT`.
"""
from std.collections import List
from std.math import abs, floor, max, min, sqrt

from flint.ui.animator import (
    SpringConfig,
    UI_ANIM_INSTANT,
    UI_ANIM_NORMAL,
    UI_ANIM_REDUCED,
    UiSpring,
)
from flint.ui.draw_list import UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8


comptime GLASS_MAT_CLEAR: Int = 0
comptime GLASS_MAT_TINTED: Int = 1
comptime GLASS_MAT_FROSTED: Int = 2

comptime GLASS_ACTION_IDLE: Int = 0
comptime GLASS_ACTION_MERGING: Int = 1
comptime GLASS_ACTION_BUSY: Int = 2
comptime GLASS_ACTION_DONE: Int = 3


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _with_alpha(col: UInt32, a: Int) -> UInt32:
    var ca = UInt32(max(0, min(255, a)))
    return (col & UInt32(0x00FFFFFF)) | (ca << UInt32(24))


# ---------------------------------------------------------------------------
# 1. 2D SDF Primitives, Gooey Polynomial `smin` & Snell's Law Lens Optics
# ---------------------------------------------------------------------------


@always_inline
def sdf_rounded_box(
    px: Float32,
    py: Float32,
    cx: Float32,
    cy: Float32,
    half_w: Float32,
    half_h: Float32,
    radius: Float32,
) -> Float32:
    """Exact 2D signed distance to an axis-aligned rounded box (negative inside)."""
    var r = max(Float32(0.0), min(radius, min(half_w, half_h)))
    var qx = abs(px - cx) - (half_w - r)
    var qy = abs(py - cy) - (half_h - r)
    var ox = max(qx, Float32(0.0))
    var oy = max(qy, Float32(0.0))
    return sqrt(ox * ox + oy * oy) + min(max(qx, qy), Float32(0.0)) - r


@always_inline
def sdf_circle(px: Float32, py: Float32, cx: Float32, cy: Float32, radius: Float32) -> Float32:
    var dx = px - cx
    var dy = py - cy
    return sqrt(dx * dx + dy * dy) - max(Float32(0.0), radius)


@always_inline
def smin_poly(a: Float32, b: Float32, k: Float32) -> Float32:
    """C1-continuous polynomial smooth minimum for gooey liquid-glass droplet merging."""
    if k <= Float32(1e-5):
        return min(a, b)
    var h = max(k - abs(a - b), Float32(0.0)) / k
    return min(a, b) - h * h * k * Float32(0.25)


@fieldwise_init
struct GlassMaterialParams(Copyable, ImplicitlyCopyable, Movable):
    var material_kind: Int
    var ior: Float32
    var dispersion: Float32
    var bevel_width_px: Float32
    var bevel_height_px: Float32
    var thickness_px: Float32
    var blur_radius_px: Int
    var tint_rgba: UInt32
    var tint_strength: Float32
    var specular_strength: Float32
    var light_dir_x: Float32
    var light_dir_y: Float32

    @staticmethod
    def clear() -> Self:
        return Self(
            GLASS_MAT_CLEAR,
            Float32(1.50),
            Float32(0.048),
            Float32(14.0),
            Float32(9.0),
            Float32(18.0),
            1,
            rgba8(240, 248, 255, 255),
            Float32(0.08),
            Float32(0.90),
            Float32(-0.55),
            Float32(-0.83),
        )

    @staticmethod
    def tinted(tint_col: UInt32, strength: Float32 = Float32(0.26)) -> Self:
        return Self(
            GLASS_MAT_TINTED,
            Float32(1.52),
            Float32(0.042),
            Float32(14.0),
            Float32(9.0),
            Float32(18.0),
            2,
            tint_col,
            _clamp01(strength),
            Float32(0.85),
            Float32(-0.55),
            Float32(-0.83),
        )

    @staticmethod
    def frosted() -> Self:
        return Self(
            GLASS_MAT_FROSTED,
            Float32(1.48),
            Float32(0.032),
            Float32(16.0),
            Float32(8.0),
            Float32(14.0),
            4,
            rgba8(230, 240, 255, 255),
            Float32(0.18),
            Float32(0.75),
            Float32(-0.55),
            Float32(-0.83),
        )


@fieldwise_init
struct GlassOpticSample(Copyable, ImplicitlyCopyable, Movable):
    var inside: Bool
    var alpha: Float32
    var sdf: Float32
    var nx: Float32
    var ny: Float32
    var nz: Float32
    var disp_rx: Float32
    var disp_ry: Float32
    var disp_gx: Float32
    var disp_gy: Float32
    var disp_bx: Float32
    var disp_by: Float32
    var fresnel: Float32
    var rim_specular: Float32


@always_inline
def _snell_offset_xy(nx: Float32, ny: Float32, nz: Float32, ior: Float32, thickness: Float32) -> Tuple[Float32, Float32]:
    var eta = Float32(1.0) / max(Float32(1.01), ior)
    var sin2_i = max(Float32(0.0), Float32(1.0) - nz * nz)
    var sin2_t = eta * eta * sin2_i
    var cos_t = sqrt(max(Float32(0.05), Float32(1.0) - min(Float32(0.95), sin2_t)))
    var scale = (eta * thickness) / cos_t
    return (-nx * scale, -ny * scale)


def eval_glass_lens_optics(
    sdf: Float32,
    grad_x: Float32,
    grad_y: Float32,
    mat: GlassMaterialParams,
) -> GlassOpticSample:
    """Evaluates Snell's Law bevel refraction, RGB chromatic dispersion & Fresnel rim."""
    # Anti-aliased 1.25 px coverage ramp across boundary
    var alpha = _clamp01((Float32(0.75) - sdf) / Float32(1.5))
    if alpha <= Float32(0.0):
        return GlassOpticSample(False, 0.0, sdf, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    var edge_d = max(Float32(0.0), -sdf)
    var bw = max(Float32(1.0), mat.bevel_width_px)
    var t = _clamp01(edge_d / bw)

    # Smooth convex bevel profile h(t) = H * (1 - (1 - t)^3): steep near rim, flat plateau for t >= 1
    var omt = Float32(1.0) - t
    var dh_dd = (Float32(3.0) * mat.bevel_height_px / bw) * omt * omt

    var glen = sqrt(grad_x * grad_x + grad_y * grad_y)
    var gx = grad_x / glen if glen > Float32(1e-5) else Float32(0.0)
    var gy = grad_y / glen if glen > Float32(1e-5) else Float32(0.0)

    # Outward-tilting convex normal
    var rx = gx * dh_dd
    var ry = gy * dh_dd
    var rz = Float32(1.0)
    var inv_n = Float32(1.0) / sqrt(rx * rx + ry * ry + rz * rz)
    var nx = rx * inv_n
    var ny = ry * inv_n
    var nz = rz * inv_n

    # Per-channel Cauchy chromatic dispersion (blue bends more than red)
    var ior_r = max(Float32(1.02), mat.ior - mat.dispersion)
    var ior_g = max(Float32(1.02), mat.ior)
    var ior_b = max(Float32(1.02), mat.ior + mat.dispersion)
    var off_r = _snell_offset_xy(nx, ny, nz, ior_r, mat.thickness_px)
    var off_g = _snell_offset_xy(nx, ny, nz, ior_g, mat.thickness_px)
    var off_b = _snell_offset_xy(nx, ny, nz, ior_b, mat.thickness_px)

    # Schlick Fresnel grazing reflectance (F0 ~ 0.04 for glass)
    var omc = Float32(1.0) - _clamp01(nz)
    var omc2 = omc * omc
    var fresnel = Float32(0.04) + Float32(0.96) * omc2 * omc2 * omc

    # Directional specular highlight along curved rim (key + opposing fill glint)
    var ldot = max(Float32(0.0), nx * mat.light_dir_x + ny * mat.light_dir_y)
    var opp = max(Float32(0.0), -(nx * mat.light_dir_x + ny * mat.light_dir_y))
    var rim_band = omt * omt
    var rim_spec = _clamp01((ldot * Float32(1.25) + opp * Float32(0.45) + fresnel * Float32(0.75)) * rim_band * mat.specular_strength)

    return GlassOpticSample(
        True,
        alpha,
        sdf,
        nx,
        ny,
        nz,
        off_r[0],
        off_r[1],
        off_g[0],
        off_g[1],
        off_b[0],
        off_b[1],
        fresnel,
        rim_spec,
    )


@fieldwise_init
struct GlassLensShape(Copyable, ImplicitlyCopyable, Movable):
    """Rounded-box lens with optional gooey `smin` merged circular droplet."""
    var cx: Float32
    var cy: Float32
    var half_w: Float32
    var half_h: Float32
    var radius: Float32
    var has_droplet: Bool
    var drop_cx: Float32
    var drop_cy: Float32
    var drop_r: Float32
    var smooth_k: Float32

    @staticmethod
    def pill(x: Float32, y: Float32, w: Float32, h: Float32, radius: Float32) -> Self:
        return Self(
            x + w * Float32(0.5),
            y + h * Float32(0.5),
            w * Float32(0.5),
            h * Float32(0.5),
            radius,
            False,
            0.0,
            0.0,
            0.0,
            0.0,
        )

    def eval_sdf(self, px: Float32, py: Float32) -> Float32:
        var d0 = sdf_rounded_box(px, py, self.cx, self.cy, self.half_w, self.half_h, self.radius)
        if not self.has_droplet or self.drop_r <= Float32(0.1):
            return d0
        var d1 = sdf_circle(px, py, self.drop_cx, self.drop_cy, self.drop_r)
        return smin_poly(d0, d1, self.smooth_k)


@always_inline
def _sample_channel_bilinear(
    pixels: List[UInt32],
    w: Int,
    h: Int,
    fx: Float32,
    fy: Float32,
    shift: UInt32,
) -> Float32:
    var cx = max(Float32(0.0), min(Float32(w - 1), fx))
    var cy = max(Float32(0.0), min(Float32(h - 1), fy))
    var x0 = Int(floor(cx))
    var y0 = Int(floor(cy))
    var x1 = min(w - 1, x0 + 1)
    var y1 = min(h - 1, y0 + 1)
    var tx = cx - Float32(x0)
    var ty = cy - Float32(y0)
    var c00 = Float32((pixels[y0 * w + x0] >> shift) & UInt32(0xFF))
    var c10 = Float32((pixels[y0 * w + x1] >> shift) & UInt32(0xFF))
    var c01 = Float32((pixels[y1 * w + x0] >> shift) & UInt32(0xFF))
    var c11 = Float32((pixels[y1 * w + x1] >> shift) & UInt32(0xFF))
    var top = c00 + (c10 - c00) * tx
    var bot = c01 + (c11 - c01) * tx
    return top + (bot - top) * ty


def _box_blur_argb(src: List[UInt32], w: Int, h: Int, radius: Int) -> List[UInt32]:
    if radius <= 0:
        return src.copy()
    var r = min(radius, 8)
    var tmp = List[UInt32](length=w * h, fill=0xFF000000)
    var out = List[UInt32](length=w * h, fill=0xFF000000)
    var span = Float32(2 * r + 1)

    for y in range(h):
        var row = y * w
        for x in range(w):
            var sr = Float32(0.0); var sg = Float32(0.0); var sb = Float32(0.0)
            for dx in range(-r, r + 1):
                var sx = max(0, min(w - 1, x + dx))
                var px = src[row + sx]
                sr += Float32((px >> UInt32(16)) & UInt32(0xFF))
                sg += Float32((px >> UInt32(8)) & UInt32(0xFF))
                sb += Float32(px & UInt32(0xFF))
            tmp[row + x] = (
                UInt32(0xFF000000)
                | (UInt32(Int(sr / span)) << UInt32(16))
                | (UInt32(Int(sg / span)) << UInt32(8))
                | UInt32(Int(sb / span))
            )

    for y in range(h):
        for x in range(w):
            var sr = Float32(0.0); var sg = Float32(0.0); var sb = Float32(0.0)
            for dy in range(-r, r + 1):
                var sy = max(0, min(h - 1, y + dy))
                var px = tmp[sy * w + x]
                sr += Float32((px >> UInt32(16)) & UInt32(0xFF))
                sg += Float32((px >> UInt32(8)) & UInt32(0xFF))
                sb += Float32(px & UInt32(0xFF))
            out[y * w + x] = (
                UInt32(0xFF000000)
                | (UInt32(Int(sr / span)) << UInt32(16))
                | (UInt32(Int(sg / span)) << UInt32(8))
                | UInt32(Int(sb / span))
            )
    return out^


def render_glass_lens_rgba(
    backdrop: List[UInt32],
    width: Int,
    height: Int,
    shape: GlassLensShape,
    mat: GlassMaterialParams,
) -> List[UInt32]:
    """Composites a physically refracting Liquid Glass lens with RGB dispersion over `backdrop` (`0xAARRGGBB`)."""
    var out = backdrop.copy()
    if width <= 0 or height <= 0 or len(backdrop) < width * height:
        return out^

    var blurred = _box_blur_argb(backdrop, width, height, mat.blur_radius_px)
    # Theme `rgba8` packs Flint `0xAARRGGBB` (`R=[16:23], G=[8:15], B=[0:7]`)
    var tr = Float32((mat.tint_rgba >> UInt32(16)) & UInt32(0xFF))
    var tg = Float32((mat.tint_rgba >> UInt32(8)) & UInt32(0xFF))
    var tb = Float32(mat.tint_rgba & UInt32(0xFF))

    for y in range(height):
        var py = Float32(y) + Float32(0.5)
        for x in range(width):
            var px = Float32(x) + Float32(0.5)
            var d = shape.eval_sdf(px, py)
            if d > Float32(10.0):
                continue

            # Soft drop shadow underneath glass lens
            var idx = y * width + x
            if d > Float32(0.75):
                var d_sh = shape.eval_sdf(px, py - Float32(4.0))
                if d_sh < Float32(8.0):
                    var sh_k = _clamp01((Float32(8.0) - max(Float32(0.0), d_sh)) / Float32(8.0))
                    var dark = Float32(1.0) - sh_k * sh_k * Float32(0.28)
                    var bp = out[idx]
                    var br = Int(Float32((bp >> UInt32(16)) & UInt32(0xFF)) * dark)
                    var bg = Int(Float32((bp >> UInt32(8)) & UInt32(0xFF)) * dark)
                    var bb = Int(Float32(bp & UInt32(0xFF)) * dark)
                    out[idx] = UInt32(0xFF000000) | (UInt32(br) << UInt32(16)) | (UInt32(bg) << UInt32(8)) | UInt32(bb)
                continue

            var gx = (shape.eval_sdf(px + Float32(0.5), py) - shape.eval_sdf(px - Float32(0.5), py))
            var gy = (shape.eval_sdf(px, py + Float32(0.5)) - shape.eval_sdf(px, py - Float32(0.5)))
            var opt = eval_glass_lens_optics(d, gx, gy, mat)
            if not opt.inside:
                continue

            # Sample refracted RGB channels separately (chromatic dispersion!)
            var rr = _sample_channel_bilinear(blurred, width, height, px + opt.disp_rx, py + opt.disp_ry, UInt32(16))
            var rg = _sample_channel_bilinear(blurred, width, height, px + opt.disp_gx, py + opt.disp_gy, UInt32(8))
            var rb = _sample_channel_bilinear(blurred, width, height, px + opt.disp_bx, py + opt.disp_by, UInt32(0))

            # Tint absorption + Fresnel specular rim
            var ts = mat.tint_strength
            var cr = rr * (Float32(1.0) - ts) + tr * ts + opt.rim_specular * Float32(190.0)
            var cg = rg * (Float32(1.0) - ts) + tg * ts + opt.rim_specular * Float32(198.0)
            var cb = rb * (Float32(1.0) - ts) + tb * ts + opt.rim_specular * Float32(210.0)

            # Anti-aliased blend with backdrop
            var bg_px = out[idx]
            var br = Float32((bg_px >> UInt32(16)) & UInt32(0xFF))
            var bg = Float32((bg_px >> UInt32(8)) & UInt32(0xFF))
            var bb = Float32(bg_px & UInt32(0xFF))
            var a = opt.alpha
            var fr = max(0, min(255, Int(br * (Float32(1.0) - a) + min(Float32(255.0), cr) * a + Float32(0.5))))
            var fg = max(0, min(255, Int(bg * (Float32(1.0) - a) + min(Float32(255.0), cg) * a + Float32(0.5))))
            var fb = max(0, min(255, Int(bb * (Float32(1.0) - a) + min(Float32(255.0), cb) * a + Float32(0.5))))
            out[idx] = UInt32(0xFF000000) | (UInt32(fr) << UInt32(16)) | (UInt32(fg) << UInt32(8)) | UInt32(fb)

    return out^


def draw_glass_surface(
    mut dl: UiDrawList,
    x: Float32,
    y: Float32,
    w: Float32,
    h: Float32,
    radius: Float32,
    mat: GlassMaterialParams,
    rim_boost: Float32 = Float32(0.0),
    smin_k: Float32 = Float32(0.0),
):
    """Emits a GPU `PRIM_GLASS_LENS` optical surface (Snell IOR + RGB dispersion + blur + smin + Fresnel)."""
    var fill_a = Int(Float32(42.0) + mat.tint_strength * Float32(130.0))
    var fill_col = _with_alpha(mat.tint_rgba, fill_a)
    var border_a = Int(min(Float32(235.0), Float32(95.0) + mat.specular_strength * Float32(80.0) + rim_boost * Float32(60.0)))
    var rim_col = rgba8(235, 246, 255, border_a)
    dl.add_ambient_shadow(x, y, w, h, radius, Float32(12.0), 96, Float32(3.0))
    dl.add_glass_lens(
        x,
        y,
        w,
        h,
        fill_col,
        rim_col,
        radius,
        mat.ior,
        mat.dispersion,
        Float32(max(2, mat.blur_radius_px * 2)),
        smin_k,
        mat.bevel_width_px,
        mat.specular_strength + rim_boost * Float32(0.35),
        True,
    )
    # Specular top bevel glint
    var glint_h = max(Float32(1.5), min(Float32(3.0), h * Float32(0.12)))
    var inset = min(radius * Float32(0.45), w * Float32(0.15))
    if w > inset * Float32(2.0) + Float32(4.0):
        dl.add_rect(
            x + inset,
            y + Float32(1.5),
            w - inset * Float32(2.0),
            glint_h,
            rgba8(255, 255, 255, Int(Float32(95.0) + rim_boost * Float32(70.0))),
            glint_h * Float32(0.5),
        )


# ---------------------------------------------------------------------------
# 2. Verb-Named Spring-Physics Glass Controls
# ---------------------------------------------------------------------------


struct GlassButton(Copyable, Movable):
    """Verb: Press — clear or tinted glass lens that swells smoothly under hover/press."""
    var label: String
    var mat: GlassMaterialParams
    var hovered: Bool
    var pressed: Bool
    var swell_spring: UiSpring
    var rim_spring: UiSpring

    def __init__(out self, label: String = "Button", mat: GlassMaterialParams = GlassMaterialParams.clear()):
        self.label = label
        self.mat = mat
        self.hovered = False
        self.pressed = False
        self.swell_spring = UiSpring.create(Float32(1.0), SpringConfig.snappy())
        self.rim_spring = UiSpring.create(Float32(0.0), SpringConfig.snappy())

    def set_pointer(mut self, hovered: Bool, pressed: Bool):
        self.hovered = hovered
        self.pressed = pressed
        var target_scale = Float32(1.055) if pressed else (Float32(1.025) if hovered else Float32(1.0))
        var target_rim = Float32(1.0) if pressed else (Float32(0.55) if hovered else Float32(0.0))
        self.swell_spring.set_target(target_scale)
        self.rim_spring.set_target(target_rim)

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        _ = self.swell_spring.step(dt, mode)
        _ = self.rim_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        return self.swell_spring.is_settled() and self.rim_spring.is_settled()

    def lens_shape(self, x: Float32, y: Float32, w: Float32, h: Float32) -> GlassLensShape:
        var s = self.swell_spring.value
        var sw = w * s
        var sh = h * s
        return GlassLensShape.pill(x - (sw - w) * Float32(0.5), y - (sh - h) * Float32(0.5), sw, sh, sh * Float32(0.5))

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, w: Float32, h: Float32):
        var s = self.swell_spring.value
        var sw = w * s
        var sh = h * s
        var sx = x - (sw - w) * Float32(0.5)
        var sy = y - (sh - h) * Float32(0.5)
        draw_glass_surface(dl, sx, sy, sw, sh, sh * Float32(0.5), self.mat, self.rim_spring.value)
        _ = theme

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        self.render(dl, theme, r.x, r.y, r.w, r.h)


struct GlassActionButton(Copyable, Movable):
    """Verb: Merge — async action pill whose trailing droplet melts into the body via `smin`."""
    var label: String
    var state: Int
    var mat: GlassMaterialParams
    var merge_spring: UiSpring  # 0 = separated droplet, 1 = fully melted into body
    var swell_spring: UiSpring

    def __init__(out self, label: String = "Deploy", mat: GlassMaterialParams = GlassMaterialParams.clear()):
        self.label = label
        self.state = GLASS_ACTION_IDLE
        self.mat = mat
        self.merge_spring = UiSpring.create(Float32(0.0), SpringConfig.drawer())
        self.swell_spring = UiSpring.create(Float32(1.0), SpringConfig.snappy())

    def trigger(mut self):
        self.state = GLASS_ACTION_MERGING
        self.merge_spring.set_target(Float32(1.0))
        self.swell_spring.set_target(Float32(1.04))

    def set_busy(mut self):
        self.state = GLASS_ACTION_BUSY
        self.merge_spring.set_target(Float32(1.0))
        self.swell_spring.set_target(Float32(1.0))

    def set_done(mut self):
        self.state = GLASS_ACTION_DONE
        self.merge_spring.set_target(Float32(1.0))
        self.swell_spring.set_target(Float32(1.02))

    def reset(mut self):
        self.state = GLASS_ACTION_IDLE
        self.merge_spring.set_target(Float32(0.0))
        self.swell_spring.set_target(Float32(1.0))

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        _ = self.merge_spring.step(dt, mode)
        _ = self.swell_spring.step(dt, mode)
        if self.state == GLASS_ACTION_MERGING and self.merge_spring.value > Float32(0.95):
            self.state = GLASS_ACTION_BUSY

    def is_settled(self) -> Bool:
        return self.merge_spring.is_settled() and self.swell_spring.is_settled()

    def lens_shape(self, x: Float32, y: Float32, w: Float32, h: Float32) -> GlassLensShape:
        var m = _clamp01(self.merge_spring.value)
        var s = self.swell_spring.value
        var bw = w * s
        var bh = h * s
        var cx = x + bw * Float32(0.5)
        var cy = y + bh * Float32(0.5)
        var drop_r = bh * Float32(0.46)
        # Droplet starts detached to the right (`+gap`) and slides into the pill right cap as m -> 1
        var gap = (Float32(1.0) - m) * (drop_r * Float32(1.55))
        var drop_cx = cx + bw * Float32(0.5) + drop_r * Float32(0.35) + gap - m * drop_r * Float32(0.85)
        # Smooth-min bridge peaks during the mid-merge transition!
        var smooth_k = Float32(6.0) + Float32(14.0) * (Float32(1.0) - abs(m * Float32(2.0) - Float32(1.0))) + m * Float32(8.0)
        return GlassLensShape(cx, cy, bw * Float32(0.5), bh * Float32(0.5), bh * Float32(0.5), True, drop_cx, cy, drop_r, smooth_k)

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, w: Float32, h: Float32):
        var ls = self.lens_shape(x, y, w, h)
        var bw = ls.half_w * Float32(2.0)
        var bh = ls.half_h * Float32(2.0)
        draw_glass_surface(dl, ls.cx - ls.half_w, ls.cy - ls.half_h, bw, bh, ls.radius, self.mat, Float32(0.4), ls.smooth_k)
        if ls.has_droplet and ls.drop_r > Float32(1.0):
            var d = ls.drop_r * Float32(2.0)
            draw_glass_surface(dl, ls.drop_cx - ls.drop_r, ls.drop_cy - ls.drop_r, d, d, ls.drop_r, self.mat, Float32(0.5), ls.smooth_k)
        _ = theme

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        self.render(dl, theme, r.x, r.y, r.w, r.h)


struct GlassTabs(Copyable, Movable):
    """Verb: Travel — segmented tabs whose refracting glass lens stretches with travel velocity."""
    var tab_count: Int
    var active_idx: Int
    var mat: GlassMaterialParams
    var pos_spring: UiSpring

    def __init__(out self, tab_count: Int = 3, initial_idx: Int = 0, mat: GlassMaterialParams = GlassMaterialParams.clear()):
        self.tab_count = max(1, tab_count)
        self.active_idx = max(0, min(self.tab_count - 1, initial_idx))
        self.mat = mat
        self.pos_spring = UiSpring.create(Float32(self.active_idx), SpringConfig.snappy())

    def select(mut self, idx: Int):
        var clamped = max(0, min(self.tab_count - 1, idx))
        self.active_idx = clamped
        self.pos_spring.set_target(Float32(clamped))

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        _ = self.pos_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        return self.pos_spring.is_settled()

    def stretch_factor(self) -> Float32:
        return Float32(1.0) + min(Float32(0.28), abs(self.pos_spring.velocity) * Float32(0.035))

    def lens_shape(self, x: Float32, y: Float32, total_w: Float32, h: Float32) -> GlassLensShape:
        var seg_w = total_w / Float32(self.tab_count)
        var stretch = self.stretch_factor()
        var pill_w = seg_w * stretch
        var center_x = x + (self.pos_spring.value + Float32(0.5)) * seg_w
        return GlassLensShape.pill(center_x - pill_w * Float32(0.5), y + Float32(2.0), pill_w, h - Float32(4.0), (h - Float32(4.0)) * Float32(0.5))

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, total_w: Float32, h: Float32):
        # Track recessed background + traveling refracting glass lens pill
        dl.add_rect(x, y, total_w, h, rgba8(16, 20, 28, 175), h * Float32(0.5))
        var ls = self.lens_shape(x, y, total_w, h)
        draw_glass_surface(
            dl,
            ls.cx - ls.half_w,
            ls.cy - ls.half_h,
            ls.half_w * Float32(2.0),
            ls.half_h * Float32(2.0),
            ls.radius,
            self.mat,
            Float32(0.35),
        )
        _ = theme

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        self.render(dl, theme, r.x, r.y, r.w, r.h)


struct GlassSlideToConfirm(Copyable, Movable):
    """Verb: Drag — slide-to-confirm track; springs back if released early, locks at threshold."""
    var threshold: Float32
    var dragging: Bool
    var confirmed: Bool
    var mat: GlassMaterialParams
    var thumb_spring: UiSpring
    var swell_spring: UiSpring

    def __init__(out self, threshold: Float32 = Float32(0.88), mat: GlassMaterialParams = GlassMaterialParams.clear()):
        self.threshold = max(Float32(0.5), min(Float32(0.99), threshold))
        self.dragging = False
        self.confirmed = False
        self.mat = mat
        self.thumb_spring = UiSpring.create(Float32(0.0), SpringConfig.snappy())
        self.swell_spring = UiSpring.create(Float32(1.0), SpringConfig.snappy())

    def begin_drag(mut self):
        if self.confirmed:
            return
        self.dragging = True
        self.swell_spring.set_target(Float32(1.08))

    def drag_to(mut self, progress_01: Float32):
        if self.confirmed:
            return
        var p = _clamp01(progress_01)
        self.dragging = True
        self.thumb_spring.snap(p)

    def end_drag(mut self):
        self.dragging = False
        self.swell_spring.set_target(Float32(1.0))
        if self.thumb_spring.value >= self.threshold:
            self.confirmed = True
            self.thumb_spring.set_target(Float32(1.0))
        else:
            self.thumb_spring.set_target(Float32(0.0))

    def reset(mut self):
        self.dragging = False
        self.confirmed = False
        self.thumb_spring.set_target(Float32(0.0))
        self.swell_spring.set_target(Float32(1.0))

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        if not self.dragging:
            _ = self.thumb_spring.step(dt, mode)
        _ = self.swell_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        return (not self.dragging) and self.thumb_spring.is_settled() and self.swell_spring.is_settled()

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, w: Float32, h: Float32):
        var r = h * Float32(0.5)
        dl.add_rect(x, y, w, h, rgba8(16, 20, 28, 185), r)
        var pad = Float32(3.0)
        var knob_h = max(Float32(12.0), (h - pad * Float32(2.0)) * self.swell_spring.value)
        var knob_w = max(knob_h, min(w * Float32(0.36), knob_h * Float32(1.45)))
        var travel = max(Float32(0.0), w - pad * Float32(2.0) - knob_w)
        var kx = x + pad + travel * _clamp01(self.thumb_spring.value)
        var ky = y + (h - knob_h) * Float32(0.5)
        draw_glass_surface(dl, kx, ky, knob_w, knob_h, knob_h * Float32(0.5), self.mat, Float32(0.5) if self.dragging else Float32(0.2))
        _ = theme

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        self.render(dl, theme, r.x, r.y, r.w, r.h)


struct GlassSwitch(Copyable, Movable):
    """Verb: Flip — on/off switch whose knob swells into clear glass while crossing the track."""
    var checked: Bool
    var mat: GlassMaterialParams
    var pos_spring: UiSpring
    var swell_spring: UiSpring

    def __init__(out self, checked: Bool = False, mat: GlassMaterialParams = GlassMaterialParams.clear()):
        self.checked = checked
        self.mat = mat
        self.pos_spring = UiSpring.create(Float32(1.0) if checked else Float32(0.0), SpringConfig.snappy())
        self.swell_spring = UiSpring.create(Float32(1.0), SpringConfig.snappy())

    def toggle(mut self):
        self.checked = not self.checked
        self.pos_spring.set_target(Float32(1.0) if self.checked else Float32(0.0))

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        _ = self.pos_spring.step(dt, mode)
        # Knob swells into clear glass mid-travel and settles back at endpoints
        var mid = Float32(1.0) - abs(self.pos_spring.value * Float32(2.0) - Float32(1.0))
        self.swell_spring.set_target(Float32(1.0) + mid * Float32(0.24))
        _ = self.swell_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        return self.pos_spring.is_settled() and self.swell_spring.is_settled()

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, w: Float32, h: Float32):
        var track_col = theme.accent_primary if self.checked else rgba8(46, 54, 68, 210)
        dl.add_rect(x, y, w, h, track_col, h * Float32(0.5))
        var pad = Float32(2.5)
        var knob_d = max(Float32(10.0), (h - pad * Float32(2.0)) * self.swell_spring.value)
        var travel = max(Float32(0.0), w - pad * Float32(2.0) - (h - pad * Float32(2.0)))
        var cx = x + pad + (h - pad * Float32(2.0)) * Float32(0.5) + travel * _clamp01(self.pos_spring.value)
        var cy = y + h * Float32(0.5)
        draw_glass_surface(dl, cx - knob_d * Float32(0.5), cy - knob_d * Float32(0.5), knob_d, knob_d, knob_d * Float32(0.5), self.mat, Float32(0.45))

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        self.render(dl, theme, r.x, r.y, r.w, r.h)


struct GlassRangeSlider(Copyable, Movable):
    """Verb: Slide — range slider whose glass pill opens into a wide refracting lens while held."""
    var value_01: Float32
    var holding: Bool
    var mat: GlassMaterialParams
    var pos_spring: UiSpring
    var lens_scale_spring: UiSpring

    def __init__(out self, initial_01: Float32 = Float32(0.5), mat: GlassMaterialParams = GlassMaterialParams.clear()):
        var v = _clamp01(initial_01)
        self.value_01 = v
        self.holding = False
        self.mat = mat
        self.pos_spring = UiSpring.create(v, SpringConfig.snappy())
        self.lens_scale_spring = UiSpring.create(Float32(1.0), SpringConfig.snappy())

    def set_holding(mut self, holding: Bool):
        self.holding = holding
        self.lens_scale_spring.set_target(Float32(1.45) if holding else Float32(1.0))

    def set_value(mut self, value_01: Float32):
        self.value_01 = _clamp01(value_01)
        self.pos_spring.set_target(self.value_01)

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        _ = self.pos_spring.step(dt, mode)
        _ = self.lens_scale_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        return self.pos_spring.is_settled() and self.lens_scale_spring.is_settled()

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, w: Float32, h: Float32):
        var bar_h = max(Float32(4.0), h * Float32(0.28))
        var bar_y = y + (h - bar_h) * Float32(0.5)
        dl.add_rect(x, bar_y, w, bar_h, rgba8(34, 42, 56, 200), bar_h * Float32(0.5))
        var t = _clamp01(self.pos_spring.value)
        dl.add_rect(x, bar_y, max(Float32(2.0), w * t), bar_h, theme.accent_primary, bar_h * Float32(0.5))
        var pill_h = max(Float32(14.0), h * Float32(0.82) * self.lens_scale_spring.value)
        var pill_w = max(pill_h, pill_h * Float32(1.45))
        var px = x + w * t - pill_w * Float32(0.5)
        var py = y + (h - pill_h) * Float32(0.5)
        draw_glass_surface(dl, px, py, pill_w, pill_h, pill_h * Float32(0.5), self.mat, Float32(0.55) if self.holding else Float32(0.2))

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        self.render(dl, theme, r.x, r.y, r.w, r.h)


struct GlassCard(Copyable, Movable):
    """Verb: Hold — frosted glass card whose rim bends moving backdrops."""
    var title: String
    var live_backdrop: Bool
    var mat: GlassMaterialParams

    def __init__(out self, title: String = "", live_backdrop: Bool = False):
        self.title = title
        self.live_backdrop = live_backdrop
        self.mat = GlassMaterialParams.frosted()

    def render(self, mut dl: UiDrawList, x: Float32, y: Float32, w: Float32, h: Float32, radius: Float32 = Float32(16.0)):
        draw_glass_surface(dl, x, y, w, h, radius, self.mat, Float32(0.15))

    def render_rect(self, mut dl: UiDrawList, r: RectF, radius: Float32 = Float32(16.0)):
        self.render(dl, r.x, r.y, r.w, r.h, radius)


struct GlassToastEntry(Copyable, Movable):
    var id: Int
    var message: String
    var dismissed: Bool
    var enter_spring: UiSpring
    var swipe_x_spring: UiSpring

    def __init__(out self, id: Int, message: String):
        self.id = id
        self.message = message
        self.dismissed = False
        self.enter_spring = UiSpring.create(Float32(0.0), SpringConfig.drawer())
        self.enter_spring.set_target(Float32(1.0))
        self.swipe_x_spring = UiSpring.create(Float32(0.0), SpringConfig.snappy())


struct GlassToaster(Copyable, Movable):
    """Verb: Arrive — stacked frosted glass toast queue with spring arrival & swipe dismissal."""
    var next_id: Int
    var entries: List[GlassToastEntry]

    def __init__(out self):
        self.next_id = 1
        self.entries = List[GlassToastEntry]()

    def push(mut self, message: String) -> Int:
        var tid = self.next_id
        self.next_id += 1
        self.entries.append(GlassToastEntry(tid, message))
        return tid

    def dismiss(mut self, id: Int):
        for i in range(len(self.entries)):
            if self.entries[i].id == id:
                self.entries[i].dismissed = True
                self.entries[i].enter_spring.set_target(Float32(0.0))
                self.entries[i].swipe_x_spring.set_target(Float32(280.0))
                break

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        var kept = List[GlassToastEntry]()
        for i in range(len(self.entries)):
            var e = self.entries[i].copy()
            _ = e.enter_spring.step(dt, mode)
            _ = e.swipe_x_spring.step(dt, mode)
            if e.dismissed and e.enter_spring.value < Float32(0.02):
                continue
            kept.append(e^)
        self.entries = kept^

    def active_count(self) -> Int:
        return len(self.entries)

    def is_settled(self) -> Bool:
        for i in range(len(self.entries)):
            if not (self.entries[i].enter_spring.is_settled() and self.entries[i].swipe_x_spring.is_settled()):
                return False
        return True


# ---------------------------------------------------------------------------
# 3. Single-Context Idle-Sleeping `GlassStage` Scheduler
# ---------------------------------------------------------------------------


struct GlassStage(Copyable, Movable):
    """Coordinates glass surfaces on one context, pausing rendering completely when idle."""
    var anim_mode: Int
    var needs_redraw: Bool
    var active_frames: Int
    var idle_frames: Int

    def __init__(out self, anim_mode: Int = UI_ANIM_NORMAL):
        self.anim_mode = anim_mode
        self.needs_redraw = True
        self.active_frames = 0
        self.idle_frames = 0

    def set_reduced_motion(mut self, reduced: Bool):
        self.anim_mode = UI_ANIM_REDUCED if reduced else UI_ANIM_NORMAL
        self.needs_redraw = True

    def sync_activity(mut self, any_unsettled: Bool, live_backdrop: Bool = False) -> Bool:
        """Returns True only when a glass surface moved or a live backdrop requires redraw."""
        if any_unsettled or live_backdrop:
            self.needs_redraw = True
            self.active_frames += 1
        else:
            self.needs_redraw = False
            self.idle_frames += 1
        return self.needs_redraw
