"""Edge-Unmixing Chroma-Plate Alpha Keyer & Seamless Loop-Point Finder (`flint.studio.motion_prep`).

100% Pure Mojo 1.2 (MIT clean-room adaptation of `Moh4696/open-3d-skills` `alpha-cutout` + `motion-assets`):
  - Per-frame border key-plate colour estimator (`estimate_key_plate_color`).
  - Chroma-plate keyer (`key_chroma_frame`) with spill suppression and exact linear foreground
    edge unmixing `C_fg = (C - (1 - a) * C_bg) / a` eliminating coloured halo fringes.
  - Safari/universal **stacked-alpha** packer (`pack_stacked_alpha_frame`, top = RGB, bottom = luma alpha)
    and lossless unpacker (`unpack_stacked_alpha_frame`).
  - Pairwise frame-similarity loop-point finder (`find_best_loop_window`, L1 RGB + Sobel gradient
    edge distance) and raised-cosine crossfade loop seam blender (`apply_loop_crossfade`).
"""
from std.collections import List
from std.math import abs, cos, max, min, sqrt

from flint.core.math import Vec3


comptime _PI: Float32 = 3.14159265


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    return (
        (UInt32(max(0, min(255, a))) << 24)
        | (UInt32(max(0, min(255, r))) << 16)
        | (UInt32(max(0, min(255, g))) << 8)
        | UInt32(max(0, min(255, b)))
    )


# ---------------------------------------------------------------------------
# 1. Per-Frame Key-Plate Estimation, Edge-Unmixing Alpha Keyer & Stacked-Alpha
# ---------------------------------------------------------------------------


def estimate_key_plate_color(pixels: List[UInt32], width: Int, height: Int) -> Vec3:
    """Estimates the normalized RGB `[0, 1]` key-plate colour from frame borders."""
    if width <= 0 or height <= 0 or len(pixels) < width * height:
        return Vec3(0.0, 1.0, 0.0)
    var rs = Float64(0.0)
    var gs = Float64(0.0)
    var bs = Float64(0.0)
    var cnt = 0
    for x in range(width):
        var p0 = pixels[x]
        var p1 = pixels[(height - 1) * width + x]
        rs += Float64((p0 >> 16) & 255) + Float64((p1 >> 16) & 255)
        gs += Float64((p0 >> 8) & 255) + Float64((p1 >> 8) & 255)
        bs += Float64(p0 & 255) + Float64(p1 & 255)
        cnt += 2
    for y in range(1, height - 1):
        var p0 = pixels[y * width]
        var p1 = pixels[y * width + (width - 1)]
        rs += Float64((p0 >> 16) & 255) + Float64((p1 >> 16) & 255)
        gs += Float64((p0 >> 8) & 255) + Float64((p1 >> 8) & 255)
        bs += Float64(p0 & 255) + Float64(p1 & 255)
        cnt += 2
    var inv = 1.0 / Float64(max(1, cnt) * 255)
    return Vec3(Float32(rs * inv), Float32(gs * inv), Float32(bs * inv))


@fieldwise_init
struct KeyerConfig(Copyable, ImplicitlyCopyable, Movable):
    var key_color: Vec3
    var auto_plate: Bool
    var low_thresh: Float32
    var high_thresh: Float32
    var spill_strength: Float32
    var unmix_edges: Bool

    @staticmethod
    def auto_default() -> Self:
        return Self(Vec3(0.0, 1.0, 0.0), True, Float32(0.14), Float32(0.78), Float32(0.65), True)


@fieldwise_init
struct KeyerStats(Copyable, ImplicitlyCopyable, Movable):
    var plate_r: Float32
    var plate_g: Float32
    var plate_b: Float32
    var transparent_pixels: Int
    var edge_pixels: Int
    var opaque_pixels: Int


def key_chroma_frame(
    pixels: List[UInt32],
    width: Int,
    height: Int,
    cfg: KeyerConfig,
) -> Tuple[List[UInt32], KeyerStats]:
    """Keys a frame against its chroma plate with spill suppression and foreground edge unmixing."""
    var n = width * height
    var out = List[UInt32](length=n, fill=UInt32(0))
    var plate = estimate_key_plate_color(pixels, width, height) if cfg.auto_plate else cfg.key_color
    var lo = max(Float32(1e-4), cfg.low_thresh)
    var hi = max(lo + Float32(1e-3), cfg.high_thresh)
    var inv_span = Float32(1.0) / (hi - lo)

    var n_trans = 0
    var n_edge = 0
    var n_opaque = 0

    for i in range(n):
        var p = pixels[i]
        var r = Float32((p >> 16) & 255) / Float32(255.0)
        var g = Float32((p >> 8) & 255) / Float32(255.0)
        var b = Float32(p & 255) / Float32(255.0)

        var dr = r - plate.x
        var dg = g - plate.y
        var db = b - plate.z
        var dist = sqrt(dr * dr + dg * dg + db * db)
        var alpha = _clamp01((dist - lo) * inv_span)

        if alpha <= Float32(0.004):
            n_trans += 1
            out[i] = UInt32(0)
            continue

        var fr = r
        var fg = g
        var fb = b

        # Exact edge unmixing: C_fg = (C - (1 - a) * C_bg) / a
        if cfg.unmix_edges and alpha < Float32(0.996):
            n_edge += 1
            var inv_a = Float32(1.0) / max(Float32(0.08), alpha)
            var om = Float32(1.0) - alpha
            fr = _clamp01((r - om * plate.x) * inv_a)
            fg = _clamp01((g - om * plate.y) * inv_a)
            fb = _clamp01((b - om * plate.z) * inv_a)
        else:
            n_opaque += 1

        # Key-plate spill suppression on dominant plate channel
        if cfg.spill_strength > Float32(0.0):
            if plate.y >= plate.x and plate.y >= plate.z:
                var avg_rb = Float32(0.5) * (fr + fb)
                if fg > avg_rb:
                    fg = fg - (fg - avg_rb) * cfg.spill_strength * (Float32(1.0) - alpha * Float32(0.5))
            elif plate.z >= plate.x and plate.z >= plate.y:
                var avg_rg = Float32(0.5) * (fr + fg)
                if fb > avg_rg:
                    fb = fb - (fb - avg_rg) * cfg.spill_strength * (Float32(1.0) - alpha * Float32(0.5))

        out[i] = _pack_argb(
            Int(alpha * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(fr) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(fg) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(fb) * Float32(255.0) + Float32(0.5)),
        )

    return (out^, KeyerStats(plate.x, plate.y, plate.z, n_trans, n_edge, n_opaque))


def pack_stacked_alpha_frame(rgba_pixels: List[UInt32], width: Int, height: Int) -> List[UInt32]:
    """Packs RGBA into Safari-compatible `width x (2*height)` stacked-alpha (RGB top, luma alpha bottom)."""
    var n = width * height
    var out = List[UInt32](length=n * 2, fill=_pack_argb(255, 0, 0, 0))
    for i in range(n):
        var p = rgba_pixels[i]
        var a = Int((p >> 24) & 255)
        var r = Int((p >> 16) & 255)
        var g = Int((p >> 8) & 255)
        var b = Int(p & 255)
        out[i] = _pack_argb(255, r, g, b)
        out[n + i] = _pack_argb(255, a, a, a)
    return out^


def unpack_stacked_alpha_frame(stacked: List[UInt32], width: Int, height: Int) -> List[UInt32]:
    """Unpacks a `width x (2*height)` stacked-alpha frame back into `width x height` ARGB."""
    var n = width * height
    var out = List[UInt32](length=n, fill=UInt32(0))
    if len(stacked) < n * 2:
        return out^
    for i in range(n):
        var rgb = stacked[i]
        var al = stacked[n + i]
        var a = Int((al >> 16) & 255)
        out[i] = _pack_argb(a, Int((rgb >> 16) & 255), Int((rgb >> 8) & 255), Int(rgb & 255))
    return out^


# ---------------------------------------------------------------------------
# 2. Seamless Loop-Point Finder & Cosine Crossfade Bridge
# ---------------------------------------------------------------------------


@fieldwise_init
struct LoopCandidate(Copyable, ImplicitlyCopyable, Movable):
    var start_idx: Int
    var end_idx: Int
    var seam_l1: Float32
    var seam_grad: Float32
    var total_score: Float32
    var length: Int


def _downsample_thumb(pixels: List[UInt32], w: Int, h: Int, tw: Int, th: Int) -> List[Float32]:
    var out = List[Float32](capacity=tw * th * 3)
    for ty in range(th):
        var sy = min(h - 1, (ty * h) // th)
        for tx in range(tw):
            var sx = min(w - 1, (tx * w) // tw)
            var p = pixels[sy * w + sx]
            out.append(Float32((p >> 16) & 255) / Float32(255.0))
            out.append(Float32((p >> 8) & 255) / Float32(255.0))
            out.append(Float32(p & 255) / Float32(255.0))
    return out^


def find_best_loop_window(
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    min_len: Int = 6,
    max_len: Int = 0,
) -> LoopCandidate:
    """Finds the cleanest `(start_idx, end_idx)` seamless loop seam by RGB L1 + edge-gradient distance."""
    var nf = len(frames)
    if nf < 2:
        return LoopCandidate(0, 0, Float32(0.0), Float32(0.0), Float32(0.0), nf)
    var lo_len = max(2, min(min_len, nf - 1))
    var hi_len = (nf - 1) if max_len <= 0 else min(nf - 1, max(lo_len, max_len))

    comptime TW: Int = 24
    comptime TH: Int = 24
    var thumbs = List[List[Float32]](capacity=nf)
    for fi in range(nf):
        thumbs.append(_downsample_thumb(frames[fi], width, height, TW, TH))

    var best = LoopCandidate(0, lo_len, Float32(1e9), Float32(1e9), Float32(1e9), lo_len)
    var inv_pix = Float32(1.0) / Float32(TW * TH)

    for i in range(nf):
        for j in range(i + lo_len, min(nf, i + hi_len + 1)):
            ref a = thumbs[i]
            ref b = thumbs[j]
            var l1 = Float32(0.0)
            var grad = Float32(0.0)
            for y in range(TH):
                for x in range(TW):
                    var idx = (y * TW + x) * 3
                    var d = (
                        abs(a[idx] - b[idx])
                        + abs(a[idx + 1] - b[idx + 1])
                        + abs(a[idx + 2] - b[idx + 2])
                    ) * Float32(0.33333334)
                    l1 += d
                    if x + 1 < TW:
                        var nidx = idx + 3
                        var ga = abs(a[nidx] - a[idx]) + abs(a[nidx + 1] - a[idx + 1])
                        var gb = abs(b[nidx] - b[idx]) + abs(b[nidx + 1] - b[idx + 1])
                        grad += abs(ga - gb) * Float32(0.5)
            l1 *= inv_pix
            grad *= inv_pix
            var score = l1 + grad * Float32(0.5)
            if score < best.total_score:
                best = LoopCandidate(i, j, l1, grad, score, j - i)
    return best


def apply_loop_crossfade(
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    blend_frames: Int = 4,
) -> List[List[UInt32]]:
    """Crossfades the last `blend_frames` smoothly into the opening frames with raised-cosine weights."""
    var nf = len(frames)
    var out = List[List[UInt32]](capacity=nf)
    var k = max(0, min(blend_frames, nf // 3))
    if k == 0 or nf < 3:
        for i in range(nf):
            out.append(frames[i].copy())
        return out^

    var out_n = nf - k
    var npix = width * height
    for i in range(out_n):
        if i >= out_n - k:
            var bi = i - (out_n - k)
            var t = Float32(bi + 1) / Float32(k + 1)
            var w_head = Float32(0.5) - Float32(0.5) * cos(t * _PI)
            var w_tail = Float32(1.0) - w_head
            ref f_tail = frames[i]
            ref f_head = frames[bi]
            var blended = List[UInt32](capacity=npix)
            for p in range(npix):
                var c0 = f_tail[p]
                var c1 = f_head[p]
                var a = Int(Float32((c0 >> 24) & 255) * w_tail + Float32((c1 >> 24) & 255) * w_head + Float32(0.5))
                var r = Int(Float32((c0 >> 16) & 255) * w_tail + Float32((c1 >> 16) & 255) * w_head + Float32(0.5))
                var g = Int(Float32((c0 >> 8) & 255) * w_tail + Float32((c1 >> 8) & 255) * w_head + Float32(0.5))
                var b = Int(Float32(c0 & 255) * w_tail + Float32(c1 & 255) * w_head + Float32(0.5))
                blended.append(_pack_argb(a, r, g, b))
            out.append(blended^)
        else:
            out.append(frames[i].copy())
    return out^
