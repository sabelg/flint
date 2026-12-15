"""Multi-Pass 3D Product Render-Reel Engine & Reference Beat-Sheet Analyzer (`flint.studio.render_reel`).

100% Pure Mojo 1.2 (MIT clean-room adaptation of `Moh4696/open-3d-skills` `render-reel`):
  - Deterministic `render_reel_frame(mesh, t)` multi-pass 3D software renderer:
      * Pass 0 (`coral_hero`): Coral studio light-box hero shot with warm rim light.
      * Pass 1 (`mono_mirror`): Monochrome studio with vertical mirror-floor reflection & HUD ticks.
      * Pass 2 (`finish_scan`): Scan-line finish colour swap (cobalt/obsidian/crimson/alabaster/tangerine/graphite)
        plus sliding frosted-glass spec slab.
      * Pass 3 (`wire_dust`): Progressive wireframe draw-on -> radial particle dust burst -> solid reveal.
  - Pure-Mojo Reference Beat-Sheet Analyzer (`analyze_reel_frames`): per-frame motion energy,
    luminance, colourfulness, automatic cut detection, shot pacing classification, `beats.json`
    serializer, and timeline chart PNG renderer (zero OpenCV/ffmpeg/Python).
  - Direct export to animated `.gif`, lossless `.y4m`, `beats.json`, timeline `.png`, and offline HTML5 player.
"""
from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt

from flint.assets.image import encode_png
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.sketch.stage_capture import write_animated_gif
from flint.studio.html_escape import html_escape, script_safe_json
from flint.studio.mp4_muxer import (
    Jpeg420EncoderContext,
    Mp4StreamWriter,
    mux_mp4_mjpeg_frames,
    write_mp4_bytes_durable,
)
from flint.studio.video_render import synthesize_beat_pcm_slice_i16, write_y4m_video


comptime REEL_PASS_CORAL_HERO: Int = 0
comptime REEL_PASS_MONO_MIRROR: Int = 1
comptime REEL_PASS_FINISH_SCAN: Int = 2
comptime REEL_PASS_WIRE_DUST: Int = 3

comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    var aa = UInt32(max(0, min(255, a)))
    var rr = UInt32(max(0, min(255, r)))
    var gg = UInt32(max(0, min(255, g)))
    var bb = UInt32(max(0, min(255, b)))
    return (aa << 24) | (rr << 16) | (gg << 8) | bb


@always_inline
def _blend_argb(dst: UInt32, r: Float32, g: Float32, b: Float32, alpha: Float32) -> UInt32:
    var a = _clamp01(alpha)
    var inv = Float32(1.0) - a
    var dr = Float32((dst >> 16) & 255)
    var dg = Float32((dst >> 8) & 255)
    var db = Float32(dst & 255)
    return _pack_argb(
        255,
        Int(dr * inv + r * a + Float32(0.5)),
        Int(dg * inv + g * a + Float32(0.5)),
        Int(db * inv + b * a + Float32(0.5)),
    )


@always_inline
def _ease_in_out(t: Float32) -> Float32:
    var x = _clamp01(t)
    return x * x * (Float32(3.0) - Float32(2.0) * x)


@always_inline
def _mesh_center_radius(mesh: NativeMesh) -> Tuple[Vec3, Float32]:
    var nv = len(mesh.positions) // 3
    if nv == 0:
        return (Vec3(), Float32(1.0))
    var mn = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var mx = mn
    for i in range(1, nv):
        var x = mesh.positions[i * 3]
        var y = mesh.positions[i * 3 + 1]
        var z = mesh.positions[i * 3 + 2]
        mn = Vec3(min(mn.x, x), min(mn.y, y), min(mn.z, z))
        mx = Vec3(max(mx.x, x), max(mx.y, y), max(mx.z, z))
    var c = (mn + mx) * Float32(0.5)
    var h = (mx - mn) * Float32(0.5)
    var r = max(Float32(1e-3), sqrt(h.x * h.x + h.y * h.y + h.z * h.z))
    return (c, r)


@always_inline
def _rot_y_x(p: Vec3, yaw: Float32, pitch: Float32) -> Vec3:
    var cy = cos(yaw); var sy = sin(yaw)
    var cp = cos(pitch); var sp = sin(pitch)
    var x1 = p.x * cy + p.z * sy
    var z1 = -p.x * sy + p.z * cy
    var y2 = p.y * cp - z1 * sp
    var z2 = p.y * sp + z1 * cp
    return Vec3(x1, y2, z2)


@always_inline
def _finish_palette(idx: Int) -> Vec3:
    var k = idx % 6
    if k == 0:
        return Vec3(46.0, 114.0, 214.0)   # Cobalt
    if k == 1:
        return Vec3(34.0, 38.0, 44.0)     # Obsidian
    if k == 2:
        return Vec3(204.0, 48.0, 56.0)    # Crimson
    if k == 3:
        return Vec3(236.0, 234.0, 228.0)  # Alabaster
    if k == 4:
        return Vec3(235.0, 112.0, 46.0)   # Tangerine
    return Vec3(92.0, 98.0, 108.0)        # Graphite


def _draw_line_aa(
    mut pixels: List[UInt32],
    w: Int,
    h: Int,
    x0: Int,
    y0: Int,
    x1: Int,
    y1: Int,
    r: Float32,
    g: Float32,
    b: Float32,
    alpha: Float32,
):
    var dx = abs(x1 - x0)
    var dy = abs(y1 - y0)
    var sx = 1 if x0 < x1 else -1
    var sy = 1 if y0 < y1 else -1
    var err = dx - dy
    var cx = x0
    var cy = y0
    var steps = 0
    var max_steps = dx + dy + 2
    while steps < max_steps:
        if cx >= 0 and cx < w and cy >= 0 and cy < h:
            var idx = cy * w + cx
            pixels[idx] = _blend_argb(pixels[idx], r, g, b, alpha)
        if cx == x1 and cy == y1:
            break
        var e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
        steps += 1


def _fill_background(mut pixels: List[UInt32], w: Int, h: Int, pass_id: Int):
    var inv_w = Float32(1.0) / Float32(max(1, w))
    var inv_h = Float32(1.0) / Float32(max(1, h))
    for y in range(h):
        var fy = Float32(y) * inv_h
        for x in range(w):
            var fx = Float32(x) * inv_w
            var dx = fx - Float32(0.5)
            var dy = fy - Float32(0.5)
            var vig = _clamp01(Float32(1.0) - (dx * dx + dy * dy) * Float32(1.15))
            var col: UInt32
            if pass_id == REEL_PASS_CORAL_HERO:
                var r = Float32(236.0) * (Float32(0.76) + Float32(0.24) * vig)
                var g = Float32(118.0) * (Float32(0.72) + Float32(0.28) * vig)
                var b = Float32(94.0) * (Float32(0.70) + Float32(0.30) * vig)
                col = _pack_argb(255, Int(r), Int(g), Int(b))
            elif pass_id == REEL_PASS_MONO_MIRROR:
                var base = Float32(28.0) + Float32(34.0) * (Float32(1.0) - fy) * vig
                if fy > Float32(0.70):
                    base *= Float32(0.65)
                col = _pack_argb(255, Int(base), Int(base + Float32(2.0)), Int(base + Float32(5.0)))
            elif pass_id == REEL_PASS_FINISH_SCAN:
                var base = Float32(226.0) - Float32(36.0) * fy
                col = _pack_argb(255, Int(base), Int(base + Float32(2.0)), Int(base + Float32(6.0)))
            else:
                var base = Float32(16.0) + Float32(26.0) * vig
                col = _pack_argb(255, Int(base), Int(base + Float32(4.0)), Int(base + Float32(10.0)))
            pixels[y * w + x] = col


def render_reel_frame(
    mesh: NativeMesh,
    t_norm_in: Float32,
    width: Int,
    height: Int,
    pass_override: Int = -1,
) -> List[UInt32]:
    """Renders one deterministic frame `t in [0, 1]` of the 4-pass 3D product render reel."""
    var w = max(32, width)
    var h = max(32, height)
    var t = _clamp01(t_norm_in)
    var pass_id: Int
    var local_t: Float32
    if pass_override >= 0 and pass_override <= 3:
        pass_id = pass_override
        local_t = t
    elif t < Float32(0.25):
        pass_id = REEL_PASS_CORAL_HERO
        local_t = t * Float32(4.0)
    elif t < Float32(0.50):
        pass_id = REEL_PASS_MONO_MIRROR
        local_t = (t - Float32(0.25)) * Float32(4.0)
    elif t < Float32(0.75):
        pass_id = REEL_PASS_FINISH_SCAN
        local_t = (t - Float32(0.50)) * Float32(4.0)
    else:
        pass_id = REEL_PASS_WIRE_DUST
        local_t = (t - Float32(0.75)) * Float32(4.0)

    var pixels = List[UInt32](length=w * h, fill=_pack_argb(255, 20, 22, 26))
    var zbuf = List[Float32](length=w * h, fill=Float32(1.0e9))
    _fill_background(pixels, w, h, pass_id)

    var cr = _mesh_center_radius(mesh)
    var center = cr[0]
    var rad = cr[1]
    var inv_rad = Float32(1.0) / rad

    # Camera orbit & push-in pacing per pass
    var yaw = Float32(0.45) + _ease_in_out(local_t) * Float32(1.45) + Float32(pass_id) * Float32(0.9)
    var pitch = Float32(0.26) + sin(local_t * _PI) * Float32(0.14)
    var cam_dist = Float32(3.15) - _ease_in_out(local_t) * Float32(0.45)
    if pass_id == REEL_PASS_FINISH_SCAN:
        # Hold camera steady during finish swap (signature open-3d-skills beat!)
        yaw = Float32(0.75) + local_t * Float32(0.20)
        cam_dist = Float32(2.75)

    var focal = Float32(min(w, h)) * Float32(1.15)
    var cx = Float32(w) * Float32(0.5)
    var cy = Float32(h) * (Float32(0.46) if pass_id == REEL_PASS_MONO_MIRROR else Float32(0.50))

    var nv = len(mesh.positions) // 3
    var nt = len(mesh.indices) // 3
    var sx = List[Float32](capacity=nv)
    var sy = List[Float32](capacity=nv)
    var sz = List[Float32](capacity=nv)
    var vx = List[Vec3](capacity=nv)

    for i in range(nv):
        var p0 = Vec3(
            (mesh.positions[i * 3] - center.x) * inv_rad,
            (mesh.positions[i * 3 + 1] - center.y) * inv_rad,
            (mesh.positions[i * 3 + 2] - center.z) * inv_rad,
        )
        var pr = _rot_y_x(p0, yaw, pitch)
        var z = max(Float32(0.25), cam_dist - pr.z)
        var inv_z = focal / z
        vx.append(pr)
        sx.append(cx + pr.x * inv_z)
        sy.append(cy - pr.y * inv_z)
        sz.append(z)

    # Lighting directions
    var light_dir = Vec3(0.48, 0.72, 0.50)
    var ll = sqrt(light_dir.x * light_dir.x + light_dir.y * light_dir.y + light_dir.z * light_dir.z)
    light_dir = Vec3(light_dir.x / ll, light_dir.y / ll, light_dir.z / ll)

    # Scan-line finish sweep state for Pass 2
    var scan_stage = local_t * Float32(4.0)
    var pal_idx = Int(floor(scan_stage))
    var scan_frac = scan_stage - Float32(pal_idx)
    var scan_x = Int(Float32(w) * scan_frac)
    var col_old = _finish_palette(pal_idx)
    var col_new = _finish_palette(pal_idx + 1)

    # Wireframe-to-dust-to-solid phases for Pass 3
    var draw_solid = pass_id != REEL_PASS_WIRE_DUST or local_t >= Float32(0.65)
    var solid_alpha = Float32(1.0)
    if pass_id == REEL_PASS_WIRE_DUST and local_t >= Float32(0.65):
        solid_alpha = _clamp01((local_t - Float32(0.65)) / Float32(0.35))

    if draw_solid:
        for ti in range(nt):
            var i0 = mesh.indices[ti * 3]
            var i1 = mesh.indices[ti * 3 + 1]
            var i2 = mesh.indices[ti * 3 + 2]
            if i0 < 0 or i0 >= nv or i1 < 0 or i1 >= nv or i2 < 0 or i2 >= nv:
                continue
            var ax = sx[i0]; var ay = sy[i0]; var az = sz[i0]
            var bx = sx[i1]; var by = sy[i1]; var bz = sz[i1]
            var px = sx[i2]; var py = sy[i2]; var pz = sz[i2]
            var area = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            if abs(area) < Float32(1e-3):
                continue
            var e1 = vx[i1] - vx[i0]
            var e2 = vx[i2] - vx[i0]
            var fnorm = Vec3(
                e1.y * e2.z - e1.z * e2.y,
                e1.z * e2.x - e1.x * e2.z,
                e1.x * e2.y - e1.y * e2.x,
            )
            var fnl = sqrt(fnorm.x * fnorm.x + fnorm.y * fnorm.y + fnorm.z * fnorm.z)
            if fnl <= Float32(1e-8):
                continue
            fnorm = Vec3(fnorm.x / fnl, fnorm.y / fnl, fnorm.z / fnl)
            if fnorm.z < Float32(0.0):
                fnorm = Vec3(-fnorm.x, -fnorm.y, -fnorm.z)

            var ndl = max(Float32(0.0), fnorm.x * light_dir.x + fnorm.y * light_dir.y + fnorm.z * light_dir.z)
            var rim = (Float32(1.0) - max(Float32(0.0), fnorm.z)) * (Float32(1.0) - max(Float32(0.0), fnorm.z))
            var spec = pow_spec(max(Float32(0.0), fnorm.z * Float32(0.72) + ndl * Float32(0.55)))
            var shade = Float32(0.22) + Float32(0.78) * ndl

            var min_x = max(0, Int(floor(min(ax, min(bx, px)))))
            var max_x = min(w - 1, Int(floor(max(ax, max(bx, px)))))
            var min_y = max(0, Int(floor(min(ay, min(by, py)))))
            var max_y = min(h - 1, Int(floor(max(ay, max(by, py)))))
            var inv_area = Float32(1.0) / area

            for y in range(min_y, max_y + 1):
                var fy = Float32(y) + Float32(0.5)
                var row = y * w
                for x in range(min_x, max_x + 1):
                    var fx = Float32(x) + Float32(0.5)
                    var w0 = ((bx - fx) * (py - fy) - (by - fy) * (px - fx)) * inv_area
                    var w1 = ((px - fx) * (ay - fy) - (py - fy) * (ax - fx)) * inv_area
                    var w2 = Float32(1.0) - w0 - w1
                    if w0 < Float32(0.0) or w1 < Float32(0.0) or w2 < Float32(0.0):
                        continue
                    var z = w0 * az + w1 * bz + w2 * pz
                    var pidx = row + x
                    if z < zbuf[pidx]:
                        zbuf[pidx] = z
                        var base_rgb: Vec3
                        if pass_id == REEL_PASS_CORAL_HERO:
                            base_rgb = Vec3(244.0, 238.0, 232.0)
                        elif pass_id == REEL_PASS_MONO_MIRROR:
                            base_rgb = Vec3(210.0, 214.0, 220.0)
                        elif pass_id == REEL_PASS_FINISH_SCAN:
                            base_rgb = col_new if x < scan_x else col_old
                        else:
                            base_rgb = Vec3(238.0, 128.0, 102.0)
                        var rr = base_rgb.x * shade + Float32(75.0) * spec + Float32(45.0) * rim
                        var gg = base_rgb.y * shade + Float32(72.0) * spec + Float32(42.0) * rim
                        var bb = base_rgb.z * shade + Float32(76.0) * spec + Float32(48.0) * rim
                        if solid_alpha < Float32(0.999):
                            pixels[pidx] = _blend_argb(pixels[pidx], rr, gg, bb, solid_alpha)
                        else:
                            pixels[pidx] = _pack_argb(255, Int(rr), Int(gg), Int(bb))

    # Pass 1: Mirror floor reflection + crisp studio HUD ticks
    if pass_id == REEL_PASS_MONO_MIRROR:
        var floor_y = (h * 70) // 100
        for y in range(floor_y, h):
            var src_y = floor_y - (y - floor_y)
            if src_y >= 0 and src_y < floor_y:
                var fade = Float32(0.32) * (Float32(1.0) - Float32(y - floor_y) / Float32(max(1, h - floor_y)))
                for x in range(w):
                    var sp = pixels[src_y * w + x]
                    pixels[y * w + x] = _blend_argb(
                        pixels[y * w + x],
                        Float32((sp >> 16) & 255),
                        Float32((sp >> 8) & 255),
                        Float32(sp & 255),
                        fade,
                    )
        # Corner HUD crosshairs
        _draw_line_aa(pixels, w, h, 14, 14, 28, 14, 220.0, 224.0, 232.0, 0.7)
        _draw_line_aa(pixels, w, h, 14, 14, 14, 28, 220.0, 224.0, 232.0, 0.7)
        _draw_line_aa(pixels, w, h, w - 28, h - 14, w - 14, h - 14, 220.0, 224.0, 232.0, 0.7)

    # Pass 2: Glowing scan-line bar + sliding frosted glass spec slab
    if pass_id == REEL_PASS_FINISH_SCAN:
        for y in range(h):
            if scan_x >= 0 and scan_x < w:
                pixels[y * w + scan_x] = _pack_argb(255, 255, 250, 240)
            if scan_x + 1 < w:
                pixels[y * w + scan_x + 1] = _blend_argb(pixels[y * w + scan_x + 1], 255.0, 140.0, 96.0, 0.55)
        var slab_w = max(24, w // 4)
        var slab_x0 = w - slab_w - 10 + Int((Float32(1.0) - _ease_in_out(min(Float32(1.0), local_t * Float32(2.5)))) * Float32(slab_w))
        var slab_y0 = h // 6
        var slab_y1 = (h * 5) // 6
        for y in range(max(0, slab_y0), min(h, slab_y1)):
            for x in range(max(0, slab_x0), min(w, slab_x0 + slab_w)):
                pixels[y * w + x] = _blend_argb(pixels[y * w + x], 252.0, 254.0, 255.0, 0.36)
        _draw_line_aa(pixels, w, h, slab_x0, slab_y0, min(w - 1, slab_x0 + slab_w - 1), slab_y0, 255.0, 255.0, 255.0, 0.85)

    # Pass 3: Wireframe draw-on -> radial particle dust burst
    if pass_id == REEL_PASS_WIRE_DUST:
        if local_t < Float32(0.45):
            var prog = local_t / Float32(0.45)
            var max_tris = max(1, Int(Float32(nt) * prog))
            for ti in range(max_tris):
                var i0 = mesh.indices[ti * 3]
                var i1 = mesh.indices[ti * 3 + 1]
                var i2 = mesh.indices[ti * 3 + 2]
                if i0 >= 0 and i0 < nv and i1 >= 0 and i1 < nv and i2 >= 0 and i2 < nv:
                    _draw_line_aa(pixels, w, h, Int(sx[i0]), Int(sy[i0]), Int(sx[i1]), Int(sy[i1]), 248.0, 140.0, 98.0, 0.65)
                    _draw_line_aa(pixels, w, h, Int(sx[i1]), Int(sy[i1]), Int(sx[i2]), Int(sy[i2]), 248.0, 140.0, 98.0, 0.55)
        elif local_t < Float32(0.75):
            var burst = sin(((local_t - Float32(0.45)) / Float32(0.30)) * _PI)
            for vi in range(nv):
                var hash_a = Float32((vi * 2654435761) & 1023) / Float32(1024.0) * _TAU
                var dist_px = burst * Float32(min(w, h)) * Float32(0.16) * (Float32(0.3) + Float32(0.7) * Float32((vi * 37) & 31) / Float32(31.0))
                var px_i = Int(sx[vi] + cos(hash_a) * dist_px)
                var py_i = Int(sy[vi] + sin(hash_a) * dist_px)
                if px_i >= 0 and px_i < w and py_i >= 0 and py_i < h:
                    pixels[py_i * w + px_i] = _blend_argb(pixels[py_i * w + px_i], 255.0, 168.0, 120.0, 0.90)

    return pixels^


@always_inline
def pow_spec(x: Float32) -> Float32:
    var x2 = x * x
    var x4 = x2 * x2
    return x4 * x4


# ---------------------------------------------------------------------------
# Reference Beat-Sheet Analyzer (pure-Mojo port of `study_reference.py`)
# ---------------------------------------------------------------------------


struct ReelShot(Copyable, Movable):
    var index: Int
    var start_frame: Int
    var end_frame: Int
    var mean_motion: Float32
    var mean_luma: Float32
    var mean_colorfulness: Float32
    var pacing: String  # "steady", "accel_into_cut", "ease_out"

    def __init__(
        out self,
        index: Int,
        start_frame: Int,
        end_frame: Int,
        mean_motion: Float32,
        mean_luma: Float32,
        mean_colorfulness: Float32,
        pacing: String,
    ):
        self.index = index
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.mean_motion = mean_motion
        self.mean_luma = mean_luma
        self.mean_colorfulness = mean_colorfulness
        self.pacing = pacing


struct ReelBeatSheet(Copyable, Movable):
    var fps: Int
    var frame_count: Int
    var duration_sec: Float32
    var motion_energy: List[Float32]
    var brightness: List[Float32]
    var colorfulness: List[Float32]
    var cut_frames: List[Int]
    var shots: List[ReelShot]

    def __init__(out self, fps: Int = 24):
        self.fps = max(1, fps)
        self.frame_count = 0
        self.duration_sec = Float32(0.0)
        self.motion_energy = List[Float32]()
        self.brightness = List[Float32]()
        self.colorfulness = List[Float32]()
        self.cut_frames = List[Int]()
        self.shots = List[ReelShot]()


def analyze_reel_frames(
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 24,
    cut_threshold: Float32 = Float32(0.20),
) -> ReelBeatSheet:
    """Analyzes a rendered or decoded frame sequence into cuts, motion curves, and shot pacing."""
    var sheet = ReelBeatSheet(fps)
    var nf = len(frames)
    sheet.frame_count = nf
    sheet.duration_sec = Float32(nf) / Float32(sheet.fps)
    if nf == 0 or width <= 0 or height <= 0:
        return sheet^

    var step_x = max(1, width // 64)
    var step_y = max(1, height // 64)

    for fi in range(nf):
        ref cur = frames[fi]
        var luma_sum = Float64(0.0)
        var rg_sum = Float64(0.0)
        var yb_sum = Float64(0.0)
        var diff_sum = Float64(0.0)
        var cnt = 0
        for y in range(0, height, step_y):
            var row = y * width
            for x in range(0, width, step_x):
                var idx = row + x
                var p = cur[idx]
                var r = Float64((p >> 16) & 255) / 255.0
                var g = Float64((p >> 8) & 255) / 255.0
                var b = Float64(p & 255) / 255.0
                luma_sum += 0.2126 * r + 0.7152 * g + 0.0722 * b
                rg_sum += abs(r - g)
                yb_sum += abs(0.5 * (r + g) - b)
                if fi > 0:
                    var q = frames[fi - 1][idx]
                    var pr = Float64((q >> 16) & 255) / 255.0
                    var pg = Float64((q >> 8) & 255) / 255.0
                    var pb = Float64(q & 255) / 255.0
                    diff_sum += (abs(r - pr) + abs(g - pg) + abs(b - pb)) / 3.0
                cnt += 1
        var inv_c = 1.0 / Float64(max(1, cnt))
        var mot = Float32(diff_sum * inv_c) if fi > 0 else Float32(0.0)
        var lum = Float32(luma_sum * inv_c)
        var col = Float32(sqrt((rg_sum * inv_c) * (rg_sum * inv_c) + (yb_sum * inv_c) * (yb_sum * inv_c)))
        sheet.motion_energy.append(mot)
        sheet.brightness.append(lum)
        sheet.colorfulness.append(col)
        if fi > 0 and mot >= cut_threshold:
            sheet.cut_frames.append(fi)

    # Partition into shots and classify motion pacing per shot
    var starts = List[Int]()
    starts.append(0)
    for ci in range(len(sheet.cut_frames)):
        starts.append(sheet.cut_frames[ci])
    for si in range(len(starts)):
        var s0 = starts[si]
        var s1 = starts[si + 1] if (si + 1 < len(starts)) else nf
        var m_sum = Float32(0.0)
        var l_sum = Float32(0.0)
        var c_sum = Float32(0.0)
        var first_half_m = Float32(0.0)
        var second_half_m = Float32(0.0)
        var mid = s0 + max(1, (s1 - s0) // 2)
        var fh_n = 0
        var sh_n = 0
        for fi in range(s0, s1):
            var m = sheet.motion_energy[fi] if fi > s0 else Float32(0.0)
            m_sum += m
            l_sum += sheet.brightness[fi]
            c_sum += sheet.colorfulness[fi]
            if fi > s0:
                if fi < mid:
                    first_half_m += m
                    fh_n += 1
                else:
                    second_half_m += m
                    sh_n += 1
        var n_shot = Float32(max(1, s1 - s0))
        var m1 = first_half_m / Float32(max(1, fh_n))
        var m2 = second_half_m / Float32(max(1, sh_n))
        var pacing = String("steady")
        if m2 > m1 * Float32(1.25) + Float32(0.005):
            pacing = "accel_into_cut"
        elif m1 > m2 * Float32(1.25) + Float32(0.005):
            pacing = "ease_out"
        sheet.shots.append(
            ReelShot(si, s0, s1, m_sum / n_shot, l_sum / n_shot, c_sum / n_shot, pacing)
        )
    return sheet^


def _f32_series_json(vals: List[Float32]) -> String:
    var out = String("[")
    for i in range(len(vals)):
        if i > 0:
            out += ","
        out += String(Float64(vals[i]))
    out += "]"
    return out^


def reel_beats_to_json(sheet: ReelBeatSheet) -> String:
    var cuts_s = String("[")
    for i in range(len(sheet.cut_frames)):
        if i > 0:
            cuts_s += ","
        cuts_s += String(sheet.cut_frames[i])
    cuts_s += "]"

    var shots_s = String("[")
    for i in range(len(sheet.shots)):
        if i > 0:
            shots_s += ","
        ref sh = sheet.shots[i]
        shots_s += (
            '{"index":' + String(sh.index)
            + ',"start_frame":' + String(sh.start_frame)
            + ',"end_frame":' + String(sh.end_frame)
            + ',"mean_motion":' + String(Float64(sh.mean_motion))
            + ',"mean_luma":' + String(Float64(sh.mean_luma))
            + ',"mean_colorfulness":' + String(Float64(sh.mean_colorfulness))
            + ',"pacing":' + json_quote(sh.pacing) + "}"
        )
    shots_s += "]"

    return (
        '{"fps":' + String(sheet.fps)
        + ',"frame_count":' + String(sheet.frame_count)
        + ',"duration_sec":' + String(Float64(sheet.duration_sec))
        + ',"cuts":' + cuts_s
        + ',"motion_energy":' + _f32_series_json(sheet.motion_energy)
        + ',"brightness":' + _f32_series_json(sheet.brightness)
        + ',"colorfulness":' + _f32_series_json(sheet.colorfulness)
        + ',"shots":' + shots_s + "}"
    )


def render_reel_timeline_png(sheet: ReelBeatSheet, width: Int = 512, height: Int = 160) -> List[UInt8]:
    """Renders motion energy (white), luminance (yellow), colourfulness (orange) & cuts (red) to PNG."""
    var w = max(64, width)
    var h = max(48, height)
    var pixels = List[UInt32](length=w * h, fill=_pack_argb(255, 16, 18, 22))
    var nf = max(1, sheet.frame_count)

    # Vertical cut markers in crimson
    for ci in range(len(sheet.cut_frames)):
        var cx = (sheet.cut_frames[ci] * (w - 1)) // max(1, nf - 1)
        _draw_line_aa(pixels, w, h, cx, 0, cx, h - 1, 232.0, 58.0, 62.0, 0.90)

    var prev_x = 0
    var prev_my = h - 8
    var prev_ly = h - 8
    var prev_cy = h - 8
    for fi in range(sheet.frame_count):
        var x = (fi * (w - 1)) // max(1, nf - 1)
        var my = h - 8 - Int(_clamp01(sheet.motion_energy[fi] * Float32(2.5)) * Float32(h - 16))
        var ly = h - 8 - Int(_clamp01(sheet.brightness[fi]) * Float32(h - 16))
        var cy = h - 8 - Int(_clamp01(sheet.colorfulness[fi] * Float32(2.0)) * Float32(h - 16))
        if fi > 0:
            _draw_line_aa(pixels, w, h, prev_x, prev_my, x, my, 245.0, 248.0, 255.0, 0.95)
            _draw_line_aa(pixels, w, h, prev_x, prev_ly, x, ly, 242.0, 206.0, 72.0, 0.85)
            _draw_line_aa(pixels, w, h, prev_x, prev_cy, x, cy, 240.0, 114.0, 76.0, 0.85)
        prev_x = x; prev_my = my; prev_ly = ly; prev_cy = cy

    return encode_png(pixels, w, h, "Flint RenderReel Timeline", alpha=False)


# ---------------------------------------------------------------------------
# Full Product Reel Pipeline + Offline HTML5 Player
# ---------------------------------------------------------------------------


struct ReelConfig(Copyable, Movable):
    var name: String
    var width: Int
    var height: Int
    var fps: Int
    var frames: Int
    var cut_threshold: Float32
    var mp4_out: String

    def __init__(
        out self,
        name: String = "motor_reel",
        width: Int = 256,
        height: Int = 192,
        fps: Int = 24,
        frames: Int = 32,
        cut_threshold: Float32 = Float32(0.18),
        mp4_out: String = "",
    ):
        self.name = name
        self.width = max(64, width)
        self.height = max(64, height)
        self.fps = max(5, fps)
        self.frames = max(8, frames)
        self.cut_threshold = cut_threshold
        self.mp4_out = mp4_out


struct ReelRenderResult(Copyable, Movable):
    var ok: Bool
    var frames_rendered: Int
    var detected_cuts: Int
    var shot_count: Int
    var wrote_gif: Bool
    var wrote_y4m: Bool
    var wrote_mp4: Bool
    var mp4_bytes: Int
    var wrote_html: Bool
    var wrote_beats: Bool
    var wrote_timeline_png: Bool
    var beats_json: String

    def __init__(out self):
        self.ok = False
        self.frames_rendered = 0
        self.detected_cuts = 0
        self.shot_count = 0
        self.wrote_gif = False
        self.wrote_y4m = False
        self.wrote_mp4 = False
        self.mp4_bytes = 0
        self.wrote_html = False
        self.wrote_beats = False
        self.wrote_timeline_png = False
        self.beats_json = "{}"


def _relative_media_href(html_path: String, media_path: String) -> String:
    """Computes a clean relative href from `html_path`'s parent directory to `media_path`."""
    if media_path.byte_length() == 0:
        return String("")
    var hdir = parent_directory(html_path)
    if hdir.byte_length() > 0 and hdir != ".":
        var pref = hdir if hdir.endswith("/") else (hdir + "/")
        if media_path.startswith(pref):
            return String(media_path[byte=pref.byte_length():media_path.byte_length()])
    return media_path


def export_reel_preview_html(
    name: String,
    beats_json: String,
    mp4_path: String = "",
    gif_path: String = "",
    timeline_png_path: String = "",
) -> String:
    """Emits a standalone offline HTML5 3D render-reel preview with an interactive Canvas2D
    beat/cut/luma/motion waveform scrubber synced to shot markers and an embedded `<video>`/`<img>` player (`#105`)."""
    var safe_name = html_escape(name)
    var safe_beats = script_safe_json(beats_json)
    var safe_mp4 = html_escape(mp4_path)
    var safe_gif = html_escape(gif_path)
    var safe_tl = html_escape(timeline_png_path)

    var media_html = String("")
    if mp4_path.byte_length() > 0 or gif_path.byte_length() > 0 or timeline_png_path.byte_length() > 0:
        media_html += "<div class='stage-grid'>"
        if mp4_path.byte_length() > 0:
            media_html += (
                "<div class='media-card'><div class='card-hdr'><span>MP4 Preview</span><span class='mono muted'>"
                + safe_mp4 + "</span></div>"
                + "<video id='reel-video' controls loop muted playsinline preload='metadata' src='"
                + safe_mp4 + "'></video></div>"
            )
        if gif_path.byte_length() > 0:
            media_html += (
                "<div class='media-card'><div class='card-hdr'><span>Animated GIF</span><span class='mono muted'>"
                + safe_gif + "</span></div>"
                + "<img id='reel-gif' src='" + safe_gif + "' alt='Animated reel preview for " + safe_name + "'/></div>"
            )
        if timeline_png_path.byte_length() > 0:
            media_html += (
                "<div class='media-card'><div class='card-hdr'><span>Rendered Timeline PNG</span><span class='mono muted'>"
                + safe_tl + "</span></div>"
                + "<img id='reel-timeline-img' src='" + safe_tl + "' alt='Beat timeline chart for " + safe_name + "'/></div>"
            )
        media_html += "</div>"

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        + "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        + "<title>Flint 3D Render Reel — " + safe_name + "</title>"
        + "<style>"
        + "*{box-sizing:border-box}"
        + "body{margin:0;background:#101218;color:#eef1f6;font-family:system-ui,-apple-system,sans-serif;padding:24px;max-width:1120px}"
        + ".mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}"
        + ".muted{color:#8c95a8;font-size:12px}"
        + ".bar{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 18px}"
        + ".pill{padding:6px 12px;border-radius:999px;background:#1e2230;border:1px solid #32384c;font-size:12px;color:#e4e8f2}"
        + ".stage-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin-bottom:18px}"
        + ".media-card,.scrubber-card{background:#161922;border:1px solid #2b3042;border-radius:12px;padding:14px;margin-bottom:16px}"
        + ".card-hdr{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;font-size:13px;font-weight:600}"
        + "video,img{width:100%;max-height:360px;object-fit:contain;border-radius:8px;background:#0b0d12;display:block}"
        + "#scrubber{width:100%;height:200px;display:block;border-radius:8px;background:#0d0f15;cursor:ew-resize;touch-action:none}"
        + ".ctl-row{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:10px 0}"
        + "button{background:#232838;color:#eef1f6;border:1px solid #394058;border-radius:7px;padding:6px 11px;font-size:12px;cursor:pointer}"
        + "button:hover,button.active{border-color:#f27629;color:#ff9e5e}"
        + ".legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:#aeb6c8;margin-left:auto}"
        + ".sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:middle}"
        + "#shot-markers{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}"
        + ".readout{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;background:#11131b;border:1px solid #252a3a;border-radius:8px;padding:8px 12px;margin-top:8px}"
        + "pre{background:#161922;border:1px solid #2b3042;padding:14px;border-radius:10px;overflow:auto;font-size:12px;max-height:300px}"
        + "</style></head><body>"
        + "<h2>Flint 3D Render Reel: " + safe_name + "</h2>"
        + "<div class='bar'><span class='pill'>Pass 0: Coral Light-Box</span><span class='pill'>Pass 1: Mono Mirror</span>"
        + "<span class='pill'>Pass 2: Scan-Line Finish Swap</span><span class='pill'>Pass 3: Wireframe -&gt; Dust -&gt; Solid</span></div>"
        + media_html
        + "<section class='scrubber-card'>"
        + "<div class='card-hdr'><span>Interactive Beat / Cut / Luma / Motion Scrubber</span>"
        + "<span id='scrubber-meta' class='mono muted'></span></div>"
        + "<canvas id='scrubber' width='960' height='200'></canvas>"
        + "<div class='ctl-row'>"
        + "<button id='btn-play' type='button'>Play</button>"
        + "<button id='btn-prev-cut' type='button'>Prev Cut</button>"
        + "<button id='btn-next-cut' type='button'>Next Cut</button>"
        + "<div class='legend'>"
        + "<span><i class='sw' style='background:#f4f7ff'></i>Motion</span>"
        + "<span><i class='sw' style='background:#f2ce48'></i>Luma</span>"
        + "<span><i class='sw' style='background:#f0724c'></i>Color</span>"
        + "<span><i class='sw' style='background:#e83a3e'></i>Cut</span>"
        + "</div></div>"
        + "<div id='shot-markers'></div>"
        + "<div id='scrubber-readout' class='readout mono'></div>"
        + "</section>"
        + "<h3>Beat-Sheet Telemetry</h3><pre id='beats'></pre>"
        + "<script>"
        + "const B=" + safe_beats + ";"
        + "document.getElementById('beats').textContent=JSON.stringify(B,null,2);"
        + "(function(){"
        + "const cv=document.getElementById('scrubber');if(!cv)return;const ctx=cv.getContext('2d');"
        + "const vid=document.getElementById('reel-video');"
        + "const btnPlay=document.getElementById('btn-play'),btnPrev=document.getElementById('btn-prev-cut'),btnNext=document.getElementById('btn-next-cut');"
        + "const shotBox=document.getElementById('shot-markers'),readout=document.getElementById('scrubber-readout'),metaEl=document.getElementById('scrubber-meta');"
        + "const fps=Math.max(1,Number(B.fps)||24);"
        + "const mot=Array.isArray(B.motion_energy)?B.motion_energy:[];"
        + "const lum=Array.isArray(B.brightness)?B.brightness:[];"
        + "const col=Array.isArray(B.colorfulness)?B.colorfulness:[];"
        + "const cuts=Array.isArray(B.cuts)?B.cuts:[];"
        + "const shots=Array.isArray(B.shots)?B.shots:[];"
        + "const nf=Math.max(1,Number(B.frame_count)||mot.length||lum.length||1);"
        + "if(metaEl){metaEl.textContent=nf+' frames @ '+fps+' fps ('+(nf/fps).toFixed(2)+'s) | '+cuts.length+' cuts | '+shots.length+' shots';}"
        + "let curFrame=0,dragging=false,playing=false,lastTs=0;"
        + "function clampF(f){return Math.max(0,Math.min(nf-1,Math.round(f)));}"
        + "function findShot(f){for(let i=0;i<shots.length;i++){const s=shots[i];if(f>=s.start_frame&&f<s.end_frame)return s;}return shots[shots.length-1]||null;}"
        + "function syncVideoToFrame(f){if(vid&&isFinite(vid.duration)&&vid.duration>0){const t=Math.min(vid.duration,f/fps);if(Math.abs(vid.currentTime-t)>0.015)vid.currentTime=t;}}"
        + "function setFrame(f,pushVid){curFrame=clampF(f);if(pushVid)syncVideoToFrame(curFrame);render();}"
        + "function buildShotPills(){if(!shotBox)return;shotBox.innerHTML='';shots.forEach((s,idx)=>{"
        + "const b=document.createElement('button');b.type='button';b.dataset.shotIdx=String(idx);"
        + "b.textContent='Shot '+s.index+' ['+s.start_frame+'-'+Math.max(s.start_frame,s.end_frame-1)+'] '+s.pacing;"
        + "b.onclick=()=>setFrame(s.start_frame,true);shotBox.appendChild(b);});}"
        + "function drawCurve(arr,scale,color,w,h,padX,padY){if(!arr.length)return;ctx.strokeStyle=color;ctx.lineWidth=1.8;ctx.beginPath();"
        + "const pw=w-padX*2,ph=h-padY*2,denom=Math.max(1,nf-1);"
        + "for(let i=0;i<arr.length;i++){const x=padX+(i/denom)*pw;const v=Math.max(0,Math.min(1,(Number(arr[i])||0)*scale));const y=h-padY-v*ph;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}ctx.stroke();}"
        + "function render(){const dpr=window.devicePixelRatio||1;const cw=Math.max(240,cv.clientWidth||960),ch=Math.max(120,cv.clientHeight||200);"
        + "const tw=Math.round(cw*dpr),th=Math.round(ch*dpr);if(cv.width!==tw||cv.height!==th){cv.width=tw;cv.height=th;}"
        + "ctx.setTransform(dpr,0,0,dpr,0,0);const padX=14,padY=18,pw=cw-padX*2,ph=ch-padY*2,denom=Math.max(1,nf-1);"
        + "ctx.fillStyle='#0d0f15';ctx.fillRect(0,0,cw,ch);"
        + "shots.forEach((s,idx)=>{const x0=padX+(s.start_frame/denom)*pw,x1=padX+(Math.min(nf-1,s.end_frame)/denom)*pw;"
        + "ctx.fillStyle=idx%2===0?'rgba(56,66,96,0.16)':'rgba(242,118,41,0.09)';ctx.fillRect(x0,padY,Math.max(2,x1-x0),ph);"
        + "ctx.fillStyle='#7f8aa3';ctx.font='10px ui-monospace,monospace';ctx.fillText('S'+s.index,x0+4,padY+11);});"
        + "ctx.strokeStyle='rgba(255,255,255,0.08)';ctx.lineWidth=1;for(let g=0;g<=4;g++){const gy=padY+(g/4)*ph;ctx.beginPath();ctx.moveTo(padX,gy);ctx.lineTo(cw-padX,gy);ctx.stroke();}"
        + "cuts.forEach(cf=>{const cx=padX+(cf/denom)*pw;ctx.strokeStyle='rgba(232,58,62,0.9)';ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(cx,padY);ctx.lineTo(cx,ch-padY);ctx.stroke();});"
        + "drawCurve(col,2.0,'#f0724c',cw,ch,padX,padY);drawCurve(lum,1.0,'#f2ce48',cw,ch,padX,padY);drawCurve(mot,2.5,'#f4f7ff',cw,ch,padX,padY);"
        + "const px=padX+(curFrame/denom)*pw;ctx.strokeStyle='#4cc9f0';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(px,6);ctx.lineTo(px,ch-6);ctx.stroke();"
        + "ctx.fillStyle='#4cc9f0';ctx.beginPath();ctx.arc(px,10,4,0,Math.PI*2);ctx.fill();"
        + "const sh=findShot(curFrame);if(shotBox){const btns=shotBox.querySelectorAll('button');btns.forEach((b,bi)=>b.classList.toggle('active',!!sh&&bi===sh.index));}"
        + "if(readout){const mv=(curFrame<mot.length?Number(mot[curFrame]):0).toFixed(3),lv=(curFrame<lum.length?Number(lum[curFrame]):0).toFixed(3),cvv=(curFrame<col.length?Number(col[curFrame]):0).toFixed(3);"
        + "readout.textContent='Frame '+curFrame+'/'+(nf-1)+' | '+(curFrame/fps).toFixed(2)+'s | Shot '+(sh?(sh.index+' ('+sh.pacing+')'):'-')+' | motion='+mv+' luma='+lv+' color='+cvv;}}"
        + "function frameFromEvent(e){const r=cv.getBoundingClientRect();const padX=14,pw=Math.max(1,r.width-padX*2);const u=Math.max(0,Math.min(1,(e.clientX-r.left-padX)/pw));return clampF(u*(nf-1));}"
        + "cv.addEventListener('pointerdown',e=>{dragging=true;cv.setPointerCapture(e.pointerId);setFrame(frameFromEvent(e),true);});"
        + "cv.addEventListener('pointermove',e=>{if(!dragging)return;setFrame(frameFromEvent(e),true);});"
        + "cv.addEventListener('pointerup',()=>{dragging=false;});"
        + "if(vid){vid.addEventListener('timeupdate',()=>{if(!dragging)setFrame(Math.round(vid.currentTime*fps),false);});"
        + "vid.addEventListener('play',()=>{playing=true;if(btnPlay)btnPlay.textContent='Pause';});"
        + "vid.addEventListener('pause',()=>{playing=false;if(btnPlay)btnPlay.textContent='Play';});}"
        + "function tick(ts){if(playing&&!vid){if(!lastTs)lastTs=ts;if(ts-lastTs>=1000/fps){lastTs=ts;setFrame((curFrame+1)%nf,false);}requestAnimationFrame(tick);}}"
        + "if(btnPlay){btnPlay.onclick=()=>{if(vid){if(vid.paused)vid.play();else vid.pause();}else{playing=!playing;btnPlay.textContent=playing?'Pause':'Play';lastTs=0;if(playing)requestAnimationFrame(tick);}};}"
        + "if(btnPrev){btnPrev.onclick=()=>{const prev=cuts.filter(c=>c<curFrame);setFrame(prev.length?prev[prev.length-1]:0,true);};}"
        + "if(btnNext){btnNext.onclick=()=>{const nxt=cuts.find(c=>c>curFrame);setFrame(nxt!==undefined?nxt:nf-1,true);};}"
        + "window.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')setFrame(curFrame-1,true);else if(e.key==='ArrowRight')setFrame(curFrame+1,true);else if(e.key===' '&&btnPlay){e.preventDefault();btnPlay.click();}});"
        + "window.addEventListener('resize',render);buildShotPills();render();"
        + "window.__reelScrubber={getFrame:()=>curFrame,setFrame:(f)=>setFrame(f,true),frameCount:nf,cuts,shots};"
        + "})();"
        + "</script></body></html>"
    )


def _write_str_file(path: String, text: String) -> Bool:
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0:
        _ = make_dirs(pdir)
    var b = text.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def _analyze_reel_frame_step(
    mut sheet: ReelBeatSheet,
    fi: Int,
    cur: List[UInt32],
    prev: List[UInt32],
    width: Int,
    height: Int,
    cut_threshold: Float32,
):
    """Streaming single-frame beat/cut/luma/colourfulness accumulator (O(1) frame RAM)."""
    var step_x = max(1, width // 64)
    var step_y = max(1, height // 64)
    var luma_sum = Float64(0.0)
    var rg_sum = Float64(0.0)
    var yb_sum = Float64(0.0)
    var diff_sum = Float64(0.0)
    var cnt = 0
    for y in range(0, height, step_y):
        var row = y * width
        for x in range(0, width, step_x):
            var idx = row + x
            var p = cur[idx]
            var r = Float64((p >> 16) & 255) / 255.0
            var g = Float64((p >> 8) & 255) / 255.0
            var b = Float64(p & 255) / 255.0
            luma_sum += 0.2126 * r + 0.7152 * g + 0.0722 * b
            rg_sum += abs(r - g)
            yb_sum += abs(0.5 * (r + g) - b)
            if fi > 0 and idx < len(prev):
                var q = prev[idx]
                var pr = Float64((q >> 16) & 255) / 255.0
                var pg = Float64((q >> 8) & 255) / 255.0
                var pb = Float64(q & 255) / 255.0
                diff_sum += (abs(r - pr) + abs(g - pg) + abs(b - pb)) / 3.0
            cnt += 1
    var inv_c = 1.0 / Float64(max(1, cnt))
    var mot = Float32(diff_sum * inv_c) if fi > 0 else Float32(0.0)
    var lum = Float32(luma_sum * inv_c)
    var col = Float32(sqrt((rg_sum * inv_c) * (rg_sum * inv_c) + (yb_sum * inv_c) * (yb_sum * inv_c)))
    sheet.motion_energy.append(mot)
    sheet.brightness.append(lum)
    sheet.colorfulness.append(col)
    if fi > 0 and mot >= cut_threshold:
        sheet.cut_frames.append(fi)


def _finalize_reel_beat_shots(mut sheet: ReelBeatSheet, nf: Int):
    """Partitions accumulated per-frame motion/luma/colourfulness curves into paced shots."""
    sheet.frame_count = nf
    sheet.duration_sec = Float32(nf) / Float32(sheet.fps)
    if nf <= 0:
        return
    var starts = List[Int]()
    starts.append(0)
    for ci in range(len(sheet.cut_frames)):
        starts.append(sheet.cut_frames[ci])
    for si in range(len(starts)):
        var s0 = starts[si]
        var s1 = starts[si + 1] if (si + 1 < len(starts)) else nf
        var m_sum = Float32(0.0)
        var l_sum = Float32(0.0)
        var c_sum = Float32(0.0)
        var first_half_m = Float32(0.0)
        var second_half_m = Float32(0.0)
        var mid = s0 + max(1, (s1 - s0) // 2)
        var fh_n = 0
        var sh_n = 0
        for fi in range(s0, s1):
            var m = sheet.motion_energy[fi] if fi > s0 else Float32(0.0)
            m_sum += m
            l_sum += sheet.brightness[fi]
            c_sum += sheet.colorfulness[fi]
            if fi > s0:
                if fi < mid:
                    first_half_m += m
                    fh_n += 1
                else:
                    second_half_m += m
                    sh_n += 1
        var n_shot = Float32(max(1, s1 - s0))
        var m1 = first_half_m / Float32(max(1, fh_n))
        var m2 = second_half_m / Float32(max(1, sh_n))
        var pacing = String("steady")
        if m2 > m1 * Float32(1.25) + Float32(0.005):
            pacing = "accel_into_cut"
        elif m1 > m2 * Float32(1.25) + Float32(0.005):
            pacing = "ease_out"
        sheet.shots.append(
            ReelShot(si, s0, s1, m_sum / n_shot, l_sum / n_shot, c_sum / n_shot, pacing)
        )


def render_product_reel(
    mesh: NativeMesh,
    cfg: ReelConfig,
    gif_out: String = "",
    y4m_out: String = "",
    html_out: String = "",
    beats_out: String = "",
    timeline_png_out: String = "",
    mp4_out: String = "",
    mp4_with_audio: Bool = True,
    mp4_qp: Int = 26,
    use_avc1: Bool = True,
) -> ReelRenderResult:
    """Renders all 4 product-reel passes in a single pass, streaming either H.264/AVC MP4
    (`use_avc1=True`, `Mp4StreamWriter`) or MJPEG-in-MP4 (`use_avc1=False`, `Jpeg420EncoderContext`),
    analyzing beats/cuts incrementally, and writing requested outputs (`#105`)."""
    var res = ReelRenderResult()
    var need_all_frames = gif_out.byte_length() > 0 or y4m_out.byte_length() > 0
    var effective_mp4_out = mp4_out if mp4_out.byte_length() > 0 else cfg.mp4_out
    var want_mp4 = effective_mp4_out.byte_length() > 0
    var want_avc1 = want_mp4 and use_avc1
    var want_mp4v = want_mp4 and (not use_avc1)
    var n_frames = max(0, cfg.frames)

    var mp4_writer = Mp4StreamWriter(
        effective_mp4_out,
        cfg.width,
        cfg.height,
        fps=max(1, cfg.fps),
        keyframe_interval=min(30, max(1, cfg.fps)),
        audio_sample_rate=22050 if mp4_with_audio else 0,
        chunk_frames=max(1, min(15, max(1, n_frames))),
        qp=mp4_qp,
        faststart=True,
    )
    var mp4_open_ok = False
    var mp4_stream_ok = True
    if want_avc1 and n_frames > 0:
        mp4_open_ok = mp4_writer.open()
        if not mp4_open_ok:
            mp4_stream_ok = False
    var mp4v_w = cfg.width & (~1)
    var mp4v_h = cfg.height & (~1)
    var mp4v_ctx = Jpeg420EncoderContext(80)
    var mp4v_samples = List[List[UInt8]](capacity=n_frames if want_mp4v else 0)
    var mp4v_ok = want_mp4v and mp4v_w >= 2 and mp4v_h >= 2 and n_frames > 0
    var total_audio = max(1024, Int(max(Float32(0.1), Float32(max(1, n_frames)) / Float32(max(1, cfg.fps))) * Float32(22050))) if (want_avc1 and mp4_with_audio) else 0
    var audio_cursor = 0

    var frames = List[List[UInt32]](capacity=n_frames if need_all_frames else 0)
    var prev_frame = List[UInt32]()
    var sheet = ReelBeatSheet(cfg.fps)

    for fi in range(n_frames):
        var t = Float32(fi) / Float32(max(1, n_frames - 1))
        var cur = render_reel_frame(mesh, t, cfg.width, cfg.height)
        _analyze_reel_frame_step(sheet, fi, cur, prev_frame, cfg.width, cfg.height, cfg.cut_threshold)
        if want_avc1 and mp4_open_ok:
            if mp4_with_audio:
                var target_a = ((fi + 1) * total_audio) // max(1, n_frames)
                if target_a > audio_cursor:
                    var pcm_slice = synthesize_beat_pcm_slice_i16(
                        audio_cursor, target_a - audio_cursor, Float32(120.0), 22050
                    )
                    if not mp4_writer.push_audio_pcm(pcm_slice):
                        mp4_stream_ok = False
                    audio_cursor = target_a
            if not mp4_writer.push_video_frame(cur):
                mp4_stream_ok = False
        elif mp4v_ok:
            var sample = mp4v_ctx.encode_frame(cur, mp4v_w, mp4v_h, cfg.width)
            if len(sample) == 0:
                mp4v_ok = False
            else:
                mp4v_samples.append(sample^)
        if need_all_frames:
            prev_frame = cur.copy()
            frames.append(cur^)
        else:
            prev_frame = cur^

    _finalize_reel_beat_shots(sheet, n_frames)
    res.frames_rendered = n_frames
    res.detected_cuts = len(sheet.cut_frames)
    res.shot_count = len(sheet.shots)
    res.beats_json = reel_beats_to_json(sheet)

    if gif_out.byte_length() > 0:
        var pdir = parent_directory(gif_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var delay_cs = max(2, 100 // max(1, cfg.fps))
        res.wrote_gif = write_animated_gif(gif_out, frames, cfg.width, cfg.height, delay_cs)
    if y4m_out.byte_length() > 0:
        var pdir = parent_directory(y4m_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        res.wrote_y4m = write_y4m_video(y4m_out, frames, cfg.width, cfg.height, cfg.fps)
    if want_avc1:
        if mp4_open_ok and mp4_stream_ok:
            var mres = mp4_writer.finish()
            res.wrote_mp4 = mres[0]
            res.mp4_bytes = mres[1]
        else:
            if mp4_open_ok:
                _ = mp4_writer.finish()
            res.wrote_mp4 = False
            res.mp4_bytes = 0
    elif want_mp4v:
        if mp4v_ok and len(mp4v_samples) == n_frames:
            var mp4_bytes = mux_mp4_mjpeg_frames(mp4v_samples, mp4v_w, mp4v_h, max(1, cfg.fps))
            var mres = write_mp4_bytes_durable(effective_mp4_out, mp4_bytes)
            res.wrote_mp4 = mres[0]
            res.mp4_bytes = mres[1]
        else:
            res.wrote_mp4 = False
            res.mp4_bytes = 0
    if beats_out.byte_length() > 0:
        res.wrote_beats = _write_str_file(beats_out, res.beats_json)
    if timeline_png_out.byte_length() > 0:
        var pdir = parent_directory(timeline_png_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var png = render_reel_timeline_png(sheet)
        res.wrote_timeline_png = write_file_durable(timeline_png_out, png)
    if html_out.byte_length() > 0:
        var rel_mp4 = _relative_media_href(html_out, effective_mp4_out) if res.wrote_mp4 else String("")
        var rel_gif = _relative_media_href(html_out, gif_out) if res.wrote_gif else String("")
        var rel_tl = _relative_media_href(html_out, timeline_png_out) if res.wrote_timeline_png else String("")
        res.wrote_html = _write_str_file(
            html_out,
            export_reel_preview_html(
                cfg.name,
                res.beats_json,
                mp4_path=rel_mp4,
                gif_path=rel_gif,
                timeline_png_path=rel_tl,
            ),
        )

    res.ok = res.frames_rendered > 0
    return res^
