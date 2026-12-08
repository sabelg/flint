"""Vector Motion-Graphics Frame Graph: Direct AA Rasterizer + SVG 1.1 Exporter (`flint.studio.video_canvas`).

Retained per-frame vector scene graph (`FrameCanvas`) emitting both:
  1. Fast zero-dependency anti-aliased `0xAARRGGBB` software rasterization (`rasterize_frame_argb`)
  2. Clean standard SVG 1.1 documents (`export_frame_svg`) from the exact same frame tree.
"""
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt


comptime _DEG_TO_RAD: Float32 = 0.0174532925

comptime NODE_ROUNDED_RECT: Int = 0
comptime NODE_CIRCLE: Int = 1
comptime NODE_LINE: Int = 2
comptime NODE_TEXT: Int = 3


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _hex_nibble(v: UInt8) -> UInt8:
    if v < 10:
        return UInt8(48) + v
    return UInt8(87) + v


def _argb_to_hex_rgb(col: UInt32) -> String:
    var r = UInt8((col >> UInt32(16)) & UInt32(0xFF))
    var g = UInt8((col >> UInt32(8)) & UInt32(0xFF))
    var b = UInt8(col & UInt32(0xFF))
    var buf = List[UInt8](capacity=7)
    buf.append(UInt8(35))  # '#'
    buf.append(_hex_nibble((r >> 4) & 0x0F)); buf.append(_hex_nibble(r & 0x0F))
    buf.append(_hex_nibble((g >> 4) & 0x0F)); buf.append(_hex_nibble(g & 0x0F))
    buf.append(_hex_nibble((b >> 4) & 0x0F)); buf.append(_hex_nibble(b & 0x0F))
    return String(unsafe_from_utf8=buf)


@always_inline
def _blend_pixel(bg: UInt32, fg: UInt32, alpha: Float32) -> UInt32:
    var a = _clamp01(alpha * (Float32((fg >> UInt32(24)) & UInt32(0xFF)) / Float32(255.0)))
    if a <= Float32(1e-4):
        return bg
    if a >= Float32(0.999):
        return UInt32(0xFF000000) | (fg & UInt32(0x00FFFFFF))
    var inv = Float32(1.0) - a
    var r = Int(Float32((bg >> UInt32(16)) & UInt32(0xFF)) * inv + Float32((fg >> UInt32(16)) & UInt32(0xFF)) * a + Float32(0.5))
    var g = Int(Float32((bg >> UInt32(8)) & UInt32(0xFF)) * inv + Float32((fg >> UInt32(8)) & UInt32(0xFF)) * a + Float32(0.5))
    var b = Int(Float32(bg & UInt32(0xFF)) * inv + Float32(fg & UInt32(0xFF)) * a + Float32(0.5))
    return UInt32(0xFF000000) | (UInt32(min(255, r)) << UInt32(16)) | (UInt32(min(255, g)) << UInt32(8)) | UInt32(min(255, b))


struct CanvasNode(Copyable, Movable):
    var kind: Int
    var x: Float32
    var y: Float32
    var w: Float32
    var h: Float32
    var radius: Float32
    var x2: Float32
    var y2: Float32
    var stroke_w: Float32
    var color: UInt32
    var opacity: Float32
    var text: String
    var font_scale: Int
    var rot_deg: Float32
    var scale: Float32

    def __init__(out self, kind: Int = NODE_ROUNDED_RECT):
        self.kind = kind
        self.x = Float32(0.0)
        self.y = Float32(0.0)
        self.w = Float32(0.0)
        self.h = Float32(0.0)
        self.radius = Float32(0.0)
        self.x2 = Float32(0.0)
        self.y2 = Float32(0.0)
        self.stroke_w = Float32(2.0)
        self.color = 0xFFFFFFFF
        self.opacity = Float32(1.0)
        self.text = ""
        self.font_scale = 2
        self.rot_deg = Float32(0.0)
        self.scale = Float32(1.0)


struct FrameCanvas(Copyable, Movable):
    """Per-frame retained vector graphics canvas (dual ARGB rasterizer + SVG 1.1 exporter)."""
    var width: Int
    var height: Int
    var bg_top: UInt32
    var bg_bottom: UInt32
    var nodes: List[CanvasNode]

    def __init__(out self, width: Int, height: Int, bg_top: UInt32 = 0xFF0F172A, bg_bottom: UInt32 = 0xFF1E293B):
        self.width = max(16, width)
        self.height = max(16, height)
        self.bg_top = bg_top
        self.bg_bottom = bg_bottom
        self.nodes = List[CanvasNode]()

    def set_bg_gradient(mut self, top_col: UInt32, bottom_col: UInt32):
        self.bg_top = top_col
        self.bg_bottom = bottom_col

    def add_rounded_rect(
        mut self,
        x: Float32,
        y: Float32,
        w: Float32,
        h: Float32,
        radius: Float32,
        color: UInt32,
        opacity: Float32 = Float32(1.0),
        rot_deg: Float32 = Float32(0.0),
        scale: Float32 = Float32(1.0),
    ):
        var n = CanvasNode(NODE_ROUNDED_RECT)
        n.x = x; n.y = y; n.w = w; n.h = h; n.radius = radius
        n.color = color; n.opacity = _clamp01(opacity)
        n.rot_deg = rot_deg; n.scale = max(Float32(0.0), scale)
        self.nodes.append(n^)

    def add_circle(
        mut self,
        cx: Float32,
        cy: Float32,
        radius: Float32,
        color: UInt32,
        opacity: Float32 = Float32(1.0),
        stroke_w: Float32 = Float32(0.0),
        scale: Float32 = Float32(1.0),
    ):
        var n = CanvasNode(NODE_CIRCLE)
        n.x = cx; n.y = cy; n.radius = max(Float32(0.5), radius)
        n.color = color; n.opacity = _clamp01(opacity); n.stroke_w = stroke_w
        n.scale = max(Float32(0.0), scale)
        self.nodes.append(n^)

    def add_line(
        mut self,
        x0: Float32,
        y0: Float32,
        x1: Float32,
        y1: Float32,
        stroke_w: Float32,
        color: UInt32,
        opacity: Float32 = Float32(1.0),
    ):
        var n = CanvasNode(NODE_LINE)
        n.x = x0; n.y = y0; n.x2 = x1; n.y2 = y1; n.stroke_w = max(Float32(1.0), stroke_w)
        n.color = color; n.opacity = _clamp01(opacity)
        self.nodes.append(n^)

    def add_text(
        mut self,
        x: Float32,
        y: Float32,
        text: String,
        color: UInt32,
        font_scale: Int = 2,
        opacity: Float32 = Float32(1.0),
    ):
        var n = CanvasNode(NODE_TEXT)
        n.x = x; n.y = y; n.text = text; n.color = color
        n.font_scale = max(1, font_scale); n.opacity = _clamp01(opacity)
        self.nodes.append(n^)


# Compact 5x7 ASCII bitmap glyph bitmasks (7 rows of 5 bits packed into 35 bits in UInt64)
def _glyph_5x7(ch_in: UInt8) -> UInt64:
    var c = ch_in
    if c >= 97 and c <= 122:
        c -= 32  # uppercase
    if c == 48: return UInt64(0x0E11131519110E)  # 0
    if c == 49: return UInt64(0x040C040404040E)  # 1
    if c == 50: return UInt64(0x0E11010204081F)  # 2
    if c == 51: return UInt64(0x1F02040201110E)  # 3
    if c == 52: return UInt64(0x02060A121F0202)  # 4
    if c == 53: return UInt64(0x1F101E0101110E)  # 5
    if c == 54: return UInt64(0x0608101E11110E)  # 6
    if c == 55: return UInt64(0x1F010204080808)  # 7
    if c == 56: return UInt64(0x0E11110E11110E)  # 8
    if c == 57: return UInt64(0x0E11110F01020C)  # 9
    if c == 65: return UInt64(0x0E11111F111111)  # A
    if c == 66: return UInt64(0x1E11111E11111E)  # B
    if c == 67: return UInt64(0x0E11101010110E)  # C
    if c == 68: return UInt64(0x1C12111111121C)  # D
    if c == 69: return UInt64(0x1F10101E10101F)  # E
    if c == 70: return UInt64(0x1F10101E101010)  # F
    if c == 71: return UInt64(0x0E11101711110F)  # G
    if c == 72: return UInt64(0x1111111F111111)  # H
    if c == 73: return UInt64(0x0E04040404040E)  # I
    if c == 74: return UInt64(0x0702020202120C)  # J
    if c == 75: return UInt64(0x11121418141211)  # K
    if c == 76: return UInt64(0x1010101010101F)  # L
    if c == 77: return UInt64(0x111B1515111111)  # M
    if c == 78: return UInt64(0x11191513111111)  # N
    if c == 79: return UInt64(0x0E11111111110E)  # O
    if c == 80: return UInt64(0x1E11111E101010)  # P
    if c == 81: return UInt64(0x0E11111115120D)  # Q
    if c == 82: return UInt64(0x1E11111E141211)  # R
    if c == 83: return UInt64(0x0F10100E01011E)  # S
    if c == 84: return UInt64(0x1F040404040404)  # T
    if c == 85: return UInt64(0x1111111111110E)  # U
    if c == 86: return UInt64(0x11111111110A04)  # V
    if c == 87: return UInt64(0x11111115151B11)  # W
    if c == 88: return UInt64(0x11110A040A1111)  # X
    if c == 89: return UInt64(0x11110A04040404)  # Y
    if c == 90: return UInt64(0x1F01020408101F)  # Z
    if c == 45: return UInt64(0x0000001F000000)  # -
    if c == 46: return UInt64(0x00000000000C0C)  # .
    if c == 58: return UInt64(0x000C0C000C0C00)  # :
    if c == 47: return UInt64(0x01020204080810)  # /
    if c == 37: return UInt64(0x19190204081313)  # %
    if c == 33: return UInt64(0x04040404040004)  # !
    return UInt64(0)


def _draw_text(mut pixels: List[UInt32], w: Int, h: Int, node: CanvasNode):
    var tb = node.text.as_bytes()
    var sc = node.font_scale
    var ox = Int(node.x)
    var oy = Int(node.y)
    for ci in range(len(tb)):
        var mask = _glyph_5x7(tb[ci])
        if mask != 0:
            for row in range(7):
                var row_bits = (mask >> UInt64((6 - row) * 8)) & UInt64(0x1F)
                for col in range(5):
                    if ((row_bits >> UInt64(4 - col)) & UInt64(1)) != 0:
                        for sy in range(sc):
                            var py = oy + row * sc + sy
                            if py < 0 or py >= h:
                                continue
                            for sx in range(sc):
                                var px = ox + ci * (6 * sc) + col * sc + sx
                                if px >= 0 and px < w:
                                    var idx = py * w + px
                                    pixels[idx] = _blend_pixel(pixels[idx], node.color, node.opacity)


def rasterize_frame_argb(canvas: FrameCanvas) -> List[UInt32]:
    """Rasterizes `FrameCanvas` into an anti-aliased `0xAARRGGBB` pixel buffer."""
    var w = canvas.width
    var h = canvas.height
    var pixels = List[UInt32](length=w * h, fill=0xFF000000)

    # Vertical background gradient
    var r0 = Float32((canvas.bg_top >> UInt32(16)) & UInt32(0xFF))
    var g0 = Float32((canvas.bg_top >> UInt32(8)) & UInt32(0xFF))
    var b0 = Float32(canvas.bg_top & UInt32(0xFF))
    var r1 = Float32((canvas.bg_bottom >> UInt32(16)) & UInt32(0xFF))
    var g1 = Float32((canvas.bg_bottom >> UInt32(8)) & UInt32(0xFF))
    var b1 = Float32(canvas.bg_bottom & UInt32(0xFF))
    for y in range(h):
        var t = Float32(y) / Float32(max(1, h - 1))
        var col = (
            UInt32(0xFF000000)
            | (UInt32(Int(r0 + (r1 - r0) * t + Float32(0.5))) << UInt32(16))
            | (UInt32(Int(g0 + (g1 - g0) * t + Float32(0.5))) << UInt32(8))
            | UInt32(Int(b0 + (b1 - b0) * t + Float32(0.5)))
        )
        var row = y * w
        for x in range(w):
            pixels[row + x] = col

    for ni in range(len(canvas.nodes)):
        ref n = canvas.nodes[ni]
        if n.opacity <= Float32(1e-4):
            continue
        if n.kind == NODE_ROUNDED_RECT:
            var sc = n.scale
            if sc <= Float32(1e-4):
                continue
            var cx = n.x + n.w * Float32(0.5)
            var cy = n.y + n.h * Float32(0.5)
            var hw = n.w * Float32(0.5) * sc
            var hh = n.h * Float32(0.5) * sc
            var r = max(Float32(0.0), min(n.radius * sc, min(hw, hh)))
            var has_rot = abs(n.rot_deg) > Float32(1e-4)
            var cos_a = Float32(1.0)
            var sin_a = Float32(0.0)
            var ext_x = hw
            var ext_y = hh
            if has_rot:
                var rad = n.rot_deg * _DEG_TO_RAD
                cos_a = cos(rad)
                sin_a = sin(rad)
                ext_x = hw * abs(cos_a) + hh * abs(sin_a)
                ext_y = hw * abs(sin_a) + hh * abs(cos_a)
            var x0 = max(0, Int(cx - ext_x) - 2)
            var y0 = max(0, Int(cy - ext_y) - 2)
            var x1 = min(w - 1, Int(cx + ext_x) + 2)
            var y1 = min(h - 1, Int(cy + ext_y) + 2)
            var bx = hw - r
            var by = hh - r
            for py in range(y0, y1 + 1):
                var dy = Float32(py) + Float32(0.5) - cy
                for px in range(x0, x1 + 1):
                    var dx = Float32(px) + Float32(0.5) - cx
                    var lx = dx
                    var ly = dy
                    if has_rot:
                        lx = dx * cos_a + dy * sin_a
                        ly = -dx * sin_a + dy * cos_a
                    var qx = abs(lx) - bx
                    var qy = abs(ly) - by
                    var mx = max(qx, Float32(0.0))
                    var my = max(qy, Float32(0.0))
                    var d = sqrt(mx * mx + my * my) + min(max(qx, qy), Float32(0.0)) - r
                    if d < Float32(0.75):
                        var cov = _clamp01((Float32(0.75) - d) / Float32(1.5))
                        var idx = py * w + px
                        pixels[idx] = _blend_pixel(pixels[idx], n.color, n.opacity * cov)

        elif n.kind == NODE_CIRCLE:
            var sc = n.scale
            if sc <= Float32(1e-4):
                continue
            var rad = n.radius * sc
            var sw = n.stroke_w * sc
            var pad = rad + sw + Float32(2.0)
            var x0 = max(0, Int(n.x - pad))
            var y0 = max(0, Int(n.y - pad))
            var x1 = min(w - 1, Int(n.x + pad))
            var y1 = min(h - 1, Int(n.y + pad))
            for py in range(y0, y1 + 1):
                var dy = Float32(py) + Float32(0.5) - n.y
                for px in range(x0, x1 + 1):
                    var dx = Float32(px) + Float32(0.5) - n.x
                    var dist = sqrt(dx * dx + dy * dy)
                    var d = (abs(dist - rad) - sw * Float32(0.5)) if sw > Float32(0.0) else (dist - rad)
                    if d < Float32(0.75):
                        var cov = _clamp01((Float32(0.75) - d) / Float32(1.5))
                        var idx = py * w + px
                        pixels[idx] = _blend_pixel(pixels[idx], n.color, n.opacity * cov)

        elif n.kind == NODE_LINE:
            var hw = n.stroke_w * Float32(0.5)
            var pad = hw + Float32(2.0)
            var x0 = max(0, Int(min(n.x, n.x2) - pad))
            var y0 = max(0, Int(min(n.y, n.y2) - pad))
            var x1 = min(w - 1, Int(max(n.x, n.x2) + pad))
            var y1 = min(h - 1, Int(max(n.y, n.y2) + pad))
            var vx = n.x2 - n.x
            var vy = n.y2 - n.y
            var len2 = max(Float32(1e-6), vx * vx + vy * vy)
            for py in range(y0, y1 + 1):
                var fy = Float32(py) + Float32(0.5)
                for px in range(x0, x1 + 1):
                    var fx = Float32(px) + Float32(0.5)
                    var t = _clamp01(((fx - n.x) * vx + (fy - n.y) * vy) / len2)
                    var dx = fx - (n.x + vx * t)
                    var dy = fy - (n.y + vy * t)
                    var d = sqrt(dx * dx + dy * dy) - hw
                    if d < Float32(0.75):
                        var cov = _clamp01((Float32(0.75) - d) / Float32(1.5))
                        var idx = py * w + px
                        pixels[idx] = _blend_pixel(pixels[idx], n.color, n.opacity * cov)

        else:
            _draw_text(pixels, w, h, n)

    return pixels^


def _xml_escape(s: String) -> String:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def export_frame_svg(canvas: FrameCanvas) -> String:
    """Exports `FrameCanvas` as a crisp, self-contained SVG 1.1 document."""
    var svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '
        + String(canvas.width) + " " + String(canvas.height)
        + '" width="' + String(canvas.width) + '" height="' + String(canvas.height) + '">\n'
        + '  <defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
        + '<stop offset="0%" stop-color="' + _argb_to_hex_rgb(canvas.bg_top) + '"/>'
        + '<stop offset="100%" stop-color="' + _argb_to_hex_rgb(canvas.bg_bottom) + '"/>'
        + "</linearGradient></defs>\n"
        + '  <rect width="' + String(canvas.width) + '" height="' + String(canvas.height) + '" fill="url(#bg)"/>\n'
    )
    for i in range(len(canvas.nodes)):
        ref n = canvas.nodes[i]
        var col = _argb_to_hex_rgb(n.color)
        var op = String(Float64(n.opacity))
        if n.kind == NODE_ROUNDED_RECT:
            var cx = n.x + n.w * Float32(0.5)
            var cy = n.y + n.h * Float32(0.5)
            var has_rot = abs(n.rot_deg) > Float32(1e-4)
            var has_scale = abs(n.scale - Float32(1.0)) > Float32(1e-4)
            var xform_attr = String("")
            if has_rot and has_scale:
                xform_attr = (
                    ' transform="rotate(' + String(Float64(n.rot_deg)) + " "
                    + String(Float64(cx)) + " " + String(Float64(cy))
                    + ") translate(" + String(Float64(cx)) + " " + String(Float64(cy))
                    + ") scale(" + String(Float64(n.scale))
                    + ") translate(" + String(Float64(-cx)) + " " + String(Float64(-cy)) + ')"'
                )
            elif has_rot:
                xform_attr = (
                    ' transform="rotate(' + String(Float64(n.rot_deg)) + " "
                    + String(Float64(cx)) + " " + String(Float64(cy)) + ')"'
                )
            elif has_scale:
                xform_attr = (
                    ' transform="translate(' + String(Float64(cx)) + " " + String(Float64(cy))
                    + ") scale(" + String(Float64(n.scale))
                    + ") translate(" + String(Float64(-cx)) + " " + String(Float64(-cy)) + ')"'
                )
            svg += (
                '  <rect x="' + String(Float64(n.x)) + '" y="' + String(Float64(n.y))
                + '" width="' + String(Float64(n.w)) + '" height="' + String(Float64(n.h))
                + '" rx="' + String(Float64(n.radius))
                + '" fill="' + col + '" opacity="' + op + '"' + xform_attr + "/>\n"
            )
        elif n.kind == NODE_CIRCLE:
            var xform_attr = String("")
            if abs(n.scale - Float32(1.0)) > Float32(1e-4):
                xform_attr = (
                    ' transform="translate(' + String(Float64(n.x)) + " " + String(Float64(n.y))
                    + ") scale(" + String(Float64(n.scale))
                    + ") translate(" + String(Float64(-n.x)) + " " + String(Float64(-n.y)) + ')"'
                )
            if n.stroke_w > Float32(0.0):
                svg += (
                    '  <circle cx="' + String(Float64(n.x)) + '" cy="' + String(Float64(n.y))
                    + '" r="' + String(Float64(n.radius))
                    + '" fill="none" stroke="' + col + '" stroke-width="' + String(Float64(n.stroke_w))
                    + '" opacity="' + op + '"' + xform_attr + "/>\n"
                )
            else:
                svg += (
                    '  <circle cx="' + String(Float64(n.x)) + '" cy="' + String(Float64(n.y))
                    + '" r="' + String(Float64(n.radius))
                    + '" fill="' + col + '" opacity="' + op + '"' + xform_attr + "/>\n"
                )
        elif n.kind == NODE_LINE:
            svg += (
                '  <line x1="' + String(Float64(n.x)) + '" y1="' + String(Float64(n.y))
                + '" x2="' + String(Float64(n.x2)) + '" y2="' + String(Float64(n.y2))
                + '" stroke="' + col + '" stroke-width="' + String(Float64(n.stroke_w))
                + '" stroke-linecap="round" opacity="' + op + '"/>\n'
            )
        else:
            svg += (
                '  <text x="' + String(Float64(n.x)) + '" y="' + String(Float64(n.y + Float32(n.font_scale * 7)))
                + '" fill="' + col + '" font-family="monospace" font-size="' + String(n.font_scale * 8)
                + '" opacity="' + op + '">' + _xml_escape(n.text) + "</text>\n"
            )
    svg += "</svg>\n"
    return svg
