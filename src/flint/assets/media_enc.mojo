"""Zero-Dependency Pure-Mojo Media Encoders: Animated GIF89a & YUV4MPEG2 (`.y4m`) (`flint.assets.media_enc`).

Extracted from `flint.sketch.stage_capture` and `flint.studio.video_render` so `flint.render`
exports animated GIF and Y4M captures without upward imports into `sketch` or `studio`.
"""
from std.collections import List
from std.math import max, min
from flint.platform.os import make_dirs, parent_directory, write_bytes, write_file_durable

comptime _GIF_CLEAR_CODE: Int = 256
comptime _GIF_EOI_CODE: Int = 257
comptime _GIF_MAX_CODE: Int = 4096
comptime _GIF_HASH_SIZE: Int = 8192
comptime _GIF_HASH_MASK: Int = 8191


def _append_str(mut out: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        out.append(b[i])

# ---------------------------------------------------------------------------
# Pure-Mojo Animated GIF89a + Median-Cut Quantizer + LZW Encoder (Zero Deps)
# ---------------------------------------------------------------------------


@fieldwise_init
struct _ColorBox(Copyable, Movable):
    var start: Int
    var end: Int
    var r_min: Int
    var r_max: Int
    var g_min: Int
    var g_max: Int
    var b_min: Int
    var b_max: Int
    var weight: Int


@always_inline
def _pixel_r(px: UInt32) -> Int:
    return Int((px >> 16) & 0xFF)


@always_inline
def _pixel_g(px: UInt32) -> Int:
    return Int((px >> 8) & 0xFF)


@always_inline
def _pixel_b(px: UInt32) -> Int:
    return Int(px & 0xFF)


@always_inline
def _rgb15_key(r: Int, g: Int, b: Int) -> Int:
    return ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)


def _make_color_box(
    keys: List[Int],
    hist_cnt: List[Int],
    start: Int,
    end: Int,
) -> _ColorBox:
    var r_min = 31
    var r_max = 0
    var g_min = 31
    var g_max = 0
    var b_min = 31
    var b_max = 0
    var weight = 0
    for i in range(start, end):
        var k = keys[i]
        var r = (k >> 10) & 31
        var g = (k >> 5) & 31
        var b = k & 31
        if r < r_min:
            r_min = r
        if r > r_max:
            r_max = r
        if g < g_min:
            g_min = g
        if g > g_max:
            g_max = g
        if b < b_min:
            b_min = b
        if b > b_max:
            b_max = b
        weight += hist_cnt[k]
    return _ColorBox(start, end, r_min, r_max, g_min, g_max, b_min, b_max, weight)


def _build_global_palette(
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
) -> Tuple[List[UInt8], List[UInt8]]:
    """Builds a deterministic 256-color RGB palette (768 bytes) and 32K 15-bit LUT."""
    var pixel_count = width * height
    var hist_cnt = List[Int](length=32768, fill=0)
    var hist_r = List[Int](length=32768, fill=0)
    var hist_g = List[Int](length=32768, fill=0)
    var hist_b = List[Int](length=32768, fill=0)

    var total_pixels = len(frames) * pixel_count
    var stride = 1
    if total_pixels > 524288:
        stride = max(1, total_pixels // 524288)

    for f_idx in range(len(frames)):
        ref frame = frames[f_idx]
        var limit = min(pixel_count, len(frame))
        var p = 0
        while p < limit:
            var px = frame[p]
            var r = _pixel_r(px)
            var g = _pixel_g(px)
            var b = _pixel_b(px)
            var k = _rgb15_key(r, g, b)
            hist_cnt[k] += 1
            hist_r[k] += r
            hist_g[k] += g
            hist_b[k] += b
            p += stride

    var active_keys = List[Int]()
    for k in range(32768):
        if hist_cnt[k] > 0:
            active_keys.append(k)

    var palette = List[UInt8](length=768, fill=0)
    var lut = List[UInt8](length=32768, fill=0)
    if len(active_keys) == 0:
        return (palette^, lut^)

    var boxes = List[_ColorBox](capacity=256)
    boxes.append(_make_color_box(active_keys, hist_cnt, 0, len(active_keys)))

    while len(boxes) < 256:
        var best_idx = -1
        var best_score = 0
        for b_idx in range(len(boxes)):
            ref box = boxes[b_idx]
            if box.end - box.start <= 1:
                continue
            var span = max(box.r_max - box.r_min, max(box.g_max - box.g_min, box.b_max - box.b_min))
            var score = span * max(1, box.weight)
            if score > best_score:
                best_score = score
                best_idx = b_idx
        if best_idx < 0:
            break

        var target_box = boxes[best_idx].copy()
        var dr = target_box.r_max - target_box.r_min
        var dg = target_box.g_max - target_box.g_min
        var db = target_box.b_max - target_box.b_min
        var axis = 0
        var pivot = (target_box.r_min + target_box.r_max) // 2
        if dg >= dr and dg >= db:
            axis = 1
            pivot = (target_box.g_min + target_box.g_max) // 2
        elif db >= dr and db >= dg:
            axis = 2
            pivot = (target_box.b_min + target_box.b_max) // 2

        var left = target_box.start
        var right = target_box.end - 1
        while left <= right:
            var k = active_keys[left]
            var ch = (k >> 10) & 31 if axis == 0 else ((k >> 5) & 31 if axis == 1 else (k & 31))
            if ch <= pivot:
                left += 1
            else:
                var tmp = active_keys[left]
                active_keys[left] = active_keys[right]
                active_keys[right] = tmp
                right -= 1

        var mid = left
        if mid <= target_box.start or mid >= target_box.end:
            mid = (target_box.start + target_box.end) // 2

        boxes[best_idx] = _make_color_box(active_keys, hist_cnt, target_box.start, mid)
        boxes.append(_make_color_box(active_keys, hist_cnt, mid, target_box.end))

    var num_colors = len(boxes)
    var lut_valid = List[UInt8](length=32768, fill=0)
    for c_idx in range(num_colors):
        ref box = boxes[c_idx]
        var sum_r = 0
        var sum_g = 0
        var sum_b = 0
        var sum_w = 0
        for i in range(box.start, box.end):
            var k = active_keys[i]
            sum_r += hist_r[k]
            sum_g += hist_g[k]
            sum_b += hist_b[k]
            sum_w += hist_cnt[k]
            lut[k] = UInt8(c_idx)
            lut_valid[k] = 1
        if sum_w > 0:
            palette[c_idx * 3 + 0] = UInt8(max(0, min(255, sum_r // sum_w)))
            palette[c_idx * 3 + 1] = UInt8(max(0, min(255, sum_g // sum_w)))
            palette[c_idx * 3 + 2] = UInt8(max(0, min(255, sum_b // sum_w)))

    # If we subsampled frames, fill any unseen 15-bit cell lazily on demand via nearest match.
    if stride > 1:
        for f_idx in range(len(frames)):
            ref frame = frames[f_idx]
            var limit = min(pixel_count, len(frame))
            for p in range(limit):
                var px = frame[p]
                var r = _pixel_r(px)
                var g = _pixel_g(px)
                var b = _pixel_b(px)
                var k = _rgb15_key(r, g, b)
                if lut_valid[k] != 0:
                    continue
                var best_c = 0
                var best_dist = 1 << 30
                for c_idx in range(num_colors):
                    var cr = Int(palette[c_idx * 3 + 0])
                    var cg = Int(palette[c_idx * 3 + 1])
                    var cb = Int(palette[c_idx * 3 + 2])
                    var dr = r - cr
                    var dg = g - cg
                    var db = b - cb
                    var d = dr * dr + dg * dg + db * db
                    if d < best_dist:
                        best_dist = d
                        best_c = c_idx
                lut[k] = UInt8(best_c)
                lut_valid[k] = 1

    return (palette^, lut^)


def _append_u16_le(mut out: List[UInt8], value: Int):
    out.append(UInt8(value & 0xFF))
    out.append(UInt8((value >> 8) & 0xFF))


struct _GifSubBlockWriter(Movable):
    var bit_buf: UInt32
    var bit_cnt: Int
    var sub_block: List[UInt8]

    def __init__(out self):
        self.bit_buf = 0
        self.bit_cnt = 0
        self.sub_block = List[UInt8](capacity=255)

    def _flush_block(mut self, mut out: List[UInt8]):
        var n = len(self.sub_block)
        if n == 0:
            return
        out.append(UInt8(n))
        for i in range(n):
            out.append(self.sub_block[i])
        self.sub_block.clear()

    def write_code(mut self, code: Int, code_size: Int, mut out: List[UInt8]):
        self.bit_buf |= UInt32(code) << UInt32(self.bit_cnt)
        self.bit_cnt += code_size
        while self.bit_cnt >= 8:
            self.sub_block.append(UInt8(self.bit_buf & 0xFF))
            self.bit_buf >>= 8
            self.bit_cnt -= 8
            if len(self.sub_block) == 255:
                self._flush_block(out)

    def finish(mut self, mut out: List[UInt8]):
        if self.bit_cnt > 0:
            self.sub_block.append(UInt8(self.bit_buf & 0xFF))
            self.bit_buf = 0
            self.bit_cnt = 0
        self._flush_block(out)
        out.append(0)  # GIF block terminator


def _encode_gif_lzw_frame(
    indices: List[UInt8],
    mut out: List[UInt8],
):
    """Encodes indexed frame pixels with standard GIF89a 8-bit LZW compression."""
    out.append(8)  # LZW minimum code size = 8
    var writer = _GifSubBlockWriter()
    if len(indices) == 0:
        writer.write_code(_GIF_CLEAR_CODE, 9, out)
        writer.write_code(_GIF_EOI_CODE, 9, out)
        writer.finish(out)
        return

    var ht_keys = List[Int](length=_GIF_HASH_SIZE, fill=0)
    var ht_codes = List[Int](length=_GIF_HASH_SIZE, fill=0)
    var ht_gens = List[Int](length=_GIF_HASH_SIZE, fill=0)
    var cur_gen = 1

    var code_size = 9
    var next_code = _GIF_EOI_CODE + 1  # 258
    writer.write_code(_GIF_CLEAR_CODE, code_size, out)

    var prefix = Int(indices[0])
    for i in range(1, len(indices)):
        var suffix = Int(indices[i])
        var key = (prefix << 8) | suffix
        var slot = ((key * 2654435761) >> 19) & _GIF_HASH_MASK
        var found = -1
        while ht_gens[slot] == cur_gen:
            if ht_keys[slot] == key:
                found = ht_codes[slot]
                break
            slot = (slot + 1) & _GIF_HASH_MASK

        if found >= 0:
            prefix = found
        else:
            writer.write_code(prefix, code_size, out)
            if next_code < _GIF_MAX_CODE:
                ht_gens[slot] = cur_gen
                ht_keys[slot] = key
                ht_codes[slot] = next_code
                # GIF LZW (non-early change): code_size widens after emitting the
                # code that pushes the decoder's table past (1 << code_size) - 1.
                if next_code == (1 << code_size) and code_size < 12:
                    code_size += 1
                next_code += 1
            else:
                writer.write_code(_GIF_CLEAR_CODE, code_size, out)
                cur_gen += 1
                next_code = _GIF_EOI_CODE + 1
                code_size = 9
            prefix = suffix

    writer.write_code(prefix, code_size, out)
    writer.write_code(_GIF_EOI_CODE, code_size, out)
    writer.finish(out)


def encode_animated_gif(
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    delay_cs: Int = 8,
    loop_count: Int = 0,
) -> List[UInt8]:
    """Encodes RGBA (`0xAARRGGBB`) frames into a pure-Mojo animated GIF89a byte stream."""
    if len(frames) == 0 or width <= 0 or height <= 0 or width > 65535 or height > 65535:
        return List[UInt8]()
    var pixel_count = width * height
    for f_idx in range(len(frames)):
        if len(frames[f_idx]) < pixel_count:
            return List[UInt8]()

    var pal_lut = _build_global_palette(frames, width, height)
    var palette = pal_lut[0].copy()
    var lut = pal_lut[1].copy()

    var out = List[UInt8](capacity=1024 + len(frames) * pixel_count // 2)
    # Header: "GIF89a"
    out.append(71)
    out.append(73)
    out.append(70)
    out.append(56)
    out.append(57)
    out.append(97)
    # Logical Screen Descriptor
    _append_u16_le(out, width)
    _append_u16_le(out, height)
    out.append(0xF7)  # GCT flag=1, color res=7 (8-bit), sort=0, size=7 (256 colors)
    out.append(0)  # Background color index
    out.append(0)  # Pixel aspect ratio
    # Global Color Table (768 bytes)
    for i in range(768):
        out.append(palette[i])

    # Netscape 2.0 Looping Extension for multi-frame animations
    if len(frames) > 1 and loop_count >= 0:
        out.append(0x21)
        out.append(0xFF)
        out.append(0x0B)
        for b in "NETSCAPE2.0".as_bytes():
            out.append(b)
        out.append(0x03)
        out.append(0x01)
        _append_u16_le(out, loop_count & 0xFFFF)
        out.append(0x00)

    var safe_delay = max(2, min(65535, delay_cs))
    var indexed = List[UInt8](length=pixel_count, fill=0)

    for f_idx in range(len(frames)):
        ref frame = frames[f_idx]
        for p in range(pixel_count):
            var px = frame[p]
            var k = _rgb15_key(_pixel_r(px), _pixel_g(px), _pixel_b(px))
            indexed[p] = lut[k]

        # Graphic Control Extension
        out.append(0x21)
        out.append(0xF9)
        out.append(0x04)
        out.append(0x04)  # Disposal method 1 (do not dispose), no transparency
        _append_u16_le(out, safe_delay)
        out.append(0x00)
        out.append(0x00)

        # Image Descriptor
        out.append(0x2C)
        _append_u16_le(out, 0)
        _append_u16_le(out, 0)
        _append_u16_le(out, width)
        _append_u16_le(out, height)
        out.append(0x00)  # No local color table, not interlaced

        _encode_gif_lzw_frame(indexed, out)

    out.append(0x3B)  # GIF Trailer
    return out^


def write_animated_gif(
    path: String,
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    delay_cs: Int = 8,
    loop_count: Int = 0,
) -> Bool:
    """Encodes and writes an animated GIF89a file with zero external dependencies."""
    var data = encode_animated_gif(frames, width, height, delay_cs, loop_count)
    if len(data) == 0:
        return False
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0 and pdir != ".":
        _ = make_dirs(pdir)
    return write_bytes(path, data)



def write_y4m_video(
    path: String,
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 30,
) -> Bool:
    """Writes a standard lossless-container `YUV4MPEG2` (`.y4m` C420jpeg) video stream."""
    if len(frames) == 0 or width < 2 or height < 2 or fps <= 0:
        return False
    # Ensure even dimensions for 4:2:0 chroma subsampling
    var w = width & (~1)
    var h = height & (~1)
    if w <= 0 or h <= 0:
        return False
    var min_px = (h - 1) * width + w
    for fi in range(len(frames)):
        if len(frames[fi]) < min_px:
            return False
    var cw = w // 2
    var ch = h // 2
    var frame_bytes = w * h + 2 * cw * ch

    var out = List[UInt8](capacity=64 + len(frames) * (frame_bytes + 8))
    _append_str(
        out,
        "YUV4MPEG2 W" + String(w) + " H" + String(h) + " F" + String(max(1, fps)) + ":1 Ip A1:1 C420jpeg\n",
    )

    for fi in range(len(frames)):
        ref px = frames[fi]
        _append_str(out, "FRAME\n")
        # Luma Y plane (BT.709 full-range C420jpeg)
        for y in range(h):
            var row = y * width
            for x in range(w):
                var c = px[row + x]
                var r = Float32((c >> UInt32(16)) & UInt32(0xFF))
                var g = Float32((c >> UInt32(8)) & UInt32(0xFF))
                var b = Float32(c & UInt32(0xFF))
                var yv = Int(Float32(0.2126) * r + Float32(0.7152) * g + Float32(0.0722) * b + Float32(0.5))
                out.append(UInt8(max(0, min(255, yv))))
        # Chroma Cb plane (2x2 box average)
        for cy in range(ch):
            var y0 = cy * 2
            for cx in range(cw):
                var x0 = cx * 2
                var sr = Float32(0.0); var sg = Float32(0.0); var sb = Float32(0.0)
                for dy in range(2):
                    for dx in range(2):
                        var c = px[(y0 + dy) * width + (x0 + dx)]
                        sr += Float32((c >> UInt32(16)) & UInt32(0xFF))
                        sg += Float32((c >> UInt32(8)) & UInt32(0xFF))
                        sb += Float32(c & UInt32(0xFF))
                sr *= Float32(0.25); sg *= Float32(0.25); sb *= Float32(0.25)
                var cb = Int(Float32(128.0) - Float32(0.1146) * sr - Float32(0.3854) * sg + Float32(0.5000) * sb + Float32(0.5))
                out.append(UInt8(max(0, min(255, cb))))
        # Chroma Cr plane (2x2 box average)
        for cy in range(ch):
            var y0 = cy * 2
            for cx in range(cw):
                var x0 = cx * 2
                var sr = Float32(0.0); var sg = Float32(0.0); var sb = Float32(0.0)
                for dy in range(2):
                    for dx in range(2):
                        var c = px[(y0 + dy) * width + (x0 + dx)]
                        sr += Float32((c >> UInt32(16)) & UInt32(0xFF))
                        sg += Float32((c >> UInt32(8)) & UInt32(0xFF))
                        sb += Float32(c & UInt32(0xFF))
                sr *= Float32(0.25); sg *= Float32(0.25); sb *= Float32(0.25)
                var cr = Int(Float32(128.0) + Float32(0.5000) * sr - Float32(0.4542) * sg - Float32(0.0458) * sb + Float32(0.5))
                out.append(UInt8(max(0, min(255, cr))))

    var par = parent_directory(path)
    if par.byte_length() > 0 and par != ".":
        _ = make_dirs(par)
    return write_file_durable(path, out)


