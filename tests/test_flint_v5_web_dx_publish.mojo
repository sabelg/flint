"""Flint Engine v5 Bet B (Part 2) Tests: TSR Turntable, Pure-Mojo LZW GIF89a & A/B PNG Export."""
from std.collections import List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_true
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.sketch.stage_capture import (
    TurntableConfig,
    compose_ab_split_pixels,
    compute_turntable_eye,
    encode_animated_gif,
    resolve_capture_step_time,
    write_ab_comparison_png,
    write_animated_gif,
)


def _decode_gif_lzw_frame(
    data: List[UInt8],
    mut pos: Int,
    expected_pixels: Int,
) -> Tuple[Bool, List[UInt8]]:
    """Minimal spec-compliant GIF89a 8-bit LZW decoder used to verify encoder output."""
    if pos >= len(data):
        return (False, List[UInt8]())
    var min_code_size = Int(data[pos])
    pos += 1
    if min_code_size != 8:
        return (False, List[UInt8]())

    var raw = List[UInt8]()
    while pos < len(data):
        var sub_len = Int(data[pos])
        pos += 1
        if sub_len == 0:
            break
        if pos + sub_len > len(data):
            return (False, List[UInt8]())
        for i in range(sub_len):
            raw.append(data[pos + i])
        pos += sub_len

    var clear_code = 256
    var eoi_code = 257
    var code_size = 9
    var next_code = 258
    var prefixes = List[Int](length=4096, fill=-1)
    var suffixes = List[UInt8](length=4096, fill=0)
    var first_char = List[UInt8](length=4096, fill=0)
    for i in range(256):
        suffixes[i] = UInt8(i)
        first_char[i] = UInt8(i)

    var out = List[UInt8](capacity=expected_pixels)
    var bit_pos = 0
    var total_bits = len(raw) * 8
    var prev_code = -1

    while bit_pos + code_size <= total_bits:
        var code = 0
        for b in range(code_size):
            var byte_idx = (bit_pos + b) >> 3
            var bit_idx = (bit_pos + b) & 7
            if ((Int(raw[byte_idx]) >> bit_idx) & 1) != 0:
                code |= 1 << b
        bit_pos += code_size

        if code == clear_code:
            code_size = 9
            next_code = 258
            prev_code = -1
            continue
        if code == eoi_code:
            break

        var stack = List[UInt8]()
        var cur = code
        if cur == next_code:
            if prev_code < 0:
                return (False, List[UInt8]())
            stack.append(first_char[prev_code])
            cur = prev_code
        elif cur > next_code:
            return (False, List[UInt8]())

        var iteration_guard = 0
        while cur >= 256 and iteration_guard < 4096:
            stack.append(suffixes[cur])
            cur = prefixes[cur]
            iteration_guard += 1
        if cur < 0 or cur >= 256:
            return (False, List[UInt8]())
        stack.append(UInt8(cur))
        var first = UInt8(cur)

        var s_idx = len(stack) - 1
        while s_idx >= 0:
            out.append(stack[s_idx])
            s_idx -= 1

        if prev_code >= 0 and next_code < 4096:
            prefixes[next_code] = prev_code
            suffixes[next_code] = first
            first_char[next_code] = first_char[prev_code]
            next_code += 1
            if next_code == (1 << code_size) and code_size < 12:
                code_size += 1
        prev_code = code

    return (len(out) == expected_pixels, out^)


def test_turntable_eye_determinism() raises:
    var cfg = TurntableConfig.default(
        frame_count=8,
        fps=12,
        target=Vec3(1.0, 2.0, -3.0),
        radius=5.0,
        elevation_rad=0.0,
    )
    var p0 = compute_turntable_eye(cfg, 0)
    var p0_again = compute_turntable_eye(cfg, 0)
    assert_equal(p0.x, p0_again.x)
    assert_equal(p0.y, p0_again.y)
    assert_equal(p0.z, p0_again.z)

    # Frame 0 at yaw=0, elev=0 -> (target.x, target.y, target.z + radius)
    assert_true(abs(p0.x - Float32(1.0)) < Float32(1e-4))
    assert_true(abs(p0.y - Float32(2.0)) < Float32(1e-4))
    assert_true(abs(p0.z - Float32(2.0)) < Float32(1e-4))

    # Frame 2 (quarter turn, yaw=pi/2) -> (target.x + radius, target.y, target.z)
    var p2 = compute_turntable_eye(cfg, 2)
    assert_true(abs(p2.x - Float32(6.0)) < Float32(1e-3))
    assert_true(abs(p2.y - Float32(2.0)) < Float32(1e-4))
    assert_true(abs(p2.z - Float32(-3.0)) < Float32(1e-3))

    # All frames preserve exact orbit radius around target
    for i in range(8):
        var pi = compute_turntable_eye(cfg, i)
        var d = pi - cfg.target
        var dist = sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
        assert_true(abs(dist - Float32(5.0)) < Float32(1e-3))


def test_gif89a_lzw_encoding_and_roundtrip_decode() raises:
    var w = 48
    var h = 36
    var frames = List[List[UInt32]](capacity=3)

    # 3 animated gradient + checkerboard frames rich enough to force LZW code-width widening (>512 codes).
    for f in range(3):
        var px = List[UInt32](length=w * h, fill=0)
        for y in range(h):
            for x in range(w):
                var r = ((x * 5 + f * 40) % 256) & 0xF8
                var g = ((y * 7 + f * 30) % 256) & 0xF8
                var b = (((x ^ y) * 3 + f * 50) % 256) & 0xF8
                px[y * w + x] = (
                    UInt32(0xFF000000)
                    | (UInt32(r) << 16)
                    | (UInt32(g) << 8)
                    | UInt32(b)
                )
        frames.append(px^)

    var gif = encode_animated_gif(frames, w, h, delay_cs=6, loop_count=0)
    assert_true(len(gif) > 800)
    # Header "GIF89a"
    assert_equal(Int(gif[0]), 71)
    assert_equal(Int(gif[1]), 73)
    assert_equal(Int(gif[2]), 70)
    assert_equal(Int(gif[3]), 56)
    assert_equal(Int(gif[4]), 57)
    assert_equal(Int(gif[5]), 97)
    # Width / Height LE
    assert_equal(Int(gif[6]) | (Int(gif[7]) << 8), w)
    assert_equal(Int(gif[8]) | (Int(gif[9]) << 8), h)
    # Global Color Table packed byte
    assert_equal(Int(gif[10]), 0xF7)
    # Trailer byte
    assert_equal(Int(gif[len(gif) - 1]), 0x3B)

    # Parse blocks & LZW-decode every frame back to verify zero bitstream corruption
    var pos = 13 + 768  # Skip header + LSD + 256-color GCT
    # Expect NETSCAPE2.0 extension for multi-frame GIF
    assert_equal(Int(gif[pos]), 0x21)
    assert_equal(Int(gif[pos + 1]), 0xFF)
    pos += 19

    var decoded_frames = 0
    while pos < len(gif) and Int(gif[pos]) != 0x3B:
        # Graphic Control Extension (8 bytes)
        assert_equal(Int(gif[pos]), 0x21)
        assert_equal(Int(gif[pos + 1]), 0xF9)
        pos += 8
        # Image Descriptor (10 bytes)
        assert_equal(Int(gif[pos]), 0x2C)
        var fw = Int(gif[pos + 5]) | (Int(gif[pos + 6]) << 8)
        var fh = Int(gif[pos + 7]) | (Int(gif[pos + 8]) << 8)
        assert_equal(fw, w)
        assert_equal(fh, h)
        pos += 10
        var dec = _decode_gif_lzw_frame(gif, pos, w * h)
        assert_true(dec[0])
        assert_equal(len(dec[1]), w * h)
        decoded_frames += 1

    assert_equal(decoded_frames, 3)
    assert_equal(Int(gif[pos]), 0x3B)

    # Also test file write helper
    var out_gif = "/tmp/flint_test_v5_turntable.gif"
    assert_true(write_animated_gif(out_gif, frames, w, h, 8, 0))
    var disk_bytes = read_bytes(out_gif)
    assert_equal(len(disk_bytes), len(gif))

    # Guard invalid dimensions
    var empty_frames = List[List[UInt32]]()
    assert_equal(len(encode_animated_gif(empty_frames, w, h)), 0)
    assert_equal(len(encode_animated_gif(frames, 0, h)), 0)


def test_ab_split_comparison_png() raises:
    var w = 32
    var h = 16
    var px_a = List[UInt32](length=w * h, fill=UInt32(0xFFFF2020))
    var px_b = List[UInt32](length=w * h, fill=UInt32(0xFF2040FF))
    var divider = UInt32(0xFFFF8A2B)
    var split = compose_ab_split_pixels(px_a, px_b, w, h, Float32(0.5), 2, divider)
    assert_equal(len(split), w * h)
    # Left of divider (x=0..14) is A
    assert_equal(split[0], UInt32(0xFFFF2020))
    assert_equal(split[14], UInt32(0xFFFF2020))
    # Divider at x=15,16
    assert_equal(split[15], divider)
    assert_equal(split[16], divider)
    # Right of divider (x=17..31) is B
    assert_equal(split[17], UInt32(0xFF2040FF))
    assert_equal(split[31], UInt32(0xFF2040FF))

    var out_png = "/tmp/flint_test_v5_ab_split.png"
    assert_true(write_ab_comparison_png(out_png, px_a, px_b, w, h, Float32(0.5), 2, divider, False))
    var png_bytes = read_bytes(out_png)
    assert_true(len(png_bytes) > 64)
    # PNG signature: 137 80 78 71 13 10 26 10
    assert_equal(Int(png_bytes[0]), 137)
    assert_equal(Int(png_bytes[1]), 80)
    assert_equal(Int(png_bytes[2]), 78)
    assert_equal(Int(png_bytes[3]), 71)


def test_capture_step_time_sanitization() raises:
    var res = resolve_capture_step_time(Float32(1.5), Float32(0.05), Float32(-1.0))
    assert_true(abs(res[0] - Float32(0.05)) < Float32(1e-5))
    assert_true(abs(res[1] - Float32(1.55)) < Float32(1e-4))
    var clamped = resolve_capture_step_time(Float32(0.0), Float32(999.0), Float32(3.25))
    assert_true(abs(clamped[0] - Float32(10.0)) < Float32(1e-5))
    assert_true(abs(clamped[1] - Float32(3.25)) < Float32(1e-5))


def main() raises:
    test_turntable_eye_determinism()
    test_gif89a_lzw_encoding_and_roundtrip_decode()
    test_ab_split_comparison_png()
    test_capture_step_time_sanitization()
    print("test_flint_v5_web_dx_publish: ALL PASSED")
