"""Prisma's display-space photo comparison for linear EXRs and exported PNGs."""
from std.math import sqrt, isfinite, abs
from flint.assets.hdr_image import decode_hdr_or_exr
from flint.assets.image import NativeImage, decode_png, be32
from flint.platform.os import read_bytes, file_size
from flint.prisma.geometry import require
from flint.prisma.render import channel


def comparison_image(path: String) raises -> NativeImage:
    require(
        path.find("\x00").or_else(-1) < 0 and 0 < file_size(path) <= 256 * 1024 * 1024,
        "Bad comparison file " + path,
    )
    var data = read_bytes(path)
    if path.endswith(".png"):
        require(
            len(data) >= 24 and 0 < be32(data, 16) <= 4096 and 0 < be32(data, 20) <= 4096, "Bad PNG size"
        )
        var img = decode_png(data, 4096)
        require(img.valid, "Invalid PNG")
        return img^
    require(path.endswith(".exr") or path.endswith(".hdr"), "Choose PNG, HDR or EXR")
    var linear = decode_hdr_or_exr(data)
    require(linear.valid and 0 < linear.width <= 4096 and 0 < linear.height <= 4096, "Invalid linear image")
    var img = NativeImage()
    img.width = linear.width
    img.height = linear.height
    img.valid = True
    img.bit_depth = 8
    for p in linear.pixels:
        require(isfinite(p.x) and isfinite(p.y) and isfinite(p.z), "Non-finite color")
        var r = channel(max(p.x, Float32(0)), True)
        var g = channel(max(p.y, Float32(0)), True)
        var b = channel(max(p.z, Float32(0)), True)
        img.pixels.append(UInt32(0xFF000000) | (r << 16) | (g << 8) | b)
    return img^


def crop_edge(extent: Int, tenths: Int) -> Int:
    # Match round-to-nearest-even at half-pixel bounds.
    var v = extent * tenths
    var n = v // 10
    return n + Int(v % 10 > 5 or (v % 10 == 5 and n % 2 == 1))


def metrics(a: NativeImage, b: NativeImage) raises -> String:
    var w = a.width
    var h = a.height
    require(
        a.valid
        and b.valid
        and w == b.width
        and h == b.height
        and 0 < w <= 4096
        and 0 < h <= 4096
        and len(a.pixels) == w * h
        and len(b.pixels) == w * h,
        "Images must have equal dimensions",
    )
    var left = crop_edge(w, 2)
    var right = crop_edge(w, 8)
    var top = crop_edge(h, 1)
    var bottom = crop_edge(h, 9)
    var error = 0
    var square = 0
    var crop = 0
    for y in range(h):
        for x in range(w):
            var i = y * w + x
            var delta = 0
            comptime for c in range(3):
                var d = Int((a.pixels[i] >> UInt32(8 * c)) & 255) - Int(
                    (b.pixels[i] >> UInt32(8 * c)) & 255
                )
                delta += abs(d)
                square += d * d
            error += delta
            if left <= x < right and top <= y < bottom:
                crop += delta
    var samples = Float64(w * h * 3)
    return (
        '{"width":'
        + String(w)
        + ',"height":'
        + String(h)
        + ',"display_rgb_mae_255":'
        + String(Float64(error) / samples)
        + ',"crop_mae_255":'
        + String(Float64(crop) / Float64((right - left) * (bottom - top) * 3))
        + ',"rmse_255":'
        + String(sqrt(Float64(square) / samples))
        + "}"
    )


def compare_files(a: String, b: String) raises -> String:
    return metrics(comparison_image(a), comparison_image(b))
