"""Pure-Mojo Web KTX2 GPU Texture Cooker (`tools/cook_ktx2_web.mojo`).

Cooks raw RGBA8 or PNG textures into spec-compliant KTX2 containers with full
mip pyramids in native GPU hardware block formats for zero-transcode WebGPU
upload:
  - `BC7` (`VK_FORMAT_BC7_UNORM` / `BC7_SRGB`, 4:1, desktop & GB10)
  - `BC5` (`VK_FORMAT_BC5_UNORM`, 4:1, tangent-space normal maps)
  - `ASTC 4x4` (`VK_FORMAT_ASTC_4x4_UNORM_BLOCK` / `SRGB`, 4:1, Apple/Android)
  - `ETC2 RGBA8` (`VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK` / `SRGB`, 4:1)

Usage:
  cook_ktx2_web --self-test
  cook_ktx2_web --in <img.rgba|img.png> [--width W --height H]
                [--format <bc7|bc7-srgb|bc5|astc4x4|astc4x4-srgb|etc2|etc2-srgb> --out <out.ktx2>]
                [--bc7 <out.bc7.ktx2>] [--bc5 <out.bc5.ktx2>]
                [--astc4x4 <out.astc4x4.ktx2>] [--etc2 <out.etc2.ktx2>]
                [--srgb] [--no-mips] [--fast] [--threads N]
"""
from std.collections import List
from std.math import max, min
from std.sys import argv

from flint.assets.bc_compress import (
    downsample_argb_2x,
    downsample_normals_2x,
    encode_bc5_normals,
    encode_bc7_rgba,
    encode_bc7_rgba_simd,
)
from flint.assets.image import decode_png
from flint.assets.ktx2 import (
    KTX2_TARGET_NATIVE,
    VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
    VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
    VK_FORMAT_BC5_UNORM,
    VK_FORMAT_BC7_SRGB,
    VK_FORMAT_BC7_UNORM,
    VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK,
    VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
    decode_ktx2_gpu,
    encode_astc_4x4_rgba,
    encode_etc2_rgba,
    encode_ktx2_gpu,
    is_ktx2_magic,
)
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.platform.os import read_bytes, write_bytes


def _parse_int(s: String, fallback: Int = -1) -> Int:
    var n = s.byte_length()
    if n == 0:
        return fallback
    var neg = False
    var start = 0
    if s[byte=0] == "-":
        neg = True
        start = 1
        if n == 1:
            return fallback
    var acc = 0
    for i in range(start, n):
        var b = Int(s.as_bytes()[i])
        if b < 48 or b > 57:
            return fallback
        acc = acc * 10 + (b - 48)
    return -acc if neg else acc


def _is_png_bytes(data: List[UInt8]) -> Bool:
    if len(data) < 8:
        return False
    return (
        data[0] == 0x89
        and data[1] == 0x50
        and data[2] == 0x4E
        and data[3] == 0x47
        and data[4] == 0x0D
        and data[5] == 0x0A
        and data[6] == 0x1A
        and data[7] == 0x0A
    )


def _rgba8_to_argb(raw: List[UInt8], width: Int, height: Int) -> List[UInt32]:
    var count = width * height
    var out = List[UInt32](length=count, fill=UInt32(0))
    for i in range(count):
        var off = i * 4
        var r = UInt32(raw[off])
        var g = UInt32(raw[off + 1])
        var b = UInt32(raw[off + 2])
        var a = UInt32(raw[off + 3])
        out[i] = (a << 24) | (r << 16) | (g << 8) | b
    return out^


def _argb_to_normals(argb: List[UInt32]) -> List[Vec3]:
    var n = len(argb)
    var out = List[Vec3](length=n, fill=Vec3(0.0, 0.0, 1.0))
    var scale = Float32(2.0 / 255.0)
    for i in range(n):
        var p = argb[i]
        var nx = Float32(Int((p >> 16) & 0xFF)) * scale - Float32(1.0)
        var ny = Float32(Int((p >> 8) & 0xFF)) * scale - Float32(1.0)
        var nz = Float32(Int(p & 0xFF)) * scale - Float32(1.0)
        out[i] = Vec3(nx, ny, nz).normalized()
    return out^


def _build_argb_pyramid(
    base_argb: List[UInt32],
    width: Int,
    height: Int,
    gen_mips: Bool,
) -> Tuple[List[List[UInt32]], List[Int], List[Int]]:
    var levels = List[List[UInt32]]()
    var widths = List[Int]()
    var heights = List[Int]()
    levels.append(base_argb.copy())
    widths.append(width)
    heights.append(height)
    if not gen_mips:
        return (levels^, widths^, heights^)
    var cw = width
    var ch = height
    while cw > 1 or ch > 1:
        var ds = downsample_argb_2x(levels[len(levels) - 1], cw, ch)
        cw = ds[1]
        ch = ds[2]
        levels.append(ds[0].copy())
        widths.append(cw)
        heights.append(ch)
    return (levels^, widths^, heights^)


def _build_normal_pyramid(
    base_normals: List[Vec3],
    width: Int,
    height: Int,
    gen_mips: Bool,
) -> Tuple[List[List[Vec3]], List[Int], List[Int]]:
    var levels = List[List[Vec3]]()
    var widths = List[Int]()
    var heights = List[Int]()
    levels.append(base_normals.copy())
    widths.append(width)
    heights.append(height)
    if not gen_mips:
        return (levels^, widths^, heights^)
    var cw = width
    var ch = height
    while cw > 1 or ch > 1:
        var ds = downsample_normals_2x(levels[len(levels) - 1], cw, ch)
        cw = ds[1]
        ch = ds[2]
        levels.append(ds[0].copy())
        widths.append(cw)
        heights.append(ch)
    return (levels^, widths^, heights^)


def cook_bc7_ktx2(
    levels: List[List[UInt32]],
    widths: List[Int],
    heights: List[Int],
    mut pool: JobPool,
    srgb: Bool = False,
    multi_mode: Bool = True,
) -> List[UInt8]:
    var mips = List[List[UInt8]]()
    for i in range(len(levels)):
        var mw = widths[i]
        var mh = heights[i]
        if pool.ready() and mw >= 16 and mh >= 16:
            mips.append(encode_bc7_rgba_simd(levels[i], mw, mh, pool, multi_mode))
        else:
            mips.append(encode_bc7_rgba(levels[i], mw, mh, multi_mode))
    var fmt = VK_FORMAT_BC7_SRGB if srgb else VK_FORMAT_BC7_UNORM
    return encode_ktx2_gpu(fmt, widths[0], heights[0], mips)


def cook_astc4x4_ktx2(
    levels: List[List[UInt32]],
    widths: List[Int],
    heights: List[Int],
    srgb: Bool = False,
) -> List[UInt8]:
    var mips = List[List[UInt8]]()
    for i in range(len(levels)):
        mips.append(encode_astc_4x4_rgba(levels[i], widths[i], heights[i]))
    var fmt = VK_FORMAT_ASTC_4x4_SRGB_BLOCK if srgb else VK_FORMAT_ASTC_4x4_UNORM_BLOCK
    return encode_ktx2_gpu(fmt, widths[0], heights[0], mips)


def cook_etc2_ktx2(
    levels: List[List[UInt32]],
    widths: List[Int],
    heights: List[Int],
    srgb: Bool = False,
) -> List[UInt8]:
    var mips = List[List[UInt8]]()
    for i in range(len(levels)):
        mips.append(encode_etc2_rgba(levels[i], widths[i], heights[i]))
    var fmt = VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK if srgb else VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK
    return encode_ktx2_gpu(fmt, widths[0], heights[0], mips)


def cook_bc5_ktx2(
    levels: List[List[Vec3]],
    widths: List[Int],
    heights: List[Int],
) -> List[UInt8]:
    var mips = List[List[UInt8]]()
    for i in range(len(levels)):
        mips.append(encode_bc5_normals(levels[i], widths[i], heights[i]))
    return encode_ktx2_gpu(VK_FORMAT_BC5_UNORM, widths[0], heights[0], mips)


def _expected_bcn_mip_bytes(mw: Int, mh: Int) -> Int:
    var bw = max(1, (mw + 3) // 4)
    var bh = max(1, (mh + 3) // 4)
    return bw * bh * 16


def _run_self_test() raises:
    var w = 64
    var h = 64
    var argb = List[UInt32](length=w * h, fill=UInt32(0))
    var normals = List[Vec3](length=w * h, fill=Vec3(0.0, 0.0, 1.0))
    for y in range(h):
        for x in range(w):
            var r = (x * 4) & 255
            var g = (y * 4) & 255
            var b = ((x ^ y) * 4) & 255
            var a = 255 if ((x // 8 + y // 8) & 1) == 0 else 192
            argb[y * w + x] = (UInt32(a) << 24) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)
            var nx = (Float32(x) / Float32(w - 1)) * Float32(0.8) - Float32(0.4)
            var ny = (Float32(y) / Float32(h - 1)) * Float32(0.8) - Float32(0.4)
            normals[y * w + x] = Vec3(nx, ny, Float32(0.9)).normalized()

    var pool = JobPool()
    _ = pool.start(4)
    var pyr = _build_argb_pyramid(argb, w, h, True)
    var npyr = _build_normal_pyramid(normals, w, h, True)

    var ktx_bc7 = cook_bc7_ktx2(pyr[0], pyr[1], pyr[2], pool, False, True)
    var ktx_astc = cook_astc4x4_ktx2(pyr[0], pyr[1], pyr[2], False)
    var ktx_etc2 = cook_etc2_ktx2(pyr[0], pyr[1], pyr[2], False)
    var ktx_bc5 = cook_bc5_ktx2(npyr[0], npyr[1], npyr[2])

    if not (is_ktx2_magic(ktx_bc7) and is_ktx2_magic(ktx_astc) and is_ktx2_magic(ktx_etc2) and is_ktx2_magic(ktx_bc5)):
        raise Error("Self-test failed: invalid KTX2 magic")

    var dec_bc7 = decode_ktx2_gpu(ktx_bc7, KTX2_TARGET_NATIVE)
    var dec_astc = decode_ktx2_gpu(ktx_astc, KTX2_TARGET_NATIVE)
    var dec_etc2 = decode_ktx2_gpu(ktx_etc2, KTX2_TARGET_NATIVE)
    var dec_bc5 = decode_ktx2_gpu(ktx_bc5, KTX2_TARGET_NATIVE)

    if not (dec_bc7.valid and dec_astc.valid and dec_etc2.valid and dec_bc5.valid):
        raise Error("Self-test failed: KTX2 round-trip decode invalid")

    var expected_mips = 7
    if (
        len(dec_bc7.mips) != expected_mips
        or len(dec_astc.mips) != expected_mips
        or len(dec_etc2.mips) != expected_mips
        or len(dec_bc5.mips) != expected_mips
    ):
        raise Error("Self-test failed: unexpected mip level count")

    var raw_rgba_mip_bytes = 0
    for i in range(expected_mips):
        var mw = max(1, w >> i)
        var mh = max(1, h >> i)
        raw_rgba_mip_bytes += mw * mh * 4
        var exp_b = _expected_bcn_mip_bytes(mw, mh)
        if (
            len(dec_bc7.mips[i].data) != exp_b
            or len(dec_astc.mips[i].data) != exp_b
            or len(dec_etc2.mips[i].data) != exp_b
            or len(dec_bc5.mips[i].data) != exp_b
        ):
            raise Error("Self-test failed: mip byte size mismatch at level " + String(i))

    var ratio_bc7 = Float64(raw_rgba_mip_bytes) / Float64(len(ktx_bc7))
    if ratio_bc7 < 3.4:
        raise Error("Self-test failed: BC7 compression ratio too low")

    print(
        '{"ok":true,"width":64,"height":64,"mips":7,'
        + '"raw_mip_bytes":' + String(raw_rgba_mip_bytes) + ','
        + '"bc7_bytes":' + String(len(ktx_bc7)) + ','
        + '"astc4x4_bytes":' + String(len(ktx_astc)) + ','
        + '"etc2_bytes":' + String(len(ktx_etc2)) + ','
        + '"bc5_bytes":' + String(len(ktx_bc5)) + '}'
    )


def main() raises:
    var args = argv()
    if len(args) < 2:
        print(
            '{"ok":false,"usage":"cook_ktx2_web --self-test | --in <raw.rgba|img.png> '
            + '[--width W --height H] [--format F --out OUT] [--bc7 F] [--bc5 F] [--astc4x4 F] [--etc2 F]"}'
        )
        return

    var in_path = String("")
    var out_path = String("")
    var fmt_name = String("")
    var out_bc7 = String("")
    var out_bc5 = String("")
    var out_astc = String("")
    var out_etc2 = String("")
    var width = 0
    var height = 0
    var srgb = False
    var gen_mips = True
    var multi_mode = True
    var threads = 4
    var self_test = False

    var i = 1
    while i < len(args):
        var tok = String(args[i])
        if tok == "--self-test":
            self_test = True
        elif tok == "--in" and i + 1 < len(args):
            i += 1
            in_path = String(args[i])
        elif tok == "--out" and i + 1 < len(args):
            i += 1
            out_path = String(args[i])
        elif tok == "--format" and i + 1 < len(args):
            i += 1
            fmt_name = String(args[i])
        elif tok == "--bc7" and i + 1 < len(args):
            i += 1
            out_bc7 = String(args[i])
        elif tok == "--bc5" and i + 1 < len(args):
            i += 1
            out_bc5 = String(args[i])
        elif tok == "--astc4x4" and i + 1 < len(args):
            i += 1
            out_astc = String(args[i])
        elif tok == "--etc2" and i + 1 < len(args):
            i += 1
            out_etc2 = String(args[i])
        elif tok == "--width" and i + 1 < len(args):
            i += 1
            width = _parse_int(String(args[i]), 0)
        elif tok == "--height" and i + 1 < len(args):
            i += 1
            height = _parse_int(String(args[i]), 0)
        elif tok == "--threads" and i + 1 < len(args):
            i += 1
            threads = max(0, _parse_int(String(args[i]), 4))
        elif tok == "--srgb":
            srgb = True
        elif tok == "--no-mips":
            gen_mips = False
        elif tok == "--fast":
            multi_mode = False
        i += 1

    if self_test:
        _run_self_test()
        return

    if fmt_name != "" and out_path != "":
        if fmt_name == "bc7":
            out_bc7 = out_path
        elif fmt_name == "bc7-srgb":
            out_bc7 = out_path
            srgb = True
        elif fmt_name == "bc5":
            out_bc5 = out_path
        elif fmt_name == "astc4x4" or fmt_name == "astc-4x4":
            out_astc = out_path
        elif fmt_name == "astc4x4-srgb" or fmt_name == "astc-4x4-srgb":
            out_astc = out_path
            srgb = True
        elif fmt_name == "etc2":
            out_etc2 = out_path
        elif fmt_name == "etc2-srgb":
            out_etc2 = out_path
            srgb = True
        else:
            raise Error("Unsupported format: " + fmt_name)

    if in_path == "":
        raise Error("Missing --in <path>")
    if out_bc7 == "" and out_bc5 == "" and out_astc == "" and out_etc2 == "":
        raise Error("Specify at least one output (--out/--format, --bc7, --bc5, --astc4x4, --etc2)")

    var raw = read_bytes(in_path)
    if len(raw) == 0:
        raise Error("Failed to read input bytes from " + in_path)

    var argb: List[UInt32]
    if _is_png_bytes(raw):
        var img = decode_png(raw, 16384)
        if not img.valid:
            raise Error("Failed to decode PNG input: " + in_path)
        width = img.width
        height = img.height
        argb = img.pixels.copy()
    else:
        if width <= 0 or height <= 0 or len(raw) < width * height * 4:
            raise Error("Raw RGBA8 input requires valid --width W --height H matching byte length")
        argb = _rgba8_to_argb(raw, width, height)

    var pool = JobPool()
    if threads > 1 and out_bc7 != "":
        _ = pool.start(threads)

    var need_color_pyr = out_bc7 != "" or out_astc != "" or out_etc2 != ""
    var pyr_levels = List[List[UInt32]]()
    var pyr_w = List[Int]()
    var pyr_h = List[Int]()
    if need_color_pyr:
        var p = _build_argb_pyramid(argb, width, height, gen_mips)
        pyr_levels = p[0].copy()
        pyr_w = p[1].copy()
        pyr_h = p[2].copy()

    var mip_count = len(pyr_levels)
    var bc7_len = 0
    var astc_len = 0
    var etc2_len = 0
    var bc5_len = 0

    if out_bc7 != "":
        var blob = cook_bc7_ktx2(pyr_levels, pyr_w, pyr_h, pool, srgb, multi_mode)
        if not write_bytes(out_bc7, blob):
            raise Error("Failed to write BC7 KTX2: " + out_bc7)
        bc7_len = len(blob)

    if out_astc != "":
        var blob = cook_astc4x4_ktx2(pyr_levels, pyr_w, pyr_h, srgb)
        if not write_bytes(out_astc, blob):
            raise Error("Failed to write ASTC 4x4 KTX2: " + out_astc)
        astc_len = len(blob)

    if out_etc2 != "":
        var blob = cook_etc2_ktx2(pyr_levels, pyr_w, pyr_h, srgb)
        if not write_bytes(out_etc2, blob):
            raise Error("Failed to write ETC2 KTX2: " + out_etc2)
        etc2_len = len(blob)

    if out_bc5 != "":
        var nbase = _argb_to_normals(argb)
        var npyr = _build_normal_pyramid(nbase, width, height, gen_mips)
        mip_count = len(npyr[0])
        var blob = cook_bc5_ktx2(npyr[0], npyr[1], npyr[2])
        if not write_bytes(out_bc5, blob):
            raise Error("Failed to write BC5 KTX2: " + out_bc5)
        bc5_len = len(blob)

    print(
        '{"ok":true,"width":' + String(width)
        + ',"height":' + String(height)
        + ',"mips":' + String(mip_count)
        + ',"bc7_bytes":' + String(bc7_len)
        + ',"astc4x4_bytes":' + String(astc_len)
        + ',"etc2_bytes":' + String(etc2_len)
        + ',"bc5_bytes":' + String(bc5_len) + '}'
    )
