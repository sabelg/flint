#!/usr/bin/env python3
"""Pure-stdlib PNG structure validator and pixel inspector for e2e_creative_3d."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from typing import Any

PNG_SIG = b"\x89PNG\r\n\x1a\n"
MAX_PIXELS = 64_000_000
LEGAL_DEPTHS: dict[int, set[int]] = {
    0: {1, 2, 4, 8, 16},
    2: {8, 16},
    3: {1, 2, 4, 8},
    4: {8, 16},
    6: {8, 16},
}
CHANNELS: dict[int, int] = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
ADAM7_PASSES: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


class PngValidationError(Exception):
    """Raised when a file is missing, unreadable, or violates the PNG spec."""


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _scale_16_to_8(v16: int) -> int:
    return (v16 + 128) >> 8 if v16 < 65408 else 255


def _scale_gray_to_8(val: int, bit_depth: int) -> int:
    if bit_depth == 1:
        return 255 if val else 0
    if bit_depth == 2:
        return val * 85
    if bit_depth == 4:
        return val * 17
    if bit_depth == 8:
        return val
    return _scale_16_to_8(val)


def _unpack_subbyte(row: bytearray, x: int, bit_depth: int) -> int:
    ppb = 8 // bit_depth
    shift = (ppb - 1 - (x % ppb)) * bit_depth
    mask = (1 << bit_depth) - 1
    return (row[x // ppb] >> shift) & mask


def decode_and_validate_png(path: str) -> dict[str, Any]:
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as exc:
        raise PngValidationError(f"cannot read '{path}': {exc}") from exc

    if len(data) < 57:
        raise PngValidationError(
            f"file too small ({len(data)} bytes < 57) in '{path}'"
        )
    if data[:8] != PNG_SIG:
        raise PngValidationError(f"invalid PNG signature in '{path}'")

    pos = 8
    idx = 0
    ihdr: tuple[int, int, int, int, int, int, int] | None = None
    plte: bytes | None = None
    trns: bytes | None = None
    idat_chunks: list[bytes] = []
    saw_idat = False
    saw_non_idat_after_idat = False
    saw_iend = False

    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        if not all(65 <= b <= 90 or 97 <= b <= 122 for b in ctype):
            raise PngValidationError(f"invalid chunk type {ctype!r} in '{path}'")
        if length > len(data) - pos - 12:
            raise PngValidationError(
                f"truncated chunk {ctype!r} (length={length}) in '{path}'"
            )
        payload_start = pos + 8
        payload_end = payload_start + length
        payload = data[payload_start:payload_end]
        crc_stored = struct.unpack(">I", data[payload_end : payload_end + 4])[0]
        crc_calc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if crc_stored != crc_calc:
            raise PngValidationError(
                f"CRC mismatch in chunk {ctype!r} (stored=0x{crc_stored:08x}, calc=0x{crc_calc:08x}) in '{path}'"
            )

        if idx == 0:
            if ctype != b"IHDR" or len(payload) != 13:
                raise PngValidationError(f"first chunk must be 13-byte IHDR in '{path}'")
            ihdr = struct.unpack(">IIBBBBB", payload)
            w, h, bit_depth, color_type, comp, filt, interlace = ihdr
            if w == 0 or h == 0:
                raise PngValidationError(f"zero dimension {w}x{h} in '{path}'")
            if w * h > MAX_PIXELS:
                raise PngValidationError(
                    f"dimensions {w}x{h} exceed limit {MAX_PIXELS} in '{path}'"
                )
            if color_type not in LEGAL_DEPTHS or bit_depth not in LEGAL_DEPTHS[color_type]:
                raise PngValidationError(
                    f"illegal (color_type={color_type}, bit_depth={bit_depth}) in '{path}'"
                )
            if comp != 0 or filt != 0 or interlace not in (0, 1):
                raise PngValidationError(
                    f"invalid IHDR flags comp={comp} filt={filt} interlace={interlace} in '{path}'"
                )
        else:
            assert ihdr is not None
            color_type = ihdr[3]
            if ctype == b"IHDR":
                raise PngValidationError(f"duplicate IHDR chunk in '{path}'")
            elif ctype == b"PLTE":
                if plte is not None:
                    raise PngValidationError(f"duplicate PLTE chunk in '{path}'")
                if saw_idat or trns is not None:
                    raise PngValidationError(f"PLTE out of order in '{path}'")
                if color_type in (0, 4):
                    raise PngValidationError(
                        f"PLTE forbidden for color_type={color_type} in '{path}'"
                    )
                if len(payload) < 3 or len(payload) > 768 or len(payload) % 3 != 0:
                    raise PngValidationError(
                        f"invalid PLTE length {len(payload)} in '{path}'"
                    )
                plte = payload
            elif ctype == b"tRNS":
                if trns is not None:
                    raise PngValidationError(f"duplicate tRNS chunk in '{path}'")
                if saw_idat:
                    raise PngValidationError(f"tRNS after IDAT in '{path}'")
                if color_type in (4, 6):
                    raise PngValidationError(
                        f"tRNS forbidden for color_type={color_type} in '{path}'"
                    )
                if color_type == 0 and len(payload) != 2:
                    raise PngValidationError(
                        f"invalid tRNS length {len(payload)} for color_type=0 in '{path}'"
                    )
                if color_type == 2 and len(payload) != 6:
                    raise PngValidationError(
                        f"invalid tRNS length {len(payload)} for color_type=2 in '{path}'"
                    )
                if color_type == 3:
                    if plte is None:
                        raise PngValidationError(
                            f"tRNS before PLTE for color_type=3 in '{path}'"
                        )
                    if len(payload) == 0 or len(payload) > len(plte) // 3:
                        raise PngValidationError(
                            f"invalid tRNS length {len(payload)} for PLTE entries {len(plte)//3} in '{path}'"
                        )
                trns = payload
            elif ctype == b"IDAT":
                if saw_non_idat_after_idat:
                    raise PngValidationError(f"non-contiguous IDAT chunks in '{path}'")
                saw_idat = True
                idat_chunks.append(payload)
            elif ctype == b"IEND":
                if len(payload) != 0:
                    raise PngValidationError(f"non-empty IEND chunk in '{path}'")
                saw_iend = True
                pos = payload_end + 4
                break
            else:
                if (ctype[0] & 0x20) == 0:
                    raise PngValidationError(
                        f"unknown critical chunk {ctype!r} in '{path}'"
                    )
                if saw_idat:
                    saw_non_idat_after_idat = True

        pos = payload_end + 4
        idx += 1

    if ihdr is None or not idat_chunks or not saw_iend:
        raise PngValidationError(f"incomplete PNG structure in '{path}'")
    if pos != len(data):
        raise PngValidationError(
            f"trailing bytes after IEND ({len(data) - pos} bytes) in '{path}'"
        )

    w, h, bit_depth, color_type, _comp, _filt, interlace = ihdr
    if color_type == 3 and plte is None:
        raise PngValidationError(f"indexed PNG missing PLTE chunk in '{path}'")

    try:
        raw = zlib.decompress(b"".join(idat_chunks))
    except zlib.error as exc:
        raise PngValidationError(f"zlib decompression failed in '{path}': {exc}") from exc

    channels = CHANNELS[color_type]
    passes = ((0, 0, 1, 1),) if interlace == 0 else ADAM7_PASSES
    pass_dims: list[tuple[int, int, int, int, int, int, int]] = []
    expected_len = 0
    for x0, y0, dx, dy in passes:
        if w <= x0 or h <= y0:
            continue
        pw = (w - x0 + dx - 1) // dx
        ph = (h - y0 + dy - 1) // dy
        if pw <= 0 or ph <= 0:
            continue
        stride = (pw * channels * bit_depth + 7) // 8
        expected_len += ph * (1 + stride)
        pass_dims.append((x0, y0, dx, dy, pw, ph, stride))

    if len(raw) != expected_len:
        raise PngValidationError(
            f"decompressed scanline length {len(raw)} != expected {expected_len} in '{path}'"
        )

    bpp = max(1, (channels * bit_depth + 7) // 8)
    rgba = bytearray(w * h * 4)

    trns_gray: int | None = None
    trns_rgb: tuple[int, int, int] | None = None
    pal_count = len(plte) // 3 if plte is not None else 0
    if trns is not None:
        if color_type == 0:
            trns_gray = struct.unpack(">H", trns)[0]
        elif color_type == 2:
            trns_rgb = struct.unpack(">HHH", trns)

    off = 0
    for x0, y0, dx, dy, pw, ph, stride in pass_dims:
        prev = bytearray(stride)
        for py in range(ph):
            ftype = raw[off]
            off += 1
            if ftype > 4:
                raise PngValidationError(f"invalid PNG filter byte {ftype} in '{path}'")
            row = bytearray(raw[off : off + stride])
            off += stride

            if ftype == 1:
                for i in range(bpp, stride):
                    row[i] = (row[i] + row[i - bpp]) & 0xFF
            elif ftype == 2:
                for i in range(stride):
                    row[i] = (row[i] + prev[i]) & 0xFF
            elif ftype == 3:
                for i in range(stride):
                    a = row[i - bpp] if i >= bpp else 0
                    row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
            elif ftype == 4:
                for i in range(stride):
                    a = row[i - bpp] if i >= bpp else 0
                    b = prev[i]
                    c = prev[i - bpp] if i >= bpp else 0
                    row[i] = (row[i] + _paeth(a, b, c)) & 0xFF
            prev = row

            img_y = y0 + py * dy

            # Fast paths for non-interlaced 8-bit RGB/RGBA
            if interlace == 0 and bit_depth == 8 and color_type == 6:
                dst = img_y * w * 4
                rgba[dst : dst + w * 4] = row
                continue
            if interlace == 0 and bit_depth == 8 and color_type == 2 and trns_rgb is None:
                dst = img_y * w * 4
                rgba[dst : dst + w * 4 : 4] = row[0::3]
                rgba[dst + 1 : dst + w * 4 : 4] = row[1::3]
                rgba[dst + 2 : dst + w * 4 : 4] = row[2::3]
                rgba[dst + 3 : dst + w * 4 : 4] = b"\xff" * w
                continue

            for px in range(pw):
                img_x = x0 + px * dx
                dst = (img_y * w + img_x) * 4

                if color_type == 0:
                    if bit_depth < 8:
                        raw_v = _unpack_subbyte(row, px, bit_depth)
                    elif bit_depth == 8:
                        raw_v = row[px]
                    else:
                        si = px * 2
                        raw_v = (row[si] << 8) | row[si + 1]
                    g8 = _scale_gray_to_8(raw_v, bit_depth)
                    a8 = 0 if (trns_gray is not None and raw_v == trns_gray) else 255
                    rgba[dst] = g8
                    rgba[dst + 1] = g8
                    rgba[dst + 2] = g8
                    rgba[dst + 3] = a8
                elif color_type == 2:
                    if bit_depth == 8:
                        si = px * 3
                        rr, gg, bb = row[si], row[si + 1], row[si + 2]
                        r8, g8, b8 = rr, gg, bb
                    else:
                        si = px * 6
                        rr = (row[si] << 8) | row[si + 1]
                        gg = (row[si + 2] << 8) | row[si + 3]
                        bb = (row[si + 4] << 8) | row[si + 5]
                        r8 = _scale_16_to_8(rr)
                        g8 = _scale_16_to_8(gg)
                        b8 = _scale_16_to_8(bb)
                    a8 = 0 if (trns_rgb is not None and (rr, gg, bb) == trns_rgb) else 255
                    rgba[dst] = r8
                    rgba[dst + 1] = g8
                    rgba[dst + 2] = b8
                    rgba[dst + 3] = a8
                elif color_type == 3:
                    assert plte is not None
                    pidx = _unpack_subbyte(row, px, bit_depth) if bit_depth < 8 else row[px]
                    if pidx >= pal_count:
                        raise PngValidationError(
                            f"palette index {pidx} >= palette size {pal_count} in '{path}'"
                        )
                    pbase = pidx * 3
                    rgba[dst] = plte[pbase]
                    rgba[dst + 1] = plte[pbase + 1]
                    rgba[dst + 2] = plte[pbase + 2]
                    rgba[dst + 3] = trns[pidx] if (trns is not None and pidx < len(trns)) else 255
                elif color_type == 4:
                    if bit_depth == 8:
                        si = px * 2
                        g8 = row[si]
                        a8 = row[si + 1]
                    else:
                        si = px * 4
                        g8 = _scale_16_to_8((row[si] << 8) | row[si + 1])
                        a8 = _scale_16_to_8((row[si + 2] << 8) | row[si + 3])
                    rgba[dst] = g8
                    rgba[dst + 1] = g8
                    rgba[dst + 2] = g8
                    rgba[dst + 3] = a8
                elif color_type == 6:
                    if bit_depth == 8:
                        si = px * 4
                        rgba[dst] = row[si]
                        rgba[dst + 1] = row[si + 1]
                        rgba[dst + 2] = row[si + 2]
                        rgba[dst + 3] = row[si + 3]
                    else:
                        si = px * 8
                        rgba[dst] = _scale_16_to_8((row[si] << 8) | row[si + 1])
                        rgba[dst + 1] = _scale_16_to_8((row[si + 2] << 8) | row[si + 3])
                        rgba[dst + 2] = _scale_16_to_8((row[si + 4] << 8) | row[si + 5])
                        rgba[dst + 3] = _scale_16_to_8((row[si + 6] << 8) | row[si + 7])

    return {
        "width": w,
        "height": h,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "interlace": interlace,
        "rgba": rgba,
    }


def _channel_variance(ch: bytearray, n: int) -> float:
    total = 0
    total_sq = 0
    for v in range(256):
        cnt = ch.count(v)
        if cnt:
            total += v * cnt
            total_sq += v * v * cnt
    mean = total / n
    return max(0.0, (total_sq / n) - (mean * mean))


def _distinct_colors(rgba: bytearray, ignore_alpha: bool) -> int:
    if sys.byteorder == "little":
        mv = memoryview(rgba).cast("I")
        if ignore_alpha:
            return len({px & 0xFFFFFF for px in mv})
        return len(set(mv))
    if ignore_alpha:
        return len(set(zip(rgba[0::4], rgba[1::4], rgba[2::4])))
    return len(set(zip(rgba[0::4], rgba[1::4], rgba[2::4], rgba[3::4])))


def cmd_check_nonblank(args: argparse.Namespace) -> int:
    if args.min_w < 1 or args.min_h < 1 or args.min_colors < 1:
        print(
            "[png_inspect] ERROR: min_w, min_h, and min_colors must be >= 1",
            file=sys.stderr,
        )
        return 2
    if math.isnan(args.min_variance) or math.isinf(args.min_variance) or args.min_variance < 0.0:
        print(
            "[png_inspect] ERROR: --min-variance must be a finite number >= 0.0",
            file=sys.stderr,
        )
        return 2

    try:
        img = decode_and_validate_png(args.png)
    except PngValidationError as exc:
        out = {
            "command": "check-nonblank",
            "error": str(exc),
            "ok": False,
            "path": args.png,
        }
        print(json.dumps(out, sort_keys=True))
        print(f"[png_inspect] FAIL: {exc}", file=sys.stderr)
        return 1

    w = img["width"]
    h = img["height"]
    n = w * h
    rgba: bytearray = img["rgba"]

    distinct = _distinct_colors(rgba, args.ignore_alpha)
    var_r = _channel_variance(rgba[0::4], n)
    var_g = _channel_variance(rgba[1::4], n)
    var_b = _channel_variance(rgba[2::4], n)
    var_a = _channel_variance(rgba[3::4], n)
    max_var = max(var_r, var_g, var_b) if args.ignore_alpha else max(var_r, var_g, var_b, var_a)

    errors: list[str] = []
    if w < args.min_w or h < args.min_h:
        errors.append(f"dimensions {w}x{h} < min {args.min_w}x{args.min_h}")
    if distinct < args.min_colors:
        errors.append(f"distinct_colors {distinct} < min_colors {args.min_colors}")
    if max_var <= args.min_variance:
        errors.append(
            f"max_channel_variance {max_var:.6f} <= min_variance {args.min_variance:.6f}"
        )

    ok = len(errors) == 0
    out: dict[str, Any] = {
        "bit_depth": img["bit_depth"],
        "channel_variance": {
            "a": round(var_a, 6),
            "b": round(var_b, 6),
            "g": round(var_g, 6),
            "r": round(var_r, 6),
        },
        "color_type": img["color_type"],
        "command": "check-nonblank",
        "distinct_colors": distinct,
        "height": h,
        "ignore_alpha": args.ignore_alpha,
        "interlace": img["interlace"],
        "max_channel_variance": round(max_var, 6),
        "ok": ok,
        "path": args.png,
        "pixel_count": n,
        "width": w,
    }
    if not ok:
        err_msg = "; ".join(errors)
        out["error"] = err_msg
        print(json.dumps(out, sort_keys=True))
        print(f"[png_inspect] FAIL: {args.png}: {err_msg}", file=sys.stderr)
        return 1

    print(json.dumps(out, sort_keys=True))
    return 0


def cmd_check_diff(args: argparse.Namespace) -> int:
    if (
        math.isnan(args.min_diff_frac)
        or math.isinf(args.min_diff_frac)
        or args.min_diff_frac < 0.0
        or args.min_diff_frac > 1.0
    ):
        print(
            "[png_inspect] ERROR: min_diff_frac must be within [0.0, 1.0]",
            file=sys.stderr,
        )
        return 2
    if args.tolerance < 0 or args.tolerance > 255:
        print(
            "[png_inspect] ERROR: --tolerance must be within [0, 255]",
            file=sys.stderr,
        )
        return 2

    try:
        img_a = decode_and_validate_png(args.png_a)
        img_b = decode_and_validate_png(args.png_b)
    except PngValidationError as exc:
        out = {
            "command": "check-diff",
            "error": str(exc),
            "ok": False,
            "path_a": args.png_a,
            "path_b": args.png_b,
        }
        print(json.dumps(out, sort_keys=True))
        print(f"[png_inspect] FAIL: {exc}", file=sys.stderr)
        return 1

    wa, ha = img_a["width"], img_a["height"]
    wb, hb = img_b["width"], img_b["height"]
    if (wa, ha) != (wb, hb):
        err_msg = f"dimension mismatch {wa}x{ha} vs {wb}x{hb}"
        out = {
            "command": "check-diff",
            "error": err_msg,
            "ok": False,
            "path_a": args.png_a,
            "path_b": args.png_b,
        }
        print(json.dumps(out, sort_keys=True))
        print(f"[png_inspect] FAIL: {err_msg}", file=sys.stderr)
        return 1

    rgba_a: bytearray = img_a["rgba"]
    rgba_b: bytearray = img_b["rgba"]
    n = wa * ha
    channels = 3 if args.ignore_alpha else 4
    tol = args.tolerance

    differing = 0
    max_diff = 0
    sum_abs = 0

    if rgba_a == rgba_b:
        pass
    elif args.ignore_alpha:
        for i in range(0, n * 4, 4):
            dr = abs(rgba_a[i] - rgba_b[i])
            dg = abs(rgba_a[i + 1] - rgba_b[i + 1])
            db = abs(rgba_a[i + 2] - rgba_b[i + 2])
            if dr or dg or db:
                sum_abs += dr + dg + db
                m = dr if dr >= dg else dg
                if db > m:
                    m = db
                if m > max_diff:
                    max_diff = m
                if m > tol:
                    differing += 1
    else:
        for i in range(0, n * 4, 4):
            dr = abs(rgba_a[i] - rgba_b[i])
            dg = abs(rgba_a[i + 1] - rgba_b[i + 1])
            db = abs(rgba_a[i + 2] - rgba_b[i + 2])
            da = abs(rgba_a[i + 3] - rgba_b[i + 3])
            if dr or dg or db or da:
                sum_abs += dr + dg + db + da
                m = dr if dr >= dg else dg
                if db > m:
                    m = db
                if da > m:
                    m = da
                if m > max_diff:
                    max_diff = m
                if m > tol:
                    differing += 1

    diff_frac = differing / n
    mean_abs = sum_abs / (n * channels)
    mean_norm = mean_abs / 255.0

    ok = diff_frac >= args.min_diff_frac
    out = {
        "command": "check-diff",
        "diff_frac": round(diff_frac, 6),
        "differing_pixels": differing,
        "height": ha,
        "ignore_alpha": args.ignore_alpha,
        "max_channel_diff": max_diff,
        "mean_abs_channel_diff": round(mean_abs, 6),
        "mean_channel_diff_norm": round(mean_norm, 6),
        "min_diff_frac": args.min_diff_frac,
        "ok": ok,
        "path_a": args.png_a,
        "path_b": args.png_b,
        "pixel_count": n,
        "tolerance": tol,
        "width": wa,
    }
    if not ok:
        err_msg = f"diff_frac {diff_frac:.6f} < min_diff_frac {args.min_diff_frac:.6f}"
        out["error"] = err_msg
        print(json.dumps(out, sort_keys=True))
        print(f"[png_inspect] FAIL: {err_msg}", file=sys.stderr)
        return 1

    print(json.dumps(out, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="png_inspect.py",
        description="Pure-stdlib PNG validator and pixel inspector for e2e_creative_3d",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_nb = sub.add_parser(
        "check-nonblank",
        help="Validate PNG structure, minimum dimensions, distinct color count, and variance",
    )
    p_nb.add_argument("png", help="Path to PNG file")
    p_nb.add_argument("min_w", type=int, help="Minimum width (>= 1)")
    p_nb.add_argument("min_h", type=int, help="Minimum height (>= 1)")
    p_nb.add_argument("min_colors", type=int, help="Minimum distinct colors (>= 1)")
    p_nb.add_argument(
        "--ignore-alpha",
        action="store_true",
        help="Ignore alpha channel when counting distinct colors and checking variance",
    )
    p_nb.add_argument(
        "--min-variance",
        type=float,
        default=0.0,
        help="Minimum required max-channel variance (strictly greater than; default: 0.0)",
    )
    p_nb.add_argument(
        "--json",
        action="store_true",
        help="Emit single-line JSON on stdout (enabled by default)",
    )

    p_diff = sub.add_parser(
        "check-diff",
        help="Validate two PNGs have matching dimensions and differ by at least min_diff_frac",
    )
    p_diff.add_argument("png_a", help="Path to first PNG file")
    p_diff.add_argument("png_b", help="Path to second PNG file")
    p_diff.add_argument(
        "min_diff_frac",
        type=float,
        help="Minimum fraction of differing pixels in [0.0, 1.0]",
    )
    p_diff.add_argument(
        "--tolerance",
        type=int,
        default=0,
        help="Per-channel difference tolerance 0..255 (default: 0)",
    )
    p_diff.add_argument(
        "--ignore-alpha",
        action="store_true",
        help="Compare RGB channels only",
    )
    p_diff.add_argument(
        "--json",
        action="store_true",
        help="Emit single-line JSON on stdout (enabled by default)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-nonblank":
        return cmd_check_nonblank(args)
    if args.command == "check-diff":
        return cmd_check_diff(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
