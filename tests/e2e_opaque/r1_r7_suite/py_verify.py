#!/usr/bin/env python3
"""Pure-stdlib verification & synthetic test-asset generator for Flint R1-R7 E2E suite.

Subcommands:
  mp4-check       Validate ISO BMFF (.mp4) box hierarchy, track tables, offsets & size ratio
  png-check       Validate PNG structure, non-blank pixel fraction, and channel std dev
  png-diff        Compute pixel Mean Absolute Difference (MAD) between two PNGs
  gen-exr         Generate a valid OpenEXR 2.0 scanline FLOAT HDR image
  gen-webp-vp8l   Generate a valid RIFF/WEBP VP8L lossless WebP image
  gen-ply-3dgs    Generate a valid INRIA 3D Gaussian Splatting .ply file
  gen-splat-3dgs  Generate a valid 32-byte-per-splat .splat file
  gen-tileset     Generate an OGC 3D Tiles tileset.json (from manifest, tiles, nested, or cycle)
  chrome-check    Serve --web-hosted output and verify renderBackend + non-blank canvas via Chrome CDP
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from typing import Any


PNG_SIG = b"\x89PNG\r\n\x1a\n"
ISO_CONTAINER_BOXES = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf", b"udta"}


def _fail(msg: str) -> int:
    print(json.dumps({"ok": False, "error": msg}, sort_keys=True))
    print(f"[py_verify] FAIL: {msg}", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
# 1. ISO BMFF (.mp4) Checker
# ---------------------------------------------------------------------------

def _iter_bmff_boxes(data: bytes, start: int, end: int) -> list[tuple[bytes, int, int, int]]:
    """Returns list of (box_type, box_start, payload_start, box_end)."""
    boxes: list[tuple[bytes, int, int, int]] = []
    pos = start
    while pos < end:
        if pos + 8 > end:
            raise ValueError(f"Truncated ISO BMFF box header at offset {pos}")
        size32, btype = struct.unpack(">I4s", data[pos : pos + 8])
        hdr_len = 8
        if size32 == 0:
            box_end = end
        elif size32 == 1:
            if pos + 16 > end:
                raise ValueError(f"Truncated 64-bit box header for {btype!r} at {pos}")
            size64 = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            hdr_len = 16
            if size64 < 16:
                raise ValueError(f"Invalid 64-bit box size {size64} for {btype!r}")
            box_end = pos + size64
        else:
            if size32 < 8:
                raise ValueError(f"Invalid box size {size32} for {btype!r} at {pos}")
            box_end = pos + size32
        if box_end > end:
            raise ValueError(f"Box {btype!r} extends past container ({box_end} > {end})")
        boxes.append((btype, pos, pos + hdr_len, box_end))
        pos = box_end
    return boxes


def _parse_y4m_frame_count(path: Path) -> int:
    raw = path.read_bytes()
    nl = raw.find(b"\n")
    if nl < 0 or not raw[:nl].startswith(b"YUV4MPEG2"):
        raise ValueError(f"Invalid Y4M header in {path}")
    return raw.count(b"\nFRAME")


def cmd_mp4_check(args: argparse.Namespace) -> int:
    mp4_path = Path(args.file)
    if not mp4_path.is_file():
        return _fail(f"MP4 file not found: {mp4_path}")
    data = mp4_path.read_bytes()
    fsize = len(data)
    if fsize < 24:
        return _fail(f"MP4 file too small ({fsize} bytes)")
    if args.min_bytes is not None and fsize < args.min_bytes:
        return _fail(f"MP4 size {fsize} < min_bytes {args.min_bytes}")
    if args.max_bytes is not None and fsize > args.max_bytes:
        return _fail(f"MP4 size {fsize} > max_bytes {args.max_bytes}")

    y4m_bytes = None
    if args.compare_y4m:
        y4m_path = Path(args.compare_y4m)
        if not y4m_path.is_file():
            return _fail(f"Comparison Y4M file not found: {y4m_path}")
        y4m_bytes = y4m_path.stat().st_size
        if y4m_bytes <= 0:
            return _fail(f"Comparison Y4M file is empty: {y4m_path}")
        if fsize >= y4m_bytes * 0.5:
            return _fail(
                f"MP4 ({fsize} B) is not < 0.5x Y4M ({y4m_bytes} B); ratio={fsize / y4m_bytes:.3f}"
            )

    try:
        top_boxes = _iter_bmff_boxes(data, 0, fsize)
    except ValueError as exc:
        return _fail(str(exc))

    top_types = [b[0] for b in top_boxes]
    if b"ftyp" not in top_types or b"moov" not in top_types or b"mdat" not in top_types:
        return _fail(f"Missing required top-level MP4 boxes (found {[t.decode('latin1') for t in top_types]})")

    mdat_ranges: list[tuple[int, int]] = []
    mdat_payload_bytes = 0
    for btype, _bs, ps, be in top_boxes:
        if btype == b"mdat":
            mdat_ranges.append((ps, be))
            mdat_payload_bytes += max(0, be - ps)
    if mdat_payload_bytes <= 0:
        return _fail("Empty mdat payload")

    moov_box = next(b for b in top_boxes if b[0] == b"moov")
    try:
        moov_children = _iter_bmff_boxes(data, moov_box[2], moov_box[3])
    except ValueError as exc:
        return _fail(f"Inside moov: {exc}")
    moov_types = {b[0] for b in moov_children}
    if b"mvhd" not in moov_types or b"trak" not in moov_types:
        return _fail("moov missing mvhd or trak")

    traks = [b for b in moov_children if b[0] == b"trak"]
    total_samples = 0
    chunk_offsets_checked = 0
    jpeg_samples_checked = 0
    codec_tags: list[str] = []

    for trak in traks:
        try:
            trak_children = _iter_bmff_boxes(data, trak[2], trak[3])
            mdia = next((b for b in trak_children if b[0] == b"mdia"), None)
            if mdia is None:
                return _fail("trak missing mdia")
            mdia_children = _iter_bmff_boxes(data, mdia[2], mdia[3])
            minf = next((b for b in mdia_children if b[0] == b"minf"), None)
            if minf is None:
                return _fail("mdia missing minf")
            minf_children = _iter_bmff_boxes(data, minf[2], minf[3])
            stbl = next((b for b in minf_children if b[0] == b"stbl"), None)
            if stbl is None:
                return _fail("minf missing stbl")
            stbl_children = _iter_bmff_boxes(data, stbl[2], stbl[3])
        except ValueError as exc:
            return _fail(f"Inside trak hierarchy: {exc}")

        stbl_map = {b[0]: b for b in stbl_children}
        for req in (b"stsd", b"stts", b"stsc", b"stsz"):
            if req not in stbl_map:
                return _fail(f"stbl missing required box {req.decode('latin1')}")
        if b"stco" not in stbl_map and b"co64" not in stbl_map:
            return _fail("stbl missing both stco and co64")

        # Validate stsd
        stsd = stbl_map[b"stsd"]
        if stsd[3] - stsd[2] < 8:
            return _fail("stsd payload too short")
        entry_count = struct.unpack(">I", data[stsd[2] + 4 : stsd[2] + 8])[0]
        if entry_count < 1:
            return _fail("stsd entry_count < 1")
        codec_tag = ""
        if stsd[3] - stsd[2] >= 16:
            codec_tag = data[stsd[2] + 12 : stsd[2] + 16].decode("latin1", errors="replace")
            codec_tags.append(codec_tag)

        # Validate stts
        stts = stbl_map[b"stts"]
        if stts[3] - stts[2] < 8:
            return _fail("stts payload too short")
        stts_count = struct.unpack(">I", data[stts[2] + 4 : stts[2] + 8])[0]
        if stts[2] + 8 + stts_count * 8 > stts[3]:
            return _fail("stts table truncated")
        stts_samples = 0
        for si in range(stts_count):
            sc, sdelta = struct.unpack(">II", data[stts[2] + 8 + si * 8 : stts[2] + 16 + si * 8])
            if sdelta == 0 and sc > 0:
                return _fail("stts entry has sample_delta=0")
            stts_samples += sc

        # Validate stsc
        stsc = stbl_map[b"stsc"]
        if stsc[3] - stsc[2] < 8:
            return _fail("stsc payload too short")
        stsc_count = struct.unpack(">I", data[stsc[2] + 4 : stsc[2] + 8])[0]
        if stsc_count < 1:
            return _fail("stsc entry_count < 1")
        if stsc[2] + 8 + stsc_count * 12 > stsc[3]:
            return _fail("stsc table truncated")
        stsc_entries: list[tuple[int, int, int]] = []
        prev_fc = 0
        for ci in range(stsc_count):
            fc, spc, sdi = struct.unpack(">III", data[stsc[2] + 8 + ci * 12 : stsc[2] + 20 + ci * 12])
            if fc < 1 or spc < 1 or sdi < 1:
                return _fail(
                    f"stsc invalid entry {ci}: first_chunk={fc} samples_per_chunk={spc} sdi={sdi}"
                )
            if ci > 0 and fc <= prev_fc:
                return _fail(f"stsc non-increasing first_chunk {fc} <= {prev_fc}")
            prev_fc = fc
            stsc_entries.append((fc, spc, sdi))
        if stsc_entries[0][0] != 1:
            return _fail(f"stsc first entry first_chunk={stsc_entries[0][0]} != 1")

        # Validate stsz
        stsz = stbl_map[b"stsz"]
        if stsz[3] - stsz[2] < 12:
            return _fail("stsz payload too short")
        uniform_size, sample_count = struct.unpack(">II", data[stsz[2] + 4 : stsz[2] + 12])
        if sample_count <= 0:
            return _fail("stsz sample_count <= 0")
        if stts_samples != sample_count:
            return _fail(f"stts sample count {stts_samples} != stsz sample_count {sample_count}")
        trak_sample_sizes: list[int] = []
        if uniform_size == 0:
            if stsz[2] + 12 + sample_count * 4 > stsz[3]:
                return _fail("stsz sample size table truncated")
            for k in range(sample_count):
                sz = struct.unpack(">I", data[stsz[2] + 12 + k * 4 : stsz[2] + 16 + k * 4])[0]
                if sz == 0:
                    return _fail(f"stsz entry {k} has size 0")
                trak_sample_sizes.append(sz)
        else:
            trak_sample_sizes = [uniform_size] * sample_count
        trak_total_bytes = sum(trak_sample_sizes)
        if trak_total_bytes > mdat_payload_bytes:
            return _fail(
                f"stsz total sample bytes {trak_total_bytes} > mdat_payload_bytes {mdat_payload_bytes}"
            )
        total_samples += sample_count

        # Validate stco / co64 chunk offsets fall inside mdat payload
        chunk_offsets: list[int] = []
        if b"stco" in stbl_map:
            stco = stbl_map[b"stco"]
            if stco[3] - stco[2] < 8:
                return _fail("stco payload too short")
            n_off = struct.unpack(">I", data[stco[2] + 4 : stco[2] + 8])[0]
            if n_off < 1 or stco[2] + 8 + n_off * 4 > stco[3]:
                return _fail("stco table invalid/truncated")
            for k in range(n_off):
                off = struct.unpack(">I", data[stco[2] + 8 + k * 4 : stco[2] + 12 + k * 4])[0]
                if not any(ms <= off < me for ms, me in mdat_ranges):
                    return _fail(f"stco offset {off} outside mdat payload ranges {mdat_ranges}")
                chunk_offsets.append(off)
                chunk_offsets_checked += 1
        if b"co64" in stbl_map:
            co64 = stbl_map[b"co64"]
            if co64[3] - co64[2] < 8:
                return _fail("co64 payload too short")
            n_off = struct.unpack(">I", data[co64[2] + 4 : co64[2] + 8])[0]
            if n_off < 1 or co64[2] + 8 + n_off * 8 > co64[3]:
                return _fail("co64 table invalid/truncated")
            for k in range(n_off):
                off = struct.unpack(">Q", data[co64[2] + 8 + k * 8 : co64[2] + 16 + k * 8])[0]
                if not any(ms <= off < me for ms, me in mdat_ranges):
                    return _fail(f"co64 offset {off} outside mdat payload ranges {mdat_ranges}")
                if b"stco" not in stbl_map:
                    chunk_offsets.append(off)
                chunk_offsets_checked += 1

        n_chunks = len(chunk_offsets)
        if stsc_entries[-1][0] > n_chunks:
            return _fail(
                f"stsc first_chunk {stsc_entries[-1][0]} exceeds chunk count {n_chunks}"
            )
        chunk_sample_counts: list[int] = []
        for ei, (fc, spc, _sdi) in enumerate(stsc_entries):
            next_fc = stsc_entries[ei + 1][0] if ei + 1 < len(stsc_entries) else (n_chunks + 1)
            for _chunk_idx in range(fc, next_fc):
                chunk_sample_counts.append(spc)
        if len(chunk_sample_counts) != n_chunks:
            return _fail(f"stsc chunk expansion {len(chunk_sample_counts)} != chunk count {n_chunks}")
        if sum(chunk_sample_counts) != sample_count:
            return _fail(
                f"stsc total samples {sum(chunk_sample_counts)} != stsz sample_count {sample_count}"
            )

        trak_sample_spans: list[tuple[int, int]] = []
        s_cursor = 0
        for c_idx, off in enumerate(chunk_offsets):
            containing = next(((ms, me) for ms, me in mdat_ranges if ms <= off < me), None)
            if containing is None:
                return _fail(f"chunk {c_idx} offset {off} outside mdat payload ranges {mdat_ranges}")
            _ms, me = containing
            pos = off
            for _ in range(chunk_sample_counts[c_idx]):
                s_sz = trak_sample_sizes[s_cursor]
                if pos + s_sz > me:
                    return _fail(
                        f"sample {s_cursor} in chunk {c_idx} overflows mdat ({pos} + {s_sz} > {me})"
                    )
                trak_sample_spans.append((pos, s_sz))
                pos += s_sz
                s_cursor += 1

        if codec_tag == "mp4v":
            for si, (s_off, s_sz) in enumerate(trak_sample_spans):
                if s_sz < 4:
                    return _fail(f"mp4v sample {si} too small ({s_sz} bytes) for JPEG")
                if data[s_off : s_off + 2] != b"\xff\xd8":
                    return _fail(f"mp4v sample {si} missing JPEG SOI (0xFFD8) at offset {s_off}")
                if data[s_off + s_sz - 2 : s_off + s_sz] != b"\xff\xd9":
                    return _fail(
                        f"mp4v sample {si} missing JPEG EOI (0xFFD9) at offset {s_off + s_sz - 2}"
                    )
                jpeg_samples_checked += 1

    if total_samples < args.min_frames:
        return _fail(f"total_samples {total_samples} < min_frames {args.min_frames}")

    out: dict[str, Any] = {
        "ok": True,
        "path": str(mp4_path),
        "bytes": fsize,
        "top_boxes": [t.decode("latin1") for t in top_types],
        "mdat_payload_bytes": mdat_payload_bytes,
        "samples": total_samples,
        "chunk_offsets_checked": chunk_offsets_checked,
        "jpeg_samples_checked": jpeg_samples_checked,
        "codec_tags": codec_tags,
    }
    if y4m_bytes is not None:
        out["y4m_bytes"] = y4m_bytes
        out["compression_ratio_vs_y4m"] = round(fsize / y4m_bytes, 4)
    print(json.dumps(out, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# 2. PNG Decoder, Non-Blank Check & Diff
# ---------------------------------------------------------------------------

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


def decode_png_rgba(path: Path) -> tuple[int, int, bytearray]:
    if not path.is_file():
        raise ValueError(f"PNG not found: {path}")
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != PNG_SIG:
        raise ValueError(f"Invalid PNG signature in {path}")
    pos = 8
    ihdr = None
    plte = None
    idat: list[bytes] = []
    saw_iend = False
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        if pos + 12 + length > len(data):
            raise ValueError(f"Truncated PNG chunk {ctype!r} in {path}")
        payload = data[pos + 8 : pos + 8 + length]
        crc_s = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        if crc_s != (zlib.crc32(ctype + payload) & 0xFFFFFFFF):
            raise ValueError(f"PNG CRC mismatch on {ctype!r} in {path}")
        if ctype == b"IHDR":
            if len(payload) != 13:
                raise ValueError(f"Invalid IHDR length in {path}")
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"PLTE":
            plte = payload
        elif ctype == b"IDAT":
            idat.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            break
        pos += 12 + length
    if ihdr is None or not idat or not saw_iend:
        raise ValueError(f"Incomplete PNG chunks in {path}")
    w, h, bit_depth, color_type, comp, filt, interlace = ihdr
    if w <= 0 or h <= 0 or comp != 0 or filt != 0 or interlace != 0:
        raise ValueError(f"Unsupported PNG header {ihdr} in {path}")
    if bit_depth != 8 or color_type not in (0, 2, 3, 4, 6):
        raise ValueError(f"Unsupported PNG bit_depth={bit_depth} color_type={color_type} in {path}")
    ch_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    ch = ch_map[color_type]
    raw = zlib.decompress(b"".join(idat))
    stride = w * ch
    if len(raw) != h * (1 + stride):
        raise ValueError(f"Unexpected PNG scanline length in {path}")
    rgba = bytearray(w * h * 4)
    prev = bytearray(stride)
    off = 0
    for y in range(h):
        ft = raw[off]
        off += 1
        row = bytearray(raw[off : off + stride])
        off += stride
        if ft == 1:
            for i in range(ch, stride):
                row[i] = (row[i] + row[i - ch]) & 0xFF
        elif ft == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                a = row[i - ch] if i >= ch else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                a = row[i - ch] if i >= ch else 0
                b = prev[i]
                c = prev[i - ch] if i >= ch else 0
                row[i] = (row[i] + _paeth(a, b, c)) & 0xFF
        elif ft != 0:
            raise ValueError(f"Invalid PNG filter {ft} in {path}")
        prev = row
        dst_base = y * w * 4
        if color_type == 6:
            rgba[dst_base : dst_base + w * 4] = row
        elif color_type == 2:
            rgba[dst_base : dst_base + w * 4 : 4] = row[0::3]
            rgba[dst_base + 1 : dst_base + w * 4 : 4] = row[1::3]
            rgba[dst_base + 2 : dst_base + w * 4 : 4] = row[2::3]
            rgba[dst_base + 3 : dst_base + w * 4 : 4] = b"\xff" * w
        elif color_type == 0:
            for x in range(w):
                g = row[x]
                d = dst_base + x * 4
                rgba[d] = g; rgba[d + 1] = g; rgba[d + 2] = g; rgba[d + 3] = 255
        elif color_type == 4:
            for x in range(w):
                g, a = row[x * 2], row[x * 2 + 1]
                d = dst_base + x * 4
                rgba[d] = g; rgba[d + 1] = g; rgba[d + 2] = g; rgba[d + 3] = a
        elif color_type == 3:
            if plte is None:
                raise ValueError(f"Indexed PNG missing PLTE in {path}")
            for x in range(w):
                pi = row[x] * 3
                d = dst_base + x * 4
                rgba[d] = plte[pi]; rgba[d + 1] = plte[pi + 1]; rgba[d + 2] = plte[pi + 2]; rgba[d + 3] = 255
    return w, h, rgba


def _channel_std(ch: bytearray, n: int) -> float:
    total = 0
    total_sq = 0
    for v in range(256):
        c = ch.count(v)
        if c:
            total += v * c
            total_sq += v * v * c
    mean = total / n
    return math.sqrt(max(0.0, (total_sq / n) - (mean * mean)))


def _png_stats(w: int, h: int, rgba: bytearray) -> dict[str, Any]:
    n = w * h
    nonblack = 0
    for i in range(0, n * 4, 4):
        if rgba[i] > 8 or rgba[i + 1] > 8 or rgba[i + 2] > 8:
            nonblack += 1
    nonblack_frac = nonblack / n
    std_r = _channel_std(rgba[0::4], n)
    std_g = _channel_std(rgba[1::4], n)
    std_b = _channel_std(rgba[2::4], n)
    max_std = max(std_r, std_g, std_b)
    return {
        "width": w,
        "height": h,
        "nonblack_frac": round(nonblack_frac, 6),
        "max_std": round(max_std, 6),
        "std_rgb": [round(std_r, 4), round(std_g, 4), round(std_b, 4)],
    }


def cmd_png_check(args: argparse.Namespace) -> int:
    p = Path(args.file)
    try:
        w, h, rgba = decode_png_rgba(p)
    except ValueError as exc:
        return _fail(str(exc))
    st = _png_stats(w, h, rgba)
    if st["nonblack_frac"] < args.min_nonblack_frac:
        return _fail(f"nonblack_frac {st['nonblack_frac']} < {args.min_nonblack_frac} in {p}")
    if st["max_std"] < args.min_std:
        return _fail(f"max_std {st['max_std']} < {args.min_std} in {p}")
    st["ok"] = True
    st["path"] = str(p)
    print(json.dumps(st, sort_keys=True))
    return 0


def _compute_png_mad(pa: Path, pb: Path) -> tuple[int, int, float]:
    wa, ha, ra = decode_png_rgba(pa)
    wb, hb, rb = decode_png_rgba(pb)
    if (wa, ha) != (wb, hb):
        raise ValueError(f"PNG dimension mismatch: {wa}x{ha} vs {wb}x{hb}")
    n = wa * ha
    total_abs = 0
    for i in range(0, n * 4, 4):
        total_abs += abs(ra[i] - rb[i]) + abs(ra[i + 1] - rb[i + 1]) + abs(ra[i + 2] - rb[i + 2])
    mad = total_abs / (n * 3)
    return wa, ha, mad


def cmd_png_diff(args: argparse.Namespace) -> int:
    pa, pb = Path(args.a), Path(args.b)
    try:
        w, h, mad = _compute_png_mad(pa, pb)
    except ValueError as exc:
        return _fail(str(exc))
    if mad < args.min_mean_abs_diff:
        return _fail(f"mean_abs_diff {mad:.4f} < {args.min_mean_abs_diff} ({pa} vs {pb})")
    print(json.dumps({"ok": True, "width": w, "height": h, "mean_abs_diff": round(mad, 6)}, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# 3. Synthetic Asset Generators (EXR, VP8L WebP, 3DGS PLY/SPLAT, 3D Tiles)
# ---------------------------------------------------------------------------

def cmd_gen_exr(args: argparse.Namespace) -> int:
    w, h = args.width, args.height
    if w <= 0 or h <= 0:
        return _fail("Invalid EXR dimensions")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    buf = bytearray()
    # Magic (0x01312F76 LE) + version 2 (scanline single-part)
    buf.extend(struct.pack("<II", 0x01312F76, 2))

    def put_attr(name: bytes, atype: bytes, payload: bytes) -> None:
        buf.extend(name + b"\x00" + atype + b"\x00")
        buf.extend(struct.pack("<I", len(payload)))
        buf.extend(payload)

    # channels: B, G, R sorted alphabetically, pixelType=2 (FLOAT), pLinear=1, sampling=(1,1)
    ch_payload = bytearray()
    for ch in (b"B", b"G", b"R"):
        ch_payload.extend(ch + b"\x00")
        ch_payload.extend(struct.pack("<IB3BII", 2, 1, 0, 0, 0, 1, 1))
    ch_payload.append(0)
    put_attr(b"channels", b"chlist", bytes(ch_payload))
    put_attr(b"compression", b"compression", b"\x00")
    win = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    put_attr(b"dataWindow", b"box2i", win)
    put_attr(b"displayWindow", b"box2i", win)
    put_attr(b"lineOrder", b"lineOrder", b"\x00")
    put_attr(b"pixelAspectRatio", b"float", struct.pack("<f", 1.0))
    put_attr(b"screenWindowCenter", b"v2f", struct.pack("<ff", 0.0, 0.0))
    put_attr(b"screenWindowWidth", b"float", struct.pack("<f", 1.0))
    buf.append(0)  # end of header

    row_bytes = w * 3 * 4
    chunk_bytes = 8 + row_bytes
    first_chunk_off = len(buf) + h * 8
    for y in range(h):
        buf.extend(struct.pack("<Q", first_chunk_off + y * chunk_bytes))

    for y in range(h):
        v = y / max(1, h - 1)
        buf.extend(struct.pack("<II", y, row_bytes))
        b_row: list[float] = []
        g_row: list[float] = []
        r_row: list[float] = []
        for x in range(w):
            u = x / max(1, w - 1)
            # Bright HDR sun spot + sky-to-warm-horizon gradient
            dx = u - 0.65
            dy = v - 0.28
            sun = 12.0 * math.exp(-(dx * dx + dy * dy) / 0.012)
            r_row.append(0.35 + 0.85 * v + sun)
            g_row.append(0.45 + 0.45 * (1.0 - abs(v - 0.5)) + 0.85 * sun)
            b_row.append(1.4 - 0.9 * v + 0.55 * sun)
        buf.extend(struct.pack(f"<{w}f", *b_row))
        buf.extend(struct.pack(f"<{w}f", *g_row))
        buf.extend(struct.pack(f"<{w}f", *r_row))

    out_path.write_bytes(bytes(buf))
    print(json.dumps({"ok": True, "path": str(out_path), "width": w, "height": h, "bytes": len(buf)}, sort_keys=True))
    return 0


class _LsbBitWriter:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.cur = 0
        self.bit_count = 0

    def write_bits(self, value: int, nbits: int) -> None:
        for i in range(nbits):
            self.cur |= ((value >> i) & 1) << self.bit_count
            self.bit_count += 1
            if self.bit_count == 8:
                self.buf.append(self.cur)
                self.cur = 0
                self.bit_count = 0

    def finish(self) -> bytes:
        if self.bit_count > 0:
            self.buf.append(self.cur)
            self.cur = 0
            self.bit_count = 0
        return bytes(self.buf)


def cmd_gen_webp_vp8l(args: argparse.Namespace) -> int:
    w, h = args.width, args.height
    if w <= 0 or h <= 0 or w > 16384 or h > 16384:
        return _fail("Invalid VP8L dimensions")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    alpha_bit = 1 if args.alpha else 0
    hdr_word = ((w - 1) & 0x3FFF) | (((h - 1) & 0x3FFF) << 14) | (alpha_bit << 28)
    bw = _LsbBitWriter()
    bw.write_bits(0, 1)  # transform_present = 0
    bw.write_bits(0, 1)  # color_cache_used = 0
    bw.write_bits(0, 1)  # meta_huffman = 0

    # 5 prefix codes (Green, Red, Blue, Alpha, Distance) using Simple Code Length Code:
    # Green: 2 symbols (40, 220)
    bw.write_bits(1, 1); bw.write_bits(1, 1); bw.write_bits(1, 1); bw.write_bits(40, 8); bw.write_bits(220, 8)
    # Red: 2 symbols (30, 240)
    bw.write_bits(1, 1); bw.write_bits(1, 1); bw.write_bits(1, 1); bw.write_bits(30, 8); bw.write_bits(240, 8)
    # Blue: 2 symbols (60, 210)
    bw.write_bits(1, 1); bw.write_bits(1, 1); bw.write_bits(1, 1); bw.write_bits(60, 8); bw.write_bits(210, 8)
    # Alpha: 2 symbols (128, 255) if --alpha else 1 symbol (255)
    if args.alpha:
        bw.write_bits(1, 1); bw.write_bits(1, 1); bw.write_bits(1, 1); bw.write_bits(128, 8); bw.write_bits(255, 8)
    else:
        bw.write_bits(1, 1); bw.write_bits(0, 1); bw.write_bits(1, 1); bw.write_bits(255, 8)
    # Distance: 1 symbol (0, 1-bit)
    bw.write_bits(1, 1); bw.write_bits(0, 1); bw.write_bits(0, 1); bw.write_bits(0, 1)

    for y in range(h):
        for x in range(w):
            bw.write_bits((x ^ y) & 1, 1)        # Green
            bw.write_bits((x + y) & 1, 1)        # Red
            bw.write_bits((x * 3 + y) & 1, 1)    # Blue
            if args.alpha:
                bw.write_bits((x + y * 2) & 1, 1)

    vp8l_payload = bytes([0x2F]) + struct.pack("<I", hdr_word) + bw.finish()
    chunk = bytearray(b"VP8L")
    chunk.extend(struct.pack("<I", len(vp8l_payload)))
    chunk.extend(vp8l_payload)
    if len(vp8l_payload) % 2 == 1:
        chunk.append(0)
    riff = b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + bytes(chunk)
    out_path.write_bytes(riff)
    print(json.dumps({"ok": True, "path": str(out_path), "width": w, "height": h, "alpha": args.alpha, "bytes": len(riff)}, sort_keys=True))
    return 0


def _make_3dgs_records(count: int, two_clusters: bool) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for i in range(count):
        t = (i / max(1, count - 1)) * 2.0 - 1.0
        if two_clusters:
            is_red = i < (count // 2)
            j = i if is_red else (i - count // 2)
            ang = j * 0.7
            rad = 0.25 + 0.12 * ((j % 5) / 4.0)
            x = rad * math.cos(ang)
            y = rad * math.sin(ang)
            z = -2.0 + 0.04 * ((j % 3) - 1) if is_red else 2.0 + 0.04 * ((j % 3) - 1)
            # SH0 DC: RGB = 0.5 + C0 * f_dc where C0 = 0.28209479177
            rgb = (0.98, 0.04, 0.04) if is_red else (0.04, 0.12, 0.98)
        else:
            ang = i * 0.45
            x = 0.7 * math.cos(ang)
            y = 0.4 * t
            z = 0.7 * math.sin(ang)
            rgb = (0.2 + 0.7 * ((i % 3) == 0), 0.3 + 0.6 * ((i % 3) == 1), 0.4 + 0.5 * ((i % 3) == 2))
        c0 = 0.28209479177387814
        f_dc = tuple((c - 0.5) / c0 for c in rgb)
        recs.append({
            "pos": (x, y, z),
            "nrm": (0.0, 1.0, 0.0),
            "f_dc": f_dc,
            "opacity_logit": 3.0,
            "log_scale": (-1.5, -1.5, -1.5),
            "lin_scale": (math.exp(-1.5), math.exp(-1.5), math.exp(-1.5)),
            "rgb_u8": tuple(max(0, min(255, int(c * 255))) for c in rgb) + (245,),
            "rot": (1.0, 0.0, 0.0, 0.0),
        })
    return recs


def cmd_gen_ply_3dgs(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recs = _make_3dgs_records(args.count, args.two_clusters)

    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    props.extend([f"f_rest_{k}" for k in range(45)])
    props.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])

    fmt = "ascii 1.0" if args.ascii else "binary_little_endian 1.0"
    header_lines = ["ply", f"format {fmt}", f"element vertex {len(recs)}"]
    header_lines.extend([f"property float {p}" for p in props])
    header_lines.append("end_header\n")
    header = "\n".join(header_lines).encode("ascii")

    if args.ascii:
        lines = []
        zeros_rest = " ".join(["0"] * 45)
        for r in recs:
            vals = list(r["pos"]) + list(r["nrm"]) + list(r["f_dc"])
            head = " ".join(f"{v:.6f}" for v in vals)
            tail_vals = [r["opacity_logit"], *r["log_scale"], *r["rot"]]
            tail = " ".join(f"{v:.6f}" for v in tail_vals)
            lines.append(f"{head} {zeros_rest} {tail}")
        payload = ("\n".join(lines) + "\n").encode("ascii")
    else:
        chunks = bytearray()
        zeros45 = (0.0,) * 45
        for r in recs:
            row = (*r["pos"], *r["nrm"], *r["f_dc"], *zeros45, r["opacity_logit"], *r["log_scale"], *r["rot"])
            chunks.extend(struct.pack("<62f", *row))
        payload = bytes(chunks)

    out_path.write_bytes(header + payload)
    print(json.dumps({"ok": True, "path": str(out_path), "count": len(recs), "ascii": args.ascii, "bytes": len(header) + len(payload)}, sort_keys=True))
    return 0


def cmd_gen_splat_3dgs(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recs = _make_3dgs_records(args.count, args.two_clusters)
    buf = bytearray()
    for r in recs:
        rot_u8 = tuple(max(0, min(255, int(round(q * 128.0 + 128.0)))) for q in r["rot"])
        buf.extend(struct.pack("<3f3f4B4B", *r["pos"], *r["lin_scale"], *r["rgb_u8"], *rot_u8))
    out_path.write_bytes(bytes(buf))
    print(json.dumps({"ok": True, "path": str(out_path), "count": len(recs), "bytes": len(buf)}, sort_keys=True))
    return 0


def _resolve_manifest_tile(mpath: Path, item: dict[str, Any]) -> Path | None:
    mpath_abs = mpath.resolve()
    candidates: list[Path] = []
    file_val = str(item.get("file") or "").strip()
    uri_val = str(item.get("uri") or "").strip()
    if file_val:
        fp = Path(file_val)
        candidates.append(fp)
        candidates.append(Path.cwd() / fp)
        for anc in mpath_abs.parents:
            candidates.append(anc / fp)
        candidates.append(mpath_abs.parent / "b3dm" / fp.name)
    if uri_val:
        candidates.append(mpath_abs.parent / uri_val)
        tag_val = str(item.get("tag") or "").strip()
        if tag_val:
            candidates.append(mpath_abs.parent / "b3dm" / f"{tag_val}_{Path(uri_val).name}")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def cmd_gen_tileset(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    deg2rad = math.pi / 180.0
    identity_tf = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]

    if args.cycle:
        child_path = out_dir / "child_tileset.json"
        root_ts = {
            "asset": {"version": "1.0"},
            "geometricError": 200.0,
            "root": {
                "boundingVolume": {"box": [0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0]},
                "geometricError": 100.0,
                "refine": "REPLACE",
                "children": [
                    {
                        "boundingVolume": {"box": [0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0]},
                        "geometricError": 20.0,
                        "content": {"uri": "child_tileset.json"},
                    }
                ],
            },
        }
        child_ts = {
            "asset": {"version": "1.0"},
            "geometricError": 100.0,
            "root": {
                "boundingVolume": {"box": [0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0]},
                "geometricError": 20.0,
                "refine": "REPLACE",
                "content": {"uri": "tileset.json"},
            },
        }
        (out_dir / "tileset.json").write_text(json.dumps(root_ts, indent=2), encoding="utf-8")
        child_path.write_text(json.dumps(child_ts, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "path": str(out_dir / "tileset.json"), "mode": "cycle"}, sort_keys=True))
        return 0

    if args.from_manifest:
        mpath = Path(args.from_manifest)
        if not mpath.is_file():
            return _fail(f"Manifest not found: {mpath}")
        items = json.loads(mpath.read_text(encoding="utf-8"))
        if not isinstance(items, list) or not items:
            return _fail("Manifest is empty or invalid")
        # Pick up to 6 tiles sorted by byte size ascending for fast/representative streaming
        items_sorted = sorted(items, key=lambda x: int(x.get("bytes", 0)))[:6]
        resolved_paths: list[Path] = []
        for it in items_sorted:
            rp = _resolve_manifest_tile(mpath, it)
            if rp is None:
                return _fail(
                    f"Manifest tile missing on disk: file={it.get('file')!r} uri={it.get('uri')!r}"
                )
            resolved_paths.append(rp)
        w_min = min(float(x["region_deg"][0]) for x in items_sorted) * deg2rad
        s_min = min(float(x["region_deg"][1]) for x in items_sorted) * deg2rad
        e_max = max(float(x["region_deg"][2]) for x in items_sorted) * deg2rad
        n_max = max(float(x["region_deg"][3]) for x in items_sorted) * deg2rad
        h_min = min(float(x["region_deg"][4]) for x in items_sorted)
        h_max = max(float(x["region_deg"][5]) for x in items_sorted)

        children = []
        for idx, it in enumerate(items_sorted):
            rd = it["region_deg"]
            rel_uri = str(resolved_paths[idx])
            children.append({
                "boundingVolume": {
                    "region": [
                        float(rd[0]) * deg2rad, float(rd[1]) * deg2rad,
                        float(rd[2]) * deg2rad, float(rd[3]) * deg2rad,
                        float(rd[4]), float(rd[5]),
                    ]
                },
                "geometricError": 15.0 + idx * 5.0,
                "refine": "ADD",
                "content": {"uri": rel_uri},
            })
        tileset = {
            "asset": {"version": "1.0"},
            "geometricError": 250.0,
            "root": {
                "boundingVolume": {"region": [w_min, s_min, e_max, n_max, h_min, h_max]},
                "geometricError": 180.0,
                "refine": "REPLACE",
                "transform": identity_tf,
                "content": {"uri": str(resolved_paths[0])},
                "children": children,
            },
        }
    else:
        tile_a = args.tile_a or "tile_a.b3dm"
        tile_b = args.tile_b or "tile_b.b3dm"
        child_nodes: list[dict[str, Any]] = [
            {
                "boundingVolume": {"sphere": [0.0, 0.0, 0.0, 30.0]},
                "geometricError": 12.0,
                "refine": "REPLACE",
                "content": {"uri": tile_b},
            },
            {
                "boundingVolume": {"box": [40.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0]},
                "geometricError": 8.0,
                "refine": "ADD",
                "content": {"uri": tile_a},
            },
        ]
        if args.nested:
            sub_dir = out_dir / "sub"
            sub_dir.mkdir(parents=True, exist_ok=True)
            nested_ts = {
                "asset": {"version": "1.0"},
                "geometricError": 16.0,
                "root": {
                    "boundingVolume": {"box": [-30.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 15.0]},
                    "geometricError": 4.0,
                    "refine": "ADD",
                    "content": {"uri": tile_b if os.path.isabs(tile_b) else f"../{tile_b}"},
                },
            }
            (sub_dir / "tileset.json").write_text(json.dumps(nested_ts, indent=2), encoding="utf-8")
            child_nodes.append({
                "boundingVolume": {"box": [-30.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 15.0]},
                "geometricError": 16.0,
                "refine": "ADD",
                "content": {"uri": "sub/tileset.json"},
            })

        tileset = {
            "asset": {"version": "1.0"},
            "geometricError": 300.0,
            "root": {
                "boundingVolume": {"box": [0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0]},
                "geometricError": 120.0,
                "refine": "REPLACE",
                "transform": identity_tf,
                "content": {"uri": tile_a},
                "children": child_nodes,
            },
        }

    ts_path = out_dir / "tileset.json"
    ts_path.write_text(json.dumps(tileset, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "path": str(ts_path), "nested": bool(args.nested)}, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# 4. Headless Chrome CDP Verification (--web-hosted)
# ---------------------------------------------------------------------------

class _DevTools:
    def __init__(self, requests_w, responses_fd: int) -> None:
        self.requests = requests_w
        self.responses = responses_fd
        self.buffer = bytearray()
        self.seq = 0
        self.session: str | None = None
        self.console_errors: list[str] = []
        self.exceptions: list[str] = []

    def _drain_event(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        if method == "Runtime.consoleAPICalled":
            params = msg.get("params", {})
            if params.get("type") == "error":
                txt = " ".join(str(a.get("value") or a.get("description") or "") for a in params.get("args", []))
                self.console_errors.append(txt)
        elif method == "Runtime.exceptionThrown":
            details = msg.get("params", {}).get("exceptionDetails", {})
            self.exceptions.append(str(details.get("text") or details))

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        self.seq += 1
        req: dict[str, Any] = {"id": self.seq, "method": method, "params": params}
        if self.session:
            req["sessionId"] = self.session
        self.requests.write(json.dumps(req).encode("utf-8") + b"\0")
        deadline = time.monotonic() + 20.0
        while True:
            while b"\0" not in self.buffer:
                rem = deadline - time.monotonic()
                if rem <= 0 or not select.select([self.responses], [], [], rem)[0]:
                    raise TimeoutError(f"CDP timeout on {method}")
                chunk = os.read(self.responses, 65536)
                if not chunk:
                    raise RuntimeError(f"Chrome closed CDP pipe during {method}")
                self.buffer.extend(chunk)
            raw, _, self.buffer = self.buffer.partition(b"\0")
            msg = json.loads(raw)
            if "id" not in msg:
                self._drain_event(msg)
                continue
            if msg.get("id") == self.seq:
                if "error" in msg:
                    raise RuntimeError(f"CDP error on {method}: {msg['error']}")
                return msg.get("result", {})

    def evaluate(self, expr: str) -> Any:
        res = self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")


@contextlib.contextmanager
def _launch_chrome(chrome_bin: str, work_dir: Path):
    child_read, write_fd = os.pipe()
    read_fd, child_write = os.pipe()
    profile_dir = work_dir / "chrome-profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "chrome.log"
    with os.fdopen(write_fd, "wb", buffering=0) as reqs, os.fdopen(read_fd, "rb", buffering=0) as resps, open(log_path, "wb") as log_f:
        cmd = [
            "bash", "-c", f'exec 3<&{child_read} 4>&{child_write}; exec "$@"', "_",
            chrome_bin, "--headless", "--no-sandbox", "--disable-dev-shm-usage",
            "--disable-background-networking", "--no-first-run", "--remote-debugging-pipe",
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
            f"--user-data-dir={profile_dir}", "about:blank",
        ]
        try:
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f, pass_fds=(child_read, child_write))
        finally:
            os.close(child_read)
            os.close(child_write)
        try:
            api = _DevTools(reqs, resps.fileno())
            target = api.call("Target.createTarget", url="about:blank")["targetId"]
            api.session = api.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
            yield api
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def cmd_chrome_check(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if target.is_dir():
        serve_dir = target
        html_files = sorted(serve_dir.glob("*.html"))
        if not html_files:
            return _fail(f"No .html file found in {serve_dir}")
        html_name = html_files[0].name
    elif target.is_file():
        serve_dir = target.parent
        html_name = target.name
    else:
        return _fail(f"Target not found: {target}")

    chrome_bin = os.environ.get("FLINT_CHROME_BIN", "/usr/bin/google-chrome")
    if not os.path.isfile(chrome_bin):
        return _fail(f"Chrome executable not found: {chrome_bin}")

    handler = functools.partial(_QuietHandler, directory=str(serve_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    url = f"http://127.0.0.1:{port}/{html_name}"
    if args.backend == "webgl2":
        url += "?flintBackend=webgl2"

    try:
        with tempfile.TemporaryDirectory(prefix="flint_chrome_chk_", ignore_cleanup_errors=True) as tmpd:
            tmp_path = Path(tmpd)
            with _launch_chrome(chrome_bin, tmp_path) as api:
                api.call("Page.enable")
                api.call("Runtime.enable")
                api.call("Emulation.setDeviceMetricsOverride", width=800, height=600, deviceScaleFactor=1, mobile=False)
                api.call("Page.navigate", url=url)
                time.sleep(max(0.1, args.wait_ms / 1000.0))
                api.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")

                err_text = api.evaluate('(document.querySelector("#error")?.textContent || "").trim()')
                if err_text:
                    return _fail(f"Page #error element non-empty: {err_text}")
                if api.exceptions:
                    return _fail(f"Uncaught JS exceptions: {api.exceptions}")
                if api.console_errors:
                    return _fail(f"Console errors: {api.console_errors}")

                backend = api.evaluate('document.querySelector("canvas")?.dataset?.renderBackend || ""')
                if not backend:
                    return _fail("canvas.dataset.renderBackend is empty or canvas missing")
                if args.backend == "webgl2" and backend != "webgl2":
                    return _fail(f"Expected renderBackend=webgl2, got {backend!r}")

                shot1_path = Path(args.screenshot) if args.screenshot else (tmp_path / "shot1.png")
                shot1_path.parent.mkdir(parents=True, exist_ok=True)
                s1 = api.call("Page.captureScreenshot", format="png")
                shot1_path.write_bytes(base64.b64decode(s1["data"]))
                w, h, rgba = decode_png_rgba(shot1_path)
                st = _png_stats(w, h, rgba)
                if st["nonblack_frac"] < 0.01 or st["max_std"] < 1.0:
                    return _fail(f"Blank/flat screenshot {st}")

                spline_mad = None
                if args.check_spline:
                    time.sleep(0.6)
                    api.evaluate("new Promise(r => requestAnimationFrame(r))")
                    shot2_path = tmp_path / "shot2.png"
                    s2 = api.call("Page.captureScreenshot", format="png")
                    shot2_path.write_bytes(base64.b64decode(s2["data"]))
                    _, _, spline_mad = _compute_png_mad(shot1_path, shot2_path)
                    if spline_mad < 0.15:
                        return _fail(f"Spline motion check failed: frame MAD={spline_mad:.4f} < 0.15")

                out: dict[str, Any] = {
                    "ok": True,
                    "url": url,
                    "renderBackend": backend,
                    "screenshot_stats": st,
                }
                if spline_mad is not None:
                    out["spline_mad"] = round(spline_mad, 6)
                print(json.dumps(out, sort_keys=True))
                return 0
    except Exception as exc:
        return _fail(f"Chrome CDP check exception: {exc}")
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# CLI Dispatch
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="py_verify.py", description="Pure-stdlib E2E verifier & generator")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_mp4 = sub.add_parser("mp4-check")
    p_mp4.add_argument("file")
    p_mp4.add_argument("--min-bytes", type=int, default=None)
    p_mp4.add_argument("--max-bytes", type=int, default=None)
    p_mp4.add_argument("--compare-y4m", default=None)
    p_mp4.add_argument("--min-frames", type=int, default=1)

    p_png = sub.add_parser("png-check")
    p_png.add_argument("file")
    p_png.add_argument("--min-nonblack-frac", type=float, default=0.01)
    p_png.add_argument("--min-std", type=float, default=1.0)

    p_diff = sub.add_parser("png-diff")
    p_diff.add_argument("a")
    p_diff.add_argument("b")
    p_diff.add_argument("--min-mean-abs-diff", type=float, default=1.0)

    p_exr = sub.add_parser("gen-exr")
    p_exr.add_argument("out")
    p_exr.add_argument("--width", type=int, default=64)
    p_exr.add_argument("--height", type=int, default=32)

    p_webp = sub.add_parser("gen-webp-vp8l")
    p_webp.add_argument("out")
    p_webp.add_argument("--width", type=int, default=16)
    p_webp.add_argument("--height", type=int, default=16)
    p_webp.add_argument("--alpha", action="store_true")

    p_ply = sub.add_parser("gen-ply-3dgs")
    p_ply.add_argument("out")
    p_ply.add_argument("--ascii", action="store_true")
    p_ply.add_argument("--count", type=int, default=64)
    p_ply.add_argument("--two-clusters", action="store_true")

    p_splat = sub.add_parser("gen-splat-3dgs")
    p_splat.add_argument("out")
    p_splat.add_argument("--count", type=int, default=64)
    p_splat.add_argument("--two-clusters", action="store_true")

    p_ts = sub.add_parser("gen-tileset")
    p_ts.add_argument("out_dir")
    p_ts.add_argument("--from-manifest", default=None)
    p_ts.add_argument("--tile-a", default=None)
    p_ts.add_argument("--tile-b", default=None)
    p_ts.add_argument("--cycle", action="store_true")
    p_ts.add_argument("--nested", action="store_true")

    p_chr = sub.add_parser("chrome-check")
    p_chr.add_argument("target")
    p_chr.add_argument("--backend", choices=("auto", "webgl2"), default="auto")
    p_chr.add_argument("--screenshot", default=None)
    p_chr.add_argument("--wait-ms", type=int, default=1500)
    p_chr.add_argument("--check-spline", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "mp4-check": cmd_mp4_check,
        "png-check": cmd_png_check,
        "png-diff": cmd_png_diff,
        "gen-exr": cmd_gen_exr,
        "gen-webp-vp8l": cmd_gen_webp_vp8l,
        "gen-ply-3dgs": cmd_gen_ply_3dgs,
        "gen-splat-3dgs": cmd_gen_splat_3dgs,
        "gen-tileset": cmd_gen_tileset,
        "chrome-check": cmd_chrome_check,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
