"""Pure-Mojo 1.2 Native Compressed `.mp4` (MJPEG ISO BMFF) Encoder & Muxer (`flint.studio.mp4_muxer`).

100% Pure Mojo 1.2 (zero C/C++ wrapper libraries, zero external binaries):
  - Self-contained 4:2:0 Baseline Sequential JPEG (`SOF0`) frame encoder with:
      * ITU-T.81 Table K.1 (Luminance) and Table K.2 (Chrominance) quantization tables
      * ITU-T.81 Annex K.3 (Luminance) and Annex K.4 (Chrominance) Huffman tables
      * BT.601 full-range YCbCr conversion with 2x2 chroma box-averaging
      * Precomputed `Jpeg420EncoderContext` with SIMD8 separable 2D FDCT
      * MSB-first entropy bit writer with `0xFF -> 0xFF 0x00` byte stuffing
  - Big-endian ISO BMFF `.mp4` container muxer (`ftyp` + `moov` + `mdat`, `mp4v` / `esds` OTI `0x6C`)
    with even-dimension enforcement (`w = width & (~1), h = height & (~1)`) and exact `stco` patching.
  - Pure-Mojo ISO BMFF inspection (`inspect_mp4_bytes`) and sample extraction (`extract_mp4_sample`).
"""
from std.benchmark import keep
from std.collections import List
from std.ffi import external_call
from std.math import abs, cos, floor, log2, max, min, pow, sin, sqrt

from flint.core.jobs import JobPool, default_worker_count, run_parallel_ctx
from flint.platform.os import close_fd, fsync_path, make_dirs, open_read, open_write, parent_directory, remove_file, write_file_durable
from flint.studio.video_canvas import FrameCanvas, rasterize_frame_argb


@always_inline
def _zigzag_idx(index: Int) -> Int:
    comptime _ZIGZAG = SIMD[DType.uint8, 64](
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    )
    return Int(_ZIGZAG[index])


@always_inline
def _bit_category(v: Int) -> Tuple[Int, Int]:
    if v == 0:
        return (0, 0)
    var av = abs(v)
    var cat = 0
    var tmp = av
    while tmp > 0:
        cat += 1
        tmp >>= 1
    var mag = v if v > 0 else (v + (1 << cat) - 1)
    return (cat, mag)


def _build_huff_enc_codes[
    N_SYMS: Int
](counts: Array[Int, 16], syms: Array[Int, N_SYMS]) -> Tuple[List[Int], List[Int]]:
    var codes = List[Int](length=256, fill=0)
    var lens = List[Int](length=256, fill=0)
    var code = 0
    var idx = 0
    for length in range(1, 17):
        var c = counts[length - 1]
        for _ in range(c):
            var sym = syms[idx]
            codes[sym] = code
            lens[sym] = length
            code += 1
            idx += 1
        code <<= 1
    return (codes^, lens^)


struct _JpegBitSink(Movable):
    var out: List[UInt8]
    var buf: UInt32
    var count: Int

    def __init__(out self, var initial: List[UInt8]):
        self.out = initial^
        self.buf = 0
        self.count = 0

    @always_inline
    def write_bits(mut self, code: Int, nbits: Int):
        self.buf = (self.buf << UInt32(nbits)) | UInt32(code & ((1 << nbits) - 1))
        self.count += nbits
        while self.count >= 8:
            self.count -= 8
            var b = UInt8((self.buf >> UInt32(self.count)) & 0xFF)
            self.out.append(b)
            if b == 0xFF:
                self.out.append(0x00)

    def finish(deinit self) -> List[UInt8]:
        return self.out^


struct Jpeg420EncoderContext(Copyable, Movable):
    """Precomputed 4:2:0 Baseline Sequential JPEG encoder state (tables, FDCT basis & Huffman LUTs)."""

    var quality: Int
    var lum_qtbl_zz: List[UInt8]
    var chr_qtbl_zz: List[UInt8]
    var inv_q_lum_rows: List[SIMD[DType.float32, 8]]
    var inv_q_chr_rows: List[SIMD[DType.float32, 8]]
    var cos_col_vecs: List[SIMD[DType.float32, 8]]
    var cos_scalar: List[Float32]
    var dc0_codes: List[Int]
    var dc0_lens: List[Int]
    var ac0_codes: List[Int]
    var ac0_lens: List[Int]
    var dc1_codes: List[Int]
    var dc1_lens: List[Int]
    var ac1_codes: List[Int]
    var ac1_lens: List[Int]
    var dht_bytes: List[UInt8]

    def __init__(out self, quality: Int = 80):
        var q_clamped = max(10, min(100, quality))
        self.quality = q_clamped
        var q_scale = (5000 // q_clamped) if q_clamped < 50 else (200 - 2 * q_clamped)

        # ITU-T.81 Table K.1 Luminance & Table K.2 Chrominance quantization matrices
        var std_lum_q: Array[Int, 64] = [
            16, 11, 10, 16, 24, 40, 51, 61,
            12, 12, 14, 19, 26, 58, 60, 55,
            14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62,
            18, 22, 37, 56, 68, 109, 103, 77,
            24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101,
            72, 92, 95, 98, 112, 100, 103, 99,
        ]
        var std_chr_q: Array[Int, 64] = [
            17, 18, 24, 47, 99, 99, 99, 99,
            18, 21, 26, 66, 99, 99, 99, 99,
            24, 26, 56, 99, 99, 99, 99, 99,
            47, 66, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99,
        ]

        var lum_spatial = List[Float32](length=64, fill=Float32(1.0))
        var chr_spatial = List[Float32](length=64, fill=Float32(1.0))
        self.lum_qtbl_zz = List[UInt8](length=64, fill=1)
        self.chr_qtbl_zz = List[UInt8](length=64, fill=1)
        self.inv_q_lum_rows = List[SIMD[DType.float32, 8]](capacity=8)
        self.inv_q_chr_rows = List[SIMD[DType.float32, 8]](capacity=8)
        self.cos_scalar = List[Float32](length=64, fill=Float32(0.0))
        self.cos_col_vecs = List[SIMD[DType.float32, 8]](length=8, fill=SIMD[DType.float32, 8](0.0))

        # ITU-T.81 Annex K.3 Luminance DC & AC Huffman tables
        var dc0_counts: Array[Int, 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
        var dc0_syms: Array[Int, 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        var ac0_counts: Array[Int, 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125]
        var ac0_syms: Array[Int, 162] = [
            0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
            0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
            0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
            0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
            0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
            0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
            0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
            0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
            0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
            0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
            0xF9, 0xFA,
        ]

        # ITU-T.81 Annex K.4 Chrominance DC & AC Huffman tables
        var dc1_counts: Array[Int, 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
        var dc1_syms: Array[Int, 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        var ac1_counts: Array[Int, 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119]
        var ac1_syms: Array[Int, 162] = [
            0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
            0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
            0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
            0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
            0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
            0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
            0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
            0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
            0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
            0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
            0xF9, 0xFA,
        ]

        var dc0 = _build_huff_enc_codes(dc0_counts, dc0_syms)
        self.dc0_codes = dc0[0].copy()
        self.dc0_lens = dc0[1].copy()
        var ac0 = _build_huff_enc_codes(ac0_counts, ac0_syms)
        self.ac0_codes = ac0[0].copy()
        self.ac0_lens = ac0[1].copy()

        var dc1 = _build_huff_enc_codes(dc1_counts, dc1_syms)
        self.dc1_codes = dc1[0].copy()
        self.dc1_lens = dc1[1].copy()
        var ac1 = _build_huff_enc_codes(ac1_counts, ac1_syms)
        self.ac1_codes = ac1[0].copy()
        self.ac1_lens = ac1[1].copy()

        self.dht_bytes = List[UInt8](capacity=436)
        _append_dht(self.dht_bytes, 0x00, dc0_counts, dc0_syms)
        _append_dht(self.dht_bytes, 0x10, ac0_counts, ac0_syms)
        _append_dht(self.dht_bytes, 0x01, dc1_counts, dc1_syms)
        _append_dht(self.dht_bytes, 0x11, ac1_counts, ac1_syms)

        # Populate the tables only after all owned buffers have been initialized.
        for k in range(64):
            var sp = _zigzag_idx(k)
            var ql = max(1, min(255, (std_lum_q[sp] * q_scale + 50) // 100))
            var qc = max(1, min(255, (std_chr_q[sp] * q_scale + 50) // 100))
            lum_spatial[sp] = Float32(1.0) / Float32(ql)
            chr_spatial[sp] = Float32(1.0) / Float32(qc)
            self.lum_qtbl_zz[k] = UInt8(ql)
            self.chr_qtbl_zz[k] = UInt8(qc)

        for v in range(8):
            var rl = SIMD[DType.float32, 8](0.0)
            var rc = SIMD[DType.float32, 8](0.0)
            for u in range(8):
                rl[u] = lum_spatial[v * 8 + u]
                rc[u] = chr_spatial[v * 8 + u]
            self.inv_q_lum_rows.append(rl)
            self.inv_q_chr_rows.append(rc)

        # Separable FDCT cosine table `C[u * 8 + x]` and transposed vectors `cos_col_vecs[x][u] = C[u, x]`
        var inv_sqrt2 = Float32(1.0) / sqrt(Float32(2.0))
        for u in range(8):
            var cu = inv_sqrt2 if u == 0 else Float32(1.0)
            for x in range(8):
                var c = Float32(0.5) * cu * cos((Float32(2 * x + 1) * Float32(u) * Float32(3.1415926535)) / Float32(16.0))
                self.cos_scalar[u * 8 + x] = c
                self.cos_col_vecs[x][u] = c

    @always_inline
    def _encode_block(
        self,
        mut bw: _JpegBitSink,
        blk_rows: Array[SIMD[DType.float32, 8], 8],
        ref inv_q_rows: List[SIMD[DType.float32, 8]],
        ref dc_codes: List[Int],
        ref dc_lens: List[Int],
        ref ac_codes: List[Int],
        ref ac_lens: List[Int],
        mut prev_dc: Int,
        mut q_sp: List[Int],
        mut zz_q: List[Int],
    ):
        var tmp_rows = Array[SIMD[DType.float32, 8], 8](fill=SIMD[DType.float32, 8](0.0))
        for r in range(8):
            var acc = SIMD[DType.float32, 8](0.0)
            var row = blk_rows[r]
            for x in range(8):
                acc += self.cos_col_vecs[x] * row[x]
            tmp_rows[r] = acc

        for v in range(8):
            var acc = SIMD[DType.float32, 8](0.0)
            var v_off = v * 8
            for y in range(8):
                acc += tmp_rows[y] * self.cos_scalar[v_off + y]
            var qf = acc * inv_q_rows[v]
            for u in range(8):
                var val = qf[u]
                var qi = Int(val + Float32(0.5)) if val >= Float32(0.0) else -Int(-val + Float32(0.5))
                q_sp[v_off + u] = max(-1023, min(1023, qi))

        for k in range(64):
            zz_q[k] = q_sp[_zigzag_idx(k)]

        # DC differential coding
        var diff = zz_q[0] - prev_dc
        prev_dc = zz_q[0]
        var dc_cm = _bit_category(diff)
        bw.write_bits(dc_codes[dc_cm[0]], dc_lens[dc_cm[0]])
        if dc_cm[0] > 0:
            bw.write_bits(dc_cm[1], dc_cm[0])

        # AC run-length coding
        var last_nz = 0
        for k in range(1, 64):
            if zz_q[k] != 0:
                last_nz = k
        var run = 0
        for k in range(1, last_nz + 1):
            var val = zz_q[k]
            if val == 0:
                run += 1
            else:
                while run >= 16:
                    bw.write_bits(ac_codes[0xF0], ac_lens[0xF0])
                    run -= 16
                var ac_cm = _bit_category(val)
                var rs = (run << 4) | ac_cm[0]
                bw.write_bits(ac_codes[rs], ac_lens[rs])
                bw.write_bits(ac_cm[1], ac_cm[0])
                run = 0
        if last_nz < 63:
            bw.write_bits(ac_codes[0x00], ac_lens[0x00])

    def encode_frame(
        self,
        pixels: List[UInt32],
        width: Int,
        height: Int,
        src_stride: Int = -1,
    ) -> List[UInt8]:
        """Encodes an `0xAARRGGBB` pixel buffer into a 4:2:0 Baseline Sequential JPEG (`SOF0`) byte stream."""
        var empty = List[UInt8]()
        var w = width & (~1)
        var h = height & (~1)
        var stride = src_stride if src_stride > 0 else width
        if w < 2 or h < 2 or w > 65535 or h > 65535 or stride < w:
            return empty^
        if stride > Int.max // h or len(pixels) < (h - 1) * stride + w:
            return empty^

        var hdr = List[UInt8](capacity=max(1024, (w * h) // 16 + 768))

        # 1. SOI + JFIF APP0
        hdr.append(0xFF); hdr.append(0xD8)
        var app0: Array[Int, 18] = [
            0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00,
            0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
        ]
        for b in app0:
            hdr.append(UInt8(b))

        # 2. DQT (table 0 = Lum K.1, table 1 = Chr K.2)
        hdr.append(0xFF); hdr.append(0xDB); hdr.append(0x00); hdr.append(67); hdr.append(0x00)
        for k in range(64):
            hdr.append(self.lum_qtbl_zz[k])
        hdr.append(0xFF); hdr.append(0xDB); hdr.append(0x00); hdr.append(67); hdr.append(0x01)
        for k in range(64):
            hdr.append(self.chr_qtbl_zz[k])

        # 3. SOF0 (Baseline 8-bit 4:2:0 3-component YCbCr)
        hdr.append(0xFF); hdr.append(0xC0); hdr.append(0x00); hdr.append(17); hdr.append(8)
        hdr.append(UInt8((h >> 8) & 0xFF)); hdr.append(UInt8(h & 0xFF))
        hdr.append(UInt8((w >> 8) & 0xFF)); hdr.append(UInt8(w & 0xFF))
        hdr.append(3)
        hdr.append(1); hdr.append(0x22); hdr.append(0)  # Y:  H=2, V=2, DQT=0
        hdr.append(2); hdr.append(0x11); hdr.append(1)  # Cb: H=1, V=1, DQT=1
        hdr.append(3); hdr.append(0x11); hdr.append(1)  # Cr: H=1, V=1, DQT=1

        # 4. DHT (DC0, AC0, DC1, AC1 prebuilt from Annex K.3/K.4)
        for i in range(len(self.dht_bytes)):
            hdr.append(self.dht_bytes[i])

        # 5. SOS (Y->DC0/AC0, Cb->DC1/AC1, Cr->DC1/AC1)
        var sos: Array[Int, 14] = [0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]
        for b in sos:
            hdr.append(UInt8(b))

        var bw = _JpegBitSink(hdr^)
        var prev_y = 0
        var prev_cb = 0
        var prev_cr = 0
        var q_sp = List[Int](length=64, fill=0)
        var zz_q = List[Int](length=64, fill=0)

        var mcu_w = (w + 15) // 16
        var mcu_h = (h + 15) // 16

        var y00 = Array[SIMD[DType.float32, 8], 8](fill=SIMD[DType.float32, 8](0.0))
        var y10 = Array[SIMD[DType.float32, 8], 8](fill=SIMD[DType.float32, 8](0.0))
        var y01 = Array[SIMD[DType.float32, 8], 8](fill=SIMD[DType.float32, 8](0.0))
        var y11 = Array[SIMD[DType.float32, 8], 8](fill=SIMD[DType.float32, 8](0.0))
        var cb_blk = Array[SIMD[DType.float32, 8], 8](fill=SIMD[DType.float32, 8](0.0))
        var cr_blk = Array[SIMD[DType.float32, 8], 8](fill=SIMD[DType.float32, 8](0.0))

        for my in range(mcu_h):
            var base_y = my * 16
            for mx in range(mcu_w):
                var base_x = mx * 16
                # Sample 16x16 MCU into 4 luma 8x8 blocks and 2x2 box-averaged Cb/Cr 8x8 blocks
                for cy in range(8):
                    var sy0 = min(h - 1, base_y + cy * 2)
                    var sy1 = min(h - 1, base_y + cy * 2 + 1)
                    var row0 = sy0 * stride
                    var row1 = sy1 * stride
                    var cb_row = SIMD[DType.float32, 8](0.0)
                    var cr_row = SIMD[DType.float32, 8](0.0)
                    for cx in range(8):
                        var sx0 = min(w - 1, base_x + cx * 2)
                        var sx1 = min(w - 1, base_x + cx * 2 + 1)

                        var p00 = pixels[row0 + sx0]
                        var p10 = pixels[row0 + sx1]
                        var p01 = pixels[row1 + sx0]
                        var p11 = pixels[row1 + sx1]

                        var r00 = Float32((p00 >> UInt32(16)) & UInt32(0xFF))
                        var g00 = Float32((p00 >> UInt32(8)) & UInt32(0xFF))
                        var b00 = Float32(p00 & UInt32(0xFF))

                        var r10 = Float32((p10 >> UInt32(16)) & UInt32(0xFF))
                        var g10 = Float32((p10 >> UInt32(8)) & UInt32(0xFF))
                        var b10 = Float32(p10 & UInt32(0xFF))

                        var r01 = Float32((p01 >> UInt32(16)) & UInt32(0xFF))
                        var g01 = Float32((p01 >> UInt32(8)) & UInt32(0xFF))
                        var b01 = Float32(p01 & UInt32(0xFF))

                        var r11 = Float32((p11 >> UInt32(16)) & UInt32(0xFF))
                        var g11 = Float32((p11 >> UInt32(8)) & UInt32(0xFF))
                        var b11 = Float32(p11 & UInt32(0xFF))

                        var l00 = Float32(0.299) * r00 + Float32(0.587) * g00 + Float32(0.114) * b00 - Float32(128.0)
                        var l10 = Float32(0.299) * r10 + Float32(0.587) * g10 + Float32(0.114) * b10 - Float32(128.0)
                        var l01 = Float32(0.299) * r01 + Float32(0.587) * g01 + Float32(0.114) * b01 - Float32(128.0)
                        var l11 = Float32(0.299) * r11 + Float32(0.587) * g11 + Float32(0.114) * b11 - Float32(128.0)

                        if cy < 4:
                            var yr0 = cy * 2
                            var yr1 = yr0 + 1
                            if cx < 4:
                                var xc0 = cx * 2
                                var xc1 = xc0 + 1
                                y00[yr0][xc0] = l00; y00[yr0][xc1] = l10
                                y00[yr1][xc0] = l01; y00[yr1][xc1] = l11
                            else:
                                var xc0 = (cx - 4) * 2
                                var xc1 = xc0 + 1
                                y10[yr0][xc0] = l00; y10[yr0][xc1] = l10
                                y10[yr1][xc0] = l01; y10[yr1][xc1] = l11
                        else:
                            var yr0 = (cy - 4) * 2
                            var yr1 = yr0 + 1
                            if cx < 4:
                                var xc0 = cx * 2
                                var xc1 = xc0 + 1
                                y01[yr0][xc0] = l00; y01[yr0][xc1] = l10
                                y01[yr1][xc0] = l01; y01[yr1][xc1] = l11
                            else:
                                var xc0 = (cx - 4) * 2
                                var xc1 = xc0 + 1
                                y11[yr0][xc0] = l00; y11[yr0][xc1] = l10
                                y11[yr1][xc0] = l01; y11[yr1][xc1] = l11

                        var avg_r = (r00 + r10 + r01 + r11) * Float32(0.25)
                        var avg_g = (g00 + g10 + g01 + g11) * Float32(0.25)
                        var avg_b = (b00 + b10 + b01 + b11) * Float32(0.25)
                        cb_row[cx] = Float32(-0.168736) * avg_r - Float32(0.331264) * avg_g + Float32(0.5) * avg_b
                        cr_row[cx] = Float32(0.5) * avg_r - Float32(0.418688) * avg_g - Float32(0.081312) * avg_b

                    cb_blk[cy] = cb_row
                    cr_blk[cy] = cr_row

                # Interleaved MCU order: Y(0,0), Y(1,0), Y(0,1), Y(1,1), Cb, Cr
                self._encode_block(bw, y00, self.inv_q_lum_rows, self.dc0_codes, self.dc0_lens, self.ac0_codes, self.ac0_lens, prev_y, q_sp, zz_q)
                self._encode_block(bw, y10, self.inv_q_lum_rows, self.dc0_codes, self.dc0_lens, self.ac0_codes, self.ac0_lens, prev_y, q_sp, zz_q)
                self._encode_block(bw, y01, self.inv_q_lum_rows, self.dc0_codes, self.dc0_lens, self.ac0_codes, self.ac0_lens, prev_y, q_sp, zz_q)
                self._encode_block(bw, y11, self.inv_q_lum_rows, self.dc0_codes, self.dc0_lens, self.ac0_codes, self.ac0_lens, prev_y, q_sp, zz_q)
                self._encode_block(bw, cb_blk, self.inv_q_chr_rows, self.dc1_codes, self.dc1_lens, self.ac1_codes, self.ac1_lens, prev_cb, q_sp, zz_q)
                self._encode_block(bw, cr_blk, self.inv_q_chr_rows, self.dc1_codes, self.dc1_lens, self.ac1_codes, self.ac1_lens, prev_cr, q_sp, zz_q)

        if bw.count > 0:
            var pad = 8 - bw.count
            bw.write_bits((1 << pad) - 1, pad)
        bw.out.append(0xFF)
        bw.out.append(0xD9)
        return bw^.finish()


def _append_dht[
    N_SYMS: Int
](mut out: List[UInt8], tc_th: Int, counts: Array[Int, 16], syms: Array[Int, N_SYMS]):
    var seg_len = 2 + 1 + 16 + len(syms)
    out.append(0xFF)
    out.append(0xC4)
    out.append(UInt8((seg_len >> 8) & 0xFF))
    out.append(UInt8(seg_len & 0xFF))
    out.append(UInt8(tc_th & 0xFF))
    for i in range(16):
        out.append(UInt8(counts[i] & 0xFF))
    for i in range(len(syms)):
        out.append(UInt8(syms[i] & 0xFF))


def encode_jpeg_420_frame(
    pixels: List[UInt32],
    width: Int,
    height: Int,
    quality: Int = 80,
    src_stride: Int = -1,
) -> List[UInt8]:
    """Convenience single-frame 4:2:0 Baseline JPEG encoder."""
    var ctx = Jpeg420EncoderContext(quality)
    return ctx.encode_frame(pixels, width, height, src_stride)


# ---------------------------------------------------------------------------
# Big-Endian ISO BMFF `.mp4` Muxer (`ftyp` + `moov` + `mdat`, `mp4v` OTI 0x6C)
# ---------------------------------------------------------------------------


@always_inline
def _append_be16(mut out: List[UInt8], v: Int):
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


@always_inline
def _append_be24(mut out: List[UInt8], v: Int):
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


@always_inline
def _append_be32(mut out: List[UInt8], v: Int):
    out.append(UInt8((v >> 24) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


@always_inline
def _append_be32_u64(mut out: List[UInt8], v: UInt64):
    out.append(UInt8((v >> UInt64(24)) & UInt64(0xFF)))
    out.append(UInt8((v >> UInt64(16)) & UInt64(0xFF)))
    out.append(UInt8((v >> UInt64(8)) & UInt64(0xFF)))
    out.append(UInt8(v & UInt64(0xFF)))


@always_inline
def _patch_be32(mut out: List[UInt8], offset: Int, v: Int):
    out[offset] = UInt8((v >> 24) & 0xFF)
    out[offset + 1] = UInt8((v >> 16) & 0xFF)
    out[offset + 2] = UInt8((v >> 8) & 0xFF)
    out[offset + 3] = UInt8(v & 0xFF)


def _append_tag(mut out: List[UInt8], tag: String):
    var b = tag.as_bytes()
    for i in range(min(4, len(b))):
        out.append(b[i])


def _append_zeros(mut out: List[UInt8], count: Int):
    for _ in range(count):
        out.append(0)


def _begin_box(mut out: List[UInt8], tag: String) -> Int:
    var start = len(out)
    _append_be32(out, 0)
    _append_tag(out, tag)
    return start


def _begin_full_box(mut out: List[UInt8], tag: String, version: Int, flags: Int) -> Int:
    var start = _begin_box(out, tag)
    out.append(UInt8(version & 0xFF))
    _append_be24(out, flags)
    return start


def _end_box(mut out: List[UInt8], start: Int):
    _patch_be32(out, start, len(out) - start)


def _append_identity_matrix(mut out: List[UInt8]):
    _append_be32(out, 0x00010000); _append_be32(out, 0); _append_be32(out, 0)
    _append_be32(out, 0); _append_be32(out, 0x00010000); _append_be32(out, 0)
    _append_be32(out, 0); _append_be32(out, 0); _append_be32(out, 0x40000000)


def mux_mp4_mjpeg_frames(
    encoded_frames: List[List[UInt8]],
    width: Int,
    height: Int,
    fps: Int = 30,
) -> List[UInt8]:
    """Muxes pre-encoded JPEG frames into a standard ISO BMFF `.mp4` (`ftyp` + `moov` + `mdat`)."""
    var empty = List[UInt8]()
    var w = width & (~1)
    var h = height & (~1)
    var n_frames = len(encoded_frames)
    if n_frames == 0 or w < 2 or h < 2 or w > 65535 or h > 65535:
        return empty^

    var total_payload = 0
    var max_frame_bytes = 0
    for i in range(n_frames):
        var sz = len(encoded_frames[i])
        if sz <= 0:
            return empty^
        if sz > max_frame_bytes:
            max_frame_bytes = sz
        total_payload += sz

    var safe_fps = max(1, min(1000000, fps))
    var timescale = safe_fps * 1000
    var duration = n_frames * 1000

    # Reserve exact header (28 + 602 + 4*N + 8) + total_payload
    var out = List[UInt8](capacity=640 + 4 * n_frames + total_payload)

    # 1. `ftyp` (28 bytes)
    var ftyp_start = _begin_box(out, "ftyp")
    _append_tag(out, "isom")
    _append_be32(out, 0x00000200)
    _append_tag(out, "isom")
    _append_tag(out, "iso2")
    _append_tag(out, "mp41")
    _end_box(out, ftyp_start)

    # 2. `moov`
    var moov_start = _begin_box(out, "moov")

    # `mvhd` (108 bytes)
    var mvhd_start = _begin_full_box(out, "mvhd", 0, 0)
    _append_be32(out, 0)            # creation_time
    _append_be32(out, 0)            # modification_time
    _append_be32(out, timescale)
    _append_be32(out, duration)
    _append_be32(out, 0x00010000)   # rate = 1.0
    _append_be16(out, 0x0100)       # volume = 1.0
    _append_zeros(out, 10)          # reserved
    _append_identity_matrix(out)
    _append_zeros(out, 24)          # pre_defined[6]
    _append_be32(out, 2)            # next_track_ID
    _end_box(out, mvhd_start)

    # `trak`
    var trak_start = _begin_box(out, "trak")

    # `tkhd` (92 bytes, flags = enabled | in_movie = 0x000003)
    var tkhd_start = _begin_full_box(out, "tkhd", 0, 0x000003)
    _append_be32(out, 0)            # creation_time
    _append_be32(out, 0)            # modification_time
    _append_be32(out, 1)            # track_ID
    _append_be32(out, 0)            # reserved
    _append_be32(out, duration)
    _append_zeros(out, 8)           # reserved[2]
    _append_be16(out, 0)            # layer
    _append_be16(out, 0)            # alternate_group
    _append_be16(out, 0)            # volume (0 for video)
    _append_be16(out, 0)            # reserved
    _append_identity_matrix(out)
    _append_be32(out, w << 16)      # 16.16 fixed-point width
    _append_be32(out, h << 16)      # 16.16 fixed-point height
    _end_box(out, tkhd_start)

    # `mdia`
    var mdia_start = _begin_box(out, "mdia")

    # `mdhd` (32 bytes)
    var mdhd_start = _begin_full_box(out, "mdhd", 0, 0)
    _append_be32(out, 0)
    _append_be32(out, 0)
    _append_be32(out, timescale)
    _append_be32(out, duration)
    _append_be16(out, 0x55C4)       # language = "und"
    _append_be16(out, 0)
    _end_box(out, mdhd_start)

    # `hdlr` (45 bytes)
    var hdlr_start = _begin_full_box(out, "hdlr", 0, 0)
    _append_be32(out, 0)
    _append_tag(out, "vide")
    _append_zeros(out, 12)
    var handler_name = String("VideoHandler")
    var hnb = handler_name.as_bytes()
    for i in range(len(hnb)):
        out.append(hnb[i])
    out.append(0)
    _end_box(out, hdlr_start)

    # `minf`
    var minf_start = _begin_box(out, "minf")

    # `vmhd` (20 bytes, flags must be 1)
    var vmhd_start = _begin_full_box(out, "vmhd", 0, 0x000001)
    _append_be16(out, 0)
    _append_be16(out, 0)
    _append_be16(out, 0)
    _append_be16(out, 0)
    _end_box(out, vmhd_start)

    # `dinf` -> `dref` -> `url `
    var dinf_start = _begin_box(out, "dinf")
    var dref_start = _begin_full_box(out, "dref", 0, 0)
    _append_be32(out, 1)            # entry_count
    var url_start = _begin_full_box(out, "url ", 0, 0x000001)  # self-contained
    _end_box(out, url_start)
    _end_box(out, dref_start)
    _end_box(out, dinf_start)

    # `stbl`
    var stbl_start = _begin_box(out, "stbl")

    # `stsd` -> `mp4v` -> `esds` (OTI = 0x6C JPEG)
    var stsd_start = _begin_full_box(out, "stsd", 0, 0)
    _append_be32(out, 1)            # entry_count
    var mp4v_start = _begin_box(out, "mp4v")
    _append_zeros(out, 6)           # reserved
    _append_be16(out, 1)            # data_reference_index
    _append_zeros(out, 16)          # pre_defined + reserved + pre_defined[3]
    _append_be16(out, w)
    _append_be16(out, h)
    _append_be32(out, 0x00480000)   # horizresolution = 72 dpi
    _append_be32(out, 0x00480000)   # vertresolution = 72 dpi
    _append_be32(out, 0)            # reserved
    _append_be16(out, 1)            # frame_count
    # 32-byte Pascal compressorname: len=11 + "Flint MJPEG" + 20 zero pad
    var comp_name = String("Flint MJPEG")
    var cnb = comp_name.as_bytes()
    out.append(UInt8(len(cnb)))
    for i in range(len(cnb)):
        out.append(cnb[i])
    _append_zeros(out, 31 - len(cnb))
    _append_be16(out, 0x0018)       # depth = 24
    _append_be16(out, 0xFFFF)       # pre_defined = -1

    var esds_start = _begin_full_box(out, "esds", 0, 0)
    var max_br_u64 = UInt64(max_frame_bytes) * UInt64(safe_fps) * UInt64(8)
    var avg_br_u64 = (UInt64(total_payload) * UInt64(safe_fps) * UInt64(8)) // UInt64(max(1, n_frames))
    var cap_u32 = UInt64(0xFFFFFFFF)
    if max_br_u64 > cap_u32:
        max_br_u64 = cap_u32
    if avg_br_u64 > cap_u32:
        avg_br_u64 = cap_u32
    var buf_db = min(0xFFFFFF, max_frame_bytes)

    out.append(0x03); out.append(0x15)  # ES_DescrTag, len=21
    _append_be16(out, 1)                # ES_ID = 1
    out.append(0x00)                    # flags
    out.append(0x04); out.append(0x0D)  # DecoderConfigDescrTag, len=13
    out.append(0x6C)                    # OTI = 0x6C (JPEG)
    out.append(0x11)                    # streamType = 0x04 (Visual) << 2 | 1
    _append_be24(out, buf_db)
    _append_be32_u64(out, max_br_u64)
    _append_be32_u64(out, avg_br_u64)
    out.append(0x06); out.append(0x01); out.append(0x02)  # SLConfigDescrTag
    _end_box(out, esds_start)
    _end_box(out, mp4v_start)
    _end_box(out, stsd_start)

    # `stts` (24 bytes)
    var stts_start = _begin_full_box(out, "stts", 0, 0)
    _append_be32(out, 1)            # entry_count
    _append_be32(out, n_frames)     # sample_count
    _append_be32(out, 1000)         # sample_delta
    _end_box(out, stts_start)

    # `stsc` (28 bytes)
    var stsc_start = _begin_full_box(out, "stsc", 0, 0)
    _append_be32(out, 1)            # entry_count
    _append_be32(out, 1)            # first_chunk
    _append_be32(out, n_frames)     # samples_per_chunk
    _append_be32(out, 1)            # sample_description_index
    _end_box(out, stsc_start)

    # `stsz` (20 + 4*N bytes)
    var stsz_start = _begin_full_box(out, "stsz", 0, 0)
    _append_be32(out, 0)            # sample_size = 0 (variable)
    _append_be32(out, n_frames)
    for i in range(n_frames):
        _append_be32(out, len(encoded_frames[i]))
    _end_box(out, stsz_start)

    # `stco` (20 bytes)
    var stco_start = _begin_full_box(out, "stco", 0, 0)
    _append_be32(out, 1)            # entry_count
    var stco_patch_pos = len(out)
    _append_be32(out, 0)            # patched below to mdat payload start
    _end_box(out, stco_start)

    _end_box(out, stbl_start)
    _end_box(out, minf_start)
    _end_box(out, mdia_start)
    _end_box(out, trak_start)
    _end_box(out, moov_start)

    # Patch `stco[0]` to exact `mdat` payload start (`len(out) + 8`)
    var mdat_payload_start = len(out) + 8
    _patch_be32(out, stco_patch_pos, mdat_payload_start)

    # 3. `mdat`
    var mdat_start = _begin_box(out, "mdat")
    for i in range(n_frames):
        ref f = encoded_frames[i]
        for j in range(len(f)):
            out.append(f[j])
    _end_box(out, mdat_start)

    return out^


def encode_mp4_video_argb(
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 30,
    quality: Int = 80,
) -> List[UInt8]:
    """Encodes pre-rasterized `0xAARRGGBB` frames into an ISO BMFF `.mp4` byte buffer."""
    var empty = List[UInt8]()
    var n_frames = len(frames)
    if n_frames == 0 or width <= 0 or height <= 0:
        return empty^
    var w = width & (~1)
    var h = height & (~1)
    if w < 2 or h < 2 or w > 65535 or h > 65535 or width > Int.max // height:
        return empty^
    var expected_px = width * height
    for fi in range(n_frames):
        if len(frames[fi]) < expected_px:
            return empty^

    var ctx = Jpeg420EncoderContext(quality)
    var encoded = List[List[UInt8]](capacity=n_frames)
    for fi in range(n_frames):
        var sample = ctx.encode_frame(frames[fi], w, h, width)
        if len(sample) == 0:
            return empty^
        encoded.append(sample^)
    return mux_mp4_mjpeg_frames(encoded, w, h, fps)


def encode_mp4_video(
    frames: List[FrameCanvas],
    width: Int,
    height: Int,
    fps: Int = 30,
    quality: Int = 80,
) -> List[UInt8]:
    """Rasterizes and encodes `FrameCanvas` frames one at a time into an ISO BMFF `.mp4` byte buffer."""
    var empty = List[UInt8]()
    var n_frames = len(frames)
    if n_frames == 0 or width <= 0 or height <= 0:
        return empty^
    var w = width & (~1)
    var h = height & (~1)
    if w < 2 or h < 2 or w > 65535 or h > 65535:
        return empty^

    var ctx = Jpeg420EncoderContext(quality)
    var encoded = List[List[UInt8]](capacity=n_frames)
    for fi in range(n_frames):
        if frames[fi].width < w or frames[fi].height < h:
            return empty^
        var px = rasterize_frame_argb(frames[fi])
        var sample = ctx.encode_frame(px, w, h, frames[fi].width)
        if len(sample) == 0:
            return empty^
        encoded.append(sample^)
    return mux_mp4_mjpeg_frames(encoded, w, h, fps)


def write_mp4_bytes_durable(path: String, mut mp4_bytes: List[UInt8]) -> Tuple[Bool, Int]:
    """Creates parent directories if needed and writes `.mp4` bytes atomically via `write_file_durable`."""
    if path.byte_length() == 0 or len(mp4_bytes) == 0:
        return (False, 0)
    var par = parent_directory(path)
    if par.byte_length() > 0 and par != "." and par != "/":
        _ = make_dirs(par)
    if not write_file_durable(path, mp4_bytes):
        return (False, 0)
    return (True, len(mp4_bytes))


def write_mp4_video_argb(
    path: String,
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 30,
    quality: Int = 80,
) -> Tuple[Bool, Int]:
    """Encodes ARGB frames and writes a Pure-Mojo ISO BMFF `.mp4` file. Returns `(ok, bytes_written)`."""
    if path.byte_length() == 0:
        return (False, 0)
    var mp4_bytes = encode_mp4_video_argb(frames, width, height, fps, quality)
    return write_mp4_bytes_durable(path, mp4_bytes)


def write_mp4_video(
    path: String,
    frames: List[FrameCanvas],
    width: Int,
    height: Int,
    fps: Int = 30,
    quality: Int = 80,
) -> Tuple[Bool, Int]:
    """Streams `FrameCanvas` rasterization + 4:2:0 JPEG encoding into an `.mp4` file. Returns `(ok, bytes_written)`."""
    if path.byte_length() == 0:
        return (False, 0)
    var mp4_bytes = encode_mp4_video(frames, width, height, fps, quality)
    return write_mp4_bytes_durable(path, mp4_bytes)


# ---------------------------------------------------------------------------
# Pure-Mojo ISO BMFF Inspection & Sample Extraction
# ---------------------------------------------------------------------------


@fieldwise_init
struct Mp4ValidationInfo(Copyable, Movable):
    var valid: Bool
    var major_brand: String
    var width: Int
    var height: Int
    var timescale: Int
    var duration: Int
    var sample_count: Int
    var chunk_offset_0: Int
    var mdat_offset: Int
    var mdat_payload_offset: Int
    var mdat_payload_size: Int
    var sample_sizes: List[Int]
    var error: String
    var codec_tag: String
    var has_avcc: Bool
    var has_colr_bt709: Bool
    var has_stss: Bool
    var sync_sample_count: Int
    var has_co64: Bool
    var has_audio_track: Bool
    var audio_codec_tag: String
    var video_chunk_count: Int
    var audio_chunk_count: Int
    var is_interleaved: Bool
    var chunk_offsets: List[Int]
    var chunk_sample_counts: List[Int]
    var moov_before_mdat: Bool
    var is_fragmented: Bool
    var moof_count: Int
    var has_mp4a_esds: Bool
    var aac_object_type: Int
    var aac_sample_rate: Int
    var aac_channels: Int

    def __init__(out self):
        self.valid = False
        self.major_brand = ""
        self.width = 0
        self.height = 0
        self.timescale = 0
        self.duration = 0
        self.sample_count = 0
        self.chunk_offset_0 = 0
        self.mdat_offset = 0
        self.mdat_payload_offset = 0
        self.mdat_payload_size = 0
        self.sample_sizes = List[Int]()
        self.error = ""
        self.codec_tag = ""
        self.has_avcc = False
        self.has_colr_bt709 = False
        self.has_stss = False
        self.sync_sample_count = 0
        self.has_co64 = False
        self.has_audio_track = False
        self.audio_codec_tag = ""
        self.video_chunk_count = 0
        self.audio_chunk_count = 0
        self.is_interleaved = False
        self.chunk_offsets = List[Int]()
        self.chunk_sample_counts = List[Int]()
        self.moov_before_mdat = False
        self.is_fragmented = False
        self.moof_count = 0
        self.has_mp4a_esds = False
        self.aac_object_type = 0
        self.aac_sample_rate = 0
        self.aac_channels = 0


@always_inline
def _read_be16(data: List[UInt8], offset: Int) -> Int:
    return (Int(data[offset]) << 8) | Int(data[offset + 1])


@always_inline
def _read_be32_int(data: List[UInt8], offset: Int) -> Int:
    return (
        (Int(data[offset]) << 24)
        | (Int(data[offset + 1]) << 16)
        | (Int(data[offset + 2]) << 8)
        | Int(data[offset + 3])
    )


def _read_fourcc(data: List[UInt8], offset: Int) -> String:
    var buf = List[UInt8](capacity=4)
    for i in range(4):
        buf.append(data[offset + i])
    return String(unsafe_from_utf8=buf)


def _find_child_box(data: List[UInt8], start: Int, end: Int, target: String) -> Tuple[Bool, Int, Int, Int]:
    """Scans `[start, end)` for child box `target`. Returns `(found, box_start, payload_start, box_end)`."""
    var off = start
    while off + 8 <= end:
        var sz = _read_be32_int(data, off)
        var hdr = 8
        if sz == 1:
            if off + 16 > end:
                return (False, 0, 0, 0)
            # 64-bit size (upper 32 must fit in Int)
            var hi = _read_be32_int(data, off + 8)
            var lo = _read_be32_int(data, off + 12)
            if hi != 0 or lo < 16:
                return (False, 0, 0, 0)
            sz = lo
            hdr = 16
        elif sz == 0:
            sz = end - off
        if sz < hdr or off + sz > end:
            return (False, 0, 0, 0)
        var tag = _read_fourcc(data, off + 4)
        if tag == target:
            return (True, off, off + hdr, off + sz)
        off += sz
    return (False, 0, 0, 0)


def inspect_mp4_bytes(data: List[UInt8]) -> Mp4ValidationInfo:
    """Validates an ISO BMFF `.mp4` byte stream (MJPEG `mp4v` or H.264 `avc1` + optional `soun` audio)."""
    var info = Mp4ValidationInfo()
    var n = len(data)
    if n < 28:
        info.error = "file too small for ISO BMFF"
        return info^

    # Verify top-level box chaining covers exact byte length
    var off = 0
    var box_idx = 0
    var moov_box_off = -1
    var first_mdat_off = -1
    var moov_start = 0
    var moov_end = 0
    var found_ftyp = False
    var found_moov = False
    var found_mdat = False
    var moof_starts = List[Int]()
    var moof_ends = List[Int]()
    while off + 8 <= n:
        var sz = _read_be32_int(data, off)
        var hdr = 8
        if sz == 1:
            if off + 16 > n:
                info.error = "truncated extended box"
                return info^
            var hi = _read_be32_int(data, off + 8)
            var lo = _read_be32_int(data, off + 12)
            if hi != 0 or lo < 16:
                info.error = "invalid 64-bit box size"
                return info^
            sz = lo
            hdr = 16
        elif sz == 0:
            sz = n - off
        if sz < hdr or off + sz > n:
            info.error = "invalid top-level box size"
            return info^
        var tag = _read_fourcc(data, off + 4)
        if box_idx == 0 and tag != "ftyp":
            info.error = "first box is not ftyp"
            return info^
        if tag == "ftyp":
            if sz < 16:
                info.error = "ftyp too small"
                return info^
            found_ftyp = True
            info.major_brand = _read_fourcc(data, off + 8)
        elif tag == "moov":
            found_moov = True
            if moov_box_off < 0:
                moov_box_off = off
            moov_start = off + hdr
            moov_end = off + sz
        elif tag == "moof":
            moof_starts.append(off + hdr)
            moof_ends.append(off + sz)
            info.moof_count += 1
        elif tag == "mdat":
            found_mdat = True
            if first_mdat_off < 0:
                first_mdat_off = off
            info.mdat_offset = off
            info.mdat_payload_offset = off + hdr
            info.mdat_payload_size = sz - hdr
        off += sz
        box_idx += 1

    if off != n:
        info.error = "trailing bytes after top-level boxes"
        return info^
    if not found_ftyp or not found_moov or not found_mdat:
        info.error = "missing required top-level box (ftyp/moov/mdat)"
        return info^
    if info.mdat_payload_size <= 0:
        info.error = "empty mdat payload"
        return info^
    info.moov_before_mdat = moov_box_off >= 0 and first_mdat_off >= 0 and moov_box_off < first_mdat_off
    var mvex_box = _find_child_box(data, moov_start, moov_end, "mvex")
    info.is_fragmented = mvex_box[0] and info.moof_count > 0

    var mvhd = _find_child_box(data, moov_start, moov_end, "mvhd")
    if not mvhd[0] or mvhd[3] - mvhd[2] < 24:
        info.error = "missing or invalid mvhd"
        return info^
    var mvhd_ver = Int(data[mvhd[2]])
    if mvhd_ver == 0:
        info.timescale = _read_be32_int(data, mvhd[2] + 12)
        info.duration = _read_be32_int(data, mvhd[2] + 16)
        if info.timescale <= 0 or ((not info.is_fragmented) and info.duration <= 0):
            info.error = "invalid mvhd timescale or duration"
            return info^
    elif mvhd_ver == 1:
        if mvhd[3] - mvhd[2] < 32:
            info.error = "truncated mvhd v1"
            return info^
        info.timescale = _read_be32_int(data, mvhd[2] + 20)
        var dur_hi = _read_be32_int(data, mvhd[2] + 24)
        var dur_lo = _read_be32_int(data, mvhd[2] + 28)
        info.duration = dur_lo
        if info.timescale <= 0 or ((not info.is_fragmented) and dur_hi <= 0 and dur_lo <= 0):
            info.error = "invalid mvhd timescale or duration"
            return info^
    else:
        info.error = "unsupported mvhd version"
        return info^

    var trak = _find_child_box(data, moov_start, moov_end, "trak")
    if not trak[0]:
        info.error = "missing trak"
        return info^
    var tkhd = _find_child_box(data, trak[2], trak[3], "tkhd")
    if not tkhd[0] or tkhd[3] - tkhd[2] < 84:
        info.error = "missing or invalid tkhd"
        return info^
    var tkhd_ver = Int(data[tkhd[2]])
    if tkhd_ver == 0:
        info.width = _read_be32_int(data, tkhd[2] + 76) >> 16
        info.height = _read_be32_int(data, tkhd[2] + 80) >> 16
    elif tkhd_ver == 1:
        if tkhd[3] - tkhd[2] < 96:
            info.error = "truncated tkhd v1"
            return info^
        info.width = _read_be32_int(data, tkhd[2] + 88) >> 16
        info.height = _read_be32_int(data, tkhd[2] + 92) >> 16
    else:
        info.error = "unsupported tkhd version"
        return info^
    if info.width <= 0 or info.height <= 0:
        info.error = "invalid tkhd dimensions"
        return info^

    var mdia = _find_child_box(data, trak[2], trak[3], "mdia")
    if not mdia[0]:
        info.error = "missing mdia"
        return info^
    var mdhd = _find_child_box(data, mdia[2], mdia[3], "mdhd")
    if mdhd[0]:
        if mdhd[3] - mdhd[2] < 20:
            info.error = "invalid mdhd"
            return info^
        var mdhd_ver = Int(data[mdhd[2]])
        if mdhd_ver == 0:
            var md_ts = _read_be32_int(data, mdhd[2] + 12)
            var md_dur = _read_be32_int(data, mdhd[2] + 16)
            if md_ts <= 0 or ((not info.is_fragmented) and md_dur <= 0):
                info.error = "invalid mdhd timescale or duration"
                return info^
        elif mdhd_ver == 1:
            if mdhd[3] - mdhd[2] < 32:
                info.error = "truncated mdhd v1"
                return info^
            var md_ts = _read_be32_int(data, mdhd[2] + 20)
            var md_dur_hi = _read_be32_int(data, mdhd[2] + 24)
            var md_dur_lo = _read_be32_int(data, mdhd[2] + 28)
            if md_ts <= 0 or ((not info.is_fragmented) and md_dur_hi <= 0 and md_dur_lo <= 0):
                info.error = "invalid mdhd timescale or duration"
                return info^
        else:
            info.error = "unsupported mdhd version"
            return info^
    var hdlr = _find_child_box(data, mdia[2], mdia[3], "hdlr")
    if not hdlr[0] or hdlr[3] - hdlr[2] < 12 or _read_fourcc(data, hdlr[2] + 8) != "vide":
        info.error = "missing or non-vide hdlr"
        return info^
    var minf = _find_child_box(data, mdia[2], mdia[3], "minf")
    if not minf[0]:
        info.error = "missing minf"
        return info^
    var vmhd = _find_child_box(data, minf[2], minf[3], "vmhd")
    if not vmhd[0] or vmhd[3] - vmhd[2] < 12:
        info.error = "missing or invalid vmhd"
        return info^
    var dinf = _find_child_box(data, minf[2], minf[3], "dinf")
    if not dinf[0]:
        info.error = "missing dinf"
        return info^
    var stbl = _find_child_box(data, minf[2], minf[3], "stbl")
    if not stbl[0]:
        info.error = "missing stbl"
        return info^

    var stsd = _find_child_box(data, stbl[2], stbl[3], "stsd")
    if not stsd[0] or stsd[3] - stsd[2] < 8:
        info.error = "missing or invalid stsd"
        return info^
    var stsd_entries = _read_be32_int(data, stsd[2] + 4)
    if stsd_entries < 1:
        info.error = "empty stsd"
        return info^
    var entry_start = stsd[2] + 8
    if entry_start + 86 > stsd[3]:
        info.error = "truncated stsd sample entry"
        return info^
    var entry_sz = _read_be32_int(data, entry_start)
    if entry_sz < 86 or entry_start + entry_sz > stsd[3]:
        info.error = "invalid stsd sample entry bounds"
        return info^
    var entry_tag = _read_fourcc(data, entry_start + 4)
    if entry_tag != "mp4v" and entry_tag != "avc1":
        info.error = "unsupported stsd codec tag"
        return info^
    info.codec_tag = entry_tag
    if entry_tag == "avc1" and entry_start + 86 < entry_start + entry_sz:
        var avcc = _find_child_box(data, entry_start + 86, entry_start + entry_sz, "avcC")
        info.has_avcc = avcc[0] and (avcc[3] - avcc[2] >= 7)
        var colr = _find_child_box(data, entry_start + 86, entry_start + entry_sz, "colr")
        if colr[0] and colr[3] - colr[2] >= 11:
            if (
                _read_fourcc(data, colr[2]) == "nclx"
                and _read_be16(data, colr[2] + 4) == 1
                and _read_be16(data, colr[2] + 6) == 1
                and _read_be16(data, colr[2] + 8) == 1
            ):
                info.has_colr_bt709 = True
    var ew = _read_be16(data, entry_start + 32)
    var eh = _read_be16(data, entry_start + 34)
    if ew <= 0 or eh <= 0:
        info.error = "invalid stsd dimensions"
        return info^
    if ew != info.width or eh != info.height:
        info.error = "stsd dimensions mismatch tkhd"
        return info^

    if info.is_fragmented:
        # Validate fragmented fMP4 movie fragments (`moof` -> `mfhd` + `traf` -> `tfhd`/`trun`)
        var frag_video_samples = 0
        var frag_audio_chunks = 0
        for mi in range(len(moof_starts)):
            var ms = moof_starts[mi]
            var me = moof_ends[mi]
            var mfhd = _find_child_box(data, ms, me, "mfhd")
            if not mfhd[0] or mfhd[3] - mfhd[2] < 8:
                info.error = "missing mfhd in moof"
                return info^
            var toff = ms
            while toff + 8 <= me:
                var tsz = _read_be32_int(data, toff)
                if tsz < 8 or toff + tsz > me:
                    info.error = "invalid box inside moof"
                    return info^
                if _read_fourcc(data, toff + 4) == "traf":
                    var tfhd = _find_child_box(data, toff + 8, toff + tsz, "tfhd")
                    var trun = _find_child_box(data, toff + 8, toff + tsz, "trun")
                    if not tfhd[0] or not trun[0] or tfhd[3] - tfhd[2] < 8 or trun[3] - trun[2] < 8:
                        info.error = "missing tfhd/trun in traf"
                        return info^
                    var tid = _read_be32_int(data, tfhd[2] + 4)
                    var tflags = _read_be32_int(data, trun[2]) & 0xFFFFFF
                    var sc = _read_be32_int(data, trun[2] + 4)
                    var tr_off = trun[2] + 8
                    if (tflags & 0x000001) != 0:
                        tr_off += 4
                    if (tflags & 0x000004) != 0:
                        tr_off += 4
                    var has_dur = (tflags & 0x000100) != 0
                    var has_sz = (tflags & 0x000200) != 0
                    var has_fl = (tflags & 0x000400) != 0
                    var has_cto = (tflags & 0x000800) != 0
                    if tid == 1:
                        frag_video_samples += sc
                        info.video_chunk_count += 1
                        for _ in range(sc):
                            if has_dur:
                                tr_off += 4
                            if has_sz and tr_off + 4 <= trun[3]:
                                info.sample_sizes.append(_read_be32_int(data, tr_off))
                                tr_off += 4
                            if has_fl:
                                tr_off += 4
                            if has_cto:
                                tr_off += 4
                    elif tid == 2:
                        frag_audio_chunks += 1
                toff += tsz
        # Detect optional audio `trak` inside init `moov`
        var mo_off = moov_start
        while mo_off + 8 <= moov_end:
            var bsz = _read_be32_int(data, mo_off)
            if bsz < 8 or mo_off + bsz > moov_end:
                break
            if _read_fourcc(data, mo_off + 4) == "trak":
                var md = _find_child_box(data, mo_off + 8, mo_off + bsz, "mdia")
                if md[0]:
                    var hd = _find_child_box(data, md[2], md[3], "hdlr")
                    if hd[0] and hd[3] - hd[2] >= 12 and _read_fourcc(data, hd[2] + 8) == "soun":
                        info.has_audio_track = True
                        var mi_b = _find_child_box(data, md[2], md[3], "minf")
                        if mi_b[0]:
                            var sb_b = _find_child_box(data, mi_b[2], mi_b[3], "stbl")
                            if sb_b[0]:
                                var sd_b = _find_child_box(data, sb_b[2], sb_b[3], "stsd")
                                if sd_b[0] and sd_b[3] - sd_b[2] >= 16:
                                    info.audio_codec_tag = _read_fourcc(data, sd_b[2] + 12)
                                    if info.audio_codec_tag == "mp4a":
                                        _inspect_mp4a_esds(data, sd_b[2] + 8, sd_b[3], info)
            mo_off += bsz
        info.sample_count = frag_video_samples
        info.audio_chunk_count = frag_audio_chunks
        info.is_interleaved = info.moof_count > 1 and frag_audio_chunks > 0
        if info.sample_count <= 0:
            info.error = "fragmented mp4 has zero video samples"
            return info^
        info.valid = True
        return info^

    var stts = _find_child_box(data, stbl[2], stbl[3], "stts")
    if not stts[0] or stts[3] - stts[2] < 8:
        info.error = "missing stts"
        return info^
    var stts_count = _read_be32_int(data, stts[2] + 4)
    if stts_count < 1 or stts_count > (stts[3] - stts[2] - 8) // 8:
        info.error = "invalid or empty stts"
        return info^

    var stss = _find_child_box(data, stbl[2], stbl[3], "stss")
    if stss[0] and stss[3] - stss[2] >= 8:
        info.has_stss = True
        info.sync_sample_count = _read_be32_int(data, stss[2] + 4)

    var stsc = _find_child_box(data, stbl[2], stbl[3], "stsc")
    if not stsc[0] or stsc[3] - stsc[2] < 8:
        info.error = "missing stsc"
        return info^
    var stsc_count = _read_be32_int(data, stsc[2] + 4)
    if stsc_count < 1 or stsc_count > (stsc[3] - stsc[2] - 8) // 12:
        info.error = "invalid or empty stsc"
        return info^

    var stsz = _find_child_box(data, stbl[2], stbl[3], "stsz")
    if not stsz[0] or stsz[3] - stsz[2] < 12:
        info.error = "missing stsz"
        return info^
    var const_sz = _read_be32_int(data, stsz[2] + 4)
    var s_count = _read_be32_int(data, stsz[2] + 8)
    if const_sz < 0 or s_count <= 0:
        info.error = "invalid sample_count"
        return info^

    var stco = _find_child_box(data, stbl[2], stbl[3], "stco")
    var co64 = _find_child_box(data, stbl[2], stbl[3], "co64")
    if stco[0] and stco[3] - stco[2] >= 12 and _read_be32_int(data, stco[2] + 4) >= 1:
        var c_cnt = _read_be32_int(data, stco[2] + 4)
        var avail_c = (stco[3] - stco[2] - 8) // 4
        if c_cnt > avail_c:
            info.error = "truncated stco table"
            return info^
        info.video_chunk_count = c_cnt
        info.chunk_offset_0 = _read_be32_int(data, stco[2] + 8)
        for ci in range(c_cnt):
            info.chunk_offsets.append(_read_be32_int(data, stco[2] + 8 + ci * 4))
    elif co64[0] and co64[3] - co64[2] >= 16 and _read_be32_int(data, co64[2] + 4) >= 1:
        var c_cnt = _read_be32_int(data, co64[2] + 4)
        var avail_c = (co64[3] - co64[2] - 8) // 8
        if c_cnt > avail_c:
            info.error = "truncated co64 table"
            return info^
        info.video_chunk_count = c_cnt
        for ci in range(c_cnt):
            var hi64 = _read_be32_int(data, co64[2] + 8 + ci * 8)
            var lo64 = _read_be32_int(data, co64[2] + 12 + ci * 8)
            info.chunk_offsets.append((hi64 << 32) | lo64)
        info.chunk_offset_0 = info.chunk_offsets[0]
        info.has_co64 = True
    else:
        info.error = "missing stco/co64"
        return info^
    var mdat_end = info.mdat_payload_offset + info.mdat_payload_size
    for ci in range(len(info.chunk_offsets)):
        if info.chunk_offsets[ci] < info.mdat_payload_offset or info.chunk_offsets[ci] > mdat_end:
            info.error = "samples exceed mdat bounds"
            return info^

    # Decode `stsc` per-chunk sample counts for multi-chunk extraction
    var stsc_first = List[Int](capacity=stsc_count)
    var stsc_spc = List[Int](capacity=stsc_count)
    for ri in range(stsc_count):
        stsc_first.append(_read_be32_int(data, stsc[2] + 8 + ri * 12))
        stsc_spc.append(_read_be32_int(data, stsc[2] + 12 + ri * 12))
    for ci in range(info.video_chunk_count):
        var chunk_1b = ci + 1
        var spc = stsc_spc[0]
        for ri in range(stsc_count):
            if stsc_first[ri] <= chunk_1b:
                spc = stsc_spc[ri]
            else:
                break
        info.chunk_sample_counts.append(spc)

    info.sample_count = s_count
    if const_sz > 0:
        if const_sz > info.mdat_payload_size or s_count > info.mdat_payload_size // const_sz:
            info.error = "samples exceed mdat bounds"
            return info^
        var total_sz = s_count * const_sz
        if info.chunk_offset_0 + total_sz > mdat_end:
            info.error = "samples exceed mdat bounds"
            return info^
        info.sample_sizes = List[Int](capacity=s_count)
        for _ in range(s_count):
            info.sample_sizes.append(const_sz)
    else:
        var avail_stsz = stsz[3] - stsz[2] - 12
        if s_count > avail_stsz // 4:
            info.error = "truncated stsz table"
            return info^
        info.sample_sizes = List[Int](capacity=s_count)
        var sum_sz = 0
        var max_mdat_span = mdat_end - info.chunk_offset_0
        for i in range(s_count):
            var s = _read_be32_int(data, stsz[2] + 12 + 4 * i)
            if s <= 0:
                info.sample_sizes.clear()
                info.error = "zero/negative sample size"
                return info^
            if s > max_mdat_span - sum_sz:
                info.sample_sizes.clear()
                info.error = "samples exceed mdat bounds"
                return info^
            sum_sz += s
            info.sample_sizes.append(s)

    # Scan any secondary `trak` boxes inside `moov` for a `"soun"` audio track
    var scan_off = moov_start
    while scan_off + 8 <= moov_end:
        var bsz = _read_be32_int(data, scan_off)
        if bsz < 8 or scan_off + bsz > moov_end:
            break
        if _read_fourcc(data, scan_off + 4) == "trak":
            var amdia = _find_child_box(data, scan_off + 8, scan_off + bsz, "mdia")
            if amdia[0]:
                var ahdlr = _find_child_box(data, amdia[2], amdia[3], "hdlr")
                if ahdlr[0] and ahdlr[3] - ahdlr[2] >= 12 and _read_fourcc(data, ahdlr[2] + 8) == "soun":
                    info.has_audio_track = True
                    var aminf = _find_child_box(data, amdia[2], amdia[3], "minf")
                    if aminf[0]:
                        var astbl = _find_child_box(data, aminf[2], aminf[3], "stbl")
                        if astbl[0]:
                            var astsd = _find_child_box(data, astbl[2], astbl[3], "stsd")
                            if astsd[0] and astsd[3] - astsd[2] >= 16:
                                info.audio_codec_tag = _read_fourcc(data, astsd[2] + 12)
                                if info.audio_codec_tag == "mp4a":
                                    _inspect_mp4a_esds(data, astsd[2] + 8, astsd[3], info)
                            var a_off0 = -1
                            var astco = _find_child_box(data, astbl[2], astbl[3], "stco")
                            var aco64 = _find_child_box(data, astbl[2], astbl[3], "co64")
                            if astco[0] and astco[3] - astco[2] >= 12:
                                info.audio_chunk_count = _read_be32_int(data, astco[2] + 4)
                                if info.audio_chunk_count >= 1:
                                    a_off0 = _read_be32_int(data, astco[2] + 8)
                            elif aco64[0] and aco64[3] - aco64[2] >= 16:
                                info.audio_chunk_count = _read_be32_int(data, aco64[2] + 4)
                                if info.audio_chunk_count >= 1:
                                    a_off0 = (_read_be32_int(data, aco64[2] + 8) << 32) | _read_be32_int(data, aco64[2] + 12)
                            if (
                                info.video_chunk_count >= 2
                                and info.audio_chunk_count >= 1
                                and a_off0 >= info.mdat_payload_offset
                                and a_off0 < info.chunk_offsets[len(info.chunk_offsets) - 1]
                            ):
                                info.is_interleaved = True
        scan_off += bsz

    info.valid = True
    return info^


def extract_mp4_sample(
    data: List[UInt8],
    info: Mp4ValidationInfo,
    sample_idx: Int,
) -> List[UInt8]:
    """Extracts the raw compressed frame bytes for `sample_idx` from a validated `.mp4` buffer
    (supporting both single-chunk and multi-chunk interleaved `stsc`+`stco`/`co64` tables)."""
    var out = List[UInt8]()
    if not info.valid or sample_idx < 0 or sample_idx >= len(info.sample_sizes):
        return out^
    var off = info.chunk_offset_0
    if len(info.chunk_offsets) > 1 and len(info.chunk_sample_counts) == len(info.chunk_offsets):
        var base_idx = 0
        var found = False
        for ci in range(len(info.chunk_offsets)):
            var spc = info.chunk_sample_counts[ci]
            if sample_idx < base_idx + spc:
                off = info.chunk_offsets[ci]
                for si in range(base_idx, sample_idx):
                    off += info.sample_sizes[si]
                found = True
                break
            base_idx += spc
        if not found:
            return out^
    else:
        for i in range(sample_idx):
            off += info.sample_sizes[i]
    var sz = info.sample_sizes[sample_idx]
    if off < 0 or sz <= 0 or off + sz > len(data):
        return out^
    out = List[UInt8](capacity=sz)
    for j in range(sz):
        out.append(data[off + j])
    return out^


# ---------------------------------------------------------------------------
# Pure-Mojo Constrained-Baseline H.264/AVC (`avc1`/`avcC`) + `soun` BT.709 MP4
# ---------------------------------------------------------------------------


struct _H264BitWriter(Movable):
    """MSB-first H.264 RBSP bit writer with Exp-Golomb (`ue`/`se`) and emulation prevention."""

    var raw: List[UInt8]
    var cur: UInt8
    var nbits: Int

    def __init__(out self, cap: Int = 256):
        self.raw = List[UInt8](capacity=cap)
        self.cur = UInt8(0)
        self.nbits = 0

    def write_bit(mut self, b: Int):
        self.cur = (self.cur << UInt8(1)) | UInt8(b & 1)
        self.nbits += 1
        if self.nbits == 8:
            self.raw.append(self.cur)
            self.cur = UInt8(0)
            self.nbits = 0

    def write_bits(mut self, val: Int, count: Int):
        var i = count - 1
        while i >= 0:
            self.write_bit((val >> i) & 1)
            i -= 1

    def write_ue(mut self, val: Int):
        """Unsigned Exp-Golomb code `ue(v)`."""
        var code_num = max(0, val) + 1
        var bits = 0
        var tmp = code_num
        while tmp > 1:
            tmp >>= 1
            bits += 1
        for _ in range(bits):
            self.write_bit(0)
        self.write_bits(code_num, bits + 1)

    def write_se(mut self, val: Int):
        """Signed Exp-Golomb code `se(v)`."""
        var mapped = (2 * val - 1) if val > 0 else (-2 * val)
        self.write_ue(mapped)

    def align_zero(mut self):
        while self.nbits != 0:
            self.write_bit(0)

    def write_raw_byte_aligned(mut self, b: UInt8):
        self.raw.append(b)

    def finish_rbsp(mut self):
        self.write_bit(1)
        self.align_zero()

    def to_nalu(self, nal_header: UInt8) -> List[UInt8]:
        """Wrap RBSP with NAL header byte and ISO/IEC 14496-10 emulation-prevention `0x03` bytes."""
        var out = List[UInt8](capacity=len(self.raw) + 16)
        out.append(nal_header)
        var zeros = 0
        for i in range(len(self.raw)):
            var b = self.raw[i]
            if zeros == 2 and b <= UInt8(3):
                out.append(UInt8(0x03))
                zeros = 0
            out.append(b)
            if b == UInt8(0):
                zeros += 1
            else:
                zeros = 0
        return out^


def encode_h264_sps(width: Int, height: Int) -> List[UInt8]:
    """Encode Constrained-Baseline H.264 SPS NALU (`profile_idc=66`, 8-bit `frame_num`, BT.709 VUI)."""
    var w = max(2, width & (~1))
    var h = max(2, height & (~1))
    var mb_w = (w + 15) // 16
    var mb_h = (h + 15) // 16
    var crop_r = (mb_w * 16 - w) // 2
    var crop_b = (mb_h * 16 - h) // 2
    var bw = _H264BitWriter(64)
    bw.write_bits(66, 8)     # profile_idc = Constrained Baseline
    bw.write_bits(0xC0, 8)   # constraint_set0=1, constraint_set1=1
    bw.write_bits(31, 8)     # level_idc = 3.1
    bw.write_ue(0)           # seq_parameter_set_id
    bw.write_ue(4)           # log2_max_frame_num_minus4 = 4 -> 8-bit frame_num (MaxFrameNum = 256, no mod-16 wrap under gop=30!)
    bw.write_ue(2)           # pic_order_cnt_type = 2
    bw.write_ue(1)           # max_num_ref_frames = 1
    bw.write_bit(0)          # gaps_in_frame_num_value_allowed_flag
    bw.write_ue(mb_w - 1)
    bw.write_ue(mb_h - 1)
    bw.write_bit(1)          # frame_mbs_only_flag
    bw.write_bit(1)          # direct_8x8_inference_flag
    if crop_r > 0 or crop_b > 0:
        bw.write_bit(1)      # frame_cropping_flag
        bw.write_ue(0)       # crop_left
        bw.write_ue(crop_r)
        bw.write_ue(0)       # crop_top
        bw.write_ue(crop_b)
    else:
        bw.write_bit(0)
    # VUI parameters signaling BT.709 (1/1/1)
    bw.write_bit(1)          # vui_parameters_present_flag
    bw.write_bit(0)          # aspect_ratio_info_present_flag
    bw.write_bit(0)          # overscan_info_present_flag
    bw.write_bit(1)          # video_signal_type_present_flag
    bw.write_bits(5, 3)      # video_format = unspecified
    bw.write_bit(0)          # video_full_range_flag = limited (studio swing)
    bw.write_bit(1)          # colour_description_present_flag
    bw.write_bits(1, 8)      # colour_primaries = BT.709
    bw.write_bits(1, 8)      # transfer_characteristics = BT.709
    bw.write_bits(1, 8)      # matrix_coefficients = BT.709
    bw.write_bit(0)          # chroma_loc_info_present_flag
    bw.write_bit(0)          # timing_info_present_flag
    bw.write_bit(0)          # nal_hrd_parameters_present_flag
    bw.write_bit(0)          # vcl_hrd_parameters_present_flag
    bw.write_bit(0)          # pic_struct_present_flag
    bw.write_bit(0)          # bitstream_restriction_flag
    bw.finish_rbsp()
    return bw.to_nalu(UInt8(0x67))


def encode_h264_pps() -> List[UInt8]:
    """Encode Constrained-Baseline CAVLC H.264 PPS NALU (`nal_unit_type=8`)."""
    var bw = _H264BitWriter(32)
    bw.write_ue(0)   # pic_parameter_set_id
    bw.write_ue(0)   # seq_parameter_set_id
    bw.write_bit(0)  # entropy_coding_mode_flag = 0 (CAVLC)
    bw.write_bit(0)  # bottom_field_pic_order_in_frame_present_flag
    bw.write_ue(0)   # num_slice_groups_minus1
    bw.write_ue(0)   # num_ref_idx_l0_default_active_minus1
    bw.write_ue(0)   # num_ref_idx_l1_default_active_minus1
    bw.write_bit(0)  # weighted_pred_flag
    bw.write_bits(0, 2)  # weighted_bipred_idc
    bw.write_se(0)   # pic_init_qp_minus26
    bw.write_se(0)   # pic_init_qs_minus26
    bw.write_se(0)   # chroma_qp_index_offset
    bw.write_bit(1)  # deblocking_filter_control_present_flag = 1 (in-loop deblocking enabled)
    bw.write_bit(0)  # constrained_intra_pred_flag
    bw.write_bit(0)  # redundant_pic_cnt_present_flag
    bw.finish_rbsp()
    return bw.to_nalu(UInt8(0x68))


def _argb_to_bt709_yuv420(
    pixels: List[UInt32], width: Int, height: Int
) -> Tuple[List[UInt8], List[UInt8], List[UInt8]]:
    """Convert ARGB frame to BT.709 limited-range 4:2:0 macroblock-padded planes (Y, Cb, Cr) with SIMD8 (#070)."""
    var w = max(2, width & (~1))
    var h = max(2, height & (~1))
    var mb_w = (w + 15) // 16
    var mb_h = (h + 15) // 16
    var pw = mb_w * 16
    var ph = mb_h * 16
    var cw = pw // 2
    var ch = ph // 2
    var y_plane = List[UInt8](length=pw * ph, fill=UInt8(16))
    var cb_plane = List[UInt8](length=cw * ch, fill=UInt8(128))
    var cr_plane = List[UInt8](length=cw * ch, fill=UInt8(128))

    var px_ptr = pixels.unsafe_ptr()
    var y_ptr = y_plane.unsafe_ptr()
    var cb_ptr = cb_plane.unsafe_ptr()
    var cr_ptr = cr_plane.unsafe_ptr()

    var w8 = (min(pw, width) // 8) * 8
    var c_y0 = SIMD[DType.float32, 8](16.5)
    var c_yr = SIMD[DType.float32, 8](0.182586)
    var c_yg = SIMD[DType.float32, 8](0.614231)
    var c_yb = SIMD[DType.float32, 8](0.062007)
    var lo_y = SIMD[DType.float32, 8](16.0)
    var hi_y = SIMD[DType.float32, 8](235.0)

    for y in range(ph):
        var sy = min(height - 1, y)
        var src_row = sy * width
        var dst_row = y * pw
        var x = 0
        while x < w8:
            var p = px_ptr.unsafe_load[width=8](src_row + x)
            var r = ((p >> UInt32(16)) & UInt32(0xFF)).cast[DType.float32]()
            var g = ((p >> UInt32(8)) & UInt32(0xFF)).cast[DType.float32]()
            var b = (p & UInt32(0xFF)).cast[DType.float32]()
            var yv = c_y0 + c_yr * r + c_yg * g + c_yb * b
            var yc = yv.clamp(lo_y, hi_y).cast[DType.int32]().cast[DType.uint8]()
            y_ptr.unsafe_store(dst_row + x, yc)
            x += 8
        while x < pw:
            var sx = min(width - 1, x)
            var p = pixels[src_row + sx]
            var r = Float32(Int((p >> UInt32(16)) & UInt32(0xFF)))
            var g = Float32(Int((p >> UInt32(8)) & UInt32(0xFF)))
            var b = Float32(Int(p & UInt32(0xFF)))
            var yv = Float32(16.0) + Float32(0.182586) * r + Float32(0.614231) * g + Float32(0.062007) * b
            y_plane[dst_row + x] = UInt8(max(16, min(235, Int(yv + Float32(0.5)))))
            x += 1

    var cw8 = (min(cw, width // 2) // 8) * 8
    var c_128 = SIMD[DType.float32, 8](128.5)
    var c_cbr = SIMD[DType.float32, 8](-0.100644)
    var c_cbg = SIMD[DType.float32, 8](-0.338572)
    var c_cbb = SIMD[DType.float32, 8](0.439216)
    var c_crr = SIMD[DType.float32, 8](0.439216)
    var c_crg = SIMD[DType.float32, 8](-0.398942)
    var c_crb = SIMD[DType.float32, 8](-0.040274)
    var lo_c = SIMD[DType.float32, 8](16.0)
    var hi_c = SIMD[DType.float32, 8](240.0)
    var qtr = SIMD[DType.float32, 8](0.25)

    for cy in range(ch):
        var sy0 = min(height - 1, cy * 2)
        var sy1 = min(height - 1, sy0 + 1)
        var r0_off = sy0 * width
        var r1_off = sy1 * width
        var c_row = cy * cw
        var cx = 0
        while cx < cw8:
            var sx0 = cx * 2
            var p0_lo = px_ptr.unsafe_load[width=8](r0_off + sx0)
            var p0_hi = px_ptr.unsafe_load[width=8](r0_off + sx0 + 8)
            var p1_lo = px_ptr.unsafe_load[width=8](r1_off + sx0)
            var p1_hi = px_ptr.unsafe_load[width=8](r1_off + sx0 + 8)
            var ev0 = p0_lo.deinterleave()[0].join(p0_hi.deinterleave()[0])
            var od0 = p0_lo.deinterleave()[1].join(p0_hi.deinterleave()[1])
            var ev1 = p1_lo.deinterleave()[0].join(p1_hi.deinterleave()[0])
            var od1 = p1_lo.deinterleave()[1].join(p1_hi.deinterleave()[1])
            var r_avg = (
                ((ev0 >> UInt32(16)) & UInt32(0xFF)).cast[DType.float32]()
                + ((od0 >> UInt32(16)) & UInt32(0xFF)).cast[DType.float32]()
                + ((ev1 >> UInt32(16)) & UInt32(0xFF)).cast[DType.float32]()
                + ((od1 >> UInt32(16)) & UInt32(0xFF)).cast[DType.float32]()
            ) * qtr
            var g_avg = (
                ((ev0 >> UInt32(8)) & UInt32(0xFF)).cast[DType.float32]()
                + ((od0 >> UInt32(8)) & UInt32(0xFF)).cast[DType.float32]()
                + ((ev1 >> UInt32(8)) & UInt32(0xFF)).cast[DType.float32]()
                + ((od1 >> UInt32(8)) & UInt32(0xFF)).cast[DType.float32]()
            ) * qtr
            var b_avg = (
                (ev0 & UInt32(0xFF)).cast[DType.float32]()
                + (od0 & UInt32(0xFF)).cast[DType.float32]()
                + (ev1 & UInt32(0xFF)).cast[DType.float32]()
                + (od1 & UInt32(0xFF)).cast[DType.float32]()
            ) * qtr
            var cb_v = (c_128 + c_cbr * r_avg + c_cbg * g_avg + c_cbb * b_avg).clamp(lo_c, hi_c).cast[DType.int32]().cast[DType.uint8]()
            var cr_v = (c_128 + c_crr * r_avg + c_crg * g_avg + c_crb * b_avg).clamp(lo_c, hi_c).cast[DType.int32]().cast[DType.uint8]()
            cb_ptr.unsafe_store(c_row + cx, cb_v)
            cr_ptr.unsafe_store(c_row + cx, cr_v)
            cx += 8
        while cx < cw:
            var sx = min(width - 1, cx * 2)
            var r_s = Float32(0.0); var g_s = Float32(0.0); var b_s = Float32(0.0)
            for dy in range(2):
                var py = min(height - 1, sy0 + dy)
                for dx in range(2):
                    var px = min(width - 1, sx + dx)
                    var p = pixels[py * width + px]
                    r_s += Float32(Int((p >> UInt32(16)) & UInt32(0xFF)))
                    g_s += Float32(Int((p >> UInt32(8)) & UInt32(0xFF)))
                    b_s += Float32(Int(p & UInt32(0xFF)))
            var r = r_s * Float32(0.25); var g = g_s * Float32(0.25); var b = b_s * Float32(0.25)
            var cb = Float32(128.0) - Float32(0.100644) * r - Float32(0.338572) * g + Float32(0.439216) * b
            var cr = Float32(128.0) + Float32(0.439216) * r - Float32(0.398942) * g - Float32(0.040274) * b
            cb_plane[c_row + cx] = UInt8(max(16, min(240, Int(cb + Float32(0.5)))))
            cr_plane[c_row + cx] = UInt8(max(16, min(240, Int(cr + Float32(0.5)))))
            cx += 1

    keep(pixels)
    return (y_plane^, cb_plane^, cr_plane^)


@always_inline
def _clip_u8(v: Int) -> UInt8:
    if v < 0:
        return UInt8(0)
    if v > 255:
        return UInt8(255)
    return UInt8(v)


@always_inline
def _h264_mf(qp_rem: Int, pos_type: Int) -> Int:
    """ISO/IEC 14496-10 forward quantization multiplier `MF[qp % 6][pos_type]`."""
    if qp_rem == 0:
        return 13107 if pos_type == 0 else (5243 if pos_type == 1 else 8066)
    if qp_rem == 1:
        return 11916 if pos_type == 0 else (4660 if pos_type == 1 else 7490)
    if qp_rem == 2:
        return 10082 if pos_type == 0 else (4194 if pos_type == 1 else 6554)
    if qp_rem == 3:
        return 9362 if pos_type == 0 else (3647 if pos_type == 1 else 5825)
    if qp_rem == 4:
        return 8192 if pos_type == 0 else (3355 if pos_type == 1 else 5243)
    return 7282 if pos_type == 0 else (2893 if pos_type == 1 else 4559)


@always_inline
def _h264_vscale(qp_rem: Int, pos_type: Int) -> Int:
    """ISO/IEC 14496-10 Table 8-14 `LevelScale4x4` dequantization factor `V[qp % 6][pos_type]`."""
    if qp_rem == 0:
        return 10 if pos_type == 0 else (16 if pos_type == 1 else 13)
    if qp_rem == 1:
        return 11 if pos_type == 0 else (18 if pos_type == 1 else 14)
    if qp_rem == 2:
        return 13 if pos_type == 0 else (20 if pos_type == 1 else 16)
    if qp_rem == 3:
        return 14 if pos_type == 0 else (23 if pos_type == 1 else 18)
    if qp_rem == 4:
        return 16 if pos_type == 0 else (25 if pos_type == 1 else 20)
    return 18 if pos_type == 0 else (29 if pos_type == 1 else 23)


@always_inline
def _h264_chroma_qp(qp: Int) -> Int:
    """ISO/IEC 14496-10 Table 8-15 `QP_C` mapping from luma `QP`."""
    var c = max(0, min(51, qp))
    if c <= 29:
        return c
    if c == 30: return 29
    if c == 31: return 30
    if c == 32: return 31
    if c == 33 or c == 34: return 32
    if c == 35: return 33
    if c == 36 or c == 37: return 34
    if c == 38 or c == 39: return 35
    if c == 40 or c == 41: return 36
    if c == 42 or c == 43 or c == 44: return 37
    if c == 45 or c == 46 or c == 47: return 38
    return 39


@always_inline
def _h264_pos_type(idx: Int) -> Int:
    var r = idx >> 2
    var c = idx & 3
    var re = (r & 1) == 0
    var ce = (c & 1) == 0
    if re and ce:
        return 0
    if (not re) and (not ce):
        return 1
    return 2


def _h264_fdct4x4(res: Array[Int, 16]) -> Array[Int, 16]:
    """ISO/IEC 14496-10 4x4 forward integer DCT (`Cf * X * Cf^T`) vectorized with SIMD4 (#070)."""
    # Load 4 columns into 4-wide SIMD[int32, 4] lanes to transform all 4 rows in parallel
    var c0 = SIMD[DType.int32, 4](Int32(res[0]), Int32(res[4]), Int32(res[8]), Int32(res[12]))
    var c1 = SIMD[DType.int32, 4](Int32(res[1]), Int32(res[5]), Int32(res[9]), Int32(res[13]))
    var c2 = SIMD[DType.int32, 4](Int32(res[2]), Int32(res[6]), Int32(res[10]), Int32(res[14]))
    var c3 = SIMD[DType.int32, 4](Int32(res[3]), Int32(res[7]), Int32(res[11]), Int32(res[15]))
    var hs0 = c0 + c3
    var hs1 = c1 + c2
    var hd0 = c0 - c3
    var hd1 = c1 - c2
    var ht0 = hs0 + hs1
    var ht1 = (hd0 << Int32(1)) + hd1
    var ht2 = hs0 - hs1
    var ht3 = hd0 - (hd1 << Int32(1))

    # Transpose horizontal results into 4 rows for parallel SIMD4 vertical butterfly
    var r0 = SIMD[DType.int32, 4](ht0[0], ht1[0], ht2[0], ht3[0])
    var r1 = SIMD[DType.int32, 4](ht0[1], ht1[1], ht2[1], ht3[1])
    var r2 = SIMD[DType.int32, 4](ht0[2], ht1[2], ht2[2], ht3[2])
    var r3 = SIMD[DType.int32, 4](ht0[3], ht1[3], ht2[3], ht3[3])
    var vs0 = r0 + r3
    var vs1 = r1 + r2
    var vd0 = r0 - r3
    var vd1 = r1 - r2
    var o0 = vs0 + vs1
    var o1 = (vd0 << Int32(1)) + vd1
    var o2 = vs0 - vs1
    var o3 = vd0 - (vd1 << Int32(1))

    var out = Array[Int, 16](fill=0)
    comptime for k in range(4):
        out[0 + k] = Int(o0[k])
        out[4 + k] = Int(o1[k])
        out[8 + k] = Int(o2[k])
        out[12 + k] = Int(o3[k])
    return out^


def _h264_idct4x4(d: Array[Int, 16]) -> Array[Int, 16]:
    """ISO/IEC 14496-10 4x4 inverse integer DCT with exact `(+32) >> 6` scaling."""
    var t = Array[Int, 16](fill=0)
    var out = Array[Int, 16](fill=0)
    for r in range(4):
        var b = r * 4
        var e0 = d[b + 0] + d[b + 2]
        var e1 = d[b + 0] - d[b + 2]
        var e2 = (d[b + 1] >> 1) - d[b + 3]
        var e3 = d[b + 1] + (d[b + 3] >> 1)
        t[b + 0] = e0 + e3
        t[b + 1] = e1 + e2
        t[b + 2] = e1 - e2
        t[b + 3] = e0 - e3
    for c in range(4):
        var e0 = t[0 + c] + t[8 + c]
        var e1 = t[0 + c] - t[8 + c]
        var e2 = (t[4 + c] >> 1) - t[12 + c]
        var e3 = t[4 + c] + (t[12 + c] >> 1)
        out[0 + c] = (e0 + e3 + 32) >> 6
        out[4 + c] = (e1 + e2 + 32) >> 6
        out[8 + c] = (e1 - e2 + 32) >> 6
        out[12 + c] = (e0 - e3 + 32) >> 6
    return out^


def _h264_hadamard4x4(inp: Array[Int, 16], forward: Bool) -> Array[Int, 16]:
    """4x4 Walsh-Hadamard transform for Intra_16x16 Luma DC."""
    var t = Array[Int, 16](fill=0)
    var out = Array[Int, 16](fill=0)
    for r in range(4):
        var b = r * 4
        var s0 = inp[b + 0] + inp[b + 3]
        var s1 = inp[b + 1] + inp[b + 2]
        var d0 = inp[b + 0] - inp[b + 3]
        var d1 = inp[b + 1] - inp[b + 2]
        t[b + 0] = s0 + s1
        t[b + 1] = d0 + d1
        t[b + 2] = s0 - s1
        t[b + 3] = d0 - d1
    for c in range(4):
        var s0 = t[0 + c] + t[12 + c]
        var s1 = t[4 + c] + t[8 + c]
        var d0 = t[0 + c] - t[12 + c]
        var d1 = t[4 + c] - t[8 + c]
        if forward:
            out[0 + c] = (s0 + s1) >> 1
            out[4 + c] = (d0 + d1) >> 1
            out[8 + c] = (s0 - s1) >> 1
            out[12 + c] = (d0 - d1) >> 1
        else:
            out[0 + c] = s0 + s1
            out[4 + c] = d0 + d1
            out[8 + c] = s0 - s1
            out[12 + c] = d0 - d1
    return out^


def _h264_hadamard2x2(inp: Array[Int, 4]) -> Array[Int, 4]:
    """2x2 Walsh-Hadamard transform for 4:2:0 Chroma DC."""
    var out = Array[Int, 4](fill=0)
    out[0] = inp[0] + inp[1] + inp[2] + inp[3]
    out[1] = inp[0] - inp[1] + inp[2] - inp[3]
    out[2] = inp[0] + inp[1] - inp[2] - inp[3]
    out[3] = inp[0] - inp[1] - inp[2] + inp[3]
    return out^


@always_inline
def _h264_quant_coeff(val: Int, mf: Int, qbits: Int, f: Int) -> Int:
    var av = -val if val < 0 else val
    var q = (av * mf + f) >> qbits
    if q > 2047:
        q = 2047
    return -q if val < 0 else q


# ---- ISO/IEC 14496-10 Section 9.2 CAVLC Tables & Bitstream Writer ----

def _cavlc_coeff_token_chroma_dc(tc: Int, t1: Int) -> Tuple[Int, Int]:
    if tc == 0: return (1, 2)
    if tc == 1: return (7, 6) if t1 == 0 else (1, 1)
    if tc == 2: return (4, 6) if t1 == 0 else ((6, 6) if t1 == 1 else (1, 3))
    if tc == 3:
        if t1 == 0: return (3, 6)
        if t1 == 1: return (3, 7)
        if t1 == 2: return (2, 7)
        return (5, 6)
    if t1 == 0: return (2, 6)
    if t1 == 1: return (3, 8)
    if t1 == 2: return (2, 8)
    return (0, 7)


def _cavlc_coeff_token_vlc0(tc: Int, t1: Int) -> Tuple[Int, Int]:
    if tc == 0: return (1, 1)
    if tc == 1: return (5, 6) if t1 == 0 else (1, 2)
    if tc == 2: return (7, 8) if t1 == 0 else ((4, 6) if t1 == 1 else (1, 3))
    if tc == 3: return (7, 9) if t1 == 0 else ((6, 8) if t1 == 1 else ((5, 7) if t1 == 2 else (3, 5)))
    if tc == 4: return (7, 10) if t1 == 0 else ((6, 9) if t1 == 1 else ((5, 8) if t1 == 2 else (3, 6)))
    if tc == 5: return (7, 11) if t1 == 0 else ((6, 10) if t1 == 1 else ((5, 9) if t1 == 2 else (4, 7)))
    if tc == 6: return (15, 13) if t1 == 0 else ((6, 11) if t1 == 1 else ((5, 10) if t1 == 2 else (4, 8)))
    if tc == 7: return (11, 13) if t1 == 0 else ((14, 13) if t1 == 1 else ((5, 11) if t1 == 2 else (4, 9)))
    if tc == 8: return (8, 13) if t1 == 0 else ((10, 13) if t1 == 1 else ((13, 13) if t1 == 2 else (4, 10)))
    if tc == 9: return (15, 14) if t1 == 0 else ((14, 14) if t1 == 1 else ((9, 13) if t1 == 2 else (4, 11)))
    if tc == 10: return (11, 14) if t1 == 0 else ((10, 14) if t1 == 1 else ((13, 14) if t1 == 2 else (12, 13)))
    if tc == 11: return (15, 15) if t1 == 0 else ((14, 15) if t1 == 1 else ((9, 14) if t1 == 2 else (12, 14)))
    if tc == 12: return (11, 15) if t1 == 0 else ((10, 15) if t1 == 1 else ((13, 15) if t1 == 2 else (8, 14)))
    if tc == 13: return (15, 16) if t1 == 0 else ((1, 15) if t1 == 1 else ((9, 15) if t1 == 2 else (12, 15)))
    if tc == 14: return (11, 16) if t1 == 0 else ((14, 16) if t1 == 1 else ((13, 16) if t1 == 2 else (8, 15)))
    if tc == 15: return (7, 16) if t1 == 0 else ((10, 16) if t1 == 1 else ((9, 16) if t1 == 2 else (12, 16)))
    return (4, 16) if t1 == 0 else ((6, 16) if t1 == 1 else ((5, 16) if t1 == 2 else (8, 16)))


def _cavlc_coeff_token_vlc1(tc: Int, t1: Int) -> Tuple[Int, Int]:
    if tc == 0: return (3, 2)
    if tc == 1: return (11, 6) if t1 == 0 else (2, 2)
    if tc == 2: return (7, 6) if t1 == 0 else ((7, 5) if t1 == 1 else (3, 3))
    if tc == 3: return (7, 7) if t1 == 0 else ((10, 6) if t1 == 1 else ((9, 6) if t1 == 2 else (5, 4)))
    if tc == 4: return (7, 8) if t1 == 0 else ((6, 6) if t1 == 1 else ((5, 6) if t1 == 2 else (4, 4)))
    if tc == 5: return (4, 8) if t1 == 0 else ((6, 7) if t1 == 1 else ((5, 7) if t1 == 2 else (6, 5)))
    if tc == 6: return (7, 9) if t1 == 0 else ((6, 8) if t1 == 1 else ((5, 8) if t1 == 2 else (8, 6)))
    if tc == 7: return (15, 11) if t1 == 0 else ((6, 9) if t1 == 1 else ((5, 9) if t1 == 2 else (4, 6)))
    if tc == 8: return (11, 11) if t1 == 0 else ((14, 11) if t1 == 1 else ((13, 11) if t1 == 2 else (4, 7)))
    if tc == 9: return (15, 12) if t1 == 0 else ((10, 11) if t1 == 1 else ((9, 11) if t1 == 2 else (4, 9)))
    if tc == 10: return (11, 12) if t1 == 0 else ((14, 12) if t1 == 1 else ((13, 12) if t1 == 2 else (12, 11)))
    if tc == 11: return (8, 12) if t1 == 0 else ((10, 12) if t1 == 1 else ((9, 12) if t1 == 2 else (8, 11)))
    if tc == 12: return (15, 13) if t1 == 0 else ((14, 13) if t1 == 1 else ((13, 13) if t1 == 2 else (12, 12)))
    if tc == 13: return (11, 13) if t1 == 0 else ((10, 13) if t1 == 1 else ((9, 13) if t1 == 2 else (12, 13)))
    if tc == 14: return (7, 13) if t1 == 0 else ((11, 14) if t1 == 1 else ((6, 13) if t1 == 2 else (8, 13)))
    if tc == 15: return (9, 14) if t1 == 0 else ((8, 14) if t1 == 1 else ((10, 14) if t1 == 2 else (1, 13)))
    return (7, 14) if t1 == 0 else ((6, 14) if t1 == 1 else ((5, 14) if t1 == 2 else (4, 14)))


def _cavlc_coeff_token_vlc2(tc: Int, t1: Int) -> Tuple[Int, Int]:
    if tc == 0: return (15, 4)
    if tc == 1: return (15, 6) if t1 == 0 else (14, 4)
    if tc == 2: return (11, 6) if t1 == 0 else ((15, 5) if t1 == 1 else (13, 4))
    if tc == 3: return (8, 6) if t1 == 0 else ((12, 5) if t1 == 1 else ((14, 5) if t1 == 2 else (12, 4)))
    if tc == 4: return (15, 7) if t1 == 0 else ((10, 5) if t1 == 1 else ((11, 5) if t1 == 2 else (11, 4)))
    if tc == 5: return (11, 7) if t1 == 0 else ((8, 5) if t1 == 1 else ((9, 5) if t1 == 2 else (10, 4)))
    if tc == 6: return (9, 7) if t1 == 0 else ((14, 6) if t1 == 1 else ((13, 6) if t1 == 2 else (9, 4)))
    if tc == 7: return (8, 7) if t1 == 0 else ((10, 6) if t1 == 1 else ((9, 6) if t1 == 2 else (8, 4)))
    if tc == 8: return (15, 8) if t1 == 0 else ((14, 7) if t1 == 1 else ((13, 7) if t1 == 2 else (13, 5)))
    if tc == 9: return (11, 8) if t1 == 0 else ((14, 8) if t1 == 1 else ((10, 7) if t1 == 2 else (12, 6)))
    if tc == 10: return (15, 9) if t1 == 0 else ((10, 8) if t1 == 1 else ((13, 8) if t1 == 2 else (12, 7)))
    if tc == 11: return (11, 9) if t1 == 0 else ((14, 9) if t1 == 1 else ((9, 8) if t1 == 2 else (12, 8)))
    if tc == 12: return (15, 10) if t1 == 0 else ((10, 9) if t1 == 1 else ((13, 9) if t1 == 2 else (8, 8)))
    if tc == 13: return (11, 10) if t1 == 0 else ((14, 10) if t1 == 1 else ((9, 9) if t1 == 2 else (12, 9)))
    if tc == 14: return (7, 10) if t1 == 0 else ((10, 10) if t1 == 1 else ((13, 10) if t1 == 2 else (8, 9)))
    if tc == 15: return (4, 10) if t1 == 0 else ((6, 10) if t1 == 1 else ((9, 10) if t1 == 2 else (12, 10)))
    return (1, 10) if t1 == 0 else ((2, 10) if t1 == 1 else ((5, 10) if t1 == 2 else (8, 10)))


def _cavlc_write_coeff_token(mut bw: _H264BitWriter, n_c: Int, tc: Int, t1: Int):
    if n_c < 0:
        var p = _cavlc_coeff_token_chroma_dc(tc, t1)
        bw.write_bits(p[0], p[1])
    elif n_c >= 8:
        if tc == 0:
            bw.write_bits(3, 6)
        else:
            bw.write_bits(((tc - 1) << 2) | t1, 6)
    elif n_c < 2:
        var p = _cavlc_coeff_token_vlc0(tc, t1)
        bw.write_bits(p[0], p[1])
    elif n_c < 4:
        var p = _cavlc_coeff_token_vlc1(tc, t1)
        bw.write_bits(p[0], p[1])
    else:
        var p = _cavlc_coeff_token_vlc2(tc, t1)
        bw.write_bits(p[0], p[1])


def _cavlc_write_total_zeros_chroma_dc(mut bw: _H264BitWriter, tc: Int, tz: Int):
    if tc == 1:
        if tz == 0: bw.write_bits(1, 1)
        elif tz == 1: bw.write_bits(1, 2)
        elif tz == 2: bw.write_bits(1, 3)
        else: bw.write_bits(0, 3)
    elif tc == 2:
        if tz == 0: bw.write_bits(1, 1)
        elif tz == 1: bw.write_bits(1, 2)
        else: bw.write_bits(0, 2)
    else:
        if tz == 0: bw.write_bits(1, 1)
        else: bw.write_bits(0, 1)


def _cavlc_write_total_zeros_4x4(mut bw: _H264BitWriter, tc: Int, tz: Int):
    var code: Int
    var bits: Int
    if tc == 1:
        if tz == 0: code = 1; bits = 1
        elif tz == 1: code = 3; bits = 3
        elif tz == 2: code = 2; bits = 3
        elif tz == 3: code = 3; bits = 4
        elif tz == 4: code = 2; bits = 4
        elif tz == 5: code = 3; bits = 5
        elif tz == 6: code = 2; bits = 5
        elif tz == 7: code = 3; bits = 6
        elif tz == 8: code = 2; bits = 6
        elif tz == 9: code = 3; bits = 7
        elif tz == 10: code = 2; bits = 7
        elif tz == 11: code = 3; bits = 8
        elif tz == 12: code = 2; bits = 8
        elif tz == 13: code = 3; bits = 9
        elif tz == 14: code = 2; bits = 9
        else: code = 1; bits = 9
    elif tc == 2:
        if tz == 0: code = 7; bits = 3
        elif tz == 1: code = 6; bits = 3
        elif tz == 2: code = 5; bits = 3
        elif tz == 3: code = 4; bits = 3
        elif tz == 4: code = 3; bits = 3
        elif tz == 5: code = 5; bits = 4
        elif tz == 6: code = 4; bits = 4
        elif tz == 7: code = 3; bits = 4
        elif tz == 8: code = 2; bits = 4
        elif tz == 9: code = 3; bits = 5
        elif tz == 10: code = 2; bits = 5
        elif tz == 11: code = 3; bits = 6
        elif tz == 12: code = 2; bits = 6
        elif tz == 13: code = 1; bits = 6
        else: code = 0; bits = 6
    elif tc == 3:
        if tz == 0: code = 5; bits = 4
        elif tz == 1: code = 7; bits = 3
        elif tz == 2: code = 6; bits = 3
        elif tz == 3: code = 5; bits = 3
        elif tz == 4: code = 4; bits = 4
        elif tz == 5: code = 3; bits = 4
        elif tz == 6: code = 4; bits = 3
        elif tz == 7: code = 3; bits = 3
        elif tz == 8: code = 2; bits = 4
        elif tz == 9: code = 3; bits = 5
        elif tz == 10: code = 2; bits = 5
        elif tz == 11: code = 1; bits = 6
        elif tz == 12: code = 1; bits = 5
        else: code = 0; bits = 6
    elif tc == 4:
        if tz == 0: code = 3; bits = 5
        elif tz == 1: code = 7; bits = 3
        elif tz == 2: code = 5; bits = 4
        elif tz == 3: code = 4; bits = 4
        elif tz == 4: code = 6; bits = 3
        elif tz == 5: code = 5; bits = 3
        elif tz == 6: code = 4; bits = 3
        elif tz == 7: code = 3; bits = 4
        elif tz == 8: code = 3; bits = 3
        elif tz == 9: code = 2; bits = 4
        elif tz == 10: code = 2; bits = 5
        elif tz == 11: code = 1; bits = 5
        else: code = 0; bits = 5
    elif tc == 5:
        if tz == 0: code = 5; bits = 4
        elif tz == 1: code = 4; bits = 4
        elif tz == 2: code = 3; bits = 4
        elif tz == 3: code = 7; bits = 3
        elif tz == 4: code = 6; bits = 3
        elif tz == 5: code = 5; bits = 3
        elif tz == 6: code = 4; bits = 3
        elif tz == 7: code = 3; bits = 3
        elif tz == 8: code = 2; bits = 4
        elif tz == 9: code = 1; bits = 5
        elif tz == 10: code = 1; bits = 4
        else: code = 0; bits = 5
    elif tc == 6:
        if tz == 0: code = 1; bits = 6
        elif tz == 1: code = 1; bits = 5
        elif tz == 2: code = 7; bits = 3
        elif tz == 3: code = 6; bits = 3
        elif tz == 4: code = 5; bits = 3
        elif tz == 5: code = 4; bits = 3
        elif tz == 6: code = 3; bits = 3
        elif tz == 7: code = 2; bits = 3
        elif tz == 8: code = 1; bits = 4
        elif tz == 9: code = 1; bits = 3
        else: code = 0; bits = 6
    elif tc == 7:
        if tz == 0: code = 1; bits = 6
        elif tz == 1: code = 1; bits = 5
        elif tz == 2: code = 5; bits = 3
        elif tz == 3: code = 4; bits = 3
        elif tz == 4: code = 3; bits = 3
        elif tz == 5: code = 3; bits = 2
        elif tz == 6: code = 2; bits = 3
        elif tz == 7: code = 1; bits = 4
        elif tz == 8: code = 1; bits = 3
        else: code = 0; bits = 6
    elif tc == 8:
        if tz == 0: code = 1; bits = 6
        elif tz == 1: code = 1; bits = 4
        elif tz == 2: code = 1; bits = 5
        elif tz == 3: code = 3; bits = 3
        elif tz == 4: code = 3; bits = 2
        elif tz == 5: code = 2; bits = 2
        elif tz == 6: code = 2; bits = 3
        elif tz == 7: code = 1; bits = 3
        else: code = 0; bits = 6
    elif tc == 9:
        if tz == 0: code = 1; bits = 6
        elif tz == 1: code = 0; bits = 6
        elif tz == 2: code = 1; bits = 4
        elif tz == 3: code = 3; bits = 2
        elif tz == 4: code = 2; bits = 2
        elif tz == 5: code = 1; bits = 3
        elif tz == 6: code = 1; bits = 2
        else: code = 1; bits = 5
    elif tc == 10:
        if tz == 0: code = 1; bits = 5
        elif tz == 1: code = 0; bits = 5
        elif tz == 2: code = 1; bits = 3
        elif tz == 3: code = 3; bits = 2
        elif tz == 4: code = 2; bits = 2
        elif tz == 5: code = 1; bits = 2
        else: code = 1; bits = 4
    elif tc == 11:
        if tz == 0: code = 0; bits = 4
        elif tz == 1: code = 1; bits = 4
        elif tz == 2: code = 1; bits = 3
        elif tz == 3: code = 2; bits = 3
        elif tz == 4: code = 1; bits = 1
        else: code = 3; bits = 3
    elif tc == 12:
        if tz == 0: code = 0; bits = 4
        elif tz == 1: code = 1; bits = 4
        elif tz == 2: code = 1; bits = 2
        elif tz == 3: code = 1; bits = 1
        else: code = 1; bits = 3
    elif tc == 13:
        if tz == 0: code = 0; bits = 3
        elif tz == 1: code = 1; bits = 3
        elif tz == 2: code = 1; bits = 1
        else: code = 1; bits = 2
    elif tc == 14:
        if tz == 0: code = 0; bits = 2
        elif tz == 1: code = 1; bits = 2
        else: code = 1; bits = 1
    else:
        code = 0 if tz == 0 else 1
        bits = 1
    bw.write_bits(code, bits)


def _cavlc_write_run_before(mut bw: _H264BitWriter, zeros_left: Int, run: Int):
    if zeros_left == 1:
        bw.write_bit(1 if run == 0 else 0)
    elif zeros_left == 2:
        if run == 0: bw.write_bits(1, 1)
        elif run == 1: bw.write_bits(1, 2)
        else: bw.write_bits(0, 2)
    elif zeros_left == 3:
        bw.write_bits(3 - run, 2)
    elif zeros_left == 4:
        if run == 0: bw.write_bits(3, 2)
        elif run == 1: bw.write_bits(2, 2)
        elif run == 2: bw.write_bits(1, 2)
        elif run == 3: bw.write_bits(1, 3)
        else: bw.write_bits(0, 3)
    elif zeros_left == 5:
        if run == 0: bw.write_bits(3, 2)
        elif run == 1: bw.write_bits(2, 2)
        elif run == 2: bw.write_bits(3, 3)
        elif run == 3: bw.write_bits(2, 3)
        elif run == 4: bw.write_bits(1, 3)
        else: bw.write_bits(0, 3)
    elif zeros_left == 6:
        if run == 0: bw.write_bits(3, 2)
        elif run == 1: bw.write_bits(0, 3)
        elif run == 2: bw.write_bits(1, 3)
        elif run == 3: bw.write_bits(3, 3)
        elif run == 4: bw.write_bits(2, 3)
        elif run == 5: bw.write_bits(5, 3)
        else: bw.write_bits(4, 3)
    else:
        if run < 7:
            bw.write_bits(7 - run, 3)
        else:
            bw.write_bits(1, run - 3)


def _cavlc_encode_block(
    mut bw: _H264BitWriter,
    coeffs: Array[Int, 16],
    max_num_coeff: Int,
    n_c: Int,
) -> Int:
    """ISO/IEC 14496-10 Section 9.2 CAVLC residual block encoder. Returns `TotalCoeff`."""
    var nz_vals = Array[Int, 16](fill=0)
    var nz_pos = Array[Int, 16](fill=0)
    var tc = 0
    for i in range(max_num_coeff):
        var v = coeffs[i]
        if v != 0:
            nz_vals[tc] = v
            nz_pos[tc] = i
            tc += 1

    if tc == 0:
        _cavlc_write_coeff_token(bw, n_c, 0, 0)
        return 0

    var t1 = 0
    var idx = tc - 1
    while idx >= 0 and t1 < 3:
        var v = nz_vals[idx]
        if v == 1 or v == -1:
            t1 += 1
            idx -= 1
        else:
            break

    _cavlc_write_coeff_token(bw, n_c, tc, t1)

    # Trailing ones sign flags (reverse scan order: 0 for +1, 1 for -1)
    for k in range(t1):
        var v = nz_vals[tc - 1 - k]
        bw.write_bit(1 if v < 0 else 0)

    # Remaining non-zero levels (reverse scan order)
    var suffix_len = 1 if (tc > 10 and t1 < 3) else 0
    for k in range(t1, tc):
        var v = nz_vals[tc - 1 - k]
        var lc = (2 * v - 2) if v > 0 else (-2 * v - 1)
        if k == t1 and t1 < 3:
            lc -= 2
        if suffix_len == 0:
            if lc < 14:
                bw.write_bits(1, lc + 1)
            elif lc < 30:
                bw.write_bits(1, 15)
                bw.write_bits(lc - 14, 4)
            else:
                bw.write_bits(1, 16)
                bw.write_bits(lc - 30, 12)
        else:
            var prefix = lc >> suffix_len
            if prefix < 15:
                bw.write_bits(1, prefix + 1)
                bw.write_bits(lc & ((1 << suffix_len) - 1), suffix_len)
            else:
                bw.write_bits(1, 16)
                bw.write_bits(lc - (15 << suffix_len), 12)
        var av = -v if v < 0 else v
        if suffix_len == 0:
            suffix_len = 1
        if av > (3 << (suffix_len - 1)) and suffix_len < 6:
            suffix_len += 1

    # total_zeros
    var last_pos = nz_pos[tc - 1]
    var total_zeros = last_pos + 1 - tc
    if tc < max_num_coeff:
        if max_num_coeff == 4:
            _cavlc_write_total_zeros_chroma_dc(bw, tc, total_zeros)
        else:
            _cavlc_write_total_zeros_4x4(bw, tc, total_zeros)

    # run_before (reverse scan order)
    var zeros_left = total_zeros
    for k in range(tc - 1):
        if zeros_left <= 0:
            break
        var cur_p = nz_pos[tc - 1 - k]
        var prev_p = nz_pos[tc - 2 - k]
        var run = cur_p - prev_p - 1
        _cavlc_write_run_before(bw, zeros_left, run)
        zeros_left -= run

    return tc


def _h264_predict_luma16(
    mbx: Int,
    mby: Int,
    pw: Int,
    recon_y: List[UInt8],
    src_y: List[UInt8],
) -> Tuple[Int, Array[Int, 256]]:
    """Evaluates Intra_16x16 DC, Vertical, Horizontal, and Plane prediction from reconstructed neighbors."""
    var x0 = mbx * 16
    var y0 = mby * 16
    var has_top = mby > 0
    var has_left = mbx > 0
    var cand = Array[Int, 256](fill=128)

    # Mode 2: DC (always available)
    var dc = 128
    if has_top and has_left:
        var s = 16
        for i in range(16):
            s += Int(recon_y[(y0 - 1) * pw + x0 + i]) + Int(recon_y[(y0 + i) * pw + x0 - 1])
        dc = s >> 5
    elif has_top:
        var s = 8
        for i in range(16):
            s += Int(recon_y[(y0 - 1) * pw + x0 + i])
        dc = s >> 4
    elif has_left:
        var s = 8
        for i in range(16):
            s += Int(recon_y[(y0 + i) * pw + x0 - 1])
        dc = s >> 4
    var sad = 0
    for r in range(16):
        var row = (y0 + r) * pw + x0
        for c in range(16):
            cand[r * 16 + c] = dc
            var d = Int(src_y[row + c]) - dc
            sad += d if d >= 0 else -d
    var best_sad = sad
    var best_mode = 2
    var best_pred = cand.copy()

    # Mode 0: Vertical (top available)
    if has_top:
        sad = 0
        for r in range(16):
            var row = (y0 + r) * pw + x0
            for c in range(16):
                var pv = Int(recon_y[(y0 - 1) * pw + x0 + c])
                cand[r * 16 + c] = pv
                var d = Int(src_y[row + c]) - pv
                sad += d if d >= 0 else -d
        if sad < best_sad:
            best_sad = sad
            best_mode = 0
            best_pred = cand.copy()

    # Mode 1: Horizontal (left available)
    if has_left:
        sad = 0
        for r in range(16):
            var row = (y0 + r) * pw + x0
            var pv = Int(recon_y[(y0 + r) * pw + x0 - 1])
            for c in range(16):
                cand[r * 16 + c] = pv
                var d = Int(src_y[row + c]) - pv
                sad += d if d >= 0 else -d
        if sad < best_sad:
            best_sad = sad
            best_mode = 1
            best_pred = cand.copy()

    # Mode 3: Plane (top and left available)
    if has_top and has_left:
        var H = 0
        var V = 0
        for x in range(8):
            var t_hi = Int(recon_y[(y0 - 1) * pw + x0 + 8 + x])
            var t_lo = Int(recon_y[(y0 - 1) * pw + x0 + 6 - x]) if x < 7 else Int(recon_y[(y0 - 1) * pw + x0 - 1])
            H += (x + 1) * (t_hi - t_lo)
        for y in range(8):
            var l_hi = Int(recon_y[(y0 + 8 + y) * pw + x0 - 1])
            var l_lo = Int(recon_y[(y0 + 6 - y) * pw + x0 - 1]) if y < 7 else Int(recon_y[(y0 - 1) * pw + x0 - 1])
            V += (y + 1) * (l_hi - l_lo)
        var a_p = 16 * (Int(recon_y[(y0 - 1) * pw + x0 + 15]) + Int(recon_y[(y0 + 15) * pw + x0 - 1]))
        var b_p = (5 * H + 32) >> 6
        var c_p = (5 * V + 32) >> 6
        sad = 0
        for r in range(16):
            var row = (y0 + r) * pw + x0
            for c in range(16):
                var pv = Int(_clip_u8((a_p + b_p * (c - 7) + c_p * (r - 7) + 16) >> 5))
                cand[r * 16 + c] = pv
                var d = Int(src_y[row + c]) - pv
                sad += d if d >= 0 else -d
        if sad < best_sad:
            best_mode = 3
            best_pred = cand.copy()

    return (best_mode, best_pred^)


def _h264_predict_chroma8_mode(
    mode: Int,
    mbx: Int,
    mby: Int,
    cw: Int,
    recon_c: List[UInt8],
) -> Array[Int, 64]:
    """ISO/IEC 14496-10 Section 8.3.4 Intra_Chroma 8x8 prediction (0=DC, 1=Horiz, 2=Vert, 3=Plane)."""
    var x0 = mbx * 8
    var y0 = mby * 8
    var has_top = mby > 0
    var has_left = mbx > 0
    var pred = Array[Int, 64](fill=128)
    if mode == 0:
        var t0 = 0; var t1 = 0; var l0 = 0; var l1 = 0
        if has_top:
            for i in range(4):
                t0 += Int(recon_c[(y0 - 1) * cw + x0 + i])
                t1 += Int(recon_c[(y0 - 1) * cw + x0 + 4 + i])
        if has_left:
            for i in range(4):
                l0 += Int(recon_c[(y0 + i) * cw + x0 - 1])
                l1 += Int(recon_c[(y0 + 4 + i) * cw + x0 - 1])
        var dc00 = ((t0 + l0 + 4) >> 3) if (has_top and has_left) else (((t0 + 2) >> 2) if has_top else (((l0 + 2) >> 2) if has_left else 128))
        var dc10 = ((t1 + 2) >> 2) if has_top else (((l0 + 2) >> 2) if has_left else 128)
        var dc01 = ((l1 + 2) >> 2) if has_left else (((t0 + 2) >> 2) if has_top else 128)
        var dc11 = ((t1 + l1 + 4) >> 3) if (has_top and has_left) else (((l1 + 2) >> 2) if has_left else (((t1 + 2) >> 2) if has_top else 128))
        for r in range(8):
            for c in range(8):
                pred[r * 8 + c] = dc00 if (r < 4 and c < 4) else (dc10 if (r < 4 and c >= 4) else (dc01 if (r >= 4 and c < 4) else dc11))
    elif mode == 1:
        for r in range(8):
            var pv = Int(recon_c[(y0 + r) * cw + x0 - 1])
            for c in range(8):
                pred[r * 8 + c] = pv
    elif mode == 2:
        for r in range(8):
            for c in range(8):
                pred[r * 8 + c] = Int(recon_c[(y0 - 1) * cw + x0 + c])
    else:
        var H = 0; var V = 0
        for x in range(4):
            var t_hi = Int(recon_c[(y0 - 1) * cw + x0 + 4 + x])
            var t_lo = Int(recon_c[(y0 - 1) * cw + x0 + 2 - x]) if x < 3 else Int(recon_c[(y0 - 1) * cw + x0 - 1])
            H += (x + 1) * (t_hi - t_lo)
        for y in range(4):
            var l_hi = Int(recon_c[(y0 + 4 + y) * cw + x0 - 1])
            var l_lo = Int(recon_c[(y0 + 2 - y) * cw + x0 - 1]) if y < 3 else Int(recon_c[(y0 - 1) * cw + x0 - 1])
            V += (y + 1) * (l_hi - l_lo)
        var a_p = 16 * (Int(recon_c[(y0 - 1) * cw + x0 + 7]) + Int(recon_c[(y0 + 7) * cw + x0 - 1]))
        var b_p = (34 * H + 32) >> 6
        var c_p = (34 * V + 32) >> 6
        for r in range(8):
            for c in range(8):
                pred[r * 8 + c] = Int(_clip_u8((a_p + b_p * (c - 3) + c_p * (r - 3) + 16) >> 5))
    return pred^


def _h264_select_chroma_pred(
    mbx: Int,
    mby: Int,
    cw: Int,
    recon_cb: List[UInt8],
    recon_cr: List[UInt8],
    src_cb: List[UInt8],
    src_cr: List[UInt8],
) -> Tuple[Int, Array[Int, 64], Array[Int, 64]]:
    var x0 = mbx * 8
    var y0 = mby * 8
    var best_mode = 0
    var best_sad = 1 << 30
    var best_cb = _h264_predict_chroma8_mode(0, mbx, mby, cw, recon_cb)
    var best_cr = _h264_predict_chroma8_mode(0, mbx, mby, cw, recon_cr)
    for m in range(4):
        if m == 1 and mbx == 0: continue
        if m == 2 and mby == 0: continue
        if m == 3 and (mbx == 0 or mby == 0): continue
        var pcb = _h264_predict_chroma8_mode(m, mbx, mby, cw, recon_cb)
        var pcr = _h264_predict_chroma8_mode(m, mbx, mby, cw, recon_cr)
        var sad = 0
        for r in range(8):
            var row = (y0 + r) * cw + x0
            for c in range(8):
                var d0 = Int(src_cb[row + c]) - pcb[r * 8 + c]
                var d1 = Int(src_cr[row + c]) - pcr[r * 8 + c]
                sad += (d0 if d0 >= 0 else -d0) + (d1 if d1 >= 0 else -d1)
        if sad < best_sad:
            best_sad = sad
            best_mode = m
            best_cb = pcb.copy()
            best_cr = pcr.copy()
    return (best_mode, best_cb^, best_cr^)


def _h264_zz_idx(i: Int) -> Int:
    """ISO/IEC 14496-10 Table 8-13 4x4 zig-zag scan index."""
    if i == 0: return 0
    if i == 1: return 1
    if i == 2: return 4
    if i == 3: return 8
    if i == 4: return 5
    if i == 5: return 2
    if i == 6: return 3
    if i == 7: return 6
    if i == 8: return 9
    if i == 9: return 12
    if i == 10: return 13
    if i == 11: return 10
    if i == 12: return 7
    if i == 13: return 11
    if i == 14: return 14
    return 15


def _h264_luma_blk_xy(bi: Int) -> Tuple[Int, Int]:
    """H.264 8x8 quadrant Z-order for the 16 4x4 luma sub-blocks inside a 16x16 MB."""
    var qx = (bi >> 2) & 1
    var qy = (bi >> 3) & 1
    var sx = bi & 1
    var sy = (bi >> 1) & 1
    return (qx * 2 + sx, qy * 2 + sy)


def _h264_nc_neighbor(
    nnz_grid: List[Int],
    grid_w: Int,
    bx: Int,
    by: Int,
) -> Int:
    var has_l = bx > 0
    var has_t = by > 0
    if has_l and has_t:
        return (nnz_grid[by * grid_w + bx - 1] + nnz_grid[(by - 1) * grid_w + bx] + 1) >> 1
    if has_l:
        return nnz_grid[by * grid_w + bx - 1]
    if has_t:
        return nnz_grid[(by - 1) * grid_w + bx]
    return 0


def _emit_intra16x16_cavlc_macroblock(
    mut bw: _H264BitWriter,
    mbx: Int,
    mby: Int,
    mb_w: Int,
    pw: Int,
    cw: Int,
    qp: Int,
    is_p_slice: Bool,
    src_y: List[UInt8],
    src_cb: List[UInt8],
    src_cr: List[UInt8],
    mut recon_y: List[UInt8],
    mut recon_cb: List[UInt8],
    mut recon_cr: List[UInt8],
    mut nnz_y: List[Int],
    mut nnz_cb: List[Int],
    mut nnz_cr: List[Int],
):
    """Encodes one compressed `I_16x16` macroblock via 4x4 DCT/Hadamard + Quant + CAVLC + closed-loop reconstruction."""
    var y_pred_pair = _h264_predict_luma16(mbx, mby, pw, recon_y, src_y)
    var y_mode = y_pred_pair[0]
    ref y_pred = y_pred_pair[1]

    var c_pred_tup = _h264_select_chroma_pred(mbx, mby, cw, recon_cb, recon_cr, src_cb, src_cr)
    var c_mode = c_pred_tup[0]
    ref cb_pred = c_pred_tup[1]
    ref cr_pred = c_pred_tup[2]

    var qp_c = max(0, min(51, qp))
    var qp_per = qp_c // 6
    var qp_rem = qp_c % 6
    var qbits_ac = 15 + qp_per
    var f_ac = (1 << qbits_ac) // 3
    var qbits_dc = 16 + qp_per
    var f_dc = (1 << qbits_dc) // 3

    var cqp = _h264_chroma_qp(qp_c)
    var cqp_per = cqp // 6
    var cqp_rem = cqp % 6
    var cqbits_ac = 15 + cqp_per
    var cf_ac = (1 << cqbits_ac) // 3
    var cqbits_dc = 16 + cqp_per
    var cf_dc = (1 << cqbits_dc) // 3

    var x0 = mbx * 16
    var y0 = mby * 16

    # 1. Forward 4x4 DCT on all 16 luma sub-blocks -> extract 4x4 DC + quantized AC
    var luma_dc_raw = Array[Int, 16](fill=0)
    var luma_ac_q = List[Array[Int, 16]](capacity=16)
    var has_luma_ac = False

    for bi in range(16):
        var xy = _h264_luma_blk_xy(bi)
        var sx = xy[0]
        var sy = xy[1]
        var res = Array[Int, 16](fill=0)
        for r in range(4):
            var py = y0 + sy * 4 + r
            var px = x0 + sx * 4
            for c in range(4):
                res[r * 4 + c] = Int(src_y[py * pw + px + c]) - y_pred[(sy * 4 + r) * 16 + sx * 4 + c]
        var dct = _h264_fdct4x4(res)
        luma_dc_raw[sy * 4 + sx] = dct[0]
        var qac = Array[Int, 16](fill=0)
        for k in range(1, 16):
            var zi = _h264_zz_idx(k)
            var ql = _h264_quant_coeff(dct[zi], _h264_mf(qp_rem, _h264_pos_type(zi)), qbits_ac, f_ac)
            qac[k - 1] = ql
            if ql != 0:
                has_luma_ac = True
        luma_ac_q.append(qac^)

    # Luma 4x4 Hadamard DC quantization
    var luma_dc_had = _h264_hadamard4x4(luma_dc_raw, True)
    var luma_dc_q = Array[Int, 16](fill=0)
    var luma_dc_zz = Array[Int, 16](fill=0)
    var mf_dc = _h264_mf(qp_rem, 0)
    for k in range(16):
        var zi = _h264_zz_idx(k)
        var ql = _h264_quant_coeff(luma_dc_had[zi], mf_dc, qbits_dc, f_dc)
        luma_dc_q[zi] = ql
        luma_dc_zz[k] = ql

    # 2. Forward 4x4 DCT on Cb (4 blocks) and Cr (4 blocks) -> 2x2 DC Hadamard + quantized AC
    var cx0 = mbx * 8
    var cy0 = mby * 8
    var cb_dc_raw = Array[Int, 4](fill=0)
    var cr_dc_raw = Array[Int, 4](fill=0)
    var cb_ac_q = List[Array[Int, 16]](capacity=4)
    var cr_ac_q = List[Array[Int, 16]](capacity=4)
    var has_chroma_ac = False

    for ci in range(4):
        var sx = ci & 1
        var sy = ci >> 1
        var res_cb = Array[Int, 16](fill=0)
        var res_cr = Array[Int, 16](fill=0)
        for r in range(4):
            var py = cy0 + sy * 4 + r
            var px = cx0 + sx * 4
            for c in range(4):
                res_cb[r * 4 + c] = Int(src_cb[py * cw + px + c]) - cb_pred[(sy * 4 + r) * 8 + sx * 4 + c]
                res_cr[r * 4 + c] = Int(src_cr[py * cw + px + c]) - cr_pred[(sy * 4 + r) * 8 + sx * 4 + c]
        var dcb = _h264_fdct4x4(res_cb)
        var dcr = _h264_fdct4x4(res_cr)
        cb_dc_raw[ci] = dcb[0]
        cr_dc_raw[ci] = dcr[0]
        var qcb = Array[Int, 16](fill=0)
        var qcr = Array[Int, 16](fill=0)
        for k in range(1, 16):
            var zi = _h264_zz_idx(k)
            var mfa = _h264_mf(cqp_rem, _h264_pos_type(zi))
            var lb = _h264_quant_coeff(dcb[zi], mfa, cqbits_ac, cf_ac)
            var lr = _h264_quant_coeff(dcr[zi], mfa, cqbits_ac, cf_ac)
            qcb[k - 1] = lb
            qcr[k - 1] = lr
            if lb != 0 or lr != 0:
                has_chroma_ac = True
        cb_ac_q.append(qcb^)
        cr_ac_q.append(qcr^)

    var cb_dc_had = _h264_hadamard2x2(cb_dc_raw)
    var cr_dc_had = _h264_hadamard2x2(cr_dc_raw)
    var cb_dc_q = Array[Int, 16](fill=0)
    var cr_dc_q = Array[Int, 16](fill=0)
    var cmf_dc = _h264_mf(cqp_rem, 0)
    var has_chroma_dc = False
    for k in range(4):
        var lb = _h264_quant_coeff(cb_dc_had[k], cmf_dc, cqbits_dc, cf_dc)
        var lr = _h264_quant_coeff(cr_dc_had[k], cmf_dc, cqbits_dc, cf_dc)
        cb_dc_q[k] = lb
        cr_dc_q[k] = lr
        if lb != 0 or lr != 0:
            has_chroma_dc = True

    var cbp_chroma = 2 if has_chroma_ac else (1 if has_chroma_dc else 0)
    var cbp_luma = 15 if has_luma_ac else 0
    var i_mb_type = 1 + y_mode + 4 * cbp_chroma + (12 if cbp_luma != 0 else 0)
    bw.write_ue(i_mb_type + (5 if is_p_slice else 0))
    bw.write_ue(c_mode)   # intra_chroma_pred_mode
    bw.write_se(0)        # mb_qp_delta

    # 3. CAVLC bit emission
    var y_grid_w = mb_w * 4
    var c_grid_w = mb_w * 2
    var dc_nc = _h264_nc_neighbor(nnz_y, y_grid_w, mbx * 4, mby * 4)
    _ = _cavlc_encode_block(bw, luma_dc_zz, 16, dc_nc)

    if cbp_luma != 0:
        for bi in range(16):
            var xy = _h264_luma_blk_xy(bi)
            var gx = mbx * 4 + xy[0]
            var gy = mby * 4 + xy[1]
            var nc = _h264_nc_neighbor(nnz_y, y_grid_w, gx, gy)
            nnz_y[gy * y_grid_w + gx] = _cavlc_encode_block(bw, luma_ac_q[bi], 15, nc)
    else:
        for sy in range(4):
            for sx in range(4):
                nnz_y[(mby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 0

    if cbp_chroma >= 1:
        _ = _cavlc_encode_block(bw, cb_dc_q, 4, -1)
        _ = _cavlc_encode_block(bw, cr_dc_q, 4, -1)
    if cbp_chroma == 2:
        for ci in range(4):
            var gx = mbx * 2 + (ci & 1)
            var gy = mby * 2 + (ci >> 1)
            var nc = _h264_nc_neighbor(nnz_cb, c_grid_w, gx, gy)
            nnz_cb[gy * c_grid_w + gx] = _cavlc_encode_block(bw, cb_ac_q[ci], 15, nc)
        for ci in range(4):
            var gx = mbx * 2 + (ci & 1)
            var gy = mby * 2 + (ci >> 1)
            var nc = _h264_nc_neighbor(nnz_cr, c_grid_w, gx, gy)
            nnz_cr[gy * c_grid_w + gx] = _cavlc_encode_block(bw, cr_ac_q[ci], 15, nc)
    else:
        for sy in range(2):
            for sx in range(2):
                nnz_cb[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
                nnz_cr[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0

    # 4. Closed-loop inverse quant + inverse Hadamard + inverse 4x4 DCT reconstruction
    # ISO/IEC 14496-10 Section 8.5.10: LevelScale4x4 = V * 16
    var luma_dc_inv = _h264_hadamard4x4(luma_dc_q, False)
    var v_dc_ls = _h264_vscale(qp_rem, 0) * 16
    var luma_dc_deq = Array[Int, 16](fill=0)
    for k in range(16):
        if qp_per >= 6:
            luma_dc_deq[k] = (luma_dc_inv[k] * v_dc_ls) << (qp_per - 6)
        else:
            luma_dc_deq[k] = (luma_dc_inv[k] * v_dc_ls + (1 << (5 - qp_per))) >> (6 - qp_per)

    for bi in range(16):
        var xy = _h264_luma_blk_xy(bi)
        var sx = xy[0]
        var sy = xy[1]
        var deq = Array[Int, 16](fill=0)
        deq[0] = luma_dc_deq[sy * 4 + sx]
        if cbp_luma != 0:
            for k in range(1, 16):
                var zi = _h264_zz_idx(k)
                var ql = luma_ac_q[bi][k - 1]
                if ql != 0:
                    deq[zi] = (ql * _h264_vscale(qp_rem, _h264_pos_type(zi))) << qp_per
        var rec_res = _h264_idct4x4(deq)
        for r in range(4):
            var py = y0 + sy * 4 + r
            var px = x0 + sx * 4
            for c in range(4):
                recon_y[py * pw + px + c] = _clip_u8(y_pred[(sy * 4 + r) * 16 + sx * 4 + c] + rec_res[r * 4 + c])

    var cb_dc_4 = Array[Int, 4](fill=0)
    var cr_dc_4 = Array[Int, 4](fill=0)
    for k in range(4):
        cb_dc_4[k] = cb_dc_q[k]
        cr_dc_4[k] = cr_dc_q[k]
    var cb_dc_inv = _h264_hadamard2x2(cb_dc_4)
    var cr_dc_inv = _h264_hadamard2x2(cr_dc_4)
    var cv_dc_ls = _h264_vscale(cqp_rem, 0) * 16
    for ci in range(4):
        var sx = ci & 1
        var sy = ci >> 1
        var dcb = Array[Int, 16](fill=0)
        var dcr = Array[Int, 16](fill=0)
        dcb[0] = ((cb_dc_inv[ci] * cv_dc_ls) << cqp_per) >> 5
        dcr[0] = ((cr_dc_inv[ci] * cv_dc_ls) << cqp_per) >> 5
        if cbp_chroma == 2:
            for k in range(1, 16):
                var zi = _h264_zz_idx(k)
                var vs = _h264_vscale(cqp_rem, _h264_pos_type(zi))
                if cb_ac_q[ci][k - 1] != 0:
                    dcb[zi] = (cb_ac_q[ci][k - 1] * vs) << cqp_per
                if cr_ac_q[ci][k - 1] != 0:
                    dcr[zi] = (cr_ac_q[ci][k - 1] * vs) << cqp_per
        var rcb = _h264_idct4x4(dcb)
        var rcr = _h264_idct4x4(dcr)
        for r in range(4):
            var py = cy0 + sy * 4 + r
            var px = cx0 + sx * 4
            for c in range(4):
                recon_cb[py * cw + px + c] = _clip_u8(cb_pred[(sy * 4 + r) * 8 + sx * 4 + c] + rcb[r * 4 + c])
                recon_cr[py * cw + px + c] = _clip_u8(cr_pred[(sy * 4 + r) * 8 + sx * 4 + c] + rcr[r * 4 + c])


def _encode_h264_sei_encoder_info(width: Int, height: Int, qp: Int) -> List[UInt8]:
    """Emits ISO/IEC 14496-10 SEI `user_data_unregistered` (NAL type 6, payloadType=5) encoder header."""
    var msg = (
        "Flint H.264/AVC Constrained Baseline CAVLC 4x4-DCT/Hadamard Intra4x4+Intra16x16+P_L0_16x16+HalfPelWiener+PSkip+Deblock "
        + String(width) + "x" + String(height) + " QP=" + String(qp) + " BT.709"
    )
    var mb = msg.as_bytes()
    var payload_len = 16 + len(mb)
    var bw = _H264BitWriter(payload_len + 16)
    bw.write_bits(5, 8)  # payloadType = user_data_unregistered
    var rem = payload_len
    while rem >= 255:
        bw.write_bits(255, 8)
        rem -= 255
    bw.write_bits(rem, 8)
    # 16-byte fixed UUID for Flint AVC encoder
    var uuid: Array[UInt8, 16] = [
        0x46, 0x4C, 0x4E, 0x54, 0x41, 0x56, 0x43, 0x31,
        0x14, 0x49, 0x61, 0x00, 0x20, 0x26, 0x05, 0x01,
    ]
    for i in range(16):
        bw.write_bits(Int(uuid[i]), 8)
    for i in range(len(mb)):
        bw.write_bits(Int(mb[i]), 8)
    bw.finish_rbsp()
    return bw.to_nalu(UInt8(0x06))


def _h264_intra_cbp_to_codenum(cbp: Int) -> Int:
    """ISO/IEC 14496-10 Table 9-4 `me(v)` mapping from Intra `coded_block_pattern` (0..47) to `codeNum`."""
    var intra_cbp_table: Array[Int, 48] = [
        47, 31, 15, 0, 23, 27, 29, 30,
        7, 11, 13, 14, 39, 43, 45, 46,
        16, 3, 5, 10, 12, 19, 21, 26,
        28, 35, 37, 42, 44, 1, 2, 4,
        8, 17, 18, 20, 24, 6, 9, 22,
        25, 32, 33, 34, 36, 40, 38, 41,
    ]
    for code_num in range(48):
        if intra_cbp_table[code_num] == cbp:
            return code_num
    return 0


def _h264_i4x4_predict_block(
    mode: Int,
    t: Array[Int, 8],
    l: Array[Int, 4],
    tl: Int,
    avail_t: Bool,
    avail_l: Bool,
) -> Array[Int, 16]:
    """ISO/IEC 14496-10 Section 8.3.1.2 `Intra_4x4` directional 4x4 luma predictor (modes 0..8)."""
    var p = Array[Int, 16](fill=128)
    if mode == 0:  # Vertical
        for r in range(4):
            for c in range(4):
                p[r * 4 + c] = t[c]
    elif mode == 1:  # Horizontal
        for r in range(4):
            for c in range(4):
                p[r * 4 + c] = l[r]
    elif mode == 2:  # DC
        var dc = 128
        if avail_t and avail_l:
            dc = (t[0] + t[1] + t[2] + t[3] + l[0] + l[1] + l[2] + l[3] + 4) >> 3
        elif avail_t:
            dc = (t[0] + t[1] + t[2] + t[3] + 2) >> 2
        elif avail_l:
            dc = (l[0] + l[1] + l[2] + l[3] + 2) >> 2
        for i in range(16):
            p[i] = dc
    elif mode == 3:  # Diagonal Down-Left
        for r in range(4):
            for c in range(4):
                var s = r + c
                if s == 6:
                    p[r * 4 + c] = (t[6] + 3 * t[7] + 2) >> 2
                else:
                    p[r * 4 + c] = (t[s] + 2 * t[s + 1] + t[s + 2] + 2) >> 2
    elif mode == 4:  # Diagonal Down-Right
        var b: Array[Int, 9] = [l[3], l[2], l[1], l[0], tl, t[0], t[1], t[2], t[3]]
        for r in range(4):
            for c in range(4):
                var idx = 4 + c - r
                p[r * 4 + c] = (b[idx - 1] + 2 * b[idx] + b[idx + 1] + 2) >> 2
    elif mode == 5:  # Vertical-Right
        var b: Array[Int, 9] = [l[3], l[2], l[1], l[0], tl, t[0], t[1], t[2], t[3]]
        for r in range(4):
            for c in range(4):
                var z = 2 * c - r
                if z == 0 or z == 2 or z == 4 or z == 6:
                    var k = 4 + c - (r >> 1)
                    p[r * 4 + c] = (b[k - 1] + b[k] + 1) >> 1
                elif z == 1 or z == 3 or z == 5:
                    var k = 4 + c - (r >> 1)
                    p[r * 4 + c] = (b[k - 2] + 2 * b[k - 1] + b[k] + 2) >> 2
                elif z == -1:
                    p[r * 4 + c] = (l[0] + 2 * tl + t[0] + 2) >> 2
                else:
                    var k = 4 - (r - 1) + 2 * c
                    p[r * 4 + c] = (b[k] + 2 * b[k + 1] + b[k + 2] + 2) >> 2
    elif mode == 6:  # Horizontal-Down
        var b: Array[Int, 9] = [l[3], l[2], l[1], l[0], tl, t[0], t[1], t[2], t[3]]
        for r in range(4):
            for c in range(4):
                var z = 2 * r - c
                if z == 0 or z == 2 or z == 4 or z == 6:
                    var k = 4 - r + (c >> 1)
                    p[r * 4 + c] = (b[k] + b[k + 1] + 1) >> 1
                elif z == 1 or z == 3 or z == 5:
                    var k = 4 - r + (c >> 1)
                    p[r * 4 + c] = (b[k - 1] + 2 * b[k] + b[k + 1] + 2) >> 2
                elif z == -1:
                    p[r * 4 + c] = (l[0] + 2 * tl + t[0] + 2) >> 2
                else:
                    var k = 4 + c - 1 - 2 * r
                    p[r * 4 + c] = (b[k - 1] + 2 * b[k] + b[k + 1] + 2) >> 2
    elif mode == 7:  # Vertical-Left
        for r in range(4):
            for c in range(4):
                var idx = c + (r >> 1)
                if (r & 1) == 0:
                    p[r * 4 + c] = (t[idx] + t[idx + 1] + 1) >> 1
                else:
                    p[r * 4 + c] = (t[idx] + 2 * t[idx + 1] + t[idx + 2] + 2) >> 2
    else:  # Mode 8: Horizontal-Up
        for r in range(4):
            for c in range(4):
                var z = c + 2 * r
                if z == 0 or z == 2 or z == 4:
                    var k = r + (c >> 1)
                    p[r * 4 + c] = (l[k] + l[k + 1] + 1) >> 1
                elif z == 1 or z == 3:
                    var k = r + (c >> 1)
                    p[r * 4 + c] = (l[k] + 2 * l[k + 1] + l[k + 2] + 2) >> 2
                elif z == 5:
                    p[r * 4 + c] = (l[2] + 3 * l[3] + 2) >> 2
                else:
                    p[r * 4 + c] = l[3]
    return p^


def _h264_i4x4_sad(
    y_plane: List[UInt8],
    pw: Int,
    bx: Int,
    by: Int,
    pred: Array[Int, 16],
) -> Int:
    var s = 0
    for r in range(4):
        var row = (by + r) * pw + bx
        for c in range(4):
            var d = Int(y_plane[row + c]) - pred[r * 4 + c]
            s += d if d >= 0 else -d
    return s


def _h264_estimate_i16x16_best_sad(
    y_plane: List[UInt8],
    recon_y: List[UInt8],
    pw: Int,
    mbx: Int,
    mby: Int,
) -> Int:
    """Fast Intra_16x16 best-mode SAD across DC/V/H/Plane for `I_4x4` vs `I_16x16` mode selection."""
    var x0 = mbx * 16
    var y0 = mby * 16
    var p = _h264_predict_luma16(mbx, mby, pw, recon_y, y_plane)
    var sad = 0
    for r in range(16):
        var row = (y0 + r) * pw + x0
        for c in range(16):
            var d = Int(y_plane[row + c]) - p[1][r * 16 + c]
            sad += d if d >= 0 else -d
    return sad


def _h264_estimate_i4x4_mb_cost(
    y_plane: List[UInt8],
    recon_y: List[UInt8],
    pw: Int,
    mbx: Int,
    mby: Int,
    mb_w: Int,
    qp_c: Int,
) -> Int:
    """Estimates `I_4x4` aggregate SAD + signaling overhead across the 16 4x4 luma blocks."""
    var x0 = mbx * 16
    var y0 = mby * 16
    var total_sad = 0
    for bi in range(16):
        var xy = _h264_luma_blk_xy(bi)
        var sx = xy[0]
        var sy = xy[1]
        var bx = x0 + sx * 4
        var by = y0 + sy * 4
        var avail_t = by > 0
        var avail_l = bx > 0
        var avail_tr = avail_t and ((sy == 0 and (sx < 3 or mbx + 1 < mb_w)) or (sy > 0 and sx < 3 and bi != 3 and bi != 11))
        var t = Array[Int, 8](fill=128)
        var l = Array[Int, 4](fill=128)
        var tl = 128
        if avail_t:
            for k in range(4):
                t[k] = Int(recon_y[(by - 1) * pw + bx + k]) if sy == 0 else Int(y_plane[(by - 1) * pw + bx + k])
            for k in range(4):
                if avail_tr:
                    t[4 + k] = Int(recon_y[(by - 1) * pw + bx + 4 + k]) if sy == 0 else Int(y_plane[(by - 1) * pw + bx + 4 + k])
                else:
                    t[4 + k] = t[3]
        if avail_l:
            for k in range(4):
                l[k] = Int(recon_y[(by + k) * pw + bx - 1]) if sx == 0 else Int(y_plane[(by + k) * pw + bx - 1])
        if avail_t and avail_l:
            tl = Int(recon_y[(by - 1) * pw + bx - 1]) if (sx == 0 or sy == 0) else Int(y_plane[(by - 1) * pw + bx - 1])
        var best_b = 1 << 30
        for m in range(9):
            if (m == 0 or m == 3 or m == 7) and not avail_t:
                continue
            if (m == 1 or m == 8) and not avail_l:
                continue
            if (m == 4 or m == 5 or m == 6) and not (avail_t and avail_l):
                continue
            var pred = _h264_i4x4_predict_block(m, t, l, tl, avail_t, avail_l)
            var s = _h264_i4x4_sad(y_plane, pw, bx, by, pred)
            if s < best_b:
                best_b = s
        total_sad += best_b
    var lam = max(1, (qp_c - 8) // 2) if qp_c > 10 else 1
    return total_sad + lam * 48


def _emit_intra4x4_cavlc_macroblock(
    mut bw: _H264BitWriter,
    mbx: Int,
    mby: Int,
    mb_w: Int,
    pw: Int,
    cw: Int,
    qp_c: Int,
    is_p_slice: Bool,
    y_plane: List[UInt8],
    cb_plane: List[UInt8],
    cr_plane: List[UInt8],
    mut recon_y: List[UInt8],
    mut recon_cb: List[UInt8],
    mut recon_cr: List[UInt8],
    mut nnz_y: List[Int],
    mut nnz_cb: List[Int],
    mut nnz_cr: List[Int],
    mut intra4x4_modes: List[Int],
):
    """Emits a compliant ISO/IEC 14496-10 `I_4x4` (`mb_type=0` in I-slice, `5` in P-slice) macroblock
    with closed-loop 9-mode 4x4 directional prediction, `most_probable_mode` coding, Intra CBP, and CAVLC."""
    var x0 = mbx * 16
    var y0 = mby * 16
    var cx0 = mbx * 8
    var cy0 = mby * 8
    var y_grid_w = mb_w * 4
    var c_grid_w = mb_w * 2

    var qp_per = qp_c // 6
    var qp_rem = qp_c % 6
    var qbits = 15 + qp_per
    var f_intra = (1 << qbits) // 3

    var cqp = _h264_chroma_qp(qp_c)
    var cqp_per = cqp // 6
    var cqp_rem = cqp % 6
    var cqbits = 15 + cqp_per
    var cf_intra = (1 << cqbits) // 3
    var cqbits_dc = cqbits + 1
    var cf_dc = (1 << cqbits_dc) // 3
    var lam = max(1, (qp_c - 10) // 2) if qp_c > 12 else 1

    # 1. Closed-loop 4x4 prediction, forward DCT/quant, and immediate IDCT reconstruction per 4x4 block
    var chosen_modes = Array[Int, 16](fill=2)
    var mpm_modes = Array[Int, 16](fill=2)
    var luma_q = List[Array[Int, 16]](capacity=16)
    var cbp_luma = 0

    for bi in range(16):
        var xy = _h264_luma_blk_xy(bi)
        var sx = xy[0]
        var sy = xy[1]
        var gx = mbx * 4 + sx
        var gy = mby * 4 + sy
        var bx = x0 + sx * 4
        var by = y0 + sy * 4

        var avail_t = by > 0
        var avail_l = bx > 0
        var avail_tr = avail_t and ((sy == 0 and (sx < 3 or mbx + 1 < mb_w)) or (sy > 0 and sx < 3 and bi != 3 and bi != 11))

        var mpm = 2
        if avail_l and avail_t:
            var ma = intra4x4_modes[gy * y_grid_w + (gx - 1)]
            var mb_m = intra4x4_modes[(gy - 1) * y_grid_w + gx]
            if ma >= 0 and mb_m >= 0:
                mpm = min(ma, mb_m)
        mpm_modes[bi] = mpm

        var t = Array[Int, 8](fill=128)
        var l = Array[Int, 4](fill=128)
        var tl = 128
        if avail_t:
            for k in range(4):
                t[k] = Int(recon_y[(by - 1) * pw + bx + k])
            for k in range(4):
                t[4 + k] = Int(recon_y[(by - 1) * pw + bx + 4 + k]) if avail_tr else t[3]
        if avail_l:
            for k in range(4):
                l[k] = Int(recon_y[(by + k) * pw + bx - 1])
        if avail_t and avail_l:
            tl = Int(recon_y[(by - 1) * pw + bx - 1])

        var best_mode = 2
        var best_cost = 1 << 30
        var best_pred = _h264_i4x4_predict_block(2, t, l, tl, avail_t, avail_l)
        for m in range(9):
            if (m == 0 or m == 3 or m == 7) and not avail_t:
                continue
            if (m == 1 or m == 8) and not avail_l:
                continue
            if (m == 4 or m == 5 or m == 6) and not (avail_t and avail_l):
                continue
            var pred = _h264_i4x4_predict_block(m, t, l, tl, avail_t, avail_l)
            var sad = _h264_i4x4_sad(y_plane, pw, bx, by, pred)
            var cost = sad + lam * (1 if m == mpm else 4)
            if cost < best_cost:
                best_cost = cost
                best_mode = m
                best_pred = pred^

        chosen_modes[bi] = best_mode
        intra4x4_modes[gy * y_grid_w + gx] = best_mode

        var res4 = Array[Int, 16](fill=0)
        for r in range(4):
            var row = (by + r) * pw + bx
            for c in range(4):
                res4[r * 4 + c] = Int(y_plane[row + c]) - best_pred[r * 4 + c]
        var dct = _h264_fdct4x4(res4)
        var zz_q = Array[Int, 16](fill=0)
        var deq = Array[Int, 16](fill=0)
        var blk_nz = False
        for k in range(16):
            var zi = _h264_zz_idx(k)
            var pt = _h264_pos_type(zi)
            var lvl = _h264_quant_coeff(dct[zi], _h264_mf(qp_rem, pt), qbits, f_intra)
            zz_q[k] = lvl
            if lvl != 0:
                blk_nz = True
                deq[zi] = (lvl * _h264_vscale(qp_rem, pt)) << qp_per
        if blk_nz:
            cbp_luma |= (1 << (bi >> 2))
            var rec_res = _h264_idct4x4(deq)
            for r in range(4):
                var row = (by + r) * pw + bx
                for c in range(4):
                    recon_y[row + c] = _clip_u8(best_pred[r * 4 + c] + rec_res[r * 4 + c])
        else:
            for r in range(4):
                var row = (by + r) * pw + bx
                for c in range(4):
                    recon_y[row + c] = _clip_u8(best_pred[r * 4 + c])
        luma_q.append(zz_q^)

    # 2. Chroma 8x8 prediction, transform, quantization, and reconstruction
    var c_mode = 0
    var best_c_sad = 1 << 30
    var cb_pred = _h264_predict_chroma8_mode(0, mbx, mby, cw, recon_cb)
    var cr_pred = _h264_predict_chroma8_mode(0, mbx, mby, cw, recon_cr)
    for m in range(3):
        if m == 1 and mbx == 0:
            continue
        if m == 2 and mby == 0:
            continue
        var p_cb = _h264_predict_chroma8_mode(m, mbx, mby, cw, recon_cb)
        var p_cr = _h264_predict_chroma8_mode(m, mbx, mby, cw, recon_cr)
        var csad = 0
        for r in range(8):
            for c in range(8):
                var db = Int(cb_plane[(cy0 + r) * cw + cx0 + c]) - p_cb[r * 8 + c]
                var dr = Int(cr_plane[(cy0 + r) * cw + cx0 + c]) - p_cr[r * 8 + c]
                csad += (db if db >= 0 else -db) + (dr if dr >= 0 else -dr)
        if csad < best_c_sad:
            best_c_sad = csad
            c_mode = m
            cb_pred = p_cb^
            cr_pred = p_cr^

    var cb_dc = Array[Int, 4](fill=0)
    var cr_dc = Array[Int, 4](fill=0)
    var cb_ac_q = List[Array[Int, 16]](capacity=4)
    var cr_ac_q = List[Array[Int, 16]](capacity=4)
    var has_chroma_ac = False
    for ci in range(4):
        var sx = ci & 1
        var sy = ci >> 1
        var rcb = Array[Int, 16](fill=0)
        var rcr = Array[Int, 16](fill=0)
        for r in range(4):
            var py = cy0 + sy * 4 + r
            var px = cx0 + sx * 4
            for c in range(4):
                rcb[r * 4 + c] = Int(cb_plane[py * cw + px + c]) - cb_pred[(sy * 4 + r) * 8 + sx * 4 + c]
                rcr[r * 4 + c] = Int(cr_plane[py * cw + px + c]) - cr_pred[(sy * 4 + r) * 8 + sx * 4 + c]
        var dcb = _h264_fdct4x4(rcb)
        var dcr = _h264_fdct4x4(rcr)
        cb_dc[ci] = dcb[0]
        cr_dc[ci] = dcr[0]
        var qcb = Array[Int, 16](fill=0)
        var qcr = Array[Int, 16](fill=0)
        for k in range(1, 16):
            var zi = _h264_zz_idx(k)
            var mf = _h264_mf(cqp_rem, _h264_pos_type(zi))
            var lb = _h264_quant_coeff(dcb[zi], mf, cqbits, cf_intra)
            var lr = _h264_quant_coeff(dcr[zi], mf, cqbits, cf_intra)
            qcb[k - 1] = lb
            qcr[k - 1] = lr
            if lb != 0 or lr != 0:
                has_chroma_ac = True
        cb_ac_q.append(qcb^)
        cr_ac_q.append(qcr^)

    var cb_dc_had = _h264_hadamard2x2(cb_dc)
    var cr_dc_had = _h264_hadamard2x2(cr_dc)
    var cb_dc_q = Array[Int, 16](fill=0)
    var cr_dc_q = Array[Int, 16](fill=0)
    var cmf_dc = _h264_mf(cqp_rem, 0)
    var has_chroma_dc = False
    for k in range(4):
        var lb = _h264_quant_coeff(cb_dc_had[k], cmf_dc, cqbits_dc, cf_dc)
        var lr = _h264_quant_coeff(cr_dc_had[k], cmf_dc, cqbits_dc, cf_dc)
        cb_dc_q[k] = lb
        cr_dc_q[k] = lr
        if lb != 0 or lr != 0:
            has_chroma_dc = True

    var cbp_chroma = 2 if has_chroma_ac else (1 if has_chroma_dc else 0)
    var cbp = cbp_luma | (cbp_chroma << 4)

    # 3. Emit I_4x4 header + 16 4x4 mode flags + chroma mode + Intra CBP + CAVLC residuals
    bw.write_ue(5 if is_p_slice else 0)  # mb_type = I_4x4
    for bi in range(16):
        var cm = chosen_modes[bi]
        var mpm = mpm_modes[bi]
        if cm == mpm:
            bw.write_bit(1)
        else:
            bw.write_bit(0)
            bw.write_bits(cm if cm < mpm else cm - 1, 3)
    bw.write_ue(c_mode)
    bw.write_ue(_h264_intra_cbp_to_codenum(cbp))

    if cbp != 0:
        bw.write_se(0)  # mb_qp_delta
        for bi in range(16):
            var i8x8 = bi >> 2
            var xy = _h264_luma_blk_xy(bi)
            var gx = mbx * 4 + xy[0]
            var gy = mby * 4 + xy[1]
            if (cbp_luma & (1 << i8x8)) != 0:
                var nc = _h264_nc_neighbor(nnz_y, y_grid_w, gx, gy)
                nnz_y[gy * y_grid_w + gx] = _cavlc_encode_block(bw, luma_q[bi], 16, nc)
            else:
                nnz_y[gy * y_grid_w + gx] = 0
        if cbp_chroma >= 1:
            _ = _cavlc_encode_block(bw, cb_dc_q, 4, -1)
            _ = _cavlc_encode_block(bw, cr_dc_q, 4, -1)
        if cbp_chroma == 2:
            for ci in range(4):
                var gx = mbx * 2 + (ci & 1)
                var gy = mby * 2 + (ci >> 1)
                var nc = _h264_nc_neighbor(nnz_cb, c_grid_w, gx, gy)
                nnz_cb[gy * c_grid_w + gx] = _cavlc_encode_block(bw, cb_ac_q[ci], 15, nc)
            for ci in range(4):
                var gx = mbx * 2 + (ci & 1)
                var gy = mby * 2 + (ci >> 1)
                var nc = _h264_nc_neighbor(nnz_cr, c_grid_w, gx, gy)
                nnz_cr[gy * c_grid_w + gx] = _cavlc_encode_block(bw, cr_ac_q[ci], 15, nc)
        else:
            for sy in range(2):
                for sx in range(2):
                    nnz_cb[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
                    nnz_cr[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
    else:
        for sy in range(4):
            for sx in range(4):
                nnz_y[(mby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 0
        for sy in range(2):
            for sx in range(2):
                nnz_cb[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
                nnz_cr[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0

    # 4. Chroma closed-loop reconstruction
    var cb_dc_4 = Array[Int, 4](fill=0)
    var cr_dc_4 = Array[Int, 4](fill=0)
    for k in range(4):
        cb_dc_4[k] = cb_dc_q[k]
        cr_dc_4[k] = cr_dc_q[k]
    var cb_dc_inv = _h264_hadamard2x2(cb_dc_4)
    var cr_dc_inv = _h264_hadamard2x2(cr_dc_4)
    var cv_dc_ls = _h264_vscale(cqp_rem, 0) * 16
    for ci in range(4):
        var sx = ci & 1
        var sy = ci >> 1
        var dcb = Array[Int, 16](fill=0)
        var dcr = Array[Int, 16](fill=0)
        dcb[0] = ((cb_dc_inv[ci] * cv_dc_ls) << cqp_per) >> 5
        dcr[0] = ((cr_dc_inv[ci] * cv_dc_ls) << cqp_per) >> 5
        if cbp_chroma == 2:
            for k in range(1, 16):
                var zi = _h264_zz_idx(k)
                var vs = _h264_vscale(cqp_rem, _h264_pos_type(zi))
                if cb_ac_q[ci][k - 1] != 0:
                    dcb[zi] = (cb_ac_q[ci][k - 1] * vs) << cqp_per
                if cr_ac_q[ci][k - 1] != 0:
                    dcr[zi] = (cr_ac_q[ci][k - 1] * vs) << cqp_per
        var rcb = _h264_idct4x4(dcb)
        var rcr = _h264_idct4x4(dcr)
        for r in range(4):
            var py = cy0 + sy * 4 + r
            var px = cx0 + sx * 4
            for c in range(4):
                recon_cb[py * cw + px + c] = _clip_u8(cb_pred[(sy * 4 + r) * 8 + sx * 4 + c] + rcb[r * 4 + c])
                recon_cr[py * cw + px + c] = _clip_u8(cr_pred[(sy * 4 + r) * 8 + sx * 4 + c] + rcr[r * 4 + c])


def _h264_inter_cbp_to_codenum(cbp: Int) -> Int:
    """ISO/IEC 14496-10 Table 9-4 `me(v)` mapping from Inter `coded_block_pattern` (0..47) to `codeNum`."""
    var inter_cbp_table: Array[Int, 48] = [
        0, 16, 1, 2, 4, 8, 32, 3,
        5, 10, 12, 15, 47, 7, 11, 13,
        14, 6, 9, 31, 35, 37, 42, 44,
        33, 34, 36, 40, 39, 43, 45, 46,
        17, 18, 20, 24, 19, 21, 26, 28,
        23, 27, 29, 30, 22, 25, 38, 41,
    ]
    for code_num in range(48):
        if inter_cbp_table[code_num] == cbp:
            return code_num
    return 0


@always_inline
def _h264_median3(a: Int, b: Int, c: Int) -> Int:
    return max(min(a, b), min(max(a, b), c))


def _h264_predict_mv_16x16(
    mbx: Int,
    mby: Int,
    mb_w: Int,
    mv_x: List[Int],
    mv_y: List[Int],
    ref_idx: List[Int],
) -> Tuple[Int, Int]:
    """ISO/IEC 14496-10 Section 8.4.1.3.1 median motion vector predictor `(mvp_x, mvp_y)` in quarter-pel units."""
    var avail_a = mbx > 0
    var avail_b = mby > 0
    var avail_c = mby > 0 and (mbx + 1 < mb_w)
    var avail_d = mbx > 0 and mby > 0

    var idx_a = mby * mb_w + (mbx - 1) if avail_a else -1
    var idx_b = (mby - 1) * mb_w + mbx if avail_b else -1
    var idx_c = (mby - 1) * mb_w + (mbx + 1) if avail_c else ((mby - 1) * mb_w + (mbx - 1) if avail_d else -1)
    var has_c = avail_c or avail_d

    if (not avail_b) and (not has_c):
        if avail_a and ref_idx[idx_a] == 0:
            return (mv_x[idx_a], mv_y[idx_a])
        return (0, 0)

    var ra = ref_idx[idx_a] if avail_a else -1
    var rb = ref_idx[idx_b] if avail_b else -1
    var rc = ref_idx[idx_c] if has_c else -1
    var ax = mv_x[idx_a] if ra == 0 else 0
    var ay = mv_y[idx_a] if ra == 0 else 0
    var bx = mv_x[idx_b] if rb == 0 else 0
    var by = mv_y[idx_b] if rb == 0 else 0
    var cx = mv_x[idx_c] if rc == 0 else 0
    var cy = mv_y[idx_c] if rc == 0 else 0

    var match_cnt = (1 if ra == 0 else 0) + (1 if rb == 0 else 0) + (1 if rc == 0 else 0)
    if match_cnt == 1:
        if ra == 0:
            return (ax, ay)
        if rb == 0:
            return (bx, by)
        return (cx, cy)
    return (_h264_median3(ax, bx, cx), _h264_median3(ay, by, cy))


def _h264_skip_mv_16x16(
    mbx: Int,
    mby: Int,
    mb_w: Int,
    mv_x: List[Int],
    mv_y: List[Int],
    ref_idx: List[Int],
) -> Tuple[Int, Int]:
    """ISO/IEC 14496-10 Section 8.4.1.1 `P_Skip` motion vector derivation (quarter-pel units)."""
    if mbx <= 0 or mby <= 0:
        return (0, 0)
    var idx_a = mby * mb_w + (mbx - 1)
    var idx_b = (mby - 1) * mb_w + mbx
    if (ref_idx[idx_a] == 0 and mv_x[idx_a] == 0 and mv_y[idx_a] == 0) or (
        ref_idx[idx_b] == 0 and mv_x[idx_b] == 0 and mv_y[idx_b] == 0
    ):
        return (0, 0)
    return _h264_predict_mv_16x16(mbx, mby, mb_w, mv_x, mv_y, ref_idx)


@always_inline
def _h264_mv_cost_bits(dx: Int, dy: Int) -> Int:
    """Approximate Exp-Golomb `se(v)` bit cost for `(mvd_x, mvd_y)`."""
    var ax = dx if dx >= 0 else -dx
    var ay = dy if dy >= 0 else -dy
    var c = 2
    var vx = ax * 2
    while vx > 0:
        c += 2
        vx >>= 1
    var vy = ay * 2
    while vy > 0:
        c += 2
        vy >>= 1
    return c


def _h264_sad_16x16_ref(
    y_plane: List[UInt8],
    ref_y: List[UInt8],
    pw: Int,
    ph: Int,
    x0: Int,
    y0: Int,
    dx: Int,
    dy: Int,
) -> Int:
    """Computes 16x16 luma SAD against `ref_y` shifted by integer-pel `(dx, dy)` using SIMD16 (#070)."""
    var y_ptr = y_plane.unsafe_ptr()
    var r_ptr = ref_y.unsafe_ptr()
    var rx0 = x0 + dx
    var acc = SIMD[DType.int32, 16](0)
    if rx0 >= 0 and rx0 + 16 <= pw and x0 >= 0 and x0 + 16 <= pw:
        for r in range(16):
            var sy = max(0, min(ph - 1, y0 + dy + r))
            var cv = y_ptr.unsafe_load[width=16]((y0 + r) * pw + x0).cast[DType.int16]()
            var rv = r_ptr.unsafe_load[width=16](sy * pw + rx0).cast[DType.int16]()
            var diff = cv - rv
            var adiff = abs(diff)
            acc += adiff.cast[DType.int32]()
        keep(y_plane)
        keep(ref_y)
        return Int(acc.reduce_add())
    for r in range(16):
        var sy = max(0, min(ph - 1, y0 + dy + r))
        var cur_row = (y0 + r) * pw + x0
        var ref_row = sy * pw
        var cv = y_ptr.unsafe_load[width=16](cur_row).cast[DType.int16]()
        var rv = SIMD[DType.int16, 16](0)
        comptime for c in range(16):
            var sx = max(0, min(pw - 1, rx0 + c))
            rv[c] = Int16(ref_y[ref_row + sx])
        var diff = cv - rv
        var adiff = abs(diff)
        acc += adiff.cast[DType.int32]()
    keep(y_plane)
    keep(ref_y)
    return Int(acc.reduce_add())


@always_inline
def _h264_ref_px(ref_y: List[UInt8], pw: Int, ph: Int, x: Int, y: Int) -> Int:
    var cx = max(0, min(pw - 1, x))
    var cy = max(0, min(ph - 1, y))
    return Int(ref_y[cy * pw + cx])


@always_inline
def _h264_wiener6_h_raw(ref_y: List[UInt8], pw: Int, ph: Int, x: Int, y: Int) -> Int:
    """ISO/IEC 14496-10 Section 8.4.2.2.1 6-tap Wiener `[1, -5, 20, 20, -5, 1]` horizontal unrounded sum."""
    return (
        _h264_ref_px(ref_y, pw, ph, x - 2, y)
        - 5 * _h264_ref_px(ref_y, pw, ph, x - 1, y)
        + 20 * _h264_ref_px(ref_y, pw, ph, x, y)
        + 20 * _h264_ref_px(ref_y, pw, ph, x + 1, y)
        - 5 * _h264_ref_px(ref_y, pw, ph, x + 2, y)
        + _h264_ref_px(ref_y, pw, ph, x + 3, y)
    )


@always_inline
def _h264_wiener6_v_raw(ref_y: List[UInt8], pw: Int, ph: Int, x: Int, y: Int) -> Int:
    """ISO/IEC 14496-10 Section 8.4.2.2.1 6-tap Wiener `[1, -5, 20, 20, -5, 1]` vertical unrounded sum."""
    return (
        _h264_ref_px(ref_y, pw, ph, x, y - 2)
        - 5 * _h264_ref_px(ref_y, pw, ph, x, y - 1)
        + 20 * _h264_ref_px(ref_y, pw, ph, x, y)
        + 20 * _h264_ref_px(ref_y, pw, ph, x, y + 1)
        - 5 * _h264_ref_px(ref_y, pw, ph, x, y + 2)
        + _h264_ref_px(ref_y, pw, ph, x, y + 3)
    )


@always_inline
def _h264_wiener_clip(v: Int) -> Int:
    return 0 if v < 0 else (255 if v > 255 else v)


@always_inline
def _h264_load_ref_row16(ref_y: List[UInt8], pw: Int, ph: Int, x_start: Int, y: Int) -> SIMD[DType.int32, 16]:
    var cy = max(0, min(ph - 1, y))
    var row_off = cy * pw
    if x_start >= 0 and x_start + 16 <= pw:
        var v = ref_y.unsafe_ptr().unsafe_load[width=16](row_off + x_start).cast[DType.int32]()
        keep(ref_y)
        return v
    var out = SIMD[DType.int32, 16](0)
    comptime for c in range(16):
        var cx = max(0, min(pw - 1, x_start + c))
        out[c] = Int32(ref_y[row_off + cx])
    return out


@always_inline
def _h264_wiener6_h_row16(ref_y: List[UInt8], pw: Int, ph: Int, x_start: Int, y: Int) -> SIMD[DType.int32, 16]:
    var v0 = _h264_load_ref_row16(ref_y, pw, ph, x_start - 2, y)
    var v1 = _h264_load_ref_row16(ref_y, pw, ph, x_start - 1, y)
    var v2 = _h264_load_ref_row16(ref_y, pw, ph, x_start, y)
    var v3 = _h264_load_ref_row16(ref_y, pw, ph, x_start + 1, y)
    var v4 = _h264_load_ref_row16(ref_y, pw, ph, x_start + 2, y)
    var v5 = _h264_load_ref_row16(ref_y, pw, ph, x_start + 3, y)
    return v0 - v1 * Int32(5) + v2 * Int32(20) + v3 * Int32(20) - v4 * Int32(5) + v5


@always_inline
def _h264_wiener6_v_row16(ref_y: List[UInt8], pw: Int, ph: Int, x_start: Int, y: Int) -> SIMD[DType.int32, 16]:
    var v0 = _h264_load_ref_row16(ref_y, pw, ph, x_start, y - 2)
    var v1 = _h264_load_ref_row16(ref_y, pw, ph, x_start, y - 1)
    var v2 = _h264_load_ref_row16(ref_y, pw, ph, x_start, y)
    var v3 = _h264_load_ref_row16(ref_y, pw, ph, x_start, y + 1)
    var v4 = _h264_load_ref_row16(ref_y, pw, ph, x_start, y + 2)
    var v5 = _h264_load_ref_row16(ref_y, pw, ph, x_start, y + 3)
    return v0 - v1 * Int32(5) + v2 * Int32(20) + v3 * Int32(20) - v4 * Int32(5) + v5


def _h264_mc_luma_16x16(
    ref_y: List[UInt8],
    pw: Int,
    ph: Int,
    x0: Int,
    y0: Int,
    mvx_qpel: Int,
    mvy_qpel: Int,
) -> Array[Int, 256]:
    """ISO/IEC 14496-10 Section 8.4.2.2.1 16x16 luma motion compensation with SIMD16 6-tap Wiener
    `[1, -5, 20, 20, -5, 1]` half-pel interpolation & exact quarter-pel bilinear refinement (#070)."""
    var pred = Array[Int, 256](fill=128)
    var ix = mvx_qpel >> 2
    var iy = mvy_qpel >> 2
    var fx = mvx_qpel & 3
    var fy = mvy_qpel & 3
    var bx = x0 + ix
    var lo0 = SIMD[DType.int32, 16](0)
    var hi255 = SIMD[DType.int32, 16](255)

    if fx == 0 and fy == 0:
        for r in range(16):
            var v = _h264_load_ref_row16(ref_y, pw, ph, bx, y0 + iy + r)
            var base = r * 16
            comptime for c in range(16):
                pred[base + c] = Int(v[c])
        return pred^

    if fy == 0 and fx == 2:
        for r in range(16):
            var hv = ((_h264_wiener6_h_row16(ref_y, pw, ph, bx, y0 + iy + r) + Int32(16)) >> Int32(5)).clamp(lo0, hi255)
            var base = r * 16
            comptime for c in range(16):
                pred[base + c] = Int(hv[c])
        return pred^

    if fx == 0 and fy == 2:
        for r in range(16):
            var vv = ((_h264_wiener6_v_row16(ref_y, pw, ph, bx, y0 + iy + r) + Int32(16)) >> Int32(5)).clamp(lo0, hi255)
            var base = r * 16
            comptime for c in range(16):
                pred[base + c] = Int(vv[c])
        return pred^

    if fx == 2 and fy == 2:
        # Exact Section 8.4.2.2.1 two-stage unrounded 6-tap H -> 6-tap V -> (j1 + 512) >> 10 in SIMD16
        var tmp = Array[SIMD[DType.int32, 16], 21](fill=SIMD[DType.int32, 16](0))
        for tr in range(21):
            tmp[tr] = _h264_wiener6_h_row16(ref_y, pw, ph, bx, y0 + iy + tr - 2)
        for r in range(16):
            var j1 = (
                tmp[r]
                - tmp[r + 1] * Int32(5)
                + tmp[r + 2] * Int32(20)
                + tmp[r + 3] * Int32(20)
                - tmp[r + 4] * Int32(5)
                + tmp[r + 5]
            )
            var pv = ((j1 + Int32(512)) >> Int32(10)).clamp(lo0, hi255)
            var base = r * 16
            comptime for c in range(16):
                pred[base + c] = Int(pv[c])
        return pred^

    # General quarter-pel fallback vectorized in SIMD16
    for r in range(16):
        var sy = y0 + iy + r
        var pv: SIMD[DType.int32, 16]
        if fy == 0:
            var h_vec = ((_h264_wiener6_h_row16(ref_y, pw, ph, bx, sy) + Int32(16)) >> Int32(5)).clamp(lo0, hi255)
            var g = _h264_load_ref_row16(ref_y, pw, ph, bx + (1 if fx == 3 else 0), sy)
            pv = (g + h_vec + Int32(1)) >> Int32(1)
        elif fx == 0:
            var v_vec = ((_h264_wiener6_v_row16(ref_y, pw, ph, bx, sy) + Int32(16)) >> Int32(5)).clamp(lo0, hi255)
            var g = _h264_load_ref_row16(ref_y, pw, ph, bx, sy + (1 if fy == 3 else 0))
            pv = (g + v_vec + Int32(1)) >> Int32(1)
        else:
            var h2 = ((_h264_wiener6_h_row16(ref_y, pw, ph, bx, sy + (1 if fy >= 2 else 0)) + Int32(16)) >> Int32(5)).clamp(lo0, hi255)
            var v2 = ((_h264_wiener6_v_row16(ref_y, pw, ph, bx + (1 if fx >= 2 else 0), sy) + Int32(16)) >> Int32(5)).clamp(lo0, hi255)
            pv = (h2 + v2 + Int32(1)) >> Int32(1)
        var base = r * 16
        comptime for c in range(16):
            pred[base + c] = Int(pv[c])
    return pred^


def _h264_sad_16x16_pred(
    y_plane: List[UInt8],
    pw: Int,
    x0: Int,
    y0: Int,
    pred: Array[Int, 256],
) -> Int:
    var sad = 0
    for r in range(16):
        var cur_row = (y0 + r) * pw + x0
        for c in range(16):
            var d = Int(y_plane[cur_row + c]) - pred[r * 16 + c]
            sad += d if d >= 0 else -d
    return sad


def _h264_mc_chroma_8x8(
    ref_c: List[UInt8],
    cw: Int,
    ch: Int,
    cx0: Int,
    cy0: Int,
    mvx_qpel: Int,
    mvy_qpel: Int,
) -> Array[Int, 64]:
    """ISO/IEC 14496-10 Section 8.4.2.2.2 1/8-pel chroma bilinear interpolation for 4:2:0 8x8 block."""
    var pred = Array[Int, 64](fill=128)
    # In 4:2:0, quarter-pel luma MV equals 1/8-pel chroma MV directly
    var ix = mvx_qpel >> 3
    var iy = mvy_qpel >> 3
    var fx = mvx_qpel & 7
    var fy = mvy_qpel & 7
    var w00 = (8 - fx) * (8 - fy)
    var w10 = fx * (8 - fy)
    var w01 = (8 - fx) * fy
    var w11 = fx * fy
    for r in range(8):
        var y_a = max(0, min(ch - 1, cy0 + iy + r))
        var y_b = max(0, min(ch - 1, cy0 + iy + r + 1))
        for c in range(8):
            var x_a = max(0, min(cw - 1, cx0 + ix + c))
            var x_b = max(0, min(cw - 1, cx0 + ix + c + 1))
            var p00 = Int(ref_c[y_a * cw + x_a])
            var p10 = Int(ref_c[y_a * cw + x_b])
            var p01 = Int(ref_c[y_b * cw + x_a])
            var p11 = Int(ref_c[y_b * cw + x_b])
            pred[r * 8 + c] = (w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11 + 32) >> 6
    return pred^


def _h264_diamond_me_16x16(
    y_plane: List[UInt8],
    ref_y: List[UInt8],
    pw: Int,
    ph: Int,
    x0: Int,
    y0: Int,
    mvp_x: Int,
    mvp_y: Int,
    qp_c: Int,
    search_range: Int = 16,
) -> Tuple[Int, Int, Int]:
    """Diamond integer-pel motion estimation (LDSP + SDSP) returning `(best_dx, best_dy, best_sad)`."""
    var lam = max(1, (qp_c - 10) // 2) if qp_c > 12 else 1
    var sr = max(2, min(24, search_range))

    var best_dx = 0
    var best_dy = 0
    var best_sad = _h264_sad_16x16_ref(y_plane, ref_y, pw, ph, x0, y0, 0, 0)
    var best_cost = best_sad + lam * _h264_mv_cost_bits(-mvp_x, -mvp_y)

    # Also test rounded MV predictor as starting candidate
    var pdx = max(-sr, min(sr, (mvp_x + (2 if mvp_x >= 0 else -2)) // 4))
    var pdy = max(-sr, min(sr, (mvp_y + (2 if mvp_y >= 0 else -2)) // 4))
    if pdx != 0 or pdy != 0:
        var psad = _h264_sad_16x16_ref(y_plane, ref_y, pw, ph, x0, y0, pdx, pdy)
        var pcost = psad + lam * _h264_mv_cost_bits(pdx * 4 - mvp_x, pdy * 4 - mvp_y)
        if pcost < best_cost:
            best_dx = pdx
            best_dy = pdy
            best_sad = psad
            best_cost = pcost

    # Large Diamond Search Pattern (LDSP): 8 neighbors at Manhattan distance 2
    var ldsp_dx: Array[Int, 8] = [-2, 2, 0, 0, -1, 1, -1, 1]
    var ldsp_dy: Array[Int, 8] = [0, 0, -2, 2, -1, -1, 1, 1]
    for _ in range(8):
        var cx = best_dx
        var cy = best_dy
        var improved = False
        for k in range(8):
            var nx = cx + ldsp_dx[k]
            var ny = cy + ldsp_dy[k]
            if nx < -sr or nx > sr or ny < -sr or ny > sr:
                continue
            var s = _h264_sad_16x16_ref(y_plane, ref_y, pw, ph, x0, y0, nx, ny)
            var cost = s + lam * _h264_mv_cost_bits(nx * 4 - mvp_x, ny * 4 - mvp_y)
            if cost < best_cost:
                best_dx = nx
                best_dy = ny
                best_sad = s
                best_cost = cost
                improved = True
        if not improved:
            break

    # Small Diamond Search Pattern (SDSP): 4 neighbors at distance 1
    var sdsp_dx: Array[Int, 4] = [-1, 1, 0, 0]
    var sdsp_dy: Array[Int, 4] = [0, 0, -1, 1]
    var scx = best_dx
    var scy = best_dy
    for k in range(4):
        var nx = scx + sdsp_dx[k]
        var ny = scy + sdsp_dy[k]
        if nx < -sr or nx > sr or ny < -sr or ny > sr:
            continue
        var s = _h264_sad_16x16_ref(y_plane, ref_y, pw, ph, x0, y0, nx, ny)
        var cost = s + lam * _h264_mv_cost_bits(nx * 4 - mvp_x, ny * 4 - mvp_y)
        if cost < best_cost:
            best_dx = nx
            best_dy = ny
            best_sad = s
            best_cost = cost

    # Half-pel 6-tap Wiener refinement around best integer-pel MV (8 half-pel neighbors at +-2 qpel)
    var best_qvx = best_dx * 4
    var best_qvy = best_dy * 4
    var hp_dx: Array[Int, 8] = [-2, 0, 2, -2, 2, -2, 0, 2]
    var hp_dy: Array[Int, 8] = [-2, -2, -2, 0, 0, 2, 2, 2]
    var base_qvx = best_qvx
    var base_qvy = best_qvy
    for k in range(8):
        var qvx = base_qvx + hp_dx[k]
        var qvy = base_qvy + hp_dy[k]
        var hp_pred = _h264_mc_luma_16x16(ref_y, pw, ph, x0, y0, qvx, qvy)
        var hp_sad = _h264_sad_16x16_pred(y_plane, pw, x0, y0, hp_pred)
        var hp_cost = hp_sad + lam * _h264_mv_cost_bits(qvx - mvp_x, qvy - mvp_y)
        if hp_cost < best_cost:
            best_qvx = qvx
            best_qvy = qvy
            best_sad = hp_sad
            best_cost = hp_cost

    return (best_qvx, best_qvy, best_sad)


def _emit_p_l0_16x16_cavlc_macroblock(
    mut bw: _H264BitWriter,
    mbx: Int,
    mby: Int,
    mb_w: Int,
    pw: Int,
    ph: Int,
    cw: Int,
    ch: Int,
    qp_c: Int,
    mvx_qpel: Int,
    mvy_qpel: Int,
    mvp_x: Int,
    mvp_y: Int,
    y_plane: List[UInt8],
    cb_plane: List[UInt8],
    cr_plane: List[UInt8],
    ref_y: List[UInt8],
    ref_cb: List[UInt8],
    ref_cr: List[UInt8],
    mut recon_y: List[UInt8],
    mut recon_cb: List[UInt8],
    mut recon_cr: List[UInt8],
    mut nnz_y: List[Int],
    mut nnz_cb: List[Int],
    mut nnz_cr: List[Int],
    ref_y_offset: Int = 0,
):
    """Emits a compliant `P_L0_16x16` (`mb_type=0`) macroblock with `mvd_l0` and 4x4 CAVLC inter residuals."""
    var x0 = mbx * 16
    var y0 = mby * 16
    var cx0 = mbx * 8
    var cy0 = mby * 8
    var ref_y0 = y0 + ref_y_offset
    var ref_cy0 = cy0 + (ref_y_offset >> 1)

    var y_pred = _h264_mc_luma_16x16(ref_y, pw, ph, x0, ref_y0, mvx_qpel, mvy_qpel)
    var cb_pred = _h264_mc_chroma_8x8(ref_cb, cw, ch, cx0, ref_cy0, mvx_qpel, mvy_qpel)
    var cr_pred = _h264_mc_chroma_8x8(ref_cr, cw, ch, cx0, ref_cy0, mvx_qpel, mvy_qpel)

    var qp_per = qp_c // 6
    var qp_rem = qp_c % 6
    var qbits = 15 + qp_per
    var f_inter = (1 << qbits) // 6  # ISO/IEC 14496-10 Inter deadzone rounding

    var cqp = _h264_chroma_qp(qp_c)
    var cqp_per = cqp // 6
    var cqp_rem = cqp % 6
    var cqbits = 15 + cqp_per
    var cf_inter = (1 << cqbits) // 6
    var cqbits_dc = cqbits + 1
    var cf_dc = (1 << cqbits_dc) // 6

    # 1. Forward 4x4 DCT & Inter quantization for all 16 luma 4x4 blocks (grouped into 4 8x8 CBP bits)
    var luma_q = List[Array[Int, 16]](capacity=16)
    var cbp_luma = 0
    for bi in range(16):
        var xy = _h264_luma_blk_xy(bi)
        var sx = xy[0]
        var sy = xy[1]
        var res4 = Array[Int, 16](fill=0)
        for r in range(4):
            var py = y0 + sy * 4 + r
            var px = x0 + sx * 4
            for c in range(4):
                res4[r * 4 + c] = Int(y_plane[py * pw + px + c]) - y_pred[(sy * 4 + r) * 16 + sx * 4 + c]
        var dct = _h264_fdct4x4(res4)
        var zz_q = Array[Int, 16](fill=0)
        var blk_nz = False
        for k in range(16):
            var zi = _h264_zz_idx(k)
            var mf = _h264_mf(qp_rem, _h264_pos_type(zi))
            var lvl = _h264_quant_coeff(dct[zi], mf, qbits, f_inter)
            zz_q[k] = lvl
            if lvl != 0:
                blk_nz = True
        if blk_nz:
            var i8x8 = bi >> 2
            cbp_luma |= (1 << i8x8)
        luma_q.append(zz_q^)

    # 2. Forward 4x4 DCT + 2x2 DC Hadamard for chroma Cb & Cr
    var cb_dc = Array[Int, 4](fill=0)
    var cr_dc = Array[Int, 4](fill=0)
    var cb_ac_q = List[Array[Int, 16]](capacity=4)
    var cr_ac_q = List[Array[Int, 16]](capacity=4)
    var has_chroma_ac = False
    for ci in range(4):
        var sx = ci & 1
        var sy = ci >> 1
        var rcb = Array[Int, 16](fill=0)
        var rcr = Array[Int, 16](fill=0)
        for r in range(4):
            var py = cy0 + sy * 4 + r
            var px = cx0 + sx * 4
            for c in range(4):
                rcb[r * 4 + c] = Int(cb_plane[py * cw + px + c]) - cb_pred[(sy * 4 + r) * 8 + sx * 4 + c]
                rcr[r * 4 + c] = Int(cr_plane[py * cw + px + c]) - cr_pred[(sy * 4 + r) * 8 + sx * 4 + c]
        var dcb = _h264_fdct4x4(rcb)
        var dcr = _h264_fdct4x4(rcr)
        cb_dc[ci] = dcb[0]
        cr_dc[ci] = dcr[0]
        var qcb = Array[Int, 16](fill=0)
        var qcr = Array[Int, 16](fill=0)
        for k in range(1, 16):
            var zi = _h264_zz_idx(k)
            var mf = _h264_mf(cqp_rem, _h264_pos_type(zi))
            var lb = _h264_quant_coeff(dcb[zi], mf, cqbits, cf_inter)
            var lr = _h264_quant_coeff(dcr[zi], mf, cqbits, cf_inter)
            qcb[k - 1] = lb
            qcr[k - 1] = lr
            if lb != 0 or lr != 0:
                has_chroma_ac = True
        cb_ac_q.append(qcb^)
        cr_ac_q.append(qcr^)

    var cb_dc_had = _h264_hadamard2x2(cb_dc)
    var cr_dc_had = _h264_hadamard2x2(cr_dc)
    var cb_dc_q = Array[Int, 16](fill=0)
    var cr_dc_q = Array[Int, 16](fill=0)
    var cmf_dc = _h264_mf(cqp_rem, 0)
    var has_chroma_dc = False
    for k in range(4):
        var lb = _h264_quant_coeff(cb_dc_had[k], cmf_dc, cqbits_dc, cf_dc)
        var lr = _h264_quant_coeff(cr_dc_had[k], cmf_dc, cqbits_dc, cf_dc)
        cb_dc_q[k] = lb
        cr_dc_q[k] = lr
        if lb != 0 or lr != 0:
            has_chroma_dc = True

    var cbp_chroma = 2 if has_chroma_ac else (1 if has_chroma_dc else 0)
    var cbp = cbp_luma | (cbp_chroma << 4)

    # 3. Emit P_L0_16x16 header + mvd_l0 + mapped Inter CBP + optional mb_qp_delta + CAVLC residuals
    bw.write_ue(0)                      # mb_type = 0 (P_L0_16x16)
    bw.write_se(mvx_qpel - mvp_x)       # mvd_l0[0][0][0]
    bw.write_se(mvy_qpel - mvp_y)       # mvd_l0[0][0][1]
    bw.write_ue(_h264_inter_cbp_to_codenum(cbp))

    var y_grid_w = mb_w * 4
    var c_grid_w = mb_w * 2
    if cbp != 0:
        bw.write_se(0)  # mb_qp_delta (only present when cbp != 0)
        for bi in range(16):
            var i8x8 = bi >> 2
            var xy = _h264_luma_blk_xy(bi)
            var gx = mbx * 4 + xy[0]
            var gy = mby * 4 + xy[1]
            if (cbp_luma & (1 << i8x8)) != 0:
                var nc = _h264_nc_neighbor(nnz_y, y_grid_w, gx, gy)
                nnz_y[gy * y_grid_w + gx] = _cavlc_encode_block(bw, luma_q[bi], 16, nc)
            else:
                nnz_y[gy * y_grid_w + gx] = 0
        if cbp_chroma >= 1:
            _ = _cavlc_encode_block(bw, cb_dc_q, 4, -1)
            _ = _cavlc_encode_block(bw, cr_dc_q, 4, -1)
        if cbp_chroma == 2:
            for ci in range(4):
                var gx = mbx * 2 + (ci & 1)
                var gy = mby * 2 + (ci >> 1)
                var nc = _h264_nc_neighbor(nnz_cb, c_grid_w, gx, gy)
                nnz_cb[gy * c_grid_w + gx] = _cavlc_encode_block(bw, cb_ac_q[ci], 15, nc)
            for ci in range(4):
                var gx = mbx * 2 + (ci & 1)
                var gy = mby * 2 + (ci >> 1)
                var nc = _h264_nc_neighbor(nnz_cr, c_grid_w, gx, gy)
                nnz_cr[gy * c_grid_w + gx] = _cavlc_encode_block(bw, cr_ac_q[ci], 15, nc)
        else:
            for sy in range(2):
                for sx in range(2):
                    nnz_cb[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
                    nnz_cr[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
    else:
        for sy in range(4):
            for sx in range(4):
                nnz_y[(mby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 0
        for sy in range(2):
            for sx in range(2):
                nnz_cb[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
                nnz_cr[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0

    # 4. Closed-loop Inter inverse quant + inverse 4x4 DCT reconstruction
    for bi in range(16):
        var xy = _h264_luma_blk_xy(bi)
        var sx = xy[0]
        var sy = xy[1]
        var i8x8 = bi >> 2
        if (cbp_luma & (1 << i8x8)) != 0:
            var deq = Array[Int, 16](fill=0)
            for k in range(16):
                var ql = luma_q[bi][k]
                if ql != 0:
                    var zi = _h264_zz_idx(k)
                    deq[zi] = (ql * _h264_vscale(qp_rem, _h264_pos_type(zi))) << qp_per
            var rec_res = _h264_idct4x4(deq)
            for r in range(4):
                var py = y0 + sy * 4 + r
                var px = x0 + sx * 4
                for c in range(4):
                    recon_y[py * pw + px + c] = _clip_u8(y_pred[(sy * 4 + r) * 16 + sx * 4 + c] + rec_res[r * 4 + c])
        else:
            for r in range(4):
                var py = y0 + sy * 4 + r
                var px = x0 + sx * 4
                for c in range(4):
                    recon_y[py * pw + px + c] = UInt8(y_pred[(sy * 4 + r) * 16 + sx * 4 + c])

    if cbp_chroma > 0:
        var cb_dc_4 = Array[Int, 4](fill=0)
        var cr_dc_4 = Array[Int, 4](fill=0)
        for k in range(4):
            cb_dc_4[k] = cb_dc_q[k]
            cr_dc_4[k] = cr_dc_q[k]
        var cb_dc_inv = _h264_hadamard2x2(cb_dc_4)
        var cr_dc_inv = _h264_hadamard2x2(cr_dc_4)
        var cv_dc_ls = _h264_vscale(cqp_rem, 0) * 16
        for ci in range(4):
            var sx = ci & 1
            var sy = ci >> 1
            var dcb = Array[Int, 16](fill=0)
            var dcr = Array[Int, 16](fill=0)
            dcb[0] = ((cb_dc_inv[ci] * cv_dc_ls) << cqp_per) >> 5
            dcr[0] = ((cr_dc_inv[ci] * cv_dc_ls) << cqp_per) >> 5
            if cbp_chroma == 2:
                for k in range(1, 16):
                    var zi = _h264_zz_idx(k)
                    var vs = _h264_vscale(cqp_rem, _h264_pos_type(zi))
                    if cb_ac_q[ci][k - 1] != 0:
                        dcb[zi] = (cb_ac_q[ci][k - 1] * vs) << cqp_per
                    if cr_ac_q[ci][k - 1] != 0:
                        dcr[zi] = (cr_ac_q[ci][k - 1] * vs) << cqp_per
            var rcb = _h264_idct4x4(dcb)
            var rcr = _h264_idct4x4(dcr)
            for r in range(4):
                var py = cy0 + sy * 4 + r
                var px = cx0 + sx * 4
                for c in range(4):
                    recon_cb[py * cw + px + c] = _clip_u8(cb_pred[(sy * 4 + r) * 8 + sx * 4 + c] + rcb[r * 4 + c])
                    recon_cr[py * cw + px + c] = _clip_u8(cr_pred[(sy * 4 + r) * 8 + sx * 4 + c] + rcr[r * 4 + c])
    else:
        for r in range(8):
            var py = cy0 + r
            for c in range(8):
                recon_cb[py * cw + cx0 + c] = UInt8(cb_pred[r * 8 + c])
                recon_cr[py * cw + cx0 + c] = UInt8(cr_pred[r * 8 + c])


def _h264_deblock_luma_edge(
    mut plane: List[UInt8],
    base: Int,
    step: Int,
    bS: Int,
    alpha: Int,
    beta: Int,
    tc0: Int,
):
    """ISO/IEC 14496-10 Section 8.7.2.2/8.7.2.3/8.7.2.4 1D luma edge filter (`p3..p0 | q0..q3`)."""
    var p0 = Int(plane[base - step])
    var p1 = Int(plane[base - 2 * step])
    var p2 = Int(plane[base - 3 * step])
    var q0 = Int(plane[base])
    var q1 = Int(plane[base + step])
    var q2 = Int(plane[base + 2 * step])
    var ad0 = p0 - q0 if p0 >= q0 else q0 - p0
    var adp = p1 - p0 if p1 >= p0 else p0 - p1
    var adq = q1 - q0 if q1 >= q0 else q0 - q1
    if ad0 >= alpha or adp >= beta or adq >= beta:
        return
    var ap = (p2 - p0 if p2 >= p0 else p0 - p2) < beta
    var aq = (q2 - q0 if q2 >= q0 else q0 - q2) < beta
    if bS == 4:
        var p3 = Int(plane[base - 4 * step])
        var q3 = Int(plane[base + 3 * step])
        var small_gap = ad0 < ((alpha >> 2) + 2)
        if ap and small_gap:
            plane[base - step] = _clip_u8((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3)
            plane[base - 2 * step] = _clip_u8((p2 + p1 + p0 + q0 + 2) >> 2)
            plane[base - 3 * step] = _clip_u8((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3)
        else:
            plane[base - step] = _clip_u8((2 * p1 + p0 + q1 + 2) >> 2)
        if aq and small_gap:
            plane[base] = _clip_u8((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3)
            plane[base + step] = _clip_u8((p0 + q0 + q1 + q2 + 2) >> 2)
            plane[base + 2 * step] = _clip_u8((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3)
        else:
            plane[base] = _clip_u8((2 * q1 + q0 + p1 + 2) >> 2)
    else:
        var tc = tc0 + (1 if ap else 0) + (1 if aq else 0)
        var delta = (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3
        if delta < -tc:
            delta = -tc
        elif delta > tc:
            delta = tc
        plane[base - step] = _clip_u8(p0 + delta)
        plane[base] = _clip_u8(q0 - delta)
        if ap:
            var dp1 = (p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1
            if dp1 < -tc0:
                dp1 = -tc0
            elif dp1 > tc0:
                dp1 = tc0
            plane[base - 2 * step] = _clip_u8(p1 + dp1)
        if aq:
            var dq1 = (q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1
            if dq1 < -tc0:
                dq1 = -tc0
            elif dq1 > tc0:
                dq1 = tc0
            plane[base + step] = _clip_u8(q1 + dq1)


def _h264_deblock_chroma_edge(
    mut plane: List[UInt8],
    base: Int,
    step: Int,
    bS: Int,
    alpha: Int,
    beta: Int,
    tc0: Int,
):
    """ISO/IEC 14496-10 Section 8.7.2.2/8.7.2.3/8.7.2.4 1D chroma edge filter."""
    var p0 = Int(plane[base - step])
    var p1 = Int(plane[base - 2 * step])
    var q0 = Int(plane[base])
    var q1 = Int(plane[base + step])
    var ad0 = p0 - q0 if p0 >= q0 else q0 - p0
    var adp = p1 - p0 if p1 >= p0 else p0 - p1
    var adq = q1 - q0 if q1 >= q0 else q0 - q1
    if ad0 >= alpha or adp >= beta or adq >= beta:
        return
    if bS == 4:
        plane[base - step] = _clip_u8((2 * p1 + p0 + q1 + 2) >> 2)
        plane[base] = _clip_u8((2 * q1 + q0 + p1 + 2) >> 2)
    else:
        var tc = tc0 + 1
        var delta = (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3
        if delta < -tc:
            delta = -tc
        elif delta > tc:
            delta = tc
        plane[base - step] = _clip_u8(p0 + delta)
        plane[base] = _clip_u8(q0 - delta)


def _h264_deblock_frame(
    mut recon_y: List[UInt8],
    mut recon_cb: List[UInt8],
    mut recon_cr: List[UInt8],
    mb_w: Int,
    mb_h: Int,
    qp_c: Int,
    is_intra_mb: List[Bool],
    nnz_y: List[Int],
    mv_x: List[Int],
    mv_y: List[Int],
):
    """ISO/IEC 14496-10 Section 8.7 exact in-loop deblocking filter over reconstructed Y/Cb/Cr planes."""
    var ALPHA_TBL: Array[Int, 52] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28,
        32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182,
        203, 226, 255, 255,
    ]
    var BETA_TBL: Array[Int, 52] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
        9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16,
        17, 17, 18, 18,
    ]
    var TC0_BS1: Array[Int, 52] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8,
        9, 10, 11, 13,
    ]
    var TC0_BS2: Array[Int, 52] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2,
        2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 10, 11,
        12, 13, 15, 17,
    ]
    var TC0_BS3: Array[Int, 52] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
        3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16,
        18, 20, 23, 25,
    ]

    var idx_l = max(0, min(51, qp_c))
    var idx_c = max(0, min(51, _h264_chroma_qp(qp_c)))
    var alpha_l = ALPHA_TBL[idx_l]
    var beta_l = BETA_TBL[idx_l]
    var alpha_c = ALPHA_TBL[idx_c]
    var beta_c = BETA_TBL[idx_c]
    if alpha_l == 0 and alpha_c == 0:
        return

    var pw = mb_w * 16
    var cw = mb_w * 8
    var y_grid_w = mb_w * 4

    for mby in range(mb_h):
        for mbx in range(mb_w):
            var mb_idx = mby * mb_w + mbx
            var intra_q = is_intra_mb[mb_idx]
            var x0 = mbx * 16
            var y0 = mby * 16
            var cx0 = mbx * 8
            var cy0 = mby * 8

            # 1. Vertical luma edges (x = x0, x0+4, x0+8, x0+12)
            for ex in range(4):
                var gx_q = mbx * 4 + ex
                if gx_q == 0:
                    continue
                var gx_p = gx_q - 1
                var is_mb_edge = ex == 0
                var left_mb = mby * mb_w + (mbx - 1) if is_mb_edge else mb_idx
                var intra_p = is_intra_mb[left_mb]
                for seg in range(4):
                    var gy = mby * 4 + seg
                    var bS = 0
                    if intra_q or intra_p:
                        bS = 4 if is_mb_edge else 3
                    elif nnz_y[gy * y_grid_w + gx_q] > 0 or nnz_y[gy * y_grid_w + gx_p] > 0:
                        bS = 2
                    elif is_mb_edge:
                        var dvx = mv_x[mb_idx] - mv_x[left_mb]
                        var dvy = mv_y[mb_idx] - mv_y[left_mb]
                        if dvx >= 4 or dvx <= -4 or dvy >= 4 or dvy <= -4:
                            bS = 1
                    if bS == 0:
                        continue
                    var tc0 = TC0_BS1[idx_l] if bS == 1 else (TC0_BS2[idx_l] if bS == 2 else TC0_BS3[idx_l])
                    var px = x0 + ex * 4
                    for r in range(4):
                        var py = y0 + seg * 4 + r
                        _h264_deblock_luma_edge(recon_y, py * pw + px, 1, bS, alpha_l, beta_l, tc0)

            # 2. Horizontal luma edges (y = y0, y0+4, y0+8, y0+12)
            for ey in range(4):
                var gy_q = mby * 4 + ey
                if gy_q == 0:
                    continue
                var gy_p = gy_q - 1
                var is_mb_edge = ey == 0
                var top_mb = (mby - 1) * mb_w + mbx if is_mb_edge else mb_idx
                var intra_p = is_intra_mb[top_mb]
                for seg in range(4):
                    var gx = mbx * 4 + seg
                    var bS = 0
                    if intra_q or intra_p:
                        bS = 4 if is_mb_edge else 3
                    elif nnz_y[gy_q * y_grid_w + gx] > 0 or nnz_y[gy_p * y_grid_w + gx] > 0:
                        bS = 2
                    elif is_mb_edge:
                        var dvx = mv_x[mb_idx] - mv_x[top_mb]
                        var dvy = mv_y[mb_idx] - mv_y[top_mb]
                        if dvx >= 4 or dvx <= -4 or dvy >= 4 or dvy <= -4:
                            bS = 1
                    if bS == 0:
                        continue
                    var tc0 = TC0_BS1[idx_l] if bS == 1 else (TC0_BS2[idx_l] if bS == 2 else TC0_BS3[idx_l])
                    var py = y0 + ey * 4
                    for c in range(4):
                        var px = x0 + seg * 4 + c
                        _h264_deblock_luma_edge(recon_y, py * pw + px, pw, bS, alpha_l, beta_l, tc0)

            # 3. Vertical chroma edges (cx = cx0, cx0+4)
            if alpha_c > 0:
                for ex in range(2):
                    var cpx = cx0 + ex * 4
                    if cpx == 0:
                        continue
                    var is_mb_edge = ex == 0
                    var left_mb = mby * mb_w + (mbx - 1) if is_mb_edge else mb_idx
                    var intra_p = is_intra_mb[left_mb]
                    var gx_q = mbx * 4 + ex * 2
                    var gx_p = gx_q - 1
                    for seg in range(4):
                        var gy = mby * 4 + seg
                        var bS = 0
                        if intra_q or intra_p:
                            bS = 4 if is_mb_edge else 3
                        elif nnz_y[gy * y_grid_w + gx_q] > 0 or nnz_y[gy * y_grid_w + gx_p] > 0:
                            bS = 2
                        elif is_mb_edge:
                            var dvx = mv_x[mb_idx] - mv_x[left_mb]
                            var dvy = mv_y[mb_idx] - mv_y[left_mb]
                            if dvx >= 4 or dvx <= -4 or dvy >= 4 or dvy <= -4:
                                bS = 1
                        if bS == 0:
                            continue
                        var tc0 = TC0_BS1[idx_c] if bS == 1 else (TC0_BS2[idx_c] if bS == 2 else TC0_BS3[idx_c])
                        for r in range(2):
                            var cpy = cy0 + seg * 2 + r
                            _h264_deblock_chroma_edge(recon_cb, cpy * cw + cpx, 1, bS, alpha_c, beta_c, tc0)
                            _h264_deblock_chroma_edge(recon_cr, cpy * cw + cpx, 1, bS, alpha_c, beta_c, tc0)

                # 4. Horizontal chroma edges (cy = cy0, cy0+4)
                for ey in range(2):
                    var cpy = cy0 + ey * 4
                    if cpy == 0:
                        continue
                    var is_mb_edge = ey == 0
                    var top_mb = (mby - 1) * mb_w + mbx if is_mb_edge else mb_idx
                    var intra_p = is_intra_mb[top_mb]
                    var gy_q = mby * 4 + ey * 2
                    var gy_p = gy_q - 1
                    for seg in range(4):
                        var gx = mbx * 4 + seg
                        var bS = 0
                        if intra_q or intra_p:
                            bS = 4 if is_mb_edge else 3
                        elif nnz_y[gy_q * y_grid_w + gx] > 0 or nnz_y[gy_p * y_grid_w + gx] > 0:
                            bS = 2
                        elif is_mb_edge:
                            var dvx = mv_x[mb_idx] - mv_x[top_mb]
                            var dvy = mv_y[mb_idx] - mv_y[top_mb]
                            if dvx >= 4 or dvx <= -4 or dvy >= 4 or dvy <= -4:
                                bS = 1
                        if bS == 0:
                            continue
                        var tc0 = TC0_BS1[idx_c] if bS == 1 else (TC0_BS2[idx_c] if bS == 2 else TC0_BS3[idx_c])
                        for c in range(2):
                            var cpx = cx0 + seg * 2 + c
                            _h264_deblock_chroma_edge(recon_cb, cpy * cw + cpx, cw, bS, alpha_c, beta_c, tc0)
                            _h264_deblock_chroma_edge(recon_cr, cpy * cw + cpx, cw, bS, alpha_c, beta_c, tc0)


struct _H264IdrSliceJobCtx(Movable):
    var y_addr: Int
    var cb_addr: Int
    var cr_addr: Int
    var mb_w: Int
    var pw: Int
    var cw: Int
    var idr_pic_id: Int
    var qp_c: Int
    var slice_mby0: List[Int]
    var slice_mby1: List[Int]
    var out_nalus: List[List[UInt8]]
    var out_recon_y: List[List[UInt8]]
    var out_recon_cb: List[List[UInt8]]
    var out_recon_cr: List[List[UInt8]]
    var out_nnz_y: List[List[Int]]

    def __init__(
        out self,
        y_addr: Int,
        cb_addr: Int,
        cr_addr: Int,
        mb_w: Int,
        pw: Int,
        cw: Int,
        idr_pic_id: Int,
        qp_c: Int,
        var slice_mby0: List[Int],
        var slice_mby1: List[Int],
    ):
        var ns = len(slice_mby0)
        self.y_addr = y_addr
        self.cb_addr = cb_addr
        self.cr_addr = cr_addr
        self.mb_w = mb_w
        self.pw = pw
        self.cw = cw
        self.idr_pic_id = idr_pic_id
        self.qp_c = qp_c
        self.slice_mby0 = slice_mby0^
        self.slice_mby1 = slice_mby1^
        self.out_nalus = List[List[UInt8]](capacity=ns)
        self.out_recon_y = List[List[UInt8]](capacity=ns)
        self.out_recon_cb = List[List[UInt8]](capacity=ns)
        self.out_recon_cr = List[List[UInt8]](capacity=ns)
        self.out_nnz_y = List[List[Int]](capacity=ns)
        for _ in range(ns):
            self.out_nalus.append(List[UInt8]())
            self.out_recon_y.append(List[UInt8]())
            self.out_recon_cb.append(List[UInt8]())
            self.out_recon_cr.append(List[UInt8]())
            self.out_nnz_y.append(List[Int]())


def _h264_idr_slice_worker(ctx_addr: Int, s_idx: Int):
    ref ctx = Pointer[_H264IdrSliceJobCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref y_full = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.y_addr)[unsafe_offset=0]
    ref cb_full = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.cb_addr)[unsafe_offset=0]
    ref cr_full = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.cr_addr)[unsafe_offset=0]
    var mby0 = ctx.slice_mby0[s_idx]
    var mby1 = ctx.slice_mby1[s_idx]
    var s_mb_h = mby1 - mby0
    var mb_w = ctx.mb_w
    var pw = ctx.pw
    var cw = ctx.cw
    var qp_c = ctx.qp_c
    var s_ph = s_mb_h * 16
    var s_ch = s_mb_h * 8

    # Slice-local YUV planes so `local_mby == 0` enforces exact H.264 top-of-slice neighbor unavailability
    var s_y = List[UInt8](capacity=pw * s_ph)
    var y_start = mby0 * 16 * pw
    for i in range(pw * s_ph):
        s_y.append(y_full[y_start + i])
    var s_cb = List[UInt8](capacity=cw * s_ch)
    var s_cr = List[UInt8](capacity=cw * s_ch)
    var c_start = mby0 * 8 * cw
    for i in range(cw * s_ch):
        s_cb.append(cb_full[c_start + i])
        s_cr.append(cr_full[c_start + i])

    var recon_y = List[UInt8](length=pw * s_ph, fill=UInt8(128))
    var recon_cb = List[UInt8](length=cw * s_ch, fill=UInt8(128))
    var recon_cr = List[UInt8](length=cw * s_ch, fill=UInt8(128))
    var nnz_y = List[Int](length=mb_w * 4 * s_mb_h * 4, fill=0)
    var nnz_cb = List[Int](length=mb_w * 2 * s_mb_h * 2, fill=0)
    var nnz_cr = List[Int](length=mb_w * 2 * s_mb_h * 2, fill=0)
    var intra4x4_modes = List[Int](length=mb_w * 4 * s_mb_h * 4, fill=2)
    var y_grid_w = mb_w * 4

    var bw = _H264BitWriter(mb_w * s_mb_h * 64 + 64)
    bw.write_ue(mby0 * mb_w)           # first_mb_in_slice
    bw.write_ue(7)                     # slice_type = 7 (All-I)
    bw.write_ue(0)                     # pic_parameter_set_id
    bw.write_bits(0, 8)                # 8-bit frame_num = 0 for IDR
    bw.write_ue(ctx.idr_pic_id & 255)  # idr_pic_id
    bw.write_bit(0)                    # no_output_of_prior_pics_flag
    bw.write_bit(0)                    # long_term_reference_flag
    bw.write_se(qp_c - 26)             # slice_qp_delta
    bw.write_ue(0)                     # disable_deblocking_filter_idc = 0 (frame-level Section 8.7 deblock)
    bw.write_se(0)                     # slice_alpha_c0_offset_div2 = 0
    bw.write_se(0)                     # slice_beta_offset_div2 = 0

    for lmby in range(s_mb_h):
        for mbx in range(mb_w):
            var sad16 = _h264_estimate_i16x16_best_sad(s_y, recon_y, pw, mbx, lmby)
            var cost4 = _h264_estimate_i4x4_mb_cost(s_y, recon_y, pw, mbx, lmby, mb_w, qp_c)
            if cost4 < sad16:
                _emit_intra4x4_cavlc_macroblock(
                    bw, mbx, lmby, mb_w, pw, cw, qp_c, False,
                    s_y, s_cb, s_cr,
                    recon_y, recon_cb, recon_cr,
                    nnz_y, nnz_cb, nnz_cr,
                    intra4x4_modes,
                )
            else:
                for sy in range(4):
                    for sx in range(4):
                        intra4x4_modes[(lmby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 2
                _emit_intra16x16_cavlc_macroblock(
                    bw, mbx, lmby, mb_w, pw, cw, qp_c, False,
                    s_y, s_cb, s_cr,
                    recon_y, recon_cb, recon_cr,
                    nnz_y, nnz_cb, nnz_cr,
                )
    bw.finish_rbsp()
    ctx.out_nalus[s_idx] = bw.to_nalu(UInt8(0x65))
    ctx.out_recon_y[s_idx] = recon_y^
    ctx.out_recon_cb[s_idx] = recon_cb^
    ctx.out_recon_cr[s_idx] = recon_cr^
    ctx.out_nnz_y[s_idx] = nnz_y^


struct _H264PSliceJobCtx(Movable):
    var y_addr: Int
    var cb_addr: Int
    var cr_addr: Int
    var ref_y_addr: Int
    var ref_cb_addr: Int
    var ref_cr_addr: Int
    var mb_w: Int
    var pw: Int
    var ph: Int
    var cw: Int
    var ch: Int
    var frame_num: Int
    var skip_sad_thresh: Int
    var qp_c: Int
    var slice_mby0: List[Int]
    var slice_mby1: List[Int]
    var out_nalus: List[List[UInt8]]
    var out_recon_y: List[List[UInt8]]
    var out_recon_cb: List[List[UInt8]]
    var out_recon_cr: List[List[UInt8]]
    var out_nnz_y: List[List[Int]]
    var out_mv_x: List[List[Int]]
    var out_mv_y: List[List[Int]]
    var out_is_intra: List[List[Bool]]

    def __init__(
        out self,
        y_addr: Int,
        cb_addr: Int,
        cr_addr: Int,
        ref_y_addr: Int,
        ref_cb_addr: Int,
        ref_cr_addr: Int,
        mb_w: Int,
        pw: Int,
        ph: Int,
        cw: Int,
        ch: Int,
        frame_num: Int,
        skip_sad_thresh: Int,
        qp_c: Int,
        var slice_mby0: List[Int],
        var slice_mby1: List[Int],
    ):
        var ns = len(slice_mby0)
        self.y_addr = y_addr
        self.cb_addr = cb_addr
        self.cr_addr = cr_addr
        self.ref_y_addr = ref_y_addr
        self.ref_cb_addr = ref_cb_addr
        self.ref_cr_addr = ref_cr_addr
        self.mb_w = mb_w
        self.pw = pw
        self.ph = ph
        self.cw = cw
        self.ch = ch
        self.frame_num = frame_num
        self.skip_sad_thresh = skip_sad_thresh
        self.qp_c = qp_c
        self.slice_mby0 = slice_mby0^
        self.slice_mby1 = slice_mby1^
        self.out_nalus = List[List[UInt8]](capacity=ns)
        self.out_recon_y = List[List[UInt8]](capacity=ns)
        self.out_recon_cb = List[List[UInt8]](capacity=ns)
        self.out_recon_cr = List[List[UInt8]](capacity=ns)
        self.out_nnz_y = List[List[Int]](capacity=ns)
        self.out_mv_x = List[List[Int]](capacity=ns)
        self.out_mv_y = List[List[Int]](capacity=ns)
        self.out_is_intra = List[List[Bool]](capacity=ns)
        for _ in range(ns):
            self.out_nalus.append(List[UInt8]())
            self.out_recon_y.append(List[UInt8]())
            self.out_recon_cb.append(List[UInt8]())
            self.out_recon_cr.append(List[UInt8]())
            self.out_nnz_y.append(List[Int]())
            self.out_mv_x.append(List[Int]())
            self.out_mv_y.append(List[Int]())
            self.out_is_intra.append(List[Bool]())


def _h264_p_slice_worker(ctx_addr: Int, s_idx: Int):
    ref ctx = Pointer[_H264PSliceJobCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref y_full = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.y_addr)[unsafe_offset=0]
    ref cb_full = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.cb_addr)[unsafe_offset=0]
    ref cr_full = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.cr_addr)[unsafe_offset=0]
    ref ref_y = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.ref_y_addr)[unsafe_offset=0]
    ref ref_cb = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.ref_cb_addr)[unsafe_offset=0]
    ref ref_cr = Pointer[List[UInt8], ImmAnyOrigin](unsafe_from_address=ctx.ref_cr_addr)[unsafe_offset=0]

    var mby0 = ctx.slice_mby0[s_idx]
    var mby1 = ctx.slice_mby1[s_idx]
    var s_mb_h = mby1 - mby0
    var mb_w = ctx.mb_w
    var pw = ctx.pw
    var ph = ctx.ph
    var cw = ctx.cw
    var ch = ctx.ch
    var qp_c = ctx.qp_c
    var skip_sad_thresh = ctx.skip_sad_thresh
    var s_ph = s_mb_h * 16
    var s_ch = s_mb_h * 8
    var ref_y_off = mby0 * 16

    var s_y = List[UInt8](capacity=pw * s_ph)
    var recon_y = List[UInt8](capacity=pw * s_ph)
    var y_start = mby0 * 16 * pw
    for i in range(pw * s_ph):
        s_y.append(y_full[y_start + i])
        recon_y.append(ref_y[y_start + i])
    var s_cb = List[UInt8](capacity=cw * s_ch)
    var s_cr = List[UInt8](capacity=cw * s_ch)
    var recon_cb = List[UInt8](capacity=cw * s_ch)
    var recon_cr = List[UInt8](capacity=cw * s_ch)
    var c_start = mby0 * 8 * cw
    for i in range(cw * s_ch):
        s_cb.append(cb_full[c_start + i])
        s_cr.append(cr_full[c_start + i])
        recon_cb.append(ref_cb[c_start + i])
        recon_cr.append(ref_cr[c_start + i])

    var nnz_y = List[Int](length=mb_w * 4 * s_mb_h * 4, fill=0)
    var nnz_cb = List[Int](length=mb_w * 2 * s_mb_h * 2, fill=0)
    var nnz_cr = List[Int](length=mb_w * 2 * s_mb_h * 2, fill=0)
    var intra4x4_modes = List[Int](length=mb_w * 4 * s_mb_h * 4, fill=2)
    var mv_x = List[Int](length=mb_w * s_mb_h, fill=0)
    var mv_y = List[Int](length=mb_w * s_mb_h, fill=0)
    var ref_idx_grid = List[Int](length=mb_w * s_mb_h, fill=-1)
    var is_intra_mb = List[Bool](length=mb_w * s_mb_h, fill=False)

    var bw = _H264BitWriter(mb_w * s_mb_h * 48 + 32)
    bw.write_ue(mby0 * mb_w)              # first_mb_in_slice
    bw.write_ue(5)                        # slice_type = 5 (All-P)
    bw.write_ue(0)                        # pic_parameter_set_id
    bw.write_bits(ctx.frame_num & 255, 8) # 8-bit frame_num
    bw.write_bit(0)                       # num_ref_idx_active_override_flag
    bw.write_bit(0)                       # ref_pic_list_modification_flag_l0
    bw.write_bit(0)                       # adaptive_ref_pic_marking_mode_flag
    bw.write_se(qp_c - 26)                # slice_qp_delta
    bw.write_ue(0)                        # disable_deblocking_filter_idc = 0
    bw.write_se(0)                        # slice_alpha_c0_offset_div2 = 0
    bw.write_se(0)                        # slice_beta_offset_div2 = 0

    var skip_run = 0
    var y_grid_w = mb_w * 4
    var c_grid_w = mb_w * 2
    for lmby in range(s_mb_h):
        var full_y0 = (mby0 + lmby) * 16
        var full_cy0 = (mby0 + lmby) * 8
        var ly0 = lmby * 16
        var lcy0 = lmby * 8
        for mbx in range(mb_w):
            var mb_idx = lmby * mb_w + mbx
            var x0 = mbx * 16
            var cx0 = mbx * 8

            var skip_mv = _h264_skip_mv_16x16(mbx, lmby, mb_w, mv_x, mv_y, ref_idx_grid)
            var can_skip = False
            var skip_y_p = _h264_mc_luma_16x16(ref_y, pw, ph, x0, full_y0, skip_mv[0], skip_mv[1])
            var skip_sad_y = _h264_sad_16x16_pred(y_full, pw, x0, full_y0, skip_y_p)
            if skip_sad_y <= skip_sad_thresh:
                var cb_p = _h264_mc_chroma_8x8(ref_cb, cw, ch, cx0, full_cy0, skip_mv[0], skip_mv[1])
                var cr_p = _h264_mc_chroma_8x8(ref_cr, cw, ch, cx0, full_cy0, skip_mv[0], skip_mv[1])
                var skip_sad_c = 0
                for r in range(8):
                    for c in range(8):
                        var db = Int(cb_full[(full_cy0 + r) * cw + cx0 + c]) - cb_p[r * 8 + c]
                        var dr = Int(cr_full[(full_cy0 + r) * cw + cx0 + c]) - cr_p[r * 8 + c]
                        skip_sad_c += (db if db >= 0 else -db) + (dr if dr >= 0 else -dr)
                if skip_sad_c <= skip_sad_thresh:
                    can_skip = True
                    skip_run += 1
                    mv_x[mb_idx] = skip_mv[0]
                    mv_y[mb_idx] = skip_mv[1]
                    ref_idx_grid[mb_idx] = 0
                    is_intra_mb[mb_idx] = False
                    for r in range(16):
                        for c in range(16):
                            recon_y[(ly0 + r) * pw + x0 + c] = UInt8(skip_y_p[r * 16 + c])
                    for r in range(8):
                        for c in range(8):
                            recon_cb[(lcy0 + r) * cw + cx0 + c] = UInt8(cb_p[r * 8 + c])
                            recon_cr[(lcy0 + r) * cw + cx0 + c] = UInt8(cr_p[r * 8 + c])
                    for sy in range(4):
                        for sx in range(4):
                            nnz_y[(lmby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 0
                            intra4x4_modes[(lmby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 2
                    for sy in range(2):
                        for sx in range(2):
                            nnz_cb[(lmby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
                            nnz_cr[(lmby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0

            if can_skip:
                continue

            bw.write_ue(skip_run)
            skip_run = 0

            var mvp = _h264_predict_mv_16x16(mbx, lmby, mb_w, mv_x, mv_y, ref_idx_grid)
            var me = _h264_diamond_me_16x16(y_full, ref_y, pw, ph, x0, full_y0, mvp[0], mvp[1], qp_c, 16)
            var mvx_q = me[0]
            var mvy_q = me[1]
            var inter_sad = me[2]

            var intra16_sad = _h264_estimate_i16x16_best_sad(s_y, recon_y, pw, mbx, lmby)
            var intra4_cost = _h264_estimate_i4x4_mb_cost(s_y, recon_y, pw, mbx, lmby, mb_w, qp_c)
            var best_intra_cost = min(intra16_sad, intra4_cost)

            var mv_penalty = _h264_mv_cost_bits(mvx_q - mvp[0], mvy_q - mvp[1]) * 4
            if inter_sad + mv_penalty <= best_intra_cost + 128:
                mv_x[mb_idx] = mvx_q
                mv_y[mb_idx] = mvy_q
                ref_idx_grid[mb_idx] = 0
                is_intra_mb[mb_idx] = False
                for sy in range(4):
                    for sx in range(4):
                        intra4x4_modes[(lmby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 2
                _emit_p_l0_16x16_cavlc_macroblock(
                    bw, mbx, lmby, mb_w, pw, ph, cw, ch, qp_c,
                    mvx_q, mvy_q, mvp[0], mvp[1],
                    s_y, s_cb, s_cr,
                    ref_y, ref_cb, ref_cr,
                    recon_y, recon_cb, recon_cr,
                    nnz_y, nnz_cb, nnz_cr,
                    ref_y_offset=ref_y_off,
                )
            else:
                mv_x[mb_idx] = 0
                mv_y[mb_idx] = 0
                ref_idx_grid[mb_idx] = -1
                is_intra_mb[mb_idx] = True
                if intra4_cost < intra16_sad:
                    _emit_intra4x4_cavlc_macroblock(
                        bw, mbx, lmby, mb_w, pw, cw, qp_c, True,
                        s_y, s_cb, s_cr,
                        recon_y, recon_cb, recon_cr,
                        nnz_y, nnz_cb, nnz_cr,
                        intra4x4_modes,
                    )
                else:
                    for sy in range(4):
                        for sx in range(4):
                            intra4x4_modes[(lmby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 2
                    _emit_intra16x16_cavlc_macroblock(
                        bw, mbx, lmby, mb_w, pw, cw, qp_c, True,
                        s_y, s_cb, s_cr,
                        recon_y, recon_cb, recon_cr,
                        nnz_y, nnz_cb, nnz_cr,
                    )
    if skip_run > 0:
        bw.write_ue(skip_run)
    bw.finish_rbsp()
    ctx.out_nalus[s_idx] = bw.to_nalu(UInt8(0x41))
    ctx.out_recon_y[s_idx] = recon_y^
    ctx.out_recon_cb[s_idx] = recon_cb^
    ctx.out_recon_cr[s_idx] = recon_cr^
    ctx.out_nnz_y[s_idx] = nnz_y^
    ctx.out_mv_x[s_idx] = mv_x^
    ctx.out_mv_y[s_idx] = mv_y^
    ctx.out_is_intra[s_idx] = is_intra_mb^


def _h264_partition_row_slices(mb_h: Int, num_slices: Int) -> Tuple[List[Int], List[Int]]:
    var ns = max(1, min(mb_h, num_slices))
    var mby0 = List[Int](capacity=ns)
    var mby1 = List[Int](capacity=ns)
    var base = mb_h // ns
    var rem = mb_h % ns
    var cur = 0
    for s in range(ns):
        var h_s = base + (1 if s < rem else 0)
        mby0.append(cur)
        cur += h_s
        mby1.append(cur)
    return (mby0^, mby1^)


def _encode_h264_idr_frame_recon(
    y_plane: List[UInt8],
    cb_plane: List[UInt8],
    cr_plane: List[UInt8],
    width: Int,
    height: Int,
    idr_pic_id: Int,
    qp: Int,
    pool_addr: Int = 0,
    num_slices: Int = 1,
) -> Tuple[List[UInt8], List[UInt8], List[UInt8], List[UInt8]]:
    """Encodes a compressed H.264 IDR I-frame (`I_16x16`/`I_4x4` + 4x4 DCT/Hadamard + CAVLC + Section 8.7 deblocking),
    with optional `JobPool` multi-slice row-group encoding when `num_slices > 1` (`#070`)."""
    var w = max(2, width & (~1))
    var h = max(2, height & (~1))
    var mb_w = (w + 15) // 16
    var mb_h = (h + 15) // 16
    var pw = mb_w * 16
    var ph = mb_h * 16
    var cw = pw // 2
    var ch = ph // 2
    var qp_c = max(0, min(51, qp))

    var eff_slices = max(1, min(mb_h, num_slices))
    if eff_slices > 1:
        var parts = _h264_partition_row_slices(mb_h, eff_slices)
        var ctx = _H264IdrSliceJobCtx(
            Int(Pointer(to=y_plane)),
            Int(Pointer(to=cb_plane)),
            Int(Pointer(to=cr_plane)),
            mb_w,
            pw,
            cw,
            idr_pic_id,
            qp_c,
            parts[0].copy(),
            parts[1].copy(),
        )
        if pool_addr != 0:
            ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0]
            run_parallel_ctx(pool, eff_slices, ctx, _h264_idr_slice_worker)
        else:
            var ctx_addr = Int(Pointer(to=ctx))
            for s in range(eff_slices):
                _h264_idr_slice_worker(ctx_addr, s)
        keep(y_plane)
        keep(cb_plane)
        keep(cr_plane)

        var recon_y = List[UInt8](length=pw * ph, fill=UInt8(128))
        var recon_cb = List[UInt8](length=cw * ch, fill=UInt8(128))
        var recon_cr = List[UInt8](length=cw * ch, fill=UInt8(128))
        var nnz_y = List[Int](length=mb_w * 4 * mb_h * 4, fill=0)
        var total_nalu_bytes = 160
        for s in range(eff_slices):
            var y0 = ctx.slice_mby0[s] * 16 * pw
            ref sy = ctx.out_recon_y[s]
            for i in range(len(sy)):
                recon_y[y0 + i] = sy[i]
            var c0 = ctx.slice_mby0[s] * 8 * cw
            ref scb = ctx.out_recon_cb[s]
            ref scr = ctx.out_recon_cr[s]
            for i in range(len(scb)):
                recon_cb[c0 + i] = scb[i]
                recon_cr[c0 + i] = scr[i]
            var n0 = ctx.slice_mby0[s] * 4 * mb_w * 4
            ref sn = ctx.out_nnz_y[s]
            for i in range(len(sn)):
                nnz_y[n0 + i] = sn[i]
            total_nalu_bytes += 4 + len(ctx.out_nalus[s])

        var is_intra = List[Bool](length=mb_w * mb_h, fill=True)
        var zero_mv = List[Int](length=mb_w * mb_h, fill=0)
        _h264_deblock_frame(recon_y, recon_cb, recon_cr, mb_w, mb_h, qp_c, is_intra, nnz_y, zero_mv, zero_mv)

        var sample = List[UInt8](capacity=total_nalu_bytes)
        if idr_pic_id == 0:
            var sei = _encode_h264_sei_encoder_info(w, h, qp_c)
            _append_be32(sample, len(sei))
            for i in range(len(sei)):
                sample.append(sei[i])
        for s in range(eff_slices):
            ref nalu = ctx.out_nalus[s]
            _append_be32(sample, len(nalu))
            for i in range(len(nalu)):
                sample.append(nalu[i])
        return (sample^, recon_y^, recon_cb^, recon_cr^)

    var recon_y = List[UInt8](length=pw * ph, fill=UInt8(128))
    var recon_cb = List[UInt8](length=cw * ch, fill=UInt8(128))
    var recon_cr = List[UInt8](length=cw * ch, fill=UInt8(128))
    var nnz_y = List[Int](length=mb_w * 4 * mb_h * 4, fill=0)
    var nnz_cb = List[Int](length=mb_w * 2 * mb_h * 2, fill=0)
    var nnz_cr = List[Int](length=mb_w * 2 * mb_h * 2, fill=0)
    var intra4x4_modes = List[Int](length=mb_w * 4 * mb_h * 4, fill=2)
    var y_grid_w = mb_w * 4

    var bw = _H264BitWriter(mb_w * mb_h * 64 + 64)
    bw.write_ue(0)                 # first_mb_in_slice
    bw.write_ue(7)                 # slice_type = 7 (All-I)
    bw.write_ue(0)                 # pic_parameter_set_id
    bw.write_bits(0, 8)            # 8-bit frame_num = 0 for IDR (matches log2_max_frame_num_minus4=4)
    bw.write_ue(idr_pic_id & 255)  # idr_pic_id
    bw.write_bit(0)                # no_output_of_prior_pics_flag
    bw.write_bit(0)                # long_term_reference_flag
    bw.write_se(qp_c - 26)         # slice_qp_delta (PPS pic_init_qp = 26)
    bw.write_ue(0)                 # disable_deblocking_filter_idc = 0 (enabled)
    bw.write_se(0)                 # slice_alpha_c0_offset_div2 = 0
    bw.write_se(0)                 # slice_beta_offset_div2 = 0

    for mby in range(mb_h):
        for mbx in range(mb_w):
            var sad16 = _h264_estimate_i16x16_best_sad(y_plane, recon_y, pw, mbx, mby)
            var cost4 = _h264_estimate_i4x4_mb_cost(y_plane, recon_y, pw, mbx, mby, mb_w, qp_c)
            if cost4 < sad16:
                _emit_intra4x4_cavlc_macroblock(
                    bw, mbx, mby, mb_w, pw, cw, qp_c, False,
                    y_plane, cb_plane, cr_plane,
                    recon_y, recon_cb, recon_cr,
                    nnz_y, nnz_cb, nnz_cr,
                    intra4x4_modes,
                )
            else:
                for sy in range(4):
                    for sx in range(4):
                        intra4x4_modes[(mby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 2
                _emit_intra16x16_cavlc_macroblock(
                    bw, mbx, mby, mb_w, pw, cw, qp_c, False,
                    y_plane, cb_plane, cr_plane,
                    recon_y, recon_cb, recon_cr,
                    nnz_y, nnz_cb, nnz_cr,
                )
    bw.finish_rbsp()

    # Apply exact Section 8.7 in-loop deblocking filter to reconstructed reference frame
    var is_intra = List[Bool](length=mb_w * mb_h, fill=True)
    var zero_mv = List[Int](length=mb_w * mb_h, fill=0)
    _h264_deblock_frame(recon_y, recon_cb, recon_cr, mb_w, mb_h, qp_c, is_intra, nnz_y, zero_mv, zero_mv)

    var nalu = bw.to_nalu(UInt8(0x65))
    var sample = List[UInt8](capacity=160 + len(nalu))
    if idr_pic_id == 0:
        var sei = _encode_h264_sei_encoder_info(w, h, qp_c)
        _append_be32(sample, len(sei))
        for i in range(len(sei)):
            sample.append(sei[i])
    _append_be32(sample, len(nalu))
    for i in range(len(nalu)):
        sample.append(nalu[i])
    return (sample^, recon_y^, recon_cb^, recon_cr^)


def encode_h264_idr_frame(
    y_plane: List[UInt8],
    cb_plane: List[UInt8],
    cr_plane: List[UInt8],
    width: Int,
    height: Int,
    idr_pic_id: Int = 0,
    qp: Int = 26,
    pool_addr: Int = 0,
    num_slices: Int = 1,
) -> List[UInt8]:
    """Encode a compressed IDR I-frame (`nal_unit_type=5`) with optional `JobPool` multi-slice encoding (`#070`)."""
    var res = _encode_h264_idr_frame_recon(
        y_plane, cb_plane, cr_plane, width, height, idr_pic_id, qp, pool_addr=pool_addr, num_slices=num_slices
    )
    return res[0].copy()


def _encode_h264_p_frame_recon(
    y_plane: List[UInt8],
    cb_plane: List[UInt8],
    cr_plane: List[UInt8],
    prev_y: List[UInt8],
    prev_cb: List[UInt8],
    prev_cr: List[UInt8],
    width: Int,
    height: Int,
    frame_num: Int,
    skip_sad_thresh: Int = 96,
    qp: Int = 26,
    pool_addr: Int = 0,
    num_slices: Int = 1,
) -> Tuple[List[UInt8], List[UInt8], List[UInt8], List[UInt8]]:
    """Encodes a compressed P-frame with diamond ME (`P_L0_16x16`), exact `P_Skip`, `I_16x16`/`I_4x4` intra fallback,
    Section 8.7 in-loop deblocking, and optional `JobPool` multi-slice row-group encoding when `num_slices > 1` (`#070`)."""
    var w = max(2, width & (~1))
    var h = max(2, height & (~1))
    var mb_w = (w + 15) // 16
    var mb_h = (h + 15) // 16
    var pw = mb_w * 16
    var ph = mb_h * 16
    var cw = pw // 2
    var ch = ph // 2
    var qp_c = max(0, min(51, qp))

    var ref_y = prev_y.copy() if len(prev_y) == pw * ph else List[UInt8](length=pw * ph, fill=UInt8(128))
    var ref_cb = prev_cb.copy() if len(prev_cb) == cw * ch else List[UInt8](length=cw * ch, fill=UInt8(128))
    var ref_cr = prev_cr.copy() if len(prev_cr) == cw * ch else List[UInt8](length=cw * ch, fill=UInt8(128))

    var eff_slices = max(1, min(mb_h, num_slices))
    if eff_slices > 1:
        var parts = _h264_partition_row_slices(mb_h, eff_slices)
        var ctx = _H264PSliceJobCtx(
            Int(Pointer(to=y_plane)),
            Int(Pointer(to=cb_plane)),
            Int(Pointer(to=cr_plane)),
            Int(Pointer(to=ref_y)),
            Int(Pointer(to=ref_cb)),
            Int(Pointer(to=ref_cr)),
            mb_w,
            pw,
            ph,
            cw,
            ch,
            frame_num,
            skip_sad_thresh,
            qp_c,
            parts[0].copy(),
            parts[1].copy(),
        )
        if pool_addr != 0:
            ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)[unsafe_offset=0]
            run_parallel_ctx(pool, eff_slices, ctx, _h264_p_slice_worker)
        else:
            var ctx_addr = Int(Pointer(to=ctx))
            for s in range(eff_slices):
                _h264_p_slice_worker(ctx_addr, s)
        keep(y_plane)
        keep(cb_plane)
        keep(cr_plane)
        keep(ref_y)
        keep(ref_cb)
        keep(ref_cr)

        var recon_y = List[UInt8](length=pw * ph, fill=UInt8(128))
        var recon_cb = List[UInt8](length=cw * ch, fill=UInt8(128))
        var recon_cr = List[UInt8](length=cw * ch, fill=UInt8(128))
        var nnz_y = List[Int](length=mb_w * 4 * mb_h * 4, fill=0)
        var mv_x = List[Int](length=mb_w * mb_h, fill=0)
        var mv_y = List[Int](length=mb_w * mb_h, fill=0)
        var is_intra_mb = List[Bool](length=mb_w * mb_h, fill=False)
        var total_nalu_bytes = 16
        for s in range(eff_slices):
            var y0 = ctx.slice_mby0[s] * 16 * pw
            ref sy = ctx.out_recon_y[s]
            for i in range(len(sy)):
                recon_y[y0 + i] = sy[i]
            var c0 = ctx.slice_mby0[s] * 8 * cw
            ref scb = ctx.out_recon_cb[s]
            ref scr = ctx.out_recon_cr[s]
            for i in range(len(scb)):
                recon_cb[c0 + i] = scb[i]
                recon_cr[c0 + i] = scr[i]
            var n0 = ctx.slice_mby0[s] * 4 * mb_w * 4
            ref sn = ctx.out_nnz_y[s]
            for i in range(len(sn)):
                nnz_y[n0 + i] = sn[i]
            var mb0 = ctx.slice_mby0[s] * mb_w
            ref smvx = ctx.out_mv_x[s]
            ref smvy = ctx.out_mv_y[s]
            ref sintra = ctx.out_is_intra[s]
            for i in range(len(smvx)):
                mv_x[mb0 + i] = smvx[i]
                mv_y[mb0 + i] = smvy[i]
                is_intra_mb[mb0 + i] = sintra[i]
            total_nalu_bytes += 4 + len(ctx.out_nalus[s])

        _h264_deblock_frame(recon_y, recon_cb, recon_cr, mb_w, mb_h, qp_c, is_intra_mb, nnz_y, mv_x, mv_y)

        var sample = List[UInt8](capacity=total_nalu_bytes)
        for s in range(eff_slices):
            ref nalu = ctx.out_nalus[s]
            _append_be32(sample, len(nalu))
            for i in range(len(nalu)):
                sample.append(nalu[i])
        return (sample^, recon_y^, recon_cb^, recon_cr^)

    var recon_y = ref_y.copy()
    var recon_cb = ref_cb.copy()
    var recon_cr = ref_cr.copy()
    var nnz_y = List[Int](length=mb_w * 4 * mb_h * 4, fill=0)
    var nnz_cb = List[Int](length=mb_w * 2 * mb_h * 2, fill=0)
    var nnz_cr = List[Int](length=mb_w * 2 * mb_h * 2, fill=0)
    var intra4x4_modes = List[Int](length=mb_w * 4 * mb_h * 4, fill=2)
    var mv_x = List[Int](length=mb_w * mb_h, fill=0)
    var mv_y = List[Int](length=mb_w * mb_h, fill=0)
    var ref_idx_grid = List[Int](length=mb_w * mb_h, fill=-1)
    var is_intra_mb = List[Bool](length=mb_w * mb_h, fill=False)

    var bw = _H264BitWriter(mb_w * mb_h * 48 + 32)
    bw.write_ue(0)                    # first_mb_in_slice
    bw.write_ue(5)                    # slice_type = 5 (All-P)
    bw.write_ue(0)                    # pic_parameter_set_id
    bw.write_bits(frame_num & 255, 8) # 8-bit frame_num (matches log2_max_frame_num_minus4=4)
    bw.write_bit(0)                   # num_ref_idx_active_override_flag
    bw.write_bit(0)                   # ref_pic_list_modification_flag_l0
    bw.write_bit(0)                   # adaptive_ref_pic_marking_mode_flag
    bw.write_se(qp_c - 26)            # slice_qp_delta
    bw.write_ue(0)                    # disable_deblocking_filter_idc = 0 (enabled)
    bw.write_se(0)                    # slice_alpha_c0_offset_div2 = 0
    bw.write_se(0)                    # slice_beta_offset_div2 = 0

    var skip_run = 0
    var y_grid_w = mb_w * 4
    var c_grid_w = mb_w * 2
    for mby in range(mb_h):
        for mbx in range(mb_w):
            var mb_idx = mby * mb_w + mbx
            var y0 = mby * 16
            var x0 = mbx * 16
            var cx0 = mbx * 8
            var cy0 = mby * 8

            # 1. Evaluate ISO/IEC 14496-10 Section 8.4.1.1 P_Skip candidate (including half-pel Wiener MC)
            var skip_mv = _h264_skip_mv_16x16(mbx, mby, mb_w, mv_x, mv_y, ref_idx_grid)
            var can_skip = False
            var skip_y_p = _h264_mc_luma_16x16(ref_y, pw, ph, x0, y0, skip_mv[0], skip_mv[1])
            var skip_sad_y = _h264_sad_16x16_pred(y_plane, pw, x0, y0, skip_y_p)
            if skip_sad_y <= skip_sad_thresh:
                var cb_p = _h264_mc_chroma_8x8(ref_cb, cw, ch, cx0, cy0, skip_mv[0], skip_mv[1])
                var cr_p = _h264_mc_chroma_8x8(ref_cr, cw, ch, cx0, cy0, skip_mv[0], skip_mv[1])
                var skip_sad_c = 0
                for r in range(8):
                    for c in range(8):
                        var db = Int(cb_plane[(cy0 + r) * cw + cx0 + c]) - cb_p[r * 8 + c]
                        var dr = Int(cr_plane[(cy0 + r) * cw + cx0 + c]) - cr_p[r * 8 + c]
                        skip_sad_c += (db if db >= 0 else -db) + (dr if dr >= 0 else -dr)
                if skip_sad_c <= skip_sad_thresh:
                    can_skip = True
                    skip_run += 1
                    mv_x[mb_idx] = skip_mv[0]
                    mv_y[mb_idx] = skip_mv[1]
                    ref_idx_grid[mb_idx] = 0
                    is_intra_mb[mb_idx] = False
                    for r in range(16):
                        for c in range(16):
                            recon_y[(y0 + r) * pw + x0 + c] = UInt8(skip_y_p[r * 16 + c])
                    for r in range(8):
                        for c in range(8):
                            recon_cb[(cy0 + r) * cw + cx0 + c] = UInt8(cb_p[r * 8 + c])
                            recon_cr[(cy0 + r) * cw + cx0 + c] = UInt8(cr_p[r * 8 + c])
                    for sy in range(4):
                        for sx in range(4):
                            nnz_y[(mby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 0
                            intra4x4_modes[(mby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 2
                    for sy in range(2):
                        for sx in range(2):
                            nnz_cb[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0
                            nnz_cr[(mby * 2 + sy) * c_grid_w + mbx * 2 + sx] = 0

            if can_skip:
                continue

            bw.write_ue(skip_run)
            skip_run = 0

            # 2. Diamond integer-pel + half-pel 6-tap Wiener motion estimation for P_L0_16x16
            var mvp = _h264_predict_mv_16x16(mbx, mby, mb_w, mv_x, mv_y, ref_idx_grid)
            var me = _h264_diamond_me_16x16(y_plane, ref_y, pw, ph, x0, y0, mvp[0], mvp[1], qp_c, 16)
            var mvx_q = me[0]
            var mvy_q = me[1]
            var inter_sad = me[2]

            # 3. Estimate Intra_16x16 vs Intra_4x4 vs P_L0_16x16
            var intra16_sad = _h264_estimate_i16x16_best_sad(y_plane, recon_y, pw, mbx, mby)
            var intra4_cost = _h264_estimate_i4x4_mb_cost(y_plane, recon_y, pw, mbx, mby, mb_w, qp_c)
            var best_intra_cost = min(intra16_sad, intra4_cost)

            var mv_penalty = _h264_mv_cost_bits(mvx_q - mvp[0], mvy_q - mvp[1]) * 4
            if inter_sad + mv_penalty <= best_intra_cost + 128:
                mv_x[mb_idx] = mvx_q
                mv_y[mb_idx] = mvy_q
                ref_idx_grid[mb_idx] = 0
                is_intra_mb[mb_idx] = False
                for sy in range(4):
                    for sx in range(4):
                        intra4x4_modes[(mby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 2
                _emit_p_l0_16x16_cavlc_macroblock(
                    bw, mbx, mby, mb_w, pw, ph, cw, ch, qp_c,
                    mvx_q, mvy_q, mvp[0], mvp[1],
                    y_plane, cb_plane, cr_plane,
                    ref_y, ref_cb, ref_cr,
                    recon_y, recon_cb, recon_cr,
                    nnz_y, nnz_cb, nnz_cr,
                )
            else:
                mv_x[mb_idx] = 0
                mv_y[mb_idx] = 0
                ref_idx_grid[mb_idx] = -1
                is_intra_mb[mb_idx] = True
                if intra4_cost < intra16_sad:
                    _emit_intra4x4_cavlc_macroblock(
                        bw, mbx, mby, mb_w, pw, cw, qp_c, True,
                        y_plane, cb_plane, cr_plane,
                        recon_y, recon_cb, recon_cr,
                        nnz_y, nnz_cb, nnz_cr,
                        intra4x4_modes,
                    )
                else:
                    for sy in range(4):
                        for sx in range(4):
                            intra4x4_modes[(mby * 4 + sy) * y_grid_w + mbx * 4 + sx] = 2
                    _emit_intra16x16_cavlc_macroblock(
                        bw, mbx, mby, mb_w, pw, cw, qp_c, True,
                        y_plane, cb_plane, cr_plane,
                        recon_y, recon_cb, recon_cr,
                        nnz_y, nnz_cb, nnz_cr,
                    )
    if skip_run > 0:
        bw.write_ue(skip_run)
    bw.finish_rbsp()

    # Apply exact Section 8.7 in-loop deblocking filter to reconstructed reference frame
    _h264_deblock_frame(recon_y, recon_cb, recon_cr, mb_w, mb_h, qp_c, is_intra_mb, nnz_y, mv_x, mv_y)

    var nalu = bw.to_nalu(UInt8(0x41))
    var sample = List[UInt8](capacity=4 + len(nalu))
    _append_be32(sample, len(nalu))
    for i in range(len(nalu)):
        sample.append(nalu[i])
    return (sample^, recon_y^, recon_cb^, recon_cr^)


def encode_h264_p_frame(
    y_plane: List[UInt8],
    cb_plane: List[UInt8],
    cr_plane: List[UInt8],
    prev_y: List[UInt8],
    width: Int,
    height: Int,
    frame_num: Int,
    skip_sad_thresh: Int = 96,
    qp: Int = 26,
    pool_addr: Int = 0,
    num_slices: Int = 1,
) -> List[UInt8]:
    """Encode a compressed Inter P-frame (`nal_unit_type=1`) with optional `JobPool` multi-slice encoding (`#070`)."""
    var res = _encode_h264_p_frame_recon(
        y_plane,
        cb_plane,
        cr_plane,
        prev_y,
        cb_plane,
        cr_plane,
        width,
        height,
        frame_num,
        skip_sad_thresh,
        qp,
        pool_addr=pool_addr,
        num_slices=num_slices,
    )
    return res[0].copy()


@always_inline
def _alac_sign_ext16(v: Int) -> Int:
    var u = v & 0xFFFF
    return u - 0x10000 if (u & 0x8000) != 0 else u


@always_inline
def _alac_sign_only(v: Int) -> Int:
    return 1 if v > 0 else (-1 if v < 0 else 0)


@always_inline
def _alac_bit_length(v: Int) -> Int:
    var x = v
    var b = 0
    while x > 0:
        b += 1
        x >>= 1
    return b


@always_inline
def _alac_lg3a(x: Int) -> Int:
    return max(1, _alac_bit_length(max(0, x) + 3) - 1)


def _alac_fit_lpc4(samples: List[Int]) -> Array[Int, 4]:
    """Fits 4th-order Levinson-Durbin autocorrelation LPC coefficients quantized to ALAC Q9 (`denShift=9`)."""
    var n = len(samples)
    if n < 8:
        return [512, 0, 0, 0]
    var r = Array[Float64, 5](fill=0.0)
    for lag in range(5):
        var acc = Float64(0.0)
        for i in range(lag, n):
            acc += Float64(samples[i]) * Float64(samples[i - lag])
        r[lag] = acc
    if r[0] < 1.0:
        return [0, 0, 0, 0]
    # Small ridge regularization for guaranteed stability
    r[0] *= 1.0001
    var a = Array[Float64, 4](fill=0.0)
    var err = r[0]
    for m in range(4):
        var acc = r[m + 1]
        for j in range(m):
            acc -= a[j] * r[m - j]
        var k = acc / max(1.0e-9, err)
        if k > 0.98:
            k = 0.98
        elif k < -0.98:
            k = -0.98
        var a_new = Array[Float64, 4](fill=0.0)
        a_new[m] = k
        for j in range(m):
            a_new[j] = a[j] - k * a[m - 1 - j]
        for j in range(m + 1):
            a[j] = a_new[j]
        err *= max(1.0e-6, 1.0 - k * k)
    var coef = Array[Int, 4](fill=0)
    for j in range(4):
        var q = Int(a[j] * 512.0 + (0.5 if a[j] >= 0.0 else -0.5))
        coef[j] = max(-32768, min(32767, q))
    return coef^


def _alac_rice_write_val(mut bw: _H264BitWriter, val: Int, k: Int, bps: Int):
    """Apple ALAC adaptive Golomb-Rice (`dyn_jam`) symbol encoder."""
    if k <= 0:
        if val >= 9:
            bw.write_bits(0x1FF, 9)
            bw.write_bits(val & ((1 << bps) - 1), bps)
        else:
            for _ in range(val):
                bw.write_bit(1)
            bw.write_bit(0)
        return
    var m = (1 << k) - 1
    var q = val // m
    var rem = val - q * m
    if q >= 9:
        bw.write_bits(0x1FF, 9)
        bw.write_bits(val & ((1 << bps) - 1), bps)
    else:
        for _ in range(q):
            bw.write_bit(1)
        bw.write_bit(0)
        if k > 1:
            if rem == 0:
                bw.write_bits(0, k - 1)
            else:
                bw.write_bits(rem + 1, k)


def _encode_alac_escape_frame(pcm_i16: List[Int16], offset: Int, count: Int) -> List[UInt8]:
    """Uncompressed ALAC escape fallback for incompressible random noise packets."""
    var bw = _H264BitWriter(count * 2 + 16)
    bw.write_bits(0, 3)      # ID_SCE (mono)
    bw.write_bits(0, 4)      # element_instance_tag
    bw.write_bits(0, 12)     # unused
    bw.write_bit(1)          # has_size = 1
    bw.write_bits(0, 2)      # wasted_bytes = 0
    bw.write_bit(1)          # is_not_compressed = 1
    bw.write_bits(count, 32)
    for i in range(count):
        var s = Int(pcm_i16[offset + i]) if offset + i < len(pcm_i16) else 0
        bw.write_bits(s & 0xFFFF, 16)
    bw.write_bits(7, 3)      # ID_END
    bw.align_zero()
    return bw.raw.copy()


def encode_alac_frame(pcm_i16: List[Int16], offset: Int, count: Int) -> List[UInt8]:
    """Encode one Apple Lossless (`alac`) mono 16-bit frame using 4th-order adaptive LPC +
    adaptive Golomb-Rice entropy coding (matching Apple ALAC magic cookie `pb=40, mb=10, kb=14`),
    falling back to ALAC uncompressed escape only if noise would expand past raw PCM."""
    if count <= 6:
        return _encode_alac_escape_frame(pcm_i16, offset, count)

    var samples = List[Int](capacity=count)
    for i in range(count):
        samples.append(Int(pcm_i16[offset + i]) if offset + i < len(pcm_i16) else 0)

    # 1. Fit 4th-order Levinson-Durbin LPC coefficients (Q9, denShift = 9)
    var init_coef = _alac_fit_lpc4(samples)
    var coef = init_coef.copy()
    comptime LPC_ORDER: Int = 4
    comptime LPC_QUANT: Int = 9
    comptime DEN_HALF: Int = 1 << (LPC_QUANT - 1)

    # 2. Exact Apple ALAC `pc_block` adaptive FIR prediction residuals
    var errs = List[Int](length=count, fill=0)
    errs[0] = _alac_sign_ext16(samples[0])
    for i in range(1, min(LPC_ORDER + 1, count)):
        errs[i] = _alac_sign_ext16(samples[i] - samples[i - 1])
    for i in range(LPC_ORDER + 1, count):
        var lpc_val = samples[i - LPC_ORDER - 1]
        var acc = DEN_HALF
        for j in range(LPC_ORDER):
            acc += (samples[i - 1 - j] - lpc_val) * coef[j]
        var pred = (acc >> LPC_QUANT) + lpc_val
        var err = _alac_sign_ext16(samples[i] - pred)
        errs[i] = err
        var e_rem = err
        if e_rem > 0:
            for j in range(LPC_ORDER):
                if e_rem <= 0:
                    break
                var val_d = lpc_val - samples[i - LPC_ORDER + j]
                var sgn = _alac_sign_only(val_d)
                coef[LPC_ORDER - 1 - j] -= sgn
                var mag = val_d * sgn
                e_rem -= (mag >> LPC_QUANT) * (j + 1)
        elif e_rem < 0:
            for j in range(LPC_ORDER):
                if e_rem >= 0:
                    break
                var val_d = lpc_val - samples[i - LPC_ORDER + j]
                var sgn = _alac_sign_only(val_d)
                coef[LPC_ORDER - 1 - j] += sgn
                var mag = val_d * sgn
                e_rem += (mag >> LPC_QUANT) * (j + 1)

    # 3. Emit compressed ALAC SCE header + 4th-order LPC table + adaptive Golomb-Rice bitstream
    var bw = _H264BitWriter(count * 2 + 32)
    bw.write_bits(0, 3)            # ID_SCE (mono)
    bw.write_bits(0, 4)            # element_instance_tag
    bw.write_bits(0, 12)           # unused
    bw.write_bit(1)                # has_size = 1
    bw.write_bits(0, 2)            # extra_bits_bytes = 0
    bw.write_bit(0)                # is_not_compressed = 0 (PREDICTIVE COMPRESSED!)
    bw.write_bits(count, 32)       # output sample count
    bw.write_bits(0, 4)            # prediction_type = 0 (adaptive FIR)
    bw.write_bits(LPC_QUANT, 4)    # prediction_quantitization = 9
    bw.write_bits(4, 3)            # ricemodifier = 4 (pb_local = (40*4)>>2 = 40)
    bw.write_bits(LPC_ORDER, 5)    # predictor_coef_num = 4
    for j in range(LPC_ORDER):
        bw.write_bits(init_coef[j] & 0xFFFF, 16)

    comptime PB_LOCAL: Int = 40
    comptime KB_MAX: Int = 14
    var history = 10 << 9  # initial_history(10) << 9
    var sign_modifier = 0
    var idx = 0
    while idx < count:
        var k = min(KB_MAX, _alac_lg3a(history >> 9))
        var r = errs[idx]
        var u = (r << 1) if r >= 0 else ((-r << 1) - 1)
        var x = max(0, u - sign_modifier)
        _alac_rice_write_val(bw, x, k, 16)
        if u > 0xFFFF:
            history = 0xFFFF
        else:
            history += u * PB_LOCAL - ((history * PB_LOCAL) >> 9)
        sign_modifier = 0
        idx += 1
        if history < 128 and idx < count:
            var run = 0
            while idx + run < count and errs[idx + run] == 0 and run < 0xFFFF:
                run += 1
            var k_z = max(0, min(KB_MAX, 7 - _alac_bit_length(history) + ((history + 16) >> 6)))
            _alac_rice_write_val(bw, run, k_z, 16)
            idx += run
            if run < 0xFFFF:
                sign_modifier = 1
            history = 0

    bw.write_bits(7, 3)  # ID_END
    bw.align_zero()
    if len(bw.raw) >= count * 2 + 10:
        return _encode_alac_escape_frame(pcm_i16, offset, count)
    return bw.raw.copy()


struct _BitReader(Movable):
    var data: List[UInt8]
    var bit_pos: Int

    def __init__(out self, data: List[UInt8]):
        self.data = data.copy()
        self.bit_pos = 0

    def read_bit(mut self) -> Int:
        var bi = self.bit_pos >> 3
        if bi >= len(self.data):
            return 0
        var shift = 7 - (self.bit_pos & 7)
        self.bit_pos += 1
        return (Int(self.data[bi]) >> shift) & 1

    def read_bits(mut self, n: Int) -> Int:
        var v = 0
        for _ in range(n):
            v = (v << 1) | self.read_bit()
        return v


def _alac_rice_read_val(mut br: _BitReader, k: Int, bps: Int) -> Int:
    var q = 0
    while q < 9 and br.read_bit() == 1:
        q += 1
    if q >= 9:
        return br.read_bits(bps)
    if k <= 0:
        return q
    var m = (1 << k) - 1
    if k == 1:
        return q * m
    var extra = br.read_bits(k - 1)
    if extra == 0:
        return q * m
    var rem = ((extra << 1) | br.read_bit()) - 1
    return q * m + rem


def decode_alac_frame(pkt: List[UInt8]) -> List[Int16]:
    """Pure-Mojo Apple Lossless (`alac`) mono 16-bit frame decoder (supports both predictive LPC+Golomb-Rice and escape frames)."""
    var out = List[Int16]()
    if len(pkt) < 8:
        return out^
    var br = _BitReader(pkt)
    var tag = br.read_bits(3)
    if tag != 0:
        return out^
    _ = br.read_bits(4)   # element_instance_tag
    _ = br.read_bits(12)  # unused
    var has_size = br.read_bit()
    _ = br.read_bits(2)   # extra_bits_bytes
    var is_uncompressed = br.read_bit()
    var count = br.read_bits(32) if has_size == 1 else 1024
    if count <= 0 or count > 65536:
        return out^
    if is_uncompressed == 1:
        for _ in range(count):
            out.append(Int16(_alac_sign_ext16(br.read_bits(16))))
        return out^

    _ = br.read_bits(4)  # prediction_type
    var lpc_quant = br.read_bits(4)
    var rice_mod = br.read_bits(3)
    var lpc_order = br.read_bits(5)
    var coef = List[Int](capacity=max(1, lpc_order))
    for _ in range(lpc_order):
        coef.append(_alac_sign_ext16(br.read_bits(16)))

    var pb_local = (40 * rice_mod) >> 2
    comptime KB_MAX: Int = 14
    var history = 10 << 9
    var sign_modifier = 0
    var errs = List[Int](length=count, fill=0)
    var idx = 0
    while idx < count:
        var k = min(KB_MAX, _alac_lg3a(history >> 9))
        var x = _alac_rice_read_val(br, k, 16)
        var u = x + sign_modifier
        var r = (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)
        errs[idx] = _alac_sign_ext16(r)
        if u > 0xFFFF:
            history = 0xFFFF
        else:
            history += u * pb_local - ((history * pb_local) >> 9)
        sign_modifier = 0
        idx += 1
        if history < 128 and idx < count:
            var k_z = max(0, min(KB_MAX, 7 - _alac_bit_length(history) + ((history + 16) >> 6)))
            var run = _alac_rice_read_val(br, k_z, 16)
            for _ in range(min(run, count - idx)):
                errs[idx] = 0
                idx += 1
            if run < 0xFFFF:
                sign_modifier = 1
            history = 0

    var samples = List[Int](length=count, fill=0)
    samples[0] = errs[0]
    for i in range(1, min(lpc_order + 1, count)):
        samples[i] = _alac_sign_ext16(samples[i - 1] + errs[i])
    var den_half = 1 << (lpc_quant - 1) if lpc_quant > 0 else 0
    for i in range(lpc_order + 1, count):
        var lpc_val = samples[i - lpc_order - 1]
        var acc = den_half
        for j in range(lpc_order):
            acc += (samples[i - 1 - j] - lpc_val) * coef[j]
        var val = _alac_sign_ext16((acc >> lpc_quant) + lpc_val + errs[i])
        samples[i] = val
        var e_rem = errs[i]
        if e_rem > 0:
            for j in range(lpc_order):
                if e_rem <= 0:
                    break
                var val_d = lpc_val - samples[i - lpc_order + j]
                var sgn = _alac_sign_only(val_d)
                coef[lpc_order - 1 - j] -= sgn
                var mag = val_d * sgn
                e_rem -= (mag >> lpc_quant) * (j + 1)
        elif e_rem < 0:
            for j in range(lpc_order):
                if e_rem >= 0:
                    break
                var val_d = lpc_val - samples[i - lpc_order + j]
                var sgn = _alac_sign_only(val_d)
                coef[lpc_order - 1 - j] += sgn
                var mag = val_d * sgn
                e_rem += (mag >> lpc_quant) * (j + 1)

    for i in range(count):
        out.append(Int16(samples[i]))
    return out^


def _encode_alac_uncompressed_frame(pcm_i16: List[Int16], offset: Int, count: Int) -> List[UInt8]:
    """Backwards-compatible entry routing to predictive 4th-order LPC + Golomb-Rice ALAC."""
    return encode_alac_frame(pcm_i16, offset, count)


# ---------------------------------------------------------------------------
# Pure-Mojo ISO/IEC 14496-3 AAC-LC (`mp4a` + `esds` AudioSpecificConfig + ADTS) (#070)
# ---------------------------------------------------------------------------

comptime AAC_LC_OBJECT_TYPE: Int = 2
comptime _AAC_PI: Float64 = 3.14159265358979323846


def aac_sampling_frequency_index(sample_rate: Int) -> Int:
    """Returns ISO/IEC 14496-3 Table 1.18 `samplingFrequencyIndex` (`0..12`, or `15` for explicit)."""
    if sample_rate == 96000:
        return 0
    if sample_rate == 88200:
        return 1
    if sample_rate == 64000:
        return 2
    if sample_rate == 48000:
        return 3
    if sample_rate == 44100:
        return 4
    if sample_rate == 32000:
        return 5
    if sample_rate == 24000:
        return 6
    if sample_rate == 22050:
        return 7
    if sample_rate == 16000:
        return 8
    if sample_rate == 12000:
        return 9
    if sample_rate == 11025:
        return 10
    if sample_rate == 8000:
        return 11
    if sample_rate == 7350:
        return 12
    return 15


def aac_sampling_frequency_from_index(idx: Int) -> Int:
    if idx == 0:
        return 96000
    if idx == 1:
        return 88200
    if idx == 2:
        return 64000
    if idx == 3:
        return 48000
    if idx == 4:
        return 44100
    if idx == 5:
        return 32000
    if idx == 6:
        return 24000
    if idx == 7:
        return 22050
    if idx == 8:
        return 16000
    if idx == 9:
        return 12000
    if idx == 10:
        return 11025
    if idx == 11:
        return 8000
    if idx == 12:
        return 7350
    return 0


def build_aac_lc_audio_specific_config(sample_rate: Int, channels: Int = 1) -> List[UInt8]:
    """Builds ISO/IEC 14496-3 `AudioSpecificConfig` for AAC-LC (`audioObjectType = 2`, 1024-sample frames)."""
    var sf_idx = aac_sampling_frequency_index(sample_rate)
    var ch = max(1, min(7, channels))
    var bw = _H264BitWriter(8)
    bw.write_bits(AAC_LC_OBJECT_TYPE, 5)
    bw.write_bits(sf_idx, 4)
    if sf_idx == 15:
        bw.write_bits(max(8000, sample_rate) & 0xFFFFFF, 24)
    bw.write_bits(ch, 4)
    # GASpecificConfig: frameLengthFlag=0 (1024), dependsOnCoreCoder=0, extensionFlag=0
    bw.write_bits(0, 3)
    bw.align_zero()
    return bw.raw.copy()


def parse_aac_lc_audio_specific_config(asc: List[UInt8]) -> Tuple[Bool, Int, Int, Int]:
    """Parses ISO/IEC 14496-3 `AudioSpecificConfig` -> `(valid, audio_object_type, sample_rate, channels)`."""
    if len(asc) < 2:
        return (False, 0, 0, 0)
    var br = _BitReader(asc)
    var aot = br.read_bits(5)
    var sf_idx = br.read_bits(4)
    var sr: Int
    if sf_idx == 15:
        if len(asc) < 5:
            return (False, aot, 0, 0)
        sr = br.read_bits(24)
    else:
        sr = aac_sampling_frequency_from_index(sf_idx)
    var ch = br.read_bits(4)
    if aot <= 0 or sr <= 0 or ch <= 0:
        return (False, aot, sr, ch)
    return (True, aot, sr, ch)


def _inspect_mp4a_esds(
    data: List[UInt8], entry_start: Int, stsd_end: Int, mut info: Mp4ValidationInfo
):
    """Validates `mp4a` child `esds` (`OTI = 0x40` MPEG-4 Audio + `AudioSpecificConfig` AAC-LC)."""
    if entry_start + 36 > stsd_end:
        return
    var entry_sz = _read_be32_int(data, entry_start)
    var entry_end = min(stsd_end, entry_start + max(36, entry_sz))
    # AudioSampleEntry fixed header is 28 bytes after 8-byte box header (total 36 bytes)
    var esds = _find_child_box(data, entry_start + 36, entry_end, "esds")
    if not esds[0] or esds[3] - esds[2] < 18:
        return
    # Skip 4-byte FullBox version/flags inside esds payload
    var p = esds[2] + 4
    var end = esds[3]
    var found_oti_40 = False
    while p + 2 <= end:
        var tag = Int(data[p])
        p += 1
        var dlen = 0
        for _ in range(4):
            if p >= end:
                return
            var b = Int(data[p])
            p += 1
            dlen = (dlen << 7) | (b & 0x7F)
            if (b & 0x80) == 0:
                break
        if tag == 0x03:
            if p + 3 > end:
                return
            var flags = Int(data[p + 2])
            p += 3
            if (flags & 0x80) != 0:
                p += 2
            if (flags & 0x40) != 0 and p < end:
                p += 1 + Int(data[p])
            if (flags & 0x20) != 0:
                p += 2
        elif tag == 0x04:
            if p + 13 > end:
                return
            var oti = Int(data[p])
            if oti == 0x40:
                found_oti_40 = True
            p += 13
        elif tag == 0x05:
            if p + dlen > end or dlen < 2:
                return
            var asc = List[UInt8](capacity=dlen)
            for k in range(dlen):
                asc.append(data[p + k])
            var parsed = parse_aac_lc_audio_specific_config(asc)
            if found_oti_40 and parsed[0]:
                info.has_mp4a_esds = True
                info.aac_object_type = parsed[1]
                info.aac_sample_rate = parsed[2]
                info.aac_channels = parsed[3]
            return
        else:
            p += dlen


def _aac_swb_offsets_48() -> List[Int]:
    """ISO/IEC 14496-3 Table 4.129 1024-line long-window scalefactor band offsets (48/44.1 kHz, 49 SFBs)."""
    var offs: List[Int] = [
        0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40,
        48, 56, 64, 72, 80, 88, 96,
        108, 120, 132, 144,
        160, 176,
        196, 216,
        240, 264,
        292, 320,
        352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928,
        1024,
    ]
    return offs^


def _aac_write_hcb11_escape(mut bw: _H264BitWriter, val: Int):
    """ISO/IEC 14496-3 §4.6.3.3 codebook-11 escape sequence for `val >= 16` (`N` ones + `0` + `(N+4)` bits)."""
    var v = max(16, min(8191, val))
    var n = 0
    while (1 << (n + 5)) <= v:
        n += 1
    for _ in range(n):
        bw.write_bit(1)
    bw.write_bit(0)
    bw.write_bits(v - (1 << (n + 4)), n + 4)


def _aac_read_hcb11_escape(mut br: _BitReader) -> Int:
    var n = 0
    while n < 12 and br.read_bit() == 1:
        n += 1
    var rem = br.read_bits(n + 4)
    return (1 << (n + 4)) + rem


def encode_aac_lc_frame(
    pcm_i16: List[Int16], offset: Int, count: Int, sample_rate: Int = 48000
) -> List[UInt8]:
    """Pure-Mojo ISO/IEC 14496-3 AAC-LC mono 1024-sample `raw_data_block()` encoder (`ID_SCE` + `ID_END`)."""
    _ = sample_rate
    var n_in = max(0, min(1024, min(count, len(pcm_i16) - offset)))
    var x_win = List[Float64](length=1024, fill=0.0)
    var peak_abs = 0.0
    for i in range(n_in):
        var s = Float64(Int(pcm_i16[offset + i])) / 32768.0
        var w = sin(_AAC_PI * (Float64(i) + 0.5) / 1024.0)
        var v = s * w
        x_win[i] = v
        if abs(v) > peak_abs:
            peak_abs = abs(v)

    var bw = _H264BitWriter(128)
    bw.write_bits(0, 3)  # ID_SCE (000)
    bw.write_bits(0, 4)  # element_instance_tag (0000)

    if peak_abs < 1.0e-5:
        bw.write_bits(0, 8)   # global_gain
        bw.write_bit(0)       # ics_reserved_bit
        bw.write_bits(0, 2)   # ONLY_LONG_SEQUENCE
        bw.write_bit(0)       # window_shape = SINE
        bw.write_bits(0, 6)   # max_sfb = 0
        bw.write_bit(0)       # predictor_data_present = 0
        bw.write_bit(0)       # pulse_data_present = 0
        bw.write_bit(0)       # tns_data_present = 0
        bw.write_bit(0)       # gain_control_data_present = 0
        bw.write_bits(7, 3)   # ID_END (111)
        bw.align_zero()
        return bw.raw.copy()

    comptime ACTIVE_BINS: Int = 96
    comptime ACTIVE_MAX_SFB: Int = 17  # swb_offsets[17] == 96
    var spec = List[Float64](length=ACTIVE_BINS, fill=0.0)
    var max_spec = 0.0
    var norm_f = sqrt(2.0 / 1024.0)
    for k in range(ACTIVE_BINS):
        var acc = 0.0
        var fk = _AAC_PI / 1024.0 * (Float64(k) + 0.5)
        for n in range(0, 1024, 2):
            acc += x_win[n] * cos(fk * (Float64(n) + 0.5))
            acc += x_win[n + 1] * cos(fk * (Float64(n + 1) + 0.5))
        var val = acc * norm_f * 16384.0
        spec[k] = val
        if abs(val) > max_spec:
            max_spec = abs(val)

    var target_q_43 = pow(24.0, 4.0 / 3.0)
    var raw_sf = 100.0 + 4.0 * log2(max(1.0e-6, max_spec / target_q_43))
    var global_gain = max(1, min(255, Int(floor(raw_sf + 0.5))))
    var inv_step = pow(2.0, -0.25 * Float64(global_gain - 100))

    var qspec = List[Int](length=ACTIVE_BINS, fill=0)
    for k in range(ACTIVE_BINS):
        var mag = abs(spec[k]) * inv_step
        var qm = Int(floor(pow(mag, 0.75) + 0.4054))
        if qm >= 2 and qm < 16:
            qm = 16 if qm >= 9 else 1
        elif qm > 8191:
            qm = 8191
        qspec[k] = qm if spec[k] >= 0.0 else -qm

    for k in range(0, ACTIVE_BINS, 2):
        var ax = abs(qspec[k])
        var ay = abs(qspec[k + 1])
        if ax >= 16 and ay < 16:
            qspec[k + 1] = 16 if spec[k + 1] >= 0.0 else -16
        elif ay >= 16 and ax < 16:
            qspec[k] = 16 if spec[k] >= 0.0 else -16

    var swb = _aac_swb_offsets_48()
    var sfb_active = List[Bool](length=ACTIVE_MAX_SFB, fill=False)
    var max_sfb = 0
    for sfb in range(ACTIVE_MAX_SFB):
        var b0 = swb[sfb]
        var b1 = swb[sfb + 1]
        var any_nz = False
        for k in range(b0, b1):
            if qspec[k] != 0:
                any_nz = True
                break
        sfb_active[sfb] = any_nz
        if any_nz:
            max_sfb = sfb + 1

    bw.write_bits(global_gain, 8)
    bw.write_bit(0)
    bw.write_bits(0, 2)
    bw.write_bit(0)
    bw.write_bits(max_sfb, 6)
    bw.write_bit(0)

    var s_idx = 0
    while s_idx < max_sfb:
        var cb = 11 if sfb_active[s_idx] else 0
        var run = 1
        while s_idx + run < max_sfb and (sfb_active[s_idx + run] == sfb_active[s_idx]) and run < 31:
            run += 1
        bw.write_bits(cb, 4)
        bw.write_bits(run, 5)
        s_idx += run

    for sfb in range(max_sfb):
        if sfb_active[sfb]:
            bw.write_bit(0)

    bw.write_bit(0)
    bw.write_bit(0)
    bw.write_bit(0)

    for sfb in range(max_sfb):
        if not sfb_active[sfb]:
            continue
        var b0 = swb[sfb]
        var b1 = swb[sfb + 1]
        for k in range(b0, b1, 2):
            var qx = qspec[k]
            var qy = qspec[k + 1]
            var ax = abs(qx)
            var ay = abs(qy)
            if ax == 0 and ay == 0:
                bw.write_bits(0x00, 4)
            elif ax == 0 and ay == 1:
                bw.write_bits(0x02, 5)
                bw.write_bit(1 if qy < 0 else 0)
            elif ax == 1 and ay == 0:
                bw.write_bits(0x03, 5)
                bw.write_bit(1 if qx < 0 else 0)
            elif ax == 1 and ay == 1:
                bw.write_bits(0x04, 5)
                bw.write_bit(1 if qx < 0 else 0)
                bw.write_bit(1 if qy < 0 else 0)
            else:
                bw.write_bits(0x05, 5)
                bw.write_bit(1 if qx < 0 else 0)
                bw.write_bit(1 if qy < 0 else 0)
                _aac_write_hcb11_escape(bw, max(16, ax))
                _aac_write_hcb11_escape(bw, max(16, ay))

    bw.write_bits(7, 3)  # ID_END (111)
    bw.align_zero()
    return bw.raw.copy()


def decode_aac_lc_frame(pkt: List[UInt8], sample_rate: Int = 48000) -> List[Int16]:
    """Pure-Mojo ISO/IEC 14496-3 AAC-LC mono `raw_data_block()` decoder returning 1024 PCM samples."""
    _ = sample_rate
    var out = List[Int16](length=1024, fill=Int16(0))
    if len(pkt) < 3:
        return out^
    var br = _BitReader(pkt)
    var syn_id = br.read_bits(3)
    if syn_id != 0:
        return out^
    _ = br.read_bits(4)
    var global_gain = br.read_bits(8)
    _ = br.read_bit()
    var win_seq = br.read_bits(2)
    _ = br.read_bit()
    if win_seq != 0:
        return out^
    var max_sfb = br.read_bits(6)
    var pred = br.read_bit()
    if pred != 0 or max_sfb > 49:
        return out^

    var sfb_cb = List[Int](length=max_sfb, fill=0)
    var idx = 0
    while idx < max_sfb:
        var cb = br.read_bits(4)
        var run = br.read_bits(5)
        while run == 31 and idx < max_sfb:
            for _ in range(31):
                if idx < max_sfb:
                    sfb_cb[idx] = cb
                    idx += 1
            run = br.read_bits(5)
        for _ in range(run):
            if idx < max_sfb:
                sfb_cb[idx] = cb
                idx += 1

    var sfb_gain = List[Int](length=max_sfb, fill=global_gain)
    for sfb in range(max_sfb):
        if sfb_cb[sfb] != 0:
            _ = br.read_bit()
            sfb_gain[sfb] = global_gain

    var pulse = br.read_bit()
    var tns = br.read_bit()
    var gain_ctrl = br.read_bit()
    if pulse != 0 or tns != 0 or gain_ctrl != 0:
        return out^

    var swb = _aac_swb_offsets_48()
    var spec = List[Float64](length=1024, fill=0.0)
    var active_limit = 0
    for sfb in range(max_sfb):
        if sfb_cb[sfb] != 11:
            continue
        var b0 = swb[sfb]
        var b1 = swb[sfb + 1]
        active_limit = max(active_limit, b1)
        var step = pow(2.0, 0.25 * Float64(sfb_gain[sfb] - 100))
        for k in range(b0, b1, 2):
            var p4 = br.read_bits(4)
            var qx = 0
            var qy = 0
            if p4 == 0:
                qx = 0
                qy = 0
            else:
                var c5 = (p4 << 1) | br.read_bit()
                if c5 == 0x02:
                    qy = -1 if br.read_bit() == 1 else 1
                elif c5 == 0x03:
                    qx = -1 if br.read_bit() == 1 else 1
                elif c5 == 0x04:
                    qx = -1 if br.read_bit() == 1 else 1
                    qy = -1 if br.read_bit() == 1 else 1
                elif c5 == 0x05:
                    var sx = br.read_bit()
                    var sy = br.read_bit()
                    var vx = _aac_read_hcb11_escape(br)
                    var vy = _aac_read_hcb11_escape(br)
                    qx = -vx if sx == 1 else vx
                    qy = -vy if sy == 1 else vy
            if qx != 0:
                var fx = pow(Float64(abs(qx)), 4.0 / 3.0) * step
                spec[k] = -fx if qx < 0 else fx
            if qy != 0:
                var fy = pow(Float64(abs(qy)), 4.0 / 3.0) * step
                spec[k + 1] = -fy if qy < 0 else fy

    if active_limit == 0:
        return out^
    var inv_norm = sqrt(2.0 / 1024.0) / 16384.0
    for n in range(1024):
        var acc = 0.0
        var fn_a = _AAC_PI / 1024.0 * (Float64(n) + 0.5)
        for k in range(active_limit):
            if spec[k] != 0.0:
                acc += spec[k] * cos(fn_a * (Float64(k) + 0.5))
        var w = max(0.08, sin(_AAC_PI * (Float64(n) + 0.5) / 1024.0))
        var s_f = (acc * inv_norm / w) * 32768.0
        var s_i = max(-32768, min(32767, Int(floor(s_f + 0.5))))
        out[n] = Int16(s_i)
    return out^


def wrap_aac_lc_adts_frame(
    raw_aac: List[UInt8], sample_rate: Int = 48000, channels: Int = 1
) -> List[UInt8]:
    """Wraps a raw AAC-LC frame in a standard 7-byte ISO/IEC 14496-3 ADTS header (CRC absent)."""
    var sf_idx = aac_sampling_frequency_index(sample_rate)
    if sf_idx == 15:
        sf_idx = 3
    var ch = max(1, min(7, channels))
    var frame_len = 7 + len(raw_aac)
    var out = List[UInt8](capacity=frame_len)
    out.append(UInt8(0xFF))
    out.append(UInt8(0xF1))
    out.append(UInt8((1 << 6) | ((sf_idx & 0x0F) << 2) | ((ch >> 2) & 0x01)))
    out.append(UInt8(((ch & 0x03) << 6) | ((frame_len >> 11) & 0x03)))
    out.append(UInt8((frame_len >> 3) & 0xFF))
    out.append(UInt8(((frame_len & 0x07) << 5) | 0x1F))
    out.append(UInt8(0xFC))
    for i in range(len(raw_aac)):
        out.append(raw_aac[i])
    return out^


def unwrap_aac_lc_adts_frame(adts: List[UInt8]) -> Tuple[Bool, Int, Int, List[UInt8]]:
    """Parses a 7-byte ADTS header and returns `(valid, sample_rate, channels, raw_aac_payload)`."""
    if len(adts) < 7 or adts[0] != UInt8(0xFF) or (adts[1] & UInt8(0xF6)) != UInt8(0xF0):
        return (False, 0, 0, List[UInt8]())
    var hdr_len = 7 if (adts[1] & UInt8(0x01)) != 0 else 9
    var sf_idx = Int((adts[2] >> 2) & UInt8(0x0F))
    var ch = Int(((adts[2] & UInt8(0x01)) << 2) | ((adts[3] >> 6) & UInt8(0x03)))
    var frame_len = (
        (Int(adts[3] & UInt8(0x03)) << 11)
        | (Int(adts[4]) << 3)
        | Int((adts[5] >> 5) & UInt8(0x07))
    )
    if frame_len < hdr_len or frame_len > len(adts):
        return (False, 0, 0, List[UInt8]())
    var sr = aac_sampling_frequency_from_index(sf_idx)
    var pay = List[UInt8](capacity=frame_len - hdr_len)
    for i in range(hdr_len, frame_len):
        pay.append(adts[i])
    return (sr > 0 and ch > 0, sr, ch, pay^)


def _is_aac_codec(audio_codec: String) -> Bool:
    return audio_codec == "mp4a" or audio_codec == "aac" or audio_codec == "aac-lc"


def _append_be64(mut out: List[UInt8], v: Int):
    var u = UInt64(v)
    for s in range(7, -1, -1):
        out.append(UInt8((u >> UInt64(s * 8)) & UInt64(0xFF)))


def _patch_be64(mut out: List[UInt8], offset: Int, v: Int):
    var u = UInt64(v)
    for s in range(8):
        out[offset + s] = UInt8((u >> UInt64((7 - s) * 8)) & UInt64(0xFF))


def _append_stsc_runs(mut out: List[UInt8], chunk_counts: List[Int]):
    """Emits a run-length compressed `stsc` box from per-chunk sample counts."""
    var first_chunks = List[Int]()
    var spcs = List[Int]()
    var prev_spc = -1
    for ci in range(len(chunk_counts)):
        var spc = chunk_counts[ci]
        if spc != prev_spc:
            first_chunks.append(ci + 1)
            spcs.append(spc)
            prev_spc = spc
    if len(first_chunks) == 0:
        first_chunks.append(1)
        spcs.append(0)
    var stsc = _begin_full_box(out, "stsc", 0, 0)
    _append_be32(out, len(first_chunks))
    for i in range(len(first_chunks)):
        _append_be32(out, first_chunks[i])
        _append_be32(out, spcs[i])
        _append_be32(out, 1)
    _end_box(out, stsc)


def _write_fd_ptr_all(fd: Int, data_ptr: Int, length: Int) -> Bool:
    """Writes `length` bytes directly from `data_ptr` with zero temporary buffer copies (#070)."""
    if fd < 0 or length < 0:
        return False
    var off = 0
    var base = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=data_ptr)
    while off < length:
        var written = Int(
            external_call["write", Int64](
                Int32(fd),
                base.unsafe_offset(off),
                Int64(length - off),
            )
        )
        if written <= 0:
            return False
        off += written
    return True


def _write_fd_all(fd: Int, mut data: List[UInt8]) -> Bool:
    var ok = _write_fd_ptr_all(fd, Int(data.unsafe_ptr()), len(data))
    keep(data)
    return ok


def _pwrite_fd_all(fd: Int, mut data: List[UInt8], file_offset: Int) -> Bool:
    if fd < 0 or file_offset < 0:
        return False
    var off = 0
    var n = len(data)
    while off < n:
        var written = Int(
            external_call["pwrite", Int64](
                Int32(fd),
                data.unsafe_ptr().unsafe_offset(off),
                Int64(n - off),
                Int64(file_offset + off),
            )
        )
        if written <= 0:
            return False
        off += written
    return True


def _build_avc1_moov_box(
    w: Int,
    h: Int,
    fps: Int,
    sps: List[UInt8],
    pps: List[UInt8],
    video_sample_sizes: List[Int],
    sync_samples: List[Int],
    video_chunk_counts: List[Int],
    video_chunk_offsets: List[Int],
    has_audio: Bool,
    audio_sample_rate: Int,
    audio_sample_counts: List[Int],
    audio_packet_sizes: List[Int],
    audio_chunk_counts: List[Int],
    audio_chunk_offsets: List[Int],
    use_co64: Bool,
    is_fragmented_init: Bool = False,
    audio_codec: String = "alac",
) -> Tuple[List[UInt8], Int, Int]:
    """Builds a complete ISO BMFF `moov` box for H.264/AVC (`avc1`/`avcC` + BT.709 `colr` + `stss`)
    and optional `soun` ALAC track, supporting multi-chunk interleaved `stsc` + `stco`/`co64`.
    Returns `(moov_bytes, video_chunk_table_offset, audio_chunk_table_offset)` where the table
    offsets point to the first chunk offset entry inside `moov_bytes` for optional post-patching."""
    var n_frames = len(video_sample_sizes)
    var safe_fps = max(1, min(1000000, fps))
    var timescale = safe_fps * 1000
    var duration = n_frames * 1000
    var audio_total_samples = 0
    for i in range(len(audio_sample_counts)):
        audio_total_samples += audio_sample_counts[i]

    var out = List[UInt8]()
    var moov = _begin_box(out, "moov")

    var mvhd = _begin_full_box(out, "mvhd", 0, 0)
    _append_be32(out, 0); _append_be32(out, 0)
    _append_be32(out, timescale)
    _append_be32(out, duration)
    _append_be32(out, 0x00010000)
    _append_be16(out, 0x0100)
    _append_zeros(out, 10)
    _append_identity_matrix(out)
    _append_zeros(out, 24)
    _append_be32(out, 3 if has_audio else 2)  # next_track_ID
    _end_box(out, mvhd)

    # Video `trak` (`avc1` + `avcC` + `colr` BT.709 + `stss` + `stsc` + `stco`/`co64`)
    var vtrak = _begin_box(out, "trak")
    var vtkhd = _begin_full_box(out, "tkhd", 0, 3)
    _append_be32(out, 0); _append_be32(out, 0)
    _append_be32(out, 1)  # track_id = 1
    _append_be32(out, 0)
    _append_be32(out, duration)
    _append_zeros(out, 8)
    _append_be16(out, 0); _append_be16(out, 0); _append_be16(out, 0); _append_be16(out, 0)
    _append_identity_matrix(out)
    _append_be32(out, w << 16)
    _append_be32(out, h << 16)
    _end_box(out, vtkhd)

    var vmdia = _begin_box(out, "mdia")
    var vmdhd = _begin_full_box(out, "mdhd", 0, 0)
    _append_be32(out, 0); _append_be32(out, 0)
    _append_be32(out, timescale)
    _append_be32(out, duration)
    _append_be16(out, 0x55C4); _append_be16(out, 0)
    _end_box(out, vmdhd)

    var vhdlr = _begin_full_box(out, "hdlr", 0, 0)
    _append_be32(out, 0)
    _append_tag(out, "vide")
    _append_zeros(out, 12)
    _append_tag(out, "Flnt"); out.append(UInt8(0))
    _end_box(out, vhdlr)

    var vminf = _begin_box(out, "minf")
    var vmhd = _begin_full_box(out, "vmhd", 0, 1)
    _append_be16(out, 0); _append_be16(out, 0); _append_be16(out, 0); _append_be16(out, 0)
    _end_box(out, vmhd)

    var vdinf = _begin_box(out, "dinf")
    var vdref = _begin_full_box(out, "dref", 0, 0)
    _append_be32(out, 1)
    var vurl = _begin_full_box(out, "url ", 0, 1)
    _end_box(out, vurl)
    _end_box(out, vdref)
    _end_box(out, vdinf)

    var vstbl = _begin_box(out, "stbl")
    var vstsd = _begin_full_box(out, "stsd", 0, 0)
    _append_be32(out, 1)
    var avc1 = _begin_box(out, "avc1")
    _append_zeros(out, 6)
    _append_be16(out, 1)
    _append_zeros(out, 16)
    _append_be16(out, w)
    _append_be16(out, h)
    _append_be32(out, 0x00480000)
    _append_be32(out, 0x00480000)
    _append_be32(out, 0)
    _append_be16(out, 1)
    _append_zeros(out, 32)
    _append_be16(out, 0x0018)
    _append_be16(out, 0xFFFF)

    var avcc = _begin_box(out, "avcC")
    out.append(UInt8(1))
    out.append(sps[1] if len(sps) > 1 else UInt8(66))
    out.append(sps[2] if len(sps) > 2 else UInt8(0xC0))
    out.append(sps[3] if len(sps) > 3 else UInt8(31))
    out.append(UInt8(0xFF))
    out.append(UInt8(0xE1))
    _append_be16(out, len(sps))
    for i in range(len(sps)):
        out.append(sps[i])
    out.append(UInt8(1))
    _append_be16(out, len(pps))
    for i in range(len(pps)):
        out.append(pps[i])
    _end_box(out, avcc)

    var colr = _begin_box(out, "colr")
    _append_tag(out, "nclx")
    _append_be16(out, 1)
    _append_be16(out, 1)
    _append_be16(out, 1)
    out.append(UInt8(0))
    _end_box(out, colr)

    _end_box(out, avc1)
    _end_box(out, vstsd)

    var vstts = _begin_full_box(out, "stts", 0, 0)
    _append_be32(out, 1)
    _append_be32(out, n_frames)
    _append_be32(out, 1000)
    _end_box(out, vstts)

    var vstss = _begin_full_box(out, "stss", 0, 0)
    var n_sync = len(sync_samples) if len(sync_samples) > 0 else 1
    _append_be32(out, n_sync)
    if len(sync_samples) > 0:
        for i in range(len(sync_samples)):
            _append_be32(out, sync_samples[i])
    else:
        _append_be32(out, 1)
    _end_box(out, vstss)

    _append_stsc_runs(out, video_chunk_counts)

    var vstsz = _begin_full_box(out, "stsz", 0, 0)
    _append_be32(out, 0)
    _append_be32(out, n_frames)
    for i in range(n_frames):
        _append_be32(out, video_sample_sizes[i])
    _end_box(out, vstsz)

    var v_table_off: Int
    var n_vchunks = len(video_chunk_counts)
    if use_co64:
        var vco64 = _begin_full_box(out, "co64", 0, 0)
        _append_be32(out, n_vchunks)
        v_table_off = len(out)
        for ci in range(n_vchunks):
            var off_v = video_chunk_offsets[ci] if ci < len(video_chunk_offsets) else 0
            _append_be64(out, off_v)
        _end_box(out, vco64)
    else:
        var vstco = _begin_full_box(out, "stco", 0, 0)
        _append_be32(out, n_vchunks)
        v_table_off = len(out)
        for ci in range(n_vchunks):
            var off_v = video_chunk_offsets[ci] if ci < len(video_chunk_offsets) else 0
            _append_be32(out, off_v)
        _end_box(out, vstco)

    _end_box(out, vstbl)
    _end_box(out, vminf)
    _end_box(out, vmdia)
    _end_box(out, vtrak)

    var a_table_off = -1
    if has_audio and (is_fragmented_init or len(audio_packet_sizes) > 0):
        var atrak = _begin_box(out, "trak")
        var atkhd = _begin_full_box(out, "tkhd", 0, 3)
        _append_be32(out, 0); _append_be32(out, 0)
        _append_be32(out, 2)
        _append_be32(out, 0)
        _append_be32(out, duration)
        _append_zeros(out, 8)
        _append_be16(out, 0); _append_be16(out, 1); _append_be16(out, 0x0100); _append_be16(out, 0)
        _append_identity_matrix(out)
        _append_be32(out, 0); _append_be32(out, 0)
        _end_box(out, atkhd)

        var amdia = _begin_box(out, "mdia")
        var amdhd = _begin_full_box(out, "mdhd", 0, 0)
        _append_be32(out, 0); _append_be32(out, 0)
        _append_be32(out, audio_sample_rate)
        _append_be32(out, audio_total_samples)
        _append_be16(out, 0x55C4); _append_be16(out, 0)
        _end_box(out, amdhd)

        var ahdlr = _begin_full_box(out, "hdlr", 0, 0)
        _append_be32(out, 0)
        _append_tag(out, "soun")
        _append_zeros(out, 12)
        _append_tag(out, "Snd "); out.append(UInt8(0))
        _end_box(out, ahdlr)

        var aminf = _begin_box(out, "minf")
        var smhd = _begin_full_box(out, "smhd", 0, 0)
        _append_be16(out, 0); _append_be16(out, 0)
        _end_box(out, smhd)

        var adinf = _begin_box(out, "dinf")
        var adref = _begin_full_box(out, "dref", 0, 0)
        _append_be32(out, 1)
        var aurl = _begin_full_box(out, "url ", 0, 1)
        _end_box(out, aurl)
        _end_box(out, adref)
        _end_box(out, adinf)

        var astbl = _begin_box(out, "stbl")
        var astsd = _begin_full_box(out, "stsd", 0, 0)
        _append_be32(out, 1)
        if _is_aac_codec(audio_codec):
            var mp4a_entry = _begin_box(out, "mp4a")
            _append_zeros(out, 6)
            _append_be16(out, 1)
            _append_zeros(out, 8)
            _append_be16(out, 1)  # mono channelcount
            _append_be16(out, 16) # samplesize
            _append_be16(out, 0); _append_be16(out, 0)
            _append_be32(out, audio_sample_rate << 16)
            var asc = build_aac_lc_audio_specific_config(audio_sample_rate, 1)
            var esds_box = _begin_full_box(out, "esds", 0, 0)
            # ES_Descriptor (tag 0x03)
            out.append(UInt8(0x03))
            out.append(UInt8(23 + len(asc)))
            _append_be16(out, 2)  # ES_ID = track 2
            out.append(UInt8(0))  # flags
            # DecoderConfigDescriptor (tag 0x04)
            out.append(UInt8(0x04))
            out.append(UInt8(15 + len(asc)))
            out.append(UInt8(0x40))  # objectTypeIndication = MPEG-4 Audio (ISO/IEC 14496-3)
            out.append(UInt8(0x15))  # streamType = AudioStream (5 << 2 | 1)
            _append_be24(out, 6144)  # bufferSizeDB
            _append_be32(out, 128000)  # maxBitrate
            _append_be32(out, 64000)   # avgBitrate
            # DecoderSpecificInfo (tag 0x05) -> AudioSpecificConfig
            out.append(UInt8(0x05))
            out.append(UInt8(len(asc)))
            for ai in range(len(asc)):
                out.append(asc[ai])
            # SLConfigDescriptor (tag 0x06)
            out.append(UInt8(0x06))
            out.append(UInt8(1))
            out.append(UInt8(0x02))
            _end_box(out, esds_box)
            _end_box(out, mp4a_entry)
        else:
            var alac_entry = _begin_box(out, "alac")
            _append_zeros(out, 6)
            _append_be16(out, 1)
            _append_zeros(out, 8)
            _append_be16(out, 1)
            _append_be16(out, 16)
            _append_be16(out, 0); _append_be16(out, 0)
            _append_be32(out, audio_sample_rate << 16)
            var alac_cfg = _begin_full_box(out, "alac", 0, 0)
            _append_be32(out, 1024)
            out.append(UInt8(0))
            out.append(UInt8(16))
            out.append(UInt8(40)); out.append(UInt8(10)); out.append(UInt8(14))
            out.append(UInt8(1))
            _append_be16(out, 255)
            _append_be32(out, 4096)
            _append_be32(out, audio_sample_rate * 16)
            _append_be32(out, audio_sample_rate)
            _end_box(out, alac_cfg)
            _end_box(out, alac_entry)
        _end_box(out, astsd)

        var astts = _begin_full_box(out, "stts", 0, 0)
        _append_be32(out, len(audio_sample_counts))
        for i in range(len(audio_sample_counts)):
            _append_be32(out, 1)
            _append_be32(out, audio_sample_counts[i])
        _end_box(out, astts)

        _append_stsc_runs(out, audio_chunk_counts)

        var astsz = _begin_full_box(out, "stsz", 0, 0)
        _append_be32(out, 0)
        _append_be32(out, len(audio_packet_sizes))
        for i in range(len(audio_packet_sizes)):
            _append_be32(out, audio_packet_sizes[i])
        _end_box(out, astsz)

        var n_achunks = len(audio_chunk_counts)
        if use_co64:
            var aco64 = _begin_full_box(out, "co64", 0, 0)
            _append_be32(out, n_achunks)
            a_table_off = len(out)
            for ci in range(n_achunks):
                var off_a = audio_chunk_offsets[ci] if ci < len(audio_chunk_offsets) else 0
                _append_be64(out, off_a)
            _end_box(out, aco64)
        else:
            var astco = _begin_full_box(out, "stco", 0, 0)
            _append_be32(out, n_achunks)
            a_table_off = len(out)
            for ci in range(n_achunks):
                var off_a = audio_chunk_offsets[ci] if ci < len(audio_chunk_offsets) else 0
                _append_be32(out, off_a)
            _end_box(out, astco)

        _end_box(out, astbl)
        _end_box(out, aminf)
        _end_box(out, amdia)
        _end_box(out, atrak)

    _end_box(out, moov)
    return (out^, v_table_off, a_table_off)


def mux_mp4_avc1_frames(
    frames_argb: List[List[UInt8]],
    sync_samples: List[Int],
    sps: List[UInt8],
    pps: List[UInt8],
    width: Int,
    height: Int,
    fps: Int = 30,
    audio_pcm_i16: List[Int16] = List[Int16](),
    audio_sample_rate: Int = 44100,
    use_co64: Bool = False,
    interleave_chunk_frames: Int = 0,
    audio_codec: String = "alac",
) -> List[UInt8]:
    """Mux pre-encoded H.264/AVC AVCC samples into an ISO BMFF `.mp4` with `avc1`/`avcC`,
    `colr` BT.709, `stss`, optional `co64`, optional `soun` ALAC or `mp4a` AAC-LC audio track,
    and optional multi-chunk interleaved audio/video framing when `interleave_chunk_frames > 0`."""
    var empty = List[UInt8]()
    var w = width & (~1)
    var h = height & (~1)
    var n_frames = len(frames_argb)
    if n_frames == 0 or w < 2 or h < 2 or len(sps) == 0 or len(pps) == 0:
        return empty^

    # Prepare optional audio packets (1024 samples per packet: AAC-LC `mp4a` or ALAC)
    var has_audio = len(audio_pcm_i16) > 0 and audio_sample_rate > 0
    var use_aac = _is_aac_codec(audio_codec)
    var audio_packets = List[List[UInt8]]()
    var audio_sample_counts = List[Int]()
    var audio_packet_sizes = List[Int]()
    if has_audio:
        var pkt_sz = 1024
        var off = 0
        while off < len(audio_pcm_i16):
            var cnt = min(pkt_sz, len(audio_pcm_i16) - off)
            var pkt = (
                encode_aac_lc_frame(audio_pcm_i16, off, cnt, audio_sample_rate)
                if use_aac
                else _encode_alac_uncompressed_frame(audio_pcm_i16, off, cnt)
            )
            audio_packet_sizes.append(len(pkt))
            audio_packets.append(pkt^)
            audio_sample_counts.append(1024 if use_aac else cnt)
            off += cnt

    var video_sample_sizes = List[Int](capacity=n_frames)
    for fi in range(n_frames):
        video_sample_sizes.append(len(frames_argb[fi]))

    # Partition video and audio into 1 chunk (classic) or interleaved chunks of `interleave_chunk_frames`
    var v_chunk_counts = List[Int]()
    var a_chunk_counts = List[Int]()
    var a_chunk_for_v = List[Int]()  # number of audio packets emitted after each video chunk
    var do_interleave = interleave_chunk_frames > 0 and n_frames > interleave_chunk_frames
    if do_interleave:
        var step = max(1, interleave_chunk_frames)
        var fi = 0
        while fi < n_frames:
            var cnt = min(step, n_frames - fi)
            v_chunk_counts.append(cnt)
            fi += cnt
        var n_vchunks = len(v_chunk_counts)
        if has_audio:
            var n_apkt = len(audio_packets)
            for ci in range(n_vchunks):
                var a0 = (ci * n_apkt) // n_vchunks
                var a1 = ((ci + 1) * n_apkt) // n_vchunks
                var ac = a1 - a0
                a_chunk_for_v.append(ac)
                if ac > 0:
                    a_chunk_counts.append(ac)
    else:
        v_chunk_counts.append(n_frames)
        if has_audio:
            a_chunk_counts.append(len(audio_packets))
            a_chunk_for_v.append(len(audio_packets))

    var out = List[UInt8]()

    # 1. `ftyp` with `avc1` compatible brand
    var ftyp = _begin_box(out, "ftyp")
    _append_tag(out, "isom")
    _append_be32(out, 0x00000200)
    _append_tag(out, "isom")
    _append_tag(out, "iso2")
    _append_tag(out, "avc1")
    _append_tag(out, "mp41")
    _end_box(out, ftyp)

    # 2. `moov` with placeholder chunk offsets
    var moov_base = len(out)
    var zero_v_offs = List[Int](length=len(v_chunk_counts), fill=0)
    var zero_a_offs = List[Int](length=len(a_chunk_counts), fill=0)
    var moov_res = _build_avc1_moov_box(
        w,
        h,
        fps,
        sps,
        pps,
        video_sample_sizes,
        sync_samples,
        v_chunk_counts,
        zero_v_offs,
        has_audio,
        audio_sample_rate,
        audio_sample_counts,
        audio_packet_sizes,
        a_chunk_counts,
        zero_a_offs,
        use_co64,
        audio_codec=audio_codec,
    )
    ref moov_bytes = moov_res[0]
    var v_table_pos = moov_base + moov_res[1]
    var a_table_pos = (moov_base + moov_res[2]) if moov_res[2] >= 0 else -1
    for i in range(len(moov_bytes)):
        out.append(moov_bytes[i])

    # 3. `mdat` containing interleaved `[video_chunk_i, audio_chunk_i]` (or single `[video, audio]`)
    var mdat = _begin_box(out, "mdat")
    var entry_stride = 8 if use_co64 else 4
    var v_cursor = 0
    var a_cursor = 0
    var a_chunk_idx = 0
    for ci in range(len(v_chunk_counts)):
        var v_off = len(out)
        if use_co64:
            _patch_be64(out, v_table_pos + ci * entry_stride, v_off)
        else:
            _patch_be32(out, v_table_pos + ci * entry_stride, v_off)
        var vc = v_chunk_counts[ci]
        for _ in range(vc):
            ref frame_bytes = frames_argb[v_cursor]
            for j in range(len(frame_bytes)):
                out.append(frame_bytes[j])
            v_cursor += 1
        if has_audio and a_table_pos >= 0 and ci < len(a_chunk_for_v):
            var ac = a_chunk_for_v[ci]
            if ac > 0:
                var a_off = len(out)
                if use_co64:
                    _patch_be64(out, a_table_pos + a_chunk_idx * entry_stride, a_off)
                else:
                    _patch_be32(out, a_table_pos + a_chunk_idx * entry_stride, a_off)
                for _ in range(ac):
                    ref pkt = audio_packets[a_cursor]
                    for j in range(len(pkt)):
                        out.append(pkt[j])
                    a_cursor += 1
                a_chunk_idx += 1
    _end_box(out, mdat)
    return out^


struct H264VbvRateController(Copyable, Movable):
    """Per-frame VBV/ABR H.264 QP controller maintaining a leaky-bucket bitrate budget (#070)."""
    var target_bitrate_bps: Int
    var fps: Int
    var base_qp: Int
    var min_qp: Int
    var max_qp: Int
    var current_qp: Int
    var vbv_buf_bits: Float64
    var vbv_fullness_bits: Float64
    var total_bits_emitted: Int64
    var frames_controlled: Int

    def __init__(
        out self,
        target_bitrate_bps: Int = 0,
        fps: Int = 30,
        base_qp: Int = 26,
        min_qp: Int = 14,
        max_qp: Int = 46,
        vbv_seconds: Float64 = 1.0,
    ):
        self.target_bitrate_bps = max(0, target_bitrate_bps)
        self.fps = max(1, fps)
        self.base_qp = max(0, min(51, base_qp))
        self.min_qp = max(0, min(51, min_qp))
        self.max_qp = max(self.min_qp, min(51, max_qp))
        self.current_qp = self.base_qp
        var buf = Float64(max(8192, self.target_bitrate_bps)) * max(0.25, vbv_seconds)
        self.vbv_buf_bits = buf
        self.vbv_fullness_bits = buf * 0.5
        self.total_bits_emitted = Int64(0)
        self.frames_controlled = 0

    def enabled(self) -> Bool:
        return self.target_bitrate_bps > 0

    def select_frame_qp(mut self, is_idr: Bool) -> Int:
        if self.target_bitrate_bps <= 0:
            self.current_qp = self.base_qp
            return self.current_qp
        var ratio = self.vbv_fullness_bits / max(1.0, self.vbv_buf_bits)
        # Positive (ratio - 0.5) => overspent budget => raise QP; negative => underspent => lower QP
        var err = ratio - 0.5
        var target_delta = Int(floor(err * 16.0 + 0.5))
        var step = max(-3, min(3, target_delta))
        var q = self.current_qp + step
        if is_idr and self.frames_controlled > 0 and ratio < 0.65:
            q -= 2
        self.current_qp = max(self.min_qp, min(self.max_qp, q))
        return self.current_qp

    def update_after_frame(mut self, frame_bytes: Int):
        var bits = Float64(max(0, frame_bytes) * 8)
        self.total_bits_emitted += Int64(max(0, frame_bytes) * 8)
        self.frames_controlled += 1
        if self.target_bitrate_bps <= 0:
            return
        var budget_per_frame = Float64(self.target_bitrate_bps) / Float64(self.fps)
        var next_fill = self.vbv_fullness_bits + bits - budget_per_frame
        self.vbv_fullness_bits = max(0.0, min(self.vbv_buf_bits, next_fill))


def encode_mp4_avc1_bytes(
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 30,
    keyframe_interval: Int = 30,
    audio_pcm_i16: List[Int16] = List[Int16](),
    audio_sample_rate: Int = 44100,
    use_co64: Bool = False,
    qp: Int = 26,
    interleave_chunk_frames: Int = 0,
    audio_codec: String = "alac",
    target_bitrate_bps: Int = 0,
    num_slices: Int = 0,
    pool_addr: Int = 0,
) -> List[UInt8]:
    """Encode ARGB frames into a compressed Constrained-Baseline H.264/AVC (`avc1`/`avcC`, CAVLC 4x4 DCT)
    BT.709 A/V `.mp4` with optional VBV/ABR per-frame QP control (`target_bitrate_bps > 0`) and
    multi-slice `JobPool` row-group parallel H.264 workers (`#070`)."""
    var n = len(frames)
    if n == 0 or width < 2 or height < 2:
        return List[UInt8]()
    var sps = encode_h264_sps(width, height)
    var pps = encode_h264_pps()
    var samples = List[List[UInt8]](capacity=n)
    var syncs = List[Int]()
    var prev_y = List[UInt8]()
    var prev_cb = List[UInt8]()
    var prev_cr = List[UInt8]()
    var gop = max(1, min(255, keyframe_interval))
    var idr_cnt = 0
    var rc = H264VbvRateController(target_bitrate_bps=target_bitrate_bps, fps=fps, base_qp=qp)
    var eff_slices = _resolve_h264_slice_count(height, num_slices)
    var local_pool = JobPool()
    var local_pool_active = False
    var eff_pool_addr = pool_addr
    if eff_pool_addr == 0 and eff_slices > 1:
        var nw = min(eff_slices, min(8, max(2, default_worker_count())))
        if local_pool.allocate() and local_pool.start(nw):
            local_pool_active = True
            eff_pool_addr = Int(Pointer(to=local_pool))

    for fi in range(n):
        var yuv = _argb_to_bt709_yuv420(frames[fi], width, height)
        var is_idr = (fi == 0) or ((fi % gop) == 0)
        var frame_qp = rc.select_frame_qp(is_idr)
        if is_idr:
            var enc = _encode_h264_idr_frame_recon(
                yuv[0], yuv[1], yuv[2], width, height, idr_cnt, frame_qp, eff_pool_addr, eff_slices
            )
            rc.update_after_frame(len(enc[0]))
            samples.append(enc[0].copy())
            prev_y = enc[1].copy()
            prev_cb = enc[2].copy()
            prev_cr = enc[3].copy()
            syncs.append(fi + 1)
            idr_cnt += 1
        else:
            var enc = _encode_h264_p_frame_recon(
                yuv[0],
                yuv[1],
                yuv[2],
                prev_y,
                prev_cb,
                prev_cr,
                width,
                height,
                fi % gop,
                96,
                frame_qp,
                eff_pool_addr,
                eff_slices,
            )
            rc.update_after_frame(len(enc[0]))
            samples.append(enc[0].copy())
            prev_y = enc[1].copy()
            prev_cb = enc[2].copy()
            prev_cr = enc[3].copy()

    if local_pool_active:
        local_pool.stop()

    return mux_mp4_avc1_frames(
        samples,
        syncs,
        sps,
        pps,
        width,
        height,
        fps,
        audio_pcm_i16,
        audio_sample_rate,
        use_co64,
        interleave_chunk_frames,
        audio_codec,
    )


def write_mp4_avc1_video(
    path: String,
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 30,
    audio_pcm_i16: List[Int16] = List[Int16](),
    audio_sample_rate: Int = 44100,
    use_co64: Bool = False,
    qp: Int = 26,
    audio_codec: String = "alac",
) -> Tuple[Bool, Int]:
    """Encode and durably write a compressed browser-universal H.264/AVC (`avc1`, CAVLC 4x4 DCT) A/V `.mp4`."""
    var buf = encode_mp4_avc1_bytes(
        frames, width, height, fps, 30, audio_pcm_i16, audio_sample_rate, use_co64, qp, 0, audio_codec
    )
    return write_mp4_bytes_durable(path, buf)


# ---------------------------------------------------------------------------
# Streaming Chunked `mdat` + Interleaved Audio/Video MP4 Writer (v7 #70)
# ---------------------------------------------------------------------------


def _build_fmp4_init_moov(
    w: Int,
    h: Int,
    fps: Int,
    sps: List[UInt8],
    pps: List[UInt8],
    has_audio: Bool,
    audio_sample_rate: Int,
    audio_codec: String = "alac",
) -> List[UInt8]:
    """Builds an ISO BMFF fragmented fMP4 initialization `moov` box (empty sample tables + `mvex`/`trex`)."""
    var empty_ints = List[Int]()
    var base = _build_avc1_moov_box(
        w, h, fps, sps, pps,
        empty_ints, empty_ints, empty_ints, empty_ints,
        has_audio, audio_sample_rate,
        empty_ints, empty_ints, empty_ints, empty_ints,
        False,
        is_fragmented_init=True,
        audio_codec=audio_codec,
    )
    var moov = base[0].copy()
    # Append `mvex` (`trex` for track 1 and optional track 2) inside `moov` and patch `moov` box size
    var mvex = _begin_box(moov, "mvex")
    var trex_v = _begin_full_box(moov, "trex", 0, 0)
    _append_be32(moov, 1)           # track_ID = 1 (video)
    _append_be32(moov, 1)           # default_sample_description_index
    _append_be32(moov, 1000)        # default_sample_duration
    _append_be32(moov, 0)           # default_sample_size
    _append_be32(moov, 0x01010000)  # default_sample_flags (non-sync)
    _end_box(moov, trex_v)
    if has_audio:
        var trex_a = _begin_full_box(moov, "trex", 0, 0)
        _append_be32(moov, 2)           # track_ID = 2 (audio)
        _append_be32(moov, 1)
        _append_be32(moov, 1024)
        _append_be32(moov, 0)
        _append_be32(moov, 0x02000000)  # audio packets are sync
        _end_box(moov, trex_a)
    _end_box(moov, mvex)
    _patch_be32(moov, 0, len(moov))
    return moov^


def _build_fmp4_fragment(
    seq_num: Int,
    video_base_dts: Int,
    video_sizes: List[Int],
    video_is_idr: List[Bool],
    video_payload: List[UInt8],
    audio_base_dts: Int,
    audio_durations: List[Int],
    audio_sizes: List[Int],
    audio_payload: List[UInt8],
) -> List[UInt8]:
    """Builds one complete ISO BMFF fragmented movie fragment `[moof(mfhd + traf...), mdat]`."""
    var moof = List[UInt8](capacity=256 + len(video_sizes) * 8 + len(audio_sizes) * 8)
    var moof_box = _begin_box(moof, "moof")
    var mfhd = _begin_full_box(moof, "mfhd", 0, 0)
    _append_be32(moof, max(1, seq_num))
    _end_box(moof, mfhd)

    var v_data_off_patch = -1
    var a_data_off_patch = -1
    if len(video_sizes) > 0:
        var vtraf = _begin_box(moof, "traf")
        # tfhd: default-base-is-moof (0x020000) | default-sample-duration (0x000008) | default-sample-flags (0x000020)
        var vtfhd = _begin_full_box(moof, "tfhd", 0, 0x020028)
        _append_be32(moof, 1)           # track_ID = 1
        _append_be32(moof, 1000)        # default_sample_duration
        _append_be32(moof, 0x01010000)  # default_sample_flags
        _end_box(moof, vtfhd)

        var vtfdt = _begin_full_box(moof, "tfdt", 1, 0)
        _append_be64(moof, video_base_dts)
        _end_box(moof, vtfdt)

        # trun: data-offset (0x000001) | sample-size (0x000200) | sample-flags (0x000400)
        var vtrun = _begin_full_box(moof, "trun", 0, 0x000601)
        _append_be32(moof, len(video_sizes))
        v_data_off_patch = len(moof)
        _append_be32(moof, 0)  # patched after moof closes
        for i in range(len(video_sizes)):
            _append_be32(moof, video_sizes[i])
            var is_sync = video_is_idr[i] if i < len(video_is_idr) else False
            _append_be32(moof, 0x02000000 if is_sync else 0x01010000)
        _end_box(moof, vtrun)
        _end_box(moof, vtraf)

    if len(audio_sizes) > 0:
        var atraf = _begin_box(moof, "traf")
        var atfhd = _begin_full_box(moof, "tfhd", 0, 0x020000)
        _append_be32(moof, 2)  # track_ID = 2
        _end_box(moof, atfhd)

        var atfdt = _begin_full_box(moof, "tfdt", 1, 0)
        _append_be64(moof, audio_base_dts)
        _end_box(moof, atfdt)

        # trun: data-offset (0x000001) | sample-duration (0x000100) | sample-size (0x000200)
        var atrun = _begin_full_box(moof, "trun", 0, 0x000301)
        _append_be32(moof, len(audio_sizes))
        a_data_off_patch = len(moof)
        _append_be32(moof, 0)  # patched after moof closes
        for i in range(len(audio_sizes)):
            var dur = audio_durations[i] if i < len(audio_durations) else 1024
            _append_be32(moof, dur)
            _append_be32(moof, audio_sizes[i])
        _end_box(moof, atrun)
        _end_box(moof, atraf)

    _end_box(moof, moof_box)
    var moof_size = len(moof)
    # `mdat` immediately follows `moof` with an 8-byte box header
    if v_data_off_patch >= 0:
        _patch_be32(moof, v_data_off_patch, moof_size + 8)
    if a_data_off_patch >= 0:
        _patch_be32(moof, a_data_off_patch, moof_size + 8 + len(video_payload))

    var total_mdat = 8 + len(video_payload) + len(audio_payload)
    var out = List[UInt8](capacity=moof_size + total_mdat)
    for i in range(moof_size):
        out.append(moof[i])
    _append_be32(out, total_mdat)
    _append_tag(out, "mdat")
    for i in range(len(video_payload)):
        out.append(video_payload[i])
    for i in range(len(audio_payload)):
        out.append(audio_payload[i])
    return out^


def _resolve_h264_slice_count(height: Int, requested_slices: Int) -> Int:
    """Computes effective H.264 row-group slice count (`requested_slices <= 0` auto-selects multi-slice
    for frames with >= 2 macroblock rows on multi-core hosts, `#070`)."""
    var h = max(2, height & (~1))
    var mb_h = (h + 15) // 16
    if mb_h <= 1:
        return 1
    if requested_slices > 0:
        return max(1, min(mb_h, requested_slices))
    var workers = default_worker_count()
    if workers < 2:
        return 1
    if mb_h >= 4:
        return min(mb_h, min(8, workers))
    return min(mb_h, min(2, workers))


struct Mp4StreamWriter(Movable):
    """Constant-RAM streaming H.264/AVC (`avc1`) + predictive ALAC (`soun`) ISO BMFF `.mp4` writer.

    Supports three streaming layouts:
      1. Classic tail-`moov` (`faststart=False, fragmented=False`): `ftyp` -> 64-bit `mdat` -> `moov` (`co64`).
      2. Web Faststart (`faststart=True, fragmented=False`): streams `mdat` chunks to a temporary
         sibling file and finalizes `ftyp` -> `moov` (shifted `co64`) -> `mdat` in O(64 KB) RAM.
      3. Fragmented fMP4 (`fragmented=True`): streams `ftyp` -> init `moov` (`mvex`/`trex`) ->
         incremental `[moof, mdat]` movie fragments directly to disk for live/DASH/HLS playback.
    """

    var path: String
    var staging_path: String
    var fd: Int
    var width: Int
    var height: Int
    var fps: Int
    var gop: Int
    var qp: Int
    var num_slices: Int
    var external_pool_addr: Int
    var slice_pool: JobPool
    var slice_pool_active: Bool
    var rate_ctrl: H264VbvRateController
    var audio_sample_rate: Int
    var audio_codec: String
    var chunk_frames: Int
    var faststart: Bool
    var fragmented: Bool

    var sps: List[UInt8]
    var pps: List[UInt8]
    var prev_y: List[UInt8]
    var prev_cb: List[UInt8]
    var prev_cr: List[UInt8]
    var frame_count: Int
    var idr_count: Int

    var ftyp_bytes: List[UInt8]
    var mdat_header_offset: Int
    var file_cursor: Int
    var chunks_flushed: Int
    var fragments_written: Int
    var frag_video_dts: Int
    var frag_audio_dts: Int

    # O(chunk_frames) staging buffers cleared on every `flush_chunk()`
    var pending_video_bytes: List[UInt8]
    var pending_video_count: Int
    var pending_video_sizes: List[Int]
    var pending_video_is_idr: List[Bool]
    var pending_audio_bytes: List[UInt8]
    var pending_audio_count: Int
    var pending_audio_durations: List[Int]
    var pending_audio_sizes: List[Int]
    var audio_tail_pcm: List[Int16]

    # Compact per-sample / per-chunk metadata tables for final `moov`
    var video_sample_sizes: List[Int]
    var sync_samples: List[Int]
    var video_chunk_counts: List[Int]
    var video_chunk_offsets: List[Int]
    var audio_sample_counts: List[Int]
    var audio_packet_sizes: List[Int]
    var audio_chunk_counts: List[Int]
    var audio_chunk_offsets: List[Int]

    def __init__(
        out self,
        path: String,
        width: Int,
        height: Int,
        fps: Int = 30,
        keyframe_interval: Int = 30,
        audio_sample_rate: Int = 44100,
        chunk_frames: Int = 15,
        qp: Int = 26,
        faststart: Bool = True,
        fragmented: Bool = False,
        audio_codec: String = "alac",
        target_bitrate_bps: Int = 0,
        num_slices: Int = 0,
        pool_addr: Int = 0,
    ):
        self.path = path
        self.staging_path = path + ".mdat.tmp"
        self.fd = -1
        self.width = width & (~1)
        self.height = height & (~1)
        self.fps = max(1, min(1000000, fps))
        self.gop = max(1, min(255, keyframe_interval))
        self.qp = qp
        self.num_slices = _resolve_h264_slice_count(self.height, num_slices)
        self.external_pool_addr = pool_addr
        self.slice_pool = JobPool()
        self.slice_pool_active = False
        self.rate_ctrl = H264VbvRateController(
            target_bitrate_bps=target_bitrate_bps, fps=self.fps, base_qp=qp
        )
        self.audio_sample_rate = audio_sample_rate
        self.audio_codec = audio_codec
        self.chunk_frames = max(1, chunk_frames)
        self.faststart = faststart and (not fragmented)
        self.fragmented = fragmented
        self.sps = encode_h264_sps(self.width, self.height)
        self.pps = encode_h264_pps()
        self.prev_y = List[UInt8]()
        self.prev_cb = List[UInt8]()
        self.prev_cr = List[UInt8]()
        self.frame_count = 0
        self.idr_count = 0
        self.ftyp_bytes = List[UInt8]()
        self.mdat_header_offset = 0
        self.file_cursor = 0
        self.chunks_flushed = 0
        self.fragments_written = 0
        self.frag_video_dts = 0
        self.frag_audio_dts = 0
        self.pending_video_bytes = List[UInt8]()
        self.pending_video_count = 0
        self.pending_video_sizes = List[Int]()
        self.pending_video_is_idr = List[Bool]()
        self.pending_audio_bytes = List[UInt8]()
        self.pending_audio_count = 0
        self.pending_audio_durations = List[Int]()
        self.pending_audio_sizes = List[Int]()
        self.audio_tail_pcm = List[Int16]()
        self.video_sample_sizes = List[Int]()
        self.sync_samples = List[Int]()
        self.video_chunk_counts = List[Int]()
        self.video_chunk_offsets = List[Int]()
        self.audio_sample_counts = List[Int]()
        self.audio_packet_sizes = List[Int]()
        self.audio_chunk_counts = List[Int]()
        self.audio_chunk_offsets = List[Int]()

    def _ensure_slice_pool(mut self):
        if self.external_pool_addr != 0 or self.num_slices <= 1 or self.slice_pool_active:
            return
        var nw = min(self.num_slices, min(8, max(2, default_worker_count())))
        if self.slice_pool.allocate() and self.slice_pool.start(nw):
            self.slice_pool_active = True

    def _stop_slice_pool(mut self):
        if self.slice_pool_active:
            self.slice_pool.stop()
            self.slice_pool_active = False

    def open(mut self) -> Bool:
        """Opens the output `.mp4` and writes `ftyp` + initial `mdat` (or init `moov` for fMP4)."""
        if self.path.byte_length() == 0 or self.width < 2 or self.height < 2:
            return False
        var par = parent_directory(self.path)
        if par.byte_length() > 0 and par != "." and par != "/":
            _ = make_dirs(par)

        var ftyp_buf = List[UInt8](capacity=40)
        var ftyp = _begin_box(ftyp_buf, "ftyp")
        _append_tag(ftyp_buf, "isom")
        _append_be32(ftyp_buf, 0x00000200)
        _append_tag(ftyp_buf, "isom")
        if self.fragmented:
            _append_tag(ftyp_buf, "iso5")
            _append_tag(ftyp_buf, "iso6")
        else:
            _append_tag(ftyp_buf, "iso2")
        _append_tag(ftyp_buf, "avc1")
        _append_tag(ftyp_buf, "mp41")
        _end_box(ftyp_buf, ftyp)
        self.ftyp_bytes = ftyp_buf.copy()

        if self.fragmented:
            self.fd = open_write(self.path)
            if self.fd < 0:
                return False
            var init_moov = _build_fmp4_init_moov(
                self.width, self.height, self.fps, self.sps, self.pps,
                self.audio_sample_rate > 0, self.audio_sample_rate,
                audio_codec=self.audio_codec,
            )
            var hdr = List[UInt8](capacity=len(self.ftyp_bytes) + len(init_moov))
            for i in range(len(self.ftyp_bytes)):
                hdr.append(self.ftyp_bytes[i])
            for i in range(len(init_moov)):
                hdr.append(init_moov[i])
            if not _write_fd_all(self.fd, hdr):
                close_fd(self.fd)
                self.fd = -1
                return False
            self.file_cursor = len(hdr)
            self._ensure_slice_pool()
            return True

        if self.faststart:
            # Stream raw mdat payload to sibling temp file; final `ftyp + moov + mdat` assembled on finish()
            self.fd = open_write(self.staging_path)
            if self.fd < 0:
                return False
            self.mdat_header_offset = len(self.ftyp_bytes)
            # Track relative offsets from start of `mdat` payload (0-based in staging file)
            self.file_cursor = 0
            self._ensure_slice_pool()
            return True

        self.fd = open_write(self.path)
        if self.fd < 0:
            return False
        var hdr = self.ftyp_bytes.copy()
        self.mdat_header_offset = len(hdr)
        # 64-bit extended `mdat` box: size=1, tag='mdat', largesize=0 (patched on finish)
        _append_be32(hdr, 1)
        _append_tag(hdr, "mdat")
        _append_be64(hdr, 16)

        if not _write_fd_all(self.fd, hdr):
            close_fd(self.fd)
            self.fd = -1
            return False
        self.file_cursor = len(hdr)
        self._ensure_slice_pool()
        return True

    def push_audio_pcm(mut self, pcm_i16: List[Int16]) -> Bool:
        """Buffers mono 16-bit PCM and encodes complete 1024-sample predictive ALAC packets."""
        if self.fd < 0 or self.audio_sample_rate <= 0:
            return False
        for i in range(len(pcm_i16)):
            self.audio_tail_pcm.append(pcm_i16[i])
        var off = 0
        var total = len(self.audio_tail_pcm)
        var use_aac = _is_aac_codec(self.audio_codec)
        while total - off >= 1024:
            var pkt = (
                encode_aac_lc_frame(self.audio_tail_pcm, off, 1024, self.audio_sample_rate)
                if use_aac
                else encode_alac_frame(self.audio_tail_pcm, off, 1024)
            )
            self.audio_sample_counts.append(1024)
            self.audio_packet_sizes.append(len(pkt))
            self.pending_audio_durations.append(1024)
            self.pending_audio_sizes.append(len(pkt))
            for j in range(len(pkt)):
                self.pending_audio_bytes.append(pkt[j])
            self.pending_audio_count += 1
            off += 1024
        if off > 0:
            var rem = List[Int16](capacity=total - off)
            for i in range(off, total):
                rem.append(self.audio_tail_pcm[i])
            self.audio_tail_pcm = rem^
        return True

    def push_encoded_video_sample(mut self, sample: List[UInt8], is_idr: Bool) -> Bool:
        """Appends a pre-encoded H.264 AVCC sample and auto-flushes when `chunk_frames` is reached."""
        if self.fd < 0 or len(sample) == 0:
            return False
        self.frame_count += 1
        if is_idr:
            self.sync_samples.append(self.frame_count)
        self.video_sample_sizes.append(len(sample))
        self.pending_video_sizes.append(len(sample))
        self.pending_video_is_idr.append(is_idr)
        for i in range(len(sample)):
            self.pending_video_bytes.append(sample[i])
        self.pending_video_count += 1
        if self.pending_video_count >= self.chunk_frames:
            return self.flush_chunk(False)
        return True

    def push_video_frame(mut self, argb: List[UInt32]) -> Bool:
        """Encodes one ARGB frame (IDR on GOP boundaries, CAVLC P-frame otherwise) and flushes chunks."""
        if self.fd < 0 or len(argb) < self.width * self.height:
            return False
        var fi = self.frame_count
        var yuv = _argb_to_bt709_yuv420(argb, self.width, self.height)
        var is_idr = (fi == 0) or ((fi % self.gop) == 0)
        var frame_qp = self.rate_ctrl.select_frame_qp(is_idr)
        var active_pool = (
            self.external_pool_addr
            if self.external_pool_addr != 0
            else (Int(Pointer(to=self.slice_pool)) if self.slice_pool_active else 0)
        )
        var sample: List[UInt8]
        if is_idr:
            var enc = _encode_h264_idr_frame_recon(
                yuv[0],
                yuv[1],
                yuv[2],
                self.width,
                self.height,
                self.idr_count,
                frame_qp,
                active_pool,
                self.num_slices,
            )
            sample = enc[0].copy()
            self.prev_y = enc[1].copy()
            self.prev_cb = enc[2].copy()
            self.prev_cr = enc[3].copy()
            self.idr_count += 1
        else:
            var enc = _encode_h264_p_frame_recon(
                yuv[0],
                yuv[1],
                yuv[2],
                self.prev_y,
                self.prev_cb,
                self.prev_cr,
                self.width,
                self.height,
                fi % self.gop,
                96,
                frame_qp,
                active_pool,
                self.num_slices,
            )
            sample = enc[0].copy()
            self.prev_y = enc[1].copy()
            self.prev_cb = enc[2].copy()
            self.prev_cr = enc[3].copy()
        self.rate_ctrl.update_after_frame(len(sample))
        return self.push_encoded_video_sample(sample, is_idr)

    def flush_chunk(mut self, drain_audio_tail: Bool = False) -> Bool:
        """Flushes buffered video and audio chunks interleaved (`[video_chunk, audio_chunk]` or `[moof, mdat]`)."""
        if self.fd < 0:
            return False
        if drain_audio_tail and len(self.audio_tail_pcm) > 0:
            var rem_cnt = len(self.audio_tail_pcm)
            var use_aac = _is_aac_codec(self.audio_codec)
            var pkt = (
                encode_aac_lc_frame(self.audio_tail_pcm, 0, rem_cnt, self.audio_sample_rate)
                if use_aac
                else encode_alac_frame(self.audio_tail_pcm, 0, rem_cnt)
            )
            var dur_s = 1024 if use_aac else rem_cnt
            self.audio_sample_counts.append(dur_s)
            self.audio_packet_sizes.append(len(pkt))
            self.pending_audio_durations.append(dur_s)
            self.pending_audio_sizes.append(len(pkt))
            for j in range(len(pkt)):
                self.pending_audio_bytes.append(pkt[j])
            self.pending_audio_count += 1
            self.audio_tail_pcm.clear()

        if self.fragmented:
            if self.pending_video_count == 0 and self.pending_audio_count == 0:
                return True
            self.fragments_written += 1
            var frag = _build_fmp4_fragment(
                self.fragments_written,
                self.frag_video_dts,
                self.pending_video_sizes,
                self.pending_video_is_idr,
                self.pending_video_bytes,
                self.frag_audio_dts,
                self.pending_audio_durations,
                self.pending_audio_sizes,
                self.pending_audio_bytes,
            )
            if not _write_fd_all(self.fd, frag):
                return False
            self.file_cursor += len(frag)
            self.frag_video_dts += self.pending_video_count * 1000
            for i in range(len(self.pending_audio_durations)):
                self.frag_audio_dts += self.pending_audio_durations[i]
            self.pending_video_bytes.clear()
            self.pending_video_sizes.clear()
            self.pending_video_is_idr.clear()
            self.pending_video_count = 0
            self.pending_audio_bytes.clear()
            self.pending_audio_durations.clear()
            self.pending_audio_sizes.clear()
            self.pending_audio_count = 0
            self.chunks_flushed += 1
            return True

        var did_flush = False
        if self.pending_video_count > 0:
            self.video_chunk_offsets.append(self.file_cursor)
            self.video_chunk_counts.append(self.pending_video_count)
            if not _write_fd_all(self.fd, self.pending_video_bytes):
                return False
            self.file_cursor += len(self.pending_video_bytes)
            self.pending_video_bytes.clear()
            self.pending_video_sizes.clear()
            self.pending_video_is_idr.clear()
            self.pending_video_count = 0
            did_flush = True

        if self.pending_audio_count > 0:
            self.audio_chunk_offsets.append(self.file_cursor)
            self.audio_chunk_counts.append(self.pending_audio_count)
            if not _write_fd_all(self.fd, self.pending_audio_bytes):
                return False
            self.file_cursor += len(self.pending_audio_bytes)
            self.pending_audio_bytes.clear()
            self.pending_audio_durations.clear()
            self.pending_audio_sizes.clear()
            self.pending_audio_count = 0
            did_flush = True

        if did_flush:
            self.chunks_flushed += 1
        return True

    def abort(mut self):
        self._stop_slice_pool()
        if self.fd >= 0:
            close_fd(self.fd)
            self.fd = -1
        if self.faststart and self.staging_path.byte_length() > 0:
            _ = remove_file(self.staging_path)

    def finish(mut self) -> Tuple[Bool, Int]:
        """Flushes remaining data, writes final `moov` (faststart `moov`-before-`mdat`, tail `moov`, or fMP4), and fsyncs."""
        self._stop_slice_pool()
        if self.fd < 0:
            return (False, 0)
        if not self.flush_chunk(True):
            self.abort()
            return (False, 0)
        if self.frame_count == 0:
            self.abort()
            return (False, 0)

        if self.fragmented:
            _ = external_call["fsync", Int32](Int32(self.fd))
            close_fd(self.fd)
            self.fd = -1
            var par = parent_directory(self.path)
            if par.byte_length() > 0:
                _ = fsync_path(par, True)
            return (True, self.file_cursor)

        var has_audio = len(self.audio_packet_sizes) > 0 and self.audio_sample_rate > 0
        if self.faststart:
            # Close staging payload file, measure `moov`, shift chunk offsets by `ftyp + moov + 16`, stream to final file
            close_fd(self.fd)
            self.fd = -1
            var payload_bytes = self.file_cursor
            var moov_probe = _build_avc1_moov_box(
                self.width, self.height, self.fps, self.sps, self.pps,
                self.video_sample_sizes, self.sync_samples,
                self.video_chunk_counts, self.video_chunk_offsets,
                has_audio, self.audio_sample_rate,
                self.audio_sample_counts, self.audio_packet_sizes,
                self.audio_chunk_counts, self.audio_chunk_offsets,
                True,
                audio_codec=self.audio_codec,
            )
            var moov_size = len(moov_probe[0])
            var mdat_payload_base = len(self.ftyp_bytes) + moov_size + 16
            var shifted_v = List[Int](capacity=len(self.video_chunk_offsets))
            for i in range(len(self.video_chunk_offsets)):
                shifted_v.append(self.video_chunk_offsets[i] + mdat_payload_base)
            var shifted_a = List[Int](capacity=len(self.audio_chunk_offsets))
            for i in range(len(self.audio_chunk_offsets)):
                shifted_a.append(self.audio_chunk_offsets[i] + mdat_payload_base)
            var moov_final = _build_avc1_moov_box(
                self.width, self.height, self.fps, self.sps, self.pps,
                self.video_sample_sizes, self.sync_samples,
                self.video_chunk_counts, shifted_v,
                has_audio, self.audio_sample_rate,
                self.audio_sample_counts, self.audio_packet_sizes,
                self.audio_chunk_counts, shifted_a,
                True,
                audio_codec=self.audio_codec,
            )
            var moov_bytes = moov_final[0].copy()

            var out_fd = open_write(self.path)
            if out_fd < 0:
                _ = remove_file(self.staging_path)
                return (False, 0)
            var head = List[UInt8](capacity=len(self.ftyp_bytes) + len(moov_bytes) + 16)
            for i in range(len(self.ftyp_bytes)):
                head.append(self.ftyp_bytes[i])
            for i in range(len(moov_bytes)):
                head.append(moov_bytes[i])
            _append_be32(head, 1)
            _append_tag(head, "mdat")
            _append_be64(head, 16 + payload_bytes)
            if not _write_fd_all(out_fd, head):
                close_fd(out_fd)
                _ = remove_file(self.staging_path)
                return (False, 0)

            var in_fd = open_read(self.staging_path)
            if in_fd < 0:
                close_fd(out_fd)
                _ = remove_file(self.staging_path)
                return (False, 0)
            # Reuse a single 64 KiB buffer across the entire faststart copy (zero per-chunk allocations, #070)
            var copy_buf = List[UInt8](length=65536, fill=UInt8(0))
            var copy_ptr = Int(copy_buf.unsafe_ptr())
            var copied = 0
            while True:
                var nr = Int(
                    external_call["read", Int64](
                        Int32(in_fd), copy_buf.unsafe_ptr(), Int64(65536)
                    )
                )
                if nr <= 0:
                    break
                if not _write_fd_ptr_all(out_fd, copy_ptr, nr):
                    keep(copy_buf)
                    close_fd(in_fd)
                    close_fd(out_fd)
                    _ = remove_file(self.staging_path)
                    return (False, 0)
                copied += nr
            keep(copy_buf)
            close_fd(in_fd)
            _ = remove_file(self.staging_path)
            _ = external_call["fsync", Int32](Int32(out_fd))
            close_fd(out_fd)
            var par = parent_directory(self.path)
            if par.byte_length() > 0:
                _ = fsync_path(par, True)
            var total_out = len(head) + copied
            self.file_cursor = total_out
            return (True, total_out)

        # Back-patch 64-bit `mdat` largesize (`file_cursor - mdat_header_offset`)
        var mdat_total_size = self.file_cursor - self.mdat_header_offset
        var size_patch = List[UInt8](capacity=8)
        _append_be64(size_patch, mdat_total_size)
        if not _pwrite_fd_all(self.fd, size_patch, self.mdat_header_offset + 8):
            self.abort()
            return (False, 0)

        var moov_res = _build_avc1_moov_box(
            self.width,
            self.height,
            self.fps,
            self.sps,
            self.pps,
            self.video_sample_sizes,
            self.sync_samples,
            self.video_chunk_counts,
            self.video_chunk_offsets,
            has_audio,
            self.audio_sample_rate,
            self.audio_sample_counts,
            self.audio_packet_sizes,
            self.audio_chunk_counts,
            self.audio_chunk_offsets,
            True,  # Always use 64-bit `co64` for streaming >4GB-safe files
            audio_codec=self.audio_codec,
        )
        var moov_bytes = moov_res[0].copy()
        if not _write_fd_all(self.fd, moov_bytes):
            self.abort()
            return (False, 0)
        self.file_cursor += len(moov_bytes)

        _ = external_call["fsync", Int32](Int32(self.fd))
        close_fd(self.fd)
        self.fd = -1
        var par = parent_directory(self.path)
        if par.byte_length() > 0:
            _ = fsync_path(par, True)
        return (True, self.file_cursor)


def write_mp4_avc1_streaming(
    path: String,
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 30,
    audio_pcm_i16: List[Int16] = List[Int16](),
    audio_sample_rate: Int = 44100,
    chunk_frames: Int = 15,
    keyframe_interval: Int = 30,
    qp: Int = 26,
    faststart: Bool = True,
    fragmented: Bool = False,
    audio_codec: String = "alac",
) -> Tuple[Bool, Int]:
    """Streams ARGB video frames and interleaved ALAC or AAC-LC (`mp4a`) audio chunks directly to disk with O(chunk) RAM."""
    var n = len(frames)
    if n == 0 or width < 2 or height < 2:
        return (False, 0)
    var writer = Mp4StreamWriter(
        path,
        width,
        height,
        fps,
        keyframe_interval,
        audio_sample_rate,
        chunk_frames,
        qp,
        faststart,
        fragmented,
        audio_codec,
    )
    if not writer.open():
        return (False, 0)
    var total_audio = len(audio_pcm_i16)
    var audio_cursor = 0
    for fi in range(n):
        # Push matching audio slice for this frame BEFORE video auto-flush so chunks interleave tightly
        if total_audio > 0:
            var target_a = ((fi + 1) * total_audio) // n
            if target_a > audio_cursor:
                var slice_a = List[Int16](capacity=target_a - audio_cursor)
                for ai in range(audio_cursor, target_a):
                    slice_a.append(audio_pcm_i16[ai])
                if not writer.push_audio_pcm(slice_a):
                    writer.abort()
                    return (False, 0)
                audio_cursor = target_a
        if not writer.push_video_frame(frames[fi]):
            writer.abort()
            return (False, 0)
    return writer.finish()
