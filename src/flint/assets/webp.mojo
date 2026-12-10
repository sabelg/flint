"""Pure-Mojo WebP decoder (`VP8 ` lossy RFC 6386, `VP8L` lossless RFC 9649, and `VP8X`/`ALPH` extended container)."""

from std.math import max, min
from flint.assets.image import NativeImage


# ============================================================================
# 1. Public Magic Check & Common Helpers
# ============================================================================

comptime WEBP_MAX_DIM: Int = 16384
comptime WEBP_MAX_PIXELS: Int = 67_108_864


@always_inline
def is_webp_magic(data: List[UInt8]) -> Bool:
    """Returns True if `data` starts with a valid `RIFF....WEBP` 12-byte header."""
    if len(data) < 12:
        return False
    return (
        data[0] == 0x52
        and data[1] == 0x49
        and data[2] == 0x46
        and data[3] == 0x46
        and data[8] == 0x57
        and data[9] == 0x45
        and data[10] == 0x42
        and data[11] == 0x50
    )


@always_inline
def _u16_le(data: List[UInt8], off: Int) -> Int:
    if off < 0 or off + 2 > len(data):
        return 0
    return Int(data[off]) | (Int(data[off + 1]) << 8)


@always_inline
def _u24_le(data: List[UInt8], off: Int) -> Int:
    if off < 0 or off + 3 > len(data):
        return 0
    return Int(data[off]) | (Int(data[off + 1]) << 8) | (Int(data[off + 2]) << 16)


@always_inline
def _u32_le_u64(data: List[UInt8], off: Int) -> UInt64:
    if off < 0 or off + 4 > len(data):
        return 0
    return (
        UInt64(data[off])
        | (UInt64(data[off + 1]) << 8)
        | (UInt64(data[off + 2]) << 16)
        | (UInt64(data[off + 3]) << 24)
    )


@always_inline
def _fourcc_eq(data: List[UInt8], off: Int, b0: UInt8, b1: UInt8, b2: UInt8, b3: UInt8) -> Bool:
    if off < 0 or off + 4 > len(data):
        return False
    return data[off] == b0 and data[off + 1] == b1 and data[off + 2] == b2 and data[off + 3] == b3


@always_inline
def _valid_webp_dims(w: Int, h: Int) -> Bool:
    if w <= 0 or h <= 0 or w > WEBP_MAX_DIM or h > WEBP_MAX_DIM:
        return False
    return w <= WEBP_MAX_PIXELS // h


@always_inline
def _clamp255(v: Int) -> Int:
    if v < 0:
        return 0
    if v > 255:
        return 255
    return v


@always_inline
def _sclamp128(v: Int) -> Int:
    if v < -128:
        return -128
    if v > 127:
        return 127
    return v


@always_inline
def _iabs(v: Int) -> Int:
    return -v if v < 0 else v


def _finish_webp_image(
    var full_pixels: List[UInt32],
    width: Int,
    height: Int,
    maximum_size: Int,
) -> NativeImage:
    var image = NativeImage()
    if not _valid_webp_dims(width, height) or maximum_size <= 0:
        return image^
    if len(full_pixels) != width * height:
        return image^

    var scale = 1
    while (width + scale - 1) // scale > maximum_size or (height + scale - 1) // scale > maximum_size:
        scale *= 2

    image.width = (width + scale - 1) // scale
    image.height = (height + scale - 1) // scale
    image.bit_depth = 8

    if scale == 1:
        image.pixels = full_pixels^
    else:
        image.pixels = List[UInt32](length=image.width * image.height, fill=0xFFFFFFFF)
        for y in range(image.height):
            var sy0 = y * scale
            var sy1 = min(height, sy0 + scale)
            for x in range(image.width):
                var sx0 = x * scale
                var sx1 = min(width, sx0 + scale)
                var sa = 0
                var sr = 0
                var sg = 0
                var sb = 0
                var cnt = 0
                for sy in range(sy0, sy1):
                    var srow = sy * width
                    for sx in range(sx0, sx1):
                        var px = full_pixels[srow + sx]
                        sa += Int((px >> 24) & 0xFF)
                        sr += Int((px >> 16) & 0xFF)
                        sg += Int((px >> 8) & 0xFF)
                        sb += Int(px & 0xFF)
                        cnt += 1
                var half = cnt >> 1
                var da = UInt32((sa + half) // cnt)
                var dr = UInt32((sr + half) // cnt)
                var dg = UInt32((sg + half) // cnt)
                var db = UInt32((sb + half) // cnt)
                image.pixels[y * image.width + x] = (da << 24) | (dr << 16) | (dg << 8) | db

    image.valid = True
    return image^


# ============================================================================
# 2. RFC 6386 VP8 Lossy Decoder
# ============================================================================

comptime VP8_DC_QLOOKUP: Array[Int, 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17,
    18, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 25, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
    59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74,
    75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
    91, 93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118,
    122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
]

comptime VP8_AC_QLOOKUP: Array[Int, 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76,
    78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108,
    110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140, 143, 146, 149, 152,
    155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205, 209,
    213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
]

comptime VP8_ZIGZAG: Array[Int, 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
]

comptime VP8_COEFF_BANDS: Array[Int, 16] = [
    0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7,
]

comptime VP8_KF_YMODE_PROBS: Array[Int, 4] = [145, 156, 163, 128]
comptime VP8_KF_UVMODE_PROBS: Array[Int, 3] = [142, 114, 183]

# RFC 6386 §11.2: vp8_kf_bmode_prob[10][10][9] flattened (900 entries)
comptime VP8_KF_BMODE_PROBS: Array[UInt8, 900] = [
    # above = 0 (B_DC_PRED)
    231, 120, 48, 89, 115, 113, 120, 152, 112,
    152, 179, 64, 126, 170, 118, 46, 70, 95,
    175, 69, 143, 80, 85, 82, 72, 155, 103,
    56, 58, 10, 171, 218, 189, 17, 13, 152,
    144, 71, 10, 38, 171, 213, 144, 34, 26,
    114, 26, 17, 163, 44, 195, 21, 10, 173,
    121, 24, 80, 195, 26, 62, 44, 64, 85,
    170, 46, 55, 19, 136, 160, 33, 206, 71,
    63, 20, 8, 114, 114, 208, 12, 9, 226,
    81, 40, 11, 96, 182, 84, 29, 16, 36,
    # above = 1 (B_TM_PRED)
    134, 183, 89, 137, 98, 101, 106, 165, 148,
    72, 187, 100, 130, 157, 111, 32, 75, 80,
    66, 102, 167, 99, 74, 62, 40, 234, 128,
    41, 53, 9, 178, 241, 141, 26, 8, 107,
    104, 79, 12, 27, 217, 255, 87, 17, 7,
    74, 43, 26, 146, 73, 166, 49, 23, 157,
    65, 38, 105, 160, 51, 52, 31, 115, 128,
    87, 68, 71, 44, 114, 51, 15, 186, 23,
    47, 41, 14, 110, 182, 183, 21, 17, 194,
    66, 45, 25, 102, 197, 189, 23, 18, 22,
    # above = 2 (B_VE_PRED)
    88, 88, 147, 150, 42, 46, 45, 196, 205,
    43, 97, 183, 117, 85, 38, 35, 179, 61,
    39, 53, 200, 87, 26, 21, 43, 232, 171,
    56, 34, 51, 104, 114, 102, 29, 93, 77,
    107, 54, 32, 26, 51, 1, 81, 43, 31,
    39, 28, 85, 171, 58, 165, 90, 98, 64,
    34, 22, 116, 206, 23, 34, 43, 166, 73,
    68, 25, 106, 22, 64, 171, 36, 225, 114,
    34, 19, 21, 102, 132, 188, 16, 76, 124,
    62, 18, 78, 95, 85, 57, 50, 48, 51,
    # above = 3 (B_HE_PRED)
    193, 101, 35, 159, 215, 111, 89, 46, 111,
    60, 148, 31, 172, 219, 228, 21, 18, 111,
    112, 113, 77, 85, 179, 255, 38, 120, 114,
    40, 42, 1, 196, 245, 209, 10, 25, 109,
    100, 80, 8, 43, 154, 1, 51, 26, 71,
    88, 43, 29, 140, 166, 213, 37, 43, 154,
    61, 63, 30, 155, 67, 45, 68, 1, 209,
    142, 78, 78, 16, 255, 128, 34, 197, 171,
    41, 40, 5, 102, 211, 183, 4, 1, 221,
    51, 50, 17, 168, 209, 192, 23, 25, 82,
    # above = 4 (B_LD_PRED)
    125, 98, 42, 88, 104, 85, 117, 175, 82,
    95, 84, 53, 89, 128, 100, 113, 101, 45,
    75, 79, 123, 47, 51, 128, 81, 171, 1,
    57, 17, 5, 71, 102, 57, 53, 41, 49,
    115, 21, 2, 10, 102, 255, 166, 23, 6,
    38, 33, 13, 121, 57, 73, 26, 1, 85,
    41, 10, 67, 138, 77, 110, 90, 47, 114,
    101, 29, 16, 10, 85, 128, 101, 196, 26,
    57, 18, 10, 102, 102, 213, 34, 20, 43,
    117, 20, 15, 36, 163, 128, 68, 1, 26,
    # above = 5 (B_RD_PRED)
    138, 31, 36, 171, 27, 166, 38, 44, 229,
    67, 87, 58, 169, 82, 115, 26, 59, 179,
    63, 59, 90, 180, 59, 166, 93, 73, 154,
    40, 40, 21, 116, 143, 209, 34, 39, 175,
    57, 46, 22, 24, 128, 1, 54, 17, 37,
    47, 15, 16, 183, 34, 223, 49, 45, 183,
    46, 17, 33, 183, 6, 98, 15, 32, 183,
    65, 32, 73, 115, 28, 128, 23, 128, 205,
    40, 3, 9, 115, 51, 192, 18, 6, 223,
    87, 37, 9, 115, 59, 77, 64, 21, 47,
    # above = 6 (B_VR_PRED)
    104, 55, 44, 218, 9, 54, 53, 130, 226,
    64, 90, 70, 205, 40, 41, 23, 26, 57,
    54, 57, 112, 184, 5, 41, 38, 166, 213,
    30, 34, 26, 133, 152, 116, 10, 32, 134,
    75, 32, 12, 51, 192, 255, 160, 43, 51,
    39, 19, 53, 221, 26, 114, 32, 73, 255,
    31, 9, 65, 234, 2, 15, 1, 118, 73,
    88, 31, 35, 67, 102, 85, 55, 186, 85,
    56, 21, 23, 111, 59, 205, 45, 37, 192,
    55, 38, 70, 124, 73, 102, 1, 34, 98,
    # above = 7 (B_VL_PRED)
    102, 61, 71, 37, 34, 53, 31, 243, 192,
    69, 60, 71, 38, 73, 119, 28, 222, 37,
    68, 45, 128, 34, 1, 47, 11, 245, 171,
    62, 17, 19, 70, 146, 85, 55, 62, 70,
    75, 15, 9, 9, 64, 255, 184, 119, 16,
    37, 43, 37, 154, 100, 163, 85, 160, 1,
    63, 9, 92, 136, 28, 64, 32, 201, 85,
    86, 6, 28, 5, 64, 255, 25, 248, 1,
    56, 8, 17, 132, 137, 255, 55, 116, 128,
    58, 15, 20, 82, 135, 57, 26, 121, 40,
    # above = 8 (B_HD_PRED)
    164, 50, 31, 137, 154, 133, 25, 35, 218,
    51, 103, 44, 131, 131, 123, 31, 6, 158,
    86, 40, 64, 135, 148, 224, 45, 183, 128,
    22, 26, 17, 131, 240, 154, 14, 1, 209,
    83, 12, 13, 54, 192, 255, 68, 47, 28,
    45, 16, 21, 91, 64, 222, 7, 1, 197,
    56, 21, 39, 155, 60, 138, 23, 102, 213,
    85, 26, 85, 85, 128, 128, 32, 146, 171,
    18, 11, 7, 63, 144, 171, 4, 4, 246,
    35, 27, 10, 146, 174, 171, 12, 26, 128,
    # above = 9 (B_HU_PRED)
    190, 80, 35, 99, 180, 80, 126, 54, 45,
    85, 126, 47, 87, 176, 51, 41, 20, 32,
    101, 75, 128, 139, 118, 146, 116, 128, 85,
    56, 41, 15, 176, 236, 85, 37, 9, 62,
    146, 36, 19, 30, 171, 255, 97, 27, 20,
    71, 30, 17, 119, 118, 255, 17, 18, 138,
    101, 38, 60, 138, 55, 70, 43, 26, 142,
    138, 45, 61, 62, 219, 1, 81, 188, 64,
    32, 41, 20, 117, 151, 142, 20, 21, 163,
    112, 19, 12, 61, 195, 128, 48, 4, 24,
]

# RFC 6386 §13.4: vp8_coef_update_probs[4][8][3][11] flattened (1056 entries)
comptime VP8_COEFF_UPDATE_PROBS: Array[UInt8, 1056] = [
    # type 0: Y after Y2
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255,
    249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255,
    234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255,
    250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    # type 1: Y2
    217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255,
    234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255,
    255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    # type 2: UV
    186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255,
    234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255,
    251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255,
    255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255,
    255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    # type 3: Y (B_PRED)
    248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255,
    248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255,
    255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255,
    248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255,
    255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
]

# RFC 6386 §13.5: vp8_default_coef_probs[4][8][3][11] flattened (1056 entries)
comptime VP8_DEFAULT_COEFF_PROBS: Array[UInt8, 1056] = [
    # type 0: Y after Y2
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128,
    189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128,
    106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128,
    1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128,
    181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128,
    78, 134, 202, 247, 198, 180, 255, 219, 128, 128, 128,
    1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128,
    184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128,
    77, 110, 216, 255, 236, 230, 128, 128, 128, 128, 128,
    1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128,
    170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128,
    37, 116, 196, 243, 228, 255, 255, 255, 128, 128, 128,
    1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128,
    207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128,
    102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128,
    1, 152, 252, 255, 240, 255, 128, 128, 128, 128, 128,
    177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128,
    80, 129, 211, 255, 194, 224, 128, 128, 128, 128, 128,
    1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    # type 1: Y2
    198, 35, 237, 223, 193, 187, 162, 160, 145, 155, 62,
    131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1,
    68, 47, 146, 208, 149, 167, 221, 162, 255, 223, 128,
    1, 149, 241, 255, 221, 224, 255, 255, 128, 128, 128,
    184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128,
    81, 99, 181, 242, 176, 190, 249, 202, 255, 255, 128,
    1, 129, 232, 253, 214, 197, 242, 196, 255, 255, 128,
    99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128,
    23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128,
    1, 200, 246, 255, 234, 255, 128, 128, 128, 128, 128,
    109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128,
    44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128,
    1, 132, 239, 251, 219, 209, 255, 165, 128, 128, 128,
    94, 136, 225, 251, 218, 190, 255, 255, 128, 128, 128,
    22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128,
    1, 182, 249, 255, 232, 235, 128, 128, 128, 128, 128,
    124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128,
    35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128,
    1, 157, 247, 255, 236, 231, 255, 255, 128, 128, 128,
    121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128,
    45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128,
    1, 1, 251, 255, 213, 255, 128, 128, 128, 128, 128,
    203, 1, 248, 255, 255, 128, 128, 128, 128, 128, 128,
    137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128,
    # type 2: UV
    253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128,
    175, 13, 224, 243, 193, 185, 249, 198, 255, 255, 128,
    73, 17, 171, 221, 161, 179, 236, 167, 255, 234, 128,
    1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128,
    239, 90, 244, 250, 211, 209, 255, 255, 128, 128, 128,
    155, 77, 195, 248, 188, 195, 255, 255, 128, 128, 128,
    1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128,
    201, 51, 219, 255, 196, 186, 128, 128, 128, 128, 128,
    69, 46, 190, 239, 201, 218, 255, 228, 128, 128, 128,
    1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128,
    223, 165, 249, 255, 213, 255, 128, 128, 128, 128, 128,
    141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128,
    1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128,
    190, 36, 230, 255, 236, 255, 128, 128, 128, 128, 128,
    149, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    1, 134, 252, 255, 255, 128, 128, 128, 128, 128, 128,
    213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128,
    55, 93, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    # type 3: Y (B_PRED)
    202, 24, 213, 235, 186, 191, 220, 160, 240, 175, 255,
    126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128,
    61, 46, 138, 219, 151, 178, 240, 170, 255, 216, 128,
    1, 112, 230, 250, 199, 191, 247, 159, 255, 255, 128,
    166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128,
    39, 77, 162, 232, 172, 180, 245, 178, 255, 255, 128,
    1, 52, 220, 246, 198, 199, 249, 220, 255, 255, 128,
    124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128,
    24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128,
    1, 182, 225, 249, 219, 240, 255, 224, 128, 128, 128,
    149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128,
    28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128,
    1, 81, 230, 252, 204, 203, 255, 192, 128, 128, 128,
    123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128,
    20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128,
    1, 222, 248, 255, 216, 213, 128, 128, 128, 128, 128,
    168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128,
    47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128,
    1, 121, 236, 253, 212, 214, 255, 255, 128, 128, 128,
    141, 84, 213, 252, 201, 202, 255, 219, 128, 128, 128,
    42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128,
    1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    244, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128,
]

comptime VP8_CAT1_PROBS: Array[Int, 1] = [159]
comptime VP8_CAT2_PROBS: Array[Int, 2] = [165, 145]
comptime VP8_CAT3_PROBS: Array[Int, 3] = [173, 148, 140]
comptime VP8_CAT4_PROBS: Array[Int, 4] = [176, 155, 140, 135]
comptime VP8_CAT5_PROBS: Array[Int, 5] = [180, 157, 141, 134, 130]
comptime VP8_CAT6_PROBS: Array[Int, 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129]


struct _Vp8BoolDecoder(Copyable, Movable):
    var pos: Int
    var end: Int
    var range: Int
    var value: Int
    var bit_count: Int
    var eof_bytes: Int
    var valid: Bool

    def __init__(out self, data: List[UInt8], start: Int, end: Int):
        self.range = 255
        self.bit_count = 0
        self.eof_bytes = 0
        if start < 0 or end < start or end > len(data):
            self.pos = 0
            self.end = 0
            self.value = 0
            self.valid = False
            return
        self.end = end
        var b0 = Int(data[start]) if start < end else 0
        var b1 = Int(data[start + 1]) if start + 1 < end else 0
        self.value = (b0 << 8) | b1
        self.pos = min(end, start + 2)
        self.valid = True

    @always_inline
    def read_bit(mut self, data: List[UInt8], prob: Int) -> Int:
        var split = 1 + (((self.range - 1) * prob) >> 8)
        var bigsplit = split << 8
        var bit: Int
        if self.value >= bigsplit:
            self.range -= split
            self.value -= bigsplit
            bit = 1
        else:
            self.range = split
            bit = 0
        while self.range < 128:
            self.value <<= 1
            self.range <<= 1
            self.bit_count += 1
            if self.bit_count == 8:
                self.bit_count = 0
                if self.pos < self.end:
                    self.value |= Int(data[self.pos])
                    self.pos += 1
                else:
                    self.eof_bytes += 1
                    if self.eof_bytes > 4:
                        self.valid = False
        return bit

    @always_inline
    def read_uint(mut self, data: List[UInt8], n: Int) -> Int:
        var v = 0
        for _ in range(n):
            v = (v << 1) | self.read_bit(data, 128)
        return v

    @always_inline
    def read_signed(mut self, data: List[UInt8], n: Int) -> Int:
        var v = self.read_uint(data, n)
        if self.read_bit(data, 128) != 0:
            return -v
        return v


@always_inline
def _vp8_read_seg_id(mut bd: _Vp8BoolDecoder, data: List[UInt8], seg_probs: Array[Int, 3]) -> Int:
    if bd.read_bit(data, seg_probs[0]) == 0:
        return bd.read_bit(data, seg_probs[1])
    return 2 + bd.read_bit(data, seg_probs[2])


@always_inline
def _vp8_read_ymode(mut bd: _Vp8BoolDecoder, data: List[UInt8]) -> Int:
    if bd.read_bit(data, 145) == 0:
        return 4  # B_PRED
    if bd.read_bit(data, 156) == 0:
        if bd.read_bit(data, 163) == 0:
            return 0  # DC_PRED
        return 1  # V_PRED
    if bd.read_bit(data, 128) == 0:
        return 2  # H_PRED
    return 3  # TM_PRED


@always_inline
def _vp8_read_uvmode(mut bd: _Vp8BoolDecoder, data: List[UInt8]) -> Int:
    if bd.read_bit(data, 142) == 0:
        return 0  # DC_PRED
    if bd.read_bit(data, 114) == 0:
        return 1  # V_PRED
    if bd.read_bit(data, 183) == 0:
        return 2  # H_PRED
    return 3  # TM_PRED


@always_inline
def _vp8_read_bmode(
    mut bd: _Vp8BoolDecoder,
    data: List[UInt8],
    kf_bmode: Array[UInt8, 900],
    am: Int,
    lm: Int,
) -> Int:
    var base = (am * 10 + lm) * 9
    if bd.read_bit(data, Int(kf_bmode[base + 0])) == 0:
        return 0  # B_DC_PRED
    if bd.read_bit(data, Int(kf_bmode[base + 1])) == 0:
        return 1  # B_TM_PRED
    if bd.read_bit(data, Int(kf_bmode[base + 2])) == 0:
        return 2  # B_VE_PRED
    if bd.read_bit(data, Int(kf_bmode[base + 3])) == 0:
        if bd.read_bit(data, Int(kf_bmode[base + 4])) == 0:
            return 3  # B_HE_PRED
        if bd.read_bit(data, Int(kf_bmode[base + 5])) == 0:
            return 5  # B_RD_PRED
        return 6  # B_VR_PRED
    if bd.read_bit(data, Int(kf_bmode[base + 6])) == 0:
        return 4  # B_LD_PRED
    if bd.read_bit(data, Int(kf_bmode[base + 7])) == 0:
        return 7  # B_VL_PRED
    if bd.read_bit(data, Int(kf_bmode[base + 8])) == 0:
        return 8  # B_HD_PRED
    return 9  # B_HU_PRED


def _vp8_decode_block(
    mut bd: _Vp8BoolDecoder,
    data: List[UInt8],
    coeff_probs: List[UInt8],
    bands: Array[Int, 16],
    zigzag: Array[Int, 16],
    cat1: Array[Int, 1],
    cat2: Array[Int, 2],
    cat3: Array[Int, 3],
    cat4: Array[Int, 4],
    cat5: Array[Int, 5],
    cat6: Array[Int, 11],
    block_type: Int,
    start_idx: Int,
    ctx0: Int,
    dc_q: Int,
    ac_q: Int,
    mut coeffs: Array[Int, 16],
) -> Bool:
    for k in range(16):
        coeffs[k] = 0
    var i = start_idx
    var ctx = ctx0
    var skip_eob = False
    var has_nz = False

    while i < 16:
        var band = bands[i]
        var pbase = ((block_type * 8 + band) * 3 + ctx) * 11
        if not skip_eob:
            if bd.read_bit(data, Int(coeff_probs[pbase + 0])) == 0:
                break
        if bd.read_bit(data, Int(coeff_probs[pbase + 1])) == 0:
            ctx = 0
            skip_eob = True
            i += 1
            continue
        skip_eob = False
        var val: Int
        if bd.read_bit(data, Int(coeff_probs[pbase + 2])) == 0:
            val = 1
            ctx = 1
        else:
            ctx = 2
            if bd.read_bit(data, Int(coeff_probs[pbase + 3])) == 0:
                if bd.read_bit(data, Int(coeff_probs[pbase + 4])) == 0:
                    val = 2
                elif bd.read_bit(data, Int(coeff_probs[pbase + 5])) == 0:
                    val = 3
                else:
                    val = 4
            else:
                if bd.read_bit(data, Int(coeff_probs[pbase + 6])) == 0:
                    if bd.read_bit(data, Int(coeff_probs[pbase + 7])) == 0:
                        val = 5 + bd.read_bit(data, cat1[0])
                    else:
                        var v = (bd.read_bit(data, cat2[0]) << 1) | bd.read_bit(data, cat2[1])
                        val = 7 + v
                else:
                    if bd.read_bit(data, Int(coeff_probs[pbase + 8])) == 0:
                        if bd.read_bit(data, Int(coeff_probs[pbase + 9])) == 0:
                            var v = 0
                            for k in range(3):
                                v = (v << 1) | bd.read_bit(data, cat3[k])
                            val = 11 + v
                        else:
                            var v = 0
                            for k in range(4):
                                v = (v << 1) | bd.read_bit(data, cat4[k])
                            val = 19 + v
                    else:
                        if bd.read_bit(data, Int(coeff_probs[pbase + 10])) == 0:
                            var v = 0
                            for k in range(5):
                                v = (v << 1) | bd.read_bit(data, cat5[k])
                            val = 35 + v
                        else:
                            var v = 0
                            for k in range(11):
                                v = (v << 1) | bd.read_bit(data, cat6[k])
                            val = 67 + v
        if bd.read_bit(data, 128) != 0:
            val = -val
        var q = dc_q if i == 0 else ac_q
        coeffs[zigzag[i]] = val * q
        has_nz = True
        i += 1
    return has_nz


def _vp8_wht4x4(mut inp: Array[Int, 16], mut out_dc: Array[Int, 16]):
    var tmp = Array[Int, 16](fill=0)
    for i in range(4):
        var a0 = inp[i] + inp[12 + i]
        var b0 = inp[4 + i] + inp[8 + i]
        var c0 = inp[4 + i] - inp[8 + i]
        var d0 = inp[i] - inp[12 + i]
        tmp[i] = a0 + b0
        tmp[4 + i] = c0 + d0
        tmp[8 + i] = a0 - b0
        tmp[12 + i] = d0 - c0
    for i in range(4):
        var r = i * 4
        var a0 = tmp[r] + tmp[r + 3]
        var b0 = tmp[r + 1] + tmp[r + 2]
        var c0 = tmp[r + 1] - tmp[r + 2]
        var d0 = tmp[r] - tmp[r + 3]
        out_dc[r] = (a0 + b0 + 3) >> 3
        out_dc[r + 1] = (c0 + d0 + 3) >> 3
        out_dc[r + 2] = (a0 - b0 + 3) >> 3
        out_dc[r + 3] = (d0 - c0 + 3) >> 3


def _vp8_add_idct4x4(
    coeffs: Array[Int, 16],
    mut plane: List[UInt8],
    stride: Int,
    x0: Int,
    y0: Int,
):
    comptime COSPI8SQRT2MINUS1: Int = 20091
    comptime SINPI8SQRT2: Int = 35468

    var has_ac = False
    for k in range(1, 16):
        if coeffs[k] != 0:
            has_ac = True
            break
    if not has_ac:
        var dc = (coeffs[0] + 4) >> 3
        if dc == 0:
            return
        for r in range(4):
            var row = (y0 + r) * stride + x0
            for c in range(4):
                plane[row + c] = UInt8(_clamp255(Int(plane[row + c]) + dc))
        return

    var tmp = Array[Int, 16](fill=0)
    for i in range(4):
        var a1 = coeffs[i] + coeffs[8 + i]
        var b1 = coeffs[i] - coeffs[8 + i]
        var t1 = (coeffs[4 + i] * SINPI8SQRT2) >> 16
        var t2 = coeffs[12 + i] + ((coeffs[12 + i] * COSPI8SQRT2MINUS1) >> 16)
        var c1 = t1 - t2
        t1 = coeffs[4 + i] + ((coeffs[4 + i] * COSPI8SQRT2MINUS1) >> 16)
        t2 = (coeffs[12 + i] * SINPI8SQRT2) >> 16
        var d1 = t1 + t2
        tmp[i] = a1 + d1
        tmp[12 + i] = a1 - d1
        tmp[4 + i] = b1 + c1
        tmp[8 + i] = b1 - c1

    for i in range(4):
        var r = i * 4
        var a1 = tmp[r] + tmp[r + 2]
        var b1 = tmp[r] - tmp[r + 2]
        var t1 = (tmp[r + 1] * SINPI8SQRT2) >> 16
        var t2 = tmp[r + 3] + ((tmp[r + 3] * COSPI8SQRT2MINUS1) >> 16)
        var c1 = t1 - t2
        t1 = tmp[r + 1] + ((tmp[r + 1] * COSPI8SQRT2MINUS1) >> 16)
        t2 = (tmp[r + 3] * SINPI8SQRT2) >> 16
        var d1 = t1 + t2
        var dst = (y0 + i) * stride + x0
        plane[dst + 0] = UInt8(_clamp255(Int(plane[dst + 0]) + ((a1 + d1 + 4) >> 3)))
        plane[dst + 1] = UInt8(_clamp255(Int(plane[dst + 1]) + ((b1 + c1 + 4) >> 3)))
        plane[dst + 2] = UInt8(_clamp255(Int(plane[dst + 2]) + ((b1 - c1 + 4) >> 3)))
        plane[dst + 3] = UInt8(_clamp255(Int(plane[dst + 3]) + ((a1 - d1 + 4) >> 3)))


def _vp8_predict_block_nxn(
    mut plane: List[UInt8],
    stride: Int,
    mb_x: Int,
    mb_y: Int,
    n: Int,
    shift: Int,
    mode: Int,
):
    var x0 = mb_x * n
    var y0 = mb_y * n
    if mode == 0:  # DC_PRED
        var dc: Int
        if mb_x == 0 and mb_y == 0:
            dc = 128
        elif mb_x == 0:
            var s = 0
            var row_above = (y0 - 1) * stride + x0
            for c in range(n):
                s += Int(plane[row_above + c])
            dc = (s + (n >> 1)) >> shift
        elif mb_y == 0:
            var s = 0
            for r in range(n):
                s += Int(plane[(y0 + r) * stride + x0 - 1])
            dc = (s + (n >> 1)) >> shift
        else:
            var s = 0
            var row_above = (y0 - 1) * stride + x0
            for c in range(n):
                s += Int(plane[row_above + c])
            for r in range(n):
                s += Int(plane[(y0 + r) * stride + x0 - 1])
            dc = (s + n) >> (shift + 1)
        var v = UInt8(dc)
        for r in range(n):
            var dst = (y0 + r) * stride + x0
            for c in range(n):
                plane[dst + c] = v
    elif mode == 1:  # V_PRED
        if mb_y == 0:
            for r in range(n):
                var dst = (y0 + r) * stride + x0
                for c in range(n):
                    plane[dst + c] = 127
        else:
            var row_above = (y0 - 1) * stride + x0
            for r in range(n):
                var dst = (y0 + r) * stride + x0
                for c in range(n):
                    plane[dst + c] = plane[row_above + c]
    elif mode == 2:  # H_PRED
        for r in range(n):
            var v = UInt8(129) if mb_x == 0 else plane[(y0 + r) * stride + x0 - 1]
            var dst = (y0 + r) * stride + x0
            for c in range(n):
                plane[dst + c] = v
    else:  # TM_PRED
        var top_left = 127 if mb_y == 0 else (129 if mb_x == 0 else Int(plane[(y0 - 1) * stride + x0 - 1]))
        var row_above = (y0 - 1) * stride + x0
        for r in range(n):
            var left_v = 129 if mb_x == 0 else Int(plane[(y0 + r) * stride + x0 - 1])
            var dst = (y0 + r) * stride + x0
            for c in range(n):
                var above_v = 127 if mb_y == 0 else Int(plane[row_above + c])
                plane[dst + c] = UInt8(_clamp255(left_v + above_v - top_left))


@always_inline
def _avg2(a: Int, b: Int) -> Int:
    return (a + b + 1) >> 1


@always_inline
def _avg3(a: Int, b: Int, c: Int) -> Int:
    return (a + 2 * b + c + 2) >> 2


def _vp8_predict_4x4(
    mut plane: List[UInt8],
    stride: Int,
    mb_x: Int,
    mb_y: Int,
    bx: Int,
    by: Int,
    bmode: Int,
):
    var px = mb_x * 16 + bx * 4
    var py = mb_y * 16 + by * 4

    var a0 = 127
    var a1 = 127
    var a2 = 127
    var a3 = 127
    var a4 = 127
    var a5 = 127
    var a6 = 127
    var a7 = 127
    if py > 0:
        var r_abv = (py - 1) * stride
        a0 = Int(plane[r_abv + px + 0])
        a1 = Int(plane[r_abv + px + 1])
        a2 = Int(plane[r_abv + px + 2])
        a3 = Int(plane[r_abv + px + 3])
        if bx < 3:
            a4 = Int(plane[r_abv + px + 4])
            a5 = Int(plane[r_abv + px + 5])
            a6 = Int(plane[r_abv + px + 6])
            a7 = Int(plane[r_abv + px + 7])
        elif mb_y > 0:
            var r_mb_abv = (mb_y * 16 - 1) * stride
            var rx = mb_x * 16 + 16
            a4 = Int(plane[r_mb_abv + min(rx + 0, stride - 1)])
            a5 = Int(plane[r_mb_abv + min(rx + 1, stride - 1)])
            a6 = Int(plane[r_mb_abv + min(rx + 2, stride - 1)])
            a7 = Int(plane[r_mb_abv + min(rx + 3, stride - 1)])

    var l0 = 129
    var l1 = 129
    var l2 = 129
    var l3 = 129
    if px > 0:
        l0 = Int(plane[(py + 0) * stride + px - 1])
        l1 = Int(plane[(py + 1) * stride + px - 1])
        l2 = Int(plane[(py + 2) * stride + px - 1])
        l3 = Int(plane[(py + 3) * stride + px - 1])

    var p = 127 if py == 0 else (129 if px == 0 else Int(plane[(py - 1) * stride + px - 1]))

    var r0 = (py + 0) * stride + px
    var r1 = (py + 1) * stride + px
    var r2 = (py + 2) * stride + px
    var r3 = (py + 3) * stride + px

    if bmode == 0:  # B_DC_PRED
        var dc = UInt8((a0 + a1 + a2 + a3 + l0 + l1 + l2 + l3 + 4) >> 3)
        for c in range(4):
            plane[r0 + c] = dc
            plane[r1 + c] = dc
            plane[r2 + c] = dc
            plane[r3 + c] = dc
    elif bmode == 1:  # B_TM_PRED
        var as_: Array[Int, 4] = [a0, a1, a2, a3]
        var ls_: Array[Int, 4] = [l0, l1, l2, l3]
        for rr in range(4):
            var dst = (py + rr) * stride + px
            for cc in range(4):
                plane[dst + cc] = UInt8(_clamp255(ls_[rr] + as_[cc] - p))
    elif bmode == 2:  # B_VE_PRED
        var v0 = UInt8(_avg3(p, a0, a1))
        var v1 = UInt8(_avg3(a0, a1, a2))
        var v2 = UInt8(_avg3(a1, a2, a3))
        var v3 = UInt8(_avg3(a2, a3, a4))
        for rr in range(4):
            var dst = (py + rr) * stride + px
            plane[dst + 0] = v0
            plane[dst + 1] = v1
            plane[dst + 2] = v2
            plane[dst + 3] = v3
    elif bmode == 3:  # B_HE_PRED
        var h0 = UInt8(_avg3(p, l0, l1))
        var h1 = UInt8(_avg3(l0, l1, l2))
        var h2 = UInt8(_avg3(l1, l2, l3))
        var h3 = UInt8(_avg3(l2, l3, l3))
        for cc in range(4):
            plane[r0 + cc] = h0
            plane[r1 + cc] = h1
            plane[r2 + cc] = h2
            plane[r3 + cc] = h3
    elif bmode == 4:  # B_LD_PRED
        var d0 = UInt8(_avg3(a0, a1, a2))
        var d1 = UInt8(_avg3(a1, a2, a3))
        var d2 = UInt8(_avg3(a2, a3, a4))
        var d3 = UInt8(_avg3(a3, a4, a5))
        var d4 = UInt8(_avg3(a4, a5, a6))
        var d5 = UInt8(_avg3(a5, a6, a7))
        var d6 = UInt8(_avg3(a6, a7, a7))
        plane[r0 + 0] = d0; plane[r0 + 1] = d1; plane[r0 + 2] = d2; plane[r0 + 3] = d3
        plane[r1 + 0] = d1; plane[r1 + 1] = d2; plane[r1 + 2] = d3; plane[r1 + 3] = d4
        plane[r2 + 0] = d2; plane[r2 + 1] = d3; plane[r2 + 2] = d4; plane[r2 + 3] = d5
        plane[r3 + 0] = d3; plane[r3 + 1] = d4; plane[r3 + 2] = d5; plane[r3 + 3] = d6
    elif bmode == 5:  # B_RD_PRED
        var q0 = UInt8(_avg3(l3, l2, l1))
        var q1 = UInt8(_avg3(l2, l1, l0))
        var q2 = UInt8(_avg3(l1, l0, p))
        var q3 = UInt8(_avg3(l0, p, a0))
        var q4 = UInt8(_avg3(p, a0, a1))
        var q5 = UInt8(_avg3(a0, a1, a2))
        var q6 = UInt8(_avg3(a1, a2, a3))
        plane[r0 + 0] = q3; plane[r0 + 1] = q4; plane[r0 + 2] = q5; plane[r0 + 3] = q6
        plane[r1 + 0] = q2; plane[r1 + 1] = q3; plane[r1 + 2] = q4; plane[r1 + 3] = q5
        plane[r2 + 0] = q1; plane[r2 + 1] = q2; plane[r2 + 2] = q3; plane[r2 + 3] = q4
        plane[r3 + 0] = q0; plane[r3 + 1] = q1; plane[r3 + 2] = q2; plane[r3 + 3] = q3
    elif bmode == 6:  # B_VR_PRED
        var s0 = UInt8(_avg2(p, a0))
        var s1 = UInt8(_avg2(a0, a1))
        var s2 = UInt8(_avg2(a1, a2))
        var s3 = UInt8(_avg2(a2, a3))
        var s4 = UInt8(_avg3(l0, p, a0))
        var s5 = UInt8(_avg3(p, a0, a1))
        var s6 = UInt8(_avg3(a0, a1, a2))
        var s7 = UInt8(_avg3(a1, a2, a3))
        plane[r0 + 0] = s0; plane[r0 + 1] = s1; plane[r0 + 2] = s2; plane[r0 + 3] = s3
        plane[r1 + 0] = s4; plane[r1 + 1] = s5; plane[r1 + 2] = s6; plane[r1 + 3] = s7
        plane[r2 + 0] = UInt8(_avg3(l1, l0, p)); plane[r2 + 1] = s0; plane[r2 + 2] = s1; plane[r2 + 3] = s2
        plane[r3 + 0] = UInt8(_avg3(l2, l1, l0)); plane[r3 + 1] = s4; plane[r3 + 2] = s5; plane[r3 + 3] = s6
    elif bmode == 7:  # B_VL_PRED
        plane[r0 + 0] = UInt8(_avg2(a0, a1))
        plane[r0 + 1] = UInt8(_avg2(a1, a2))
        plane[r0 + 2] = UInt8(_avg2(a2, a3))
        plane[r0 + 3] = UInt8(_avg2(a3, a4))
        plane[r1 + 0] = UInt8(_avg3(a0, a1, a2))
        plane[r1 + 1] = UInt8(_avg3(a1, a2, a3))
        plane[r1 + 2] = UInt8(_avg3(a2, a3, a4))
        plane[r1 + 3] = UInt8(_avg3(a3, a4, a5))
        plane[r2 + 0] = UInt8(_avg2(a1, a2))
        plane[r2 + 1] = UInt8(_avg2(a2, a3))
        plane[r2 + 2] = UInt8(_avg2(a3, a4))
        plane[r2 + 3] = UInt8(_avg3(a4, a5, a6))
        plane[r3 + 0] = UInt8(_avg3(a1, a2, a3))
        plane[r3 + 1] = UInt8(_avg3(a2, a3, a4))
        plane[r3 + 2] = UInt8(_avg3(a3, a4, a5))
        plane[r3 + 3] = UInt8(_avg3(a5, a6, a7))
    elif bmode == 8:  # B_HD_PRED
        var t0 = UInt8(_avg2(l0, p))
        var t1 = UInt8(_avg3(l0, p, a0))
        var t2 = UInt8(_avg2(l1, l0))
        var t3 = UInt8(_avg3(l1, l0, p))
        var t4 = UInt8(_avg2(l2, l1))
        var t5 = UInt8(_avg3(l2, l1, l0))
        plane[r0 + 0] = t0; plane[r0 + 1] = t1; plane[r0 + 2] = UInt8(_avg3(p, a0, a1)); plane[r0 + 3] = UInt8(_avg3(a0, a1, a2))
        plane[r1 + 0] = t2; plane[r1 + 1] = t3; plane[r1 + 2] = t0; plane[r1 + 3] = t1
        plane[r2 + 0] = t4; plane[r2 + 1] = t5; plane[r2 + 2] = t2; plane[r2 + 3] = t3
        plane[r3 + 0] = UInt8(_avg2(l3, l2)); plane[r3 + 1] = UInt8(_avg3(l3, l2, l1)); plane[r3 + 2] = t4; plane[r3 + 3] = t5
    else:  # B_HU_PRED (9)
        var u0 = UInt8(_avg2(l0, l1))
        var u1 = UInt8(_avg3(l0, l1, l2))
        var u2 = UInt8(_avg2(l1, l2))
        var u3 = UInt8(_avg3(l1, l2, l3))
        var u4 = UInt8(_avg2(l2, l3))
        var u5 = UInt8(_avg3(l2, l3, l3))
        var u6 = UInt8(l3)
        plane[r0 + 0] = u0; plane[r0 + 1] = u1; plane[r0 + 2] = u2; plane[r0 + 3] = u3
        plane[r1 + 0] = u2; plane[r1 + 1] = u3; plane[r1 + 2] = u4; plane[r1 + 3] = u5
        plane[r2 + 0] = u4; plane[r2 + 1] = u5; plane[r2 + 2] = u6; plane[r2 + 3] = u6
        plane[r3 + 0] = u6; plane[r3 + 1] = u6; plane[r3 + 2] = u6; plane[r3 + 3] = u6


@always_inline
def _vp8_lf_mask(
    lim: Int,
    blim: Int,
    p3: Int,
    p2: Int,
    p1: Int,
    p0: Int,
    q0: Int,
    q1: Int,
    q2: Int,
    q3: Int,
) -> Bool:
    if _iabs(p0 - q0) * 2 + (_iabs(p1 - q1) >> 1) > blim:
        return False
    if _iabs(p3 - p2) > lim or _iabs(p2 - p1) > lim or _iabs(p1 - p0) > lim:
        return False
    if _iabs(q3 - q2) > lim or _iabs(q2 - q1) > lim or _iabs(q1 - q0) > lim:
        return False
    return True


@always_inline
def _vp8_lf_common_adjust(
    use_outer_taps: Bool,
    mut p1: Int,
    mut p0: Int,
    mut q0: Int,
    mut q1: Int,
):
    var t1 = _sclamp128(p1 - q1) if use_outer_taps else 0
    var a = _sclamp128(t1 + 3 * (q0 - p0))
    var b = _sclamp128(a + 3) >> 3
    a = _sclamp128(a + 4) >> 3
    q0 = _clamp255(q0 - a)
    p0 = _clamp255(p0 + b)
    if not use_outer_taps:
        var a2 = (a + 1) >> 1
        q1 = _clamp255(q1 - a2)
        p1 = _clamp255(p1 + a2)


@always_inline
def _vp8_lf_mbfilter(
    mut p2: Int,
    mut p1: Int,
    mut p0: Int,
    mut q0: Int,
    mut q1: Int,
    mut q2: Int,
):
    var a = _sclamp128(_sclamp128(p1 - q1) + 3 * (q0 - p0))
    var u0 = _sclamp128((27 * a + 63) >> 7)
    q0 = _clamp255(q0 - u0)
    p0 = _clamp255(p0 + u0)
    var u1 = _sclamp128((18 * a + 63) >> 7)
    q1 = _clamp255(q1 - u1)
    p1 = _clamp255(p1 + u1)
    var u2 = _sclamp128((9 * a + 63) >> 7)
    q2 = _clamp255(q2 - u2)
    p2 = _clamp255(p2 + u2)


def _vp8_filter_edge_v(
    mut plane: List[UInt8],
    stride: Int,
    edge_x: Int,
    y_start: Int,
    count: Int,
    lim: Int,
    blim: Int,
    hev_thresh: Int,
    is_mb: Bool,
    simple: Bool,
):
    for i in range(count):
        var row = (y_start + i) * stride + edge_x
        var p1 = Int(plane[row - 2])
        var p0 = Int(plane[row - 1])
        var q0 = Int(plane[row + 0])
        var q1 = Int(plane[row + 1])
        if simple:
            if _iabs(p0 - q0) * 2 + (_iabs(p1 - q1) >> 1) <= blim:
                _vp8_lf_common_adjust(True, p1, p0, q0, q1)
                plane[row - 1] = UInt8(p0)
                plane[row + 0] = UInt8(q0)
        else:
            var p3 = Int(plane[row - 4])
            var p2 = Int(plane[row - 3])
            var q2 = Int(plane[row + 2])
            var q3 = Int(plane[row + 3])
            if _vp8_lf_mask(lim, blim, p3, p2, p1, p0, q0, q1, q2, q3):
                var hev = _iabs(p1 - p0) > hev_thresh or _iabs(q1 - q0) > hev_thresh
                if is_mb:
                    if hev:
                        _vp8_lf_common_adjust(True, p1, p0, q0, q1)
                        plane[row - 1] = UInt8(p0)
                        plane[row + 0] = UInt8(q0)
                    else:
                        _vp8_lf_mbfilter(p2, p1, p0, q0, q1, q2)
                        plane[row - 3] = UInt8(p2)
                        plane[row - 2] = UInt8(p1)
                        plane[row - 1] = UInt8(p0)
                        plane[row + 0] = UInt8(q0)
                        plane[row + 1] = UInt8(q1)
                        plane[row + 2] = UInt8(q2)
                else:
                    _vp8_lf_common_adjust(hev, p1, p0, q0, q1)
                    plane[row - 2] = UInt8(p1)
                    plane[row - 1] = UInt8(p0)
                    plane[row + 0] = UInt8(q0)
                    plane[row + 1] = UInt8(q1)


def _vp8_filter_edge_h(
    mut plane: List[UInt8],
    stride: Int,
    x_start: Int,
    edge_y: Int,
    count: Int,
    lim: Int,
    blim: Int,
    hev_thresh: Int,
    is_mb: Bool,
    simple: Bool,
):
    var s1 = stride
    var s2 = stride * 2
    var s3 = stride * 3
    var s4 = stride * 4
    var base = edge_y * stride + x_start
    for i in range(count):
        var idx = base + i
        var p1 = Int(plane[idx - s2])
        var p0 = Int(plane[idx - s1])
        var q0 = Int(plane[idx])
        var q1 = Int(plane[idx + s1])
        if simple:
            if _iabs(p0 - q0) * 2 + (_iabs(p1 - q1) >> 1) <= blim:
                _vp8_lf_common_adjust(True, p1, p0, q0, q1)
                plane[idx - s1] = UInt8(p0)
                plane[idx] = UInt8(q0)
        else:
            var p3 = Int(plane[idx - s4])
            var p2 = Int(plane[idx - s3])
            var q2 = Int(plane[idx + s2])
            var q3 = Int(plane[idx + s3])
            if _vp8_lf_mask(lim, blim, p3, p2, p1, p0, q0, q1, q2, q3):
                var hev = _iabs(p1 - p0) > hev_thresh or _iabs(q1 - q0) > hev_thresh
                if is_mb:
                    if hev:
                        _vp8_lf_common_adjust(True, p1, p0, q0, q1)
                        plane[idx - s1] = UInt8(p0)
                        plane[idx] = UInt8(q0)
                    else:
                        _vp8_lf_mbfilter(p2, p1, p0, q0, q1, q2)
                        plane[idx - s3] = UInt8(p2)
                        plane[idx - s2] = UInt8(p1)
                        plane[idx - s1] = UInt8(p0)
                        plane[idx] = UInt8(q0)
                        plane[idx + s1] = UInt8(q1)
                        plane[idx + s2] = UInt8(q2)
                else:
                    _vp8_lf_common_adjust(hev, p1, p0, q0, q1)
                    plane[idx - s2] = UInt8(p1)
                    plane[idx - s1] = UInt8(p0)
                    plane[idx] = UInt8(q0)
                    plane[idx + s1] = UInt8(q1)


def _vp8_yuv420_to_argb(
    y_plane: List[UInt8],
    u_plane: List[UInt8],
    v_plane: List[UInt8],
    y_stride: Int,
    uv_stride: Int,
    width: Int,
    height: Int,
) -> List[UInt32]:
    var pixels = List[UInt32](length=width * height, fill=0xFF000000)
    var uv_w = (width + 1) >> 1
    var uv_h = (height + 1) >> 1
    for y in range(height):
        var y_row = y * y_stride
        var dst_row = y * width
        var y_near = y >> 1
        var y_far = y_near
        if (y & 1) == 1:
            y_far = min(uv_h - 1, y_near + 1)
        elif y > 0:
            y_far = y_near - 1
        var uv_r0 = y_near * uv_stride
        var uv_r1 = y_far * uv_stride
        for x in range(width):
            var x_near = x >> 1
            var x_far = x_near
            if (x & 1) == 1:
                x_far = min(uv_w - 1, x_near + 1)
            elif x > 0:
                x_far = x_near - 1
            var u_val = (
                9 * Int(u_plane[uv_r0 + x_near])
                + 3 * Int(u_plane[uv_r0 + x_far])
                + 3 * Int(u_plane[uv_r1 + x_near])
                + Int(u_plane[uv_r1 + x_far])
                + 8
            ) >> 4
            var v_val = (
                9 * Int(v_plane[uv_r0 + x_near])
                + 3 * Int(v_plane[uv_r0 + x_far])
                + 3 * Int(v_plane[uv_r1 + x_near])
                + Int(v_plane[uv_r1 + x_far])
                + 8
            ) >> 4
            var yy = 76309 * (Int(y_plane[y_row + x]) - 16) + 32768
            var uu = u_val - 128
            var vv = v_val - 128
            var r = _clamp255((yy + 104597 * vv) >> 16)
            var g = _clamp255((yy - 25674 * uu - 53278 * vv) >> 16)
            var b = _clamp255((yy + 132201 * uu) >> 16)
            pixels[dst_row + x] = UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)
    return pixels^


def _decode_vp8_frame(
    data: List[UInt8],
    vp8_start: Int,
    vp8_end: Int,
) -> Tuple[Bool, Int, Int, List[UInt32]]:
    var empty_px = List[UInt32]()
    if vp8_start < 0 or vp8_end > len(data) or vp8_end - vp8_start < 10:
        return (False, 0, 0, empty_px^)

    var tag = Int(data[vp8_start]) | (Int(data[vp8_start + 1]) << 8) | (Int(data[vp8_start + 2]) << 16)
    var frame_type = tag & 1
    var version = (tag >> 1) & 7
    var show_frame = (tag >> 4) & 1
    var first_part_size = tag >> 5
    if frame_type != 0 or version > 3 or show_frame == 0:
        return (False, 0, 0, empty_px^)

    if data[vp8_start + 3] != 0x9D or data[vp8_start + 4] != 0x01 or data[vp8_start + 5] != 0x2A:
        return (False, 0, 0, empty_px^)

    var raw_w = _u16_le(data, vp8_start + 6)
    var raw_h = _u16_le(data, vp8_start + 8)
    var width = raw_w & 0x3FFF
    var height = raw_h & 0x3FFF
    if not _valid_webp_dims(width, height):
        return (False, 0, 0, empty_px^)
    if first_part_size <= 0 or vp8_start + 10 + first_part_size > vp8_end:
        return (False, 0, 0, empty_px^)

    var bd0 = _Vp8BoolDecoder(data, vp8_start + 10, vp8_start + 10 + first_part_size)
    if not bd0.valid:
        return (False, 0, 0, empty_px^)

    _ = bd0.read_bit(data, 128)  # color_space
    _ = bd0.read_bit(data, 128)  # clamping_type

    # Segmentation (§9.3)
    var seg_enabled = bd0.read_bit(data, 128)
    var seg_update_map = 0
    var seg_abs_mode = 0
    var seg_q = Array[Int, 4](fill=0)
    var seg_lf = Array[Int, 4](fill=0)
    var seg_probs = Array[Int, 3](fill=255)
    if seg_enabled != 0:
        seg_update_map = bd0.read_bit(data, 128)
        var seg_update_data = bd0.read_bit(data, 128)
        if seg_update_data != 0:
            seg_abs_mode = bd0.read_bit(data, 128)
            for i in range(4):
                if bd0.read_bit(data, 128) != 0:
                    seg_q[i] = bd0.read_signed(data, 7)
            for i in range(4):
                if bd0.read_bit(data, 128) != 0:
                    seg_lf[i] = bd0.read_signed(data, 6)
        if seg_update_map != 0:
            for i in range(3):
                if bd0.read_bit(data, 128) != 0:
                    seg_probs[i] = bd0.read_uint(data, 8)
                else:
                    seg_probs[i] = 255

    # Loop Filter (§9.4)
    var filter_type = bd0.read_bit(data, 128)
    var loop_filter_level = bd0.read_uint(data, 6)
    var sharpness_level = bd0.read_uint(data, 3)
    var mode_ref_lf_delta_enabled = bd0.read_bit(data, 128)
    var ref_lf_deltas = Array[Int, 4](fill=0)
    var mode_lf_deltas = Array[Int, 4](fill=0)
    if mode_ref_lf_delta_enabled != 0:
        if bd0.read_bit(data, 128) != 0:
            for i in range(4):
                if bd0.read_bit(data, 128) != 0:
                    ref_lf_deltas[i] = bd0.read_signed(data, 6)
            for i in range(4):
                if bd0.read_bit(data, 128) != 0:
                    mode_lf_deltas[i] = bd0.read_signed(data, 6)

    # Token Partitions (§9.5)
    var log2_parts = bd0.read_uint(data, 2)
    var num_parts = 1 << log2_parts
    var part_tbl_off = vp8_start + 10 + first_part_size
    if part_tbl_off + 3 * (num_parts - 1) > vp8_end:
        return (False, 0, 0, empty_px^)

    var part_decoders = List[_Vp8BoolDecoder](capacity=num_parts)
    var cur = part_tbl_off + 3 * (num_parts - 1)
    for p in range(num_parts - 1):
        var psz = _u24_le(data, part_tbl_off + p * 3)
        if psz < 0 or cur + psz > vp8_end:
            return (False, 0, 0, empty_px^)
        part_decoders.append(_Vp8BoolDecoder(data, cur, cur + psz))
        cur += psz
    part_decoders.append(_Vp8BoolDecoder(data, cur, vp8_end))

    # Quantizer Indices (§9.6 & §14.1)
    var y_ac_qi = bd0.read_uint(data, 7)
    var y_dc_delta = bd0.read_signed(data, 4) if bd0.read_bit(data, 128) != 0 else 0
    var y2_dc_delta = bd0.read_signed(data, 4) if bd0.read_bit(data, 128) != 0 else 0
    var y2_ac_delta = bd0.read_signed(data, 4) if bd0.read_bit(data, 128) != 0 else 0
    var uv_dc_delta = bd0.read_signed(data, 4) if bd0.read_bit(data, 128) != 0 else 0
    var uv_ac_delta = bd0.read_signed(data, 4) if bd0.read_bit(data, 128) != 0 else 0

    var dc_q_tbl = materialize[VP8_DC_QLOOKUP]()
    var ac_q_tbl = materialize[VP8_AC_QLOOKUP]()
    var q_ydc = Array[Int, 4](fill=0)
    var q_yac = Array[Int, 4](fill=0)
    var q_y2dc = Array[Int, 4](fill=0)
    var q_y2ac = Array[Int, 4](fill=0)
    var q_uvdc = Array[Int, 4](fill=0)
    var q_uvac = Array[Int, 4](fill=0)
    for s in range(4):
        var qi = y_ac_qi
        if seg_enabled != 0:
            qi = seg_q[s] if seg_abs_mode != 0 else y_ac_qi + seg_q[s]
        qi = max(0, min(127, qi))
        q_ydc[s] = dc_q_tbl[max(0, min(127, qi + y_dc_delta))]
        q_yac[s] = ac_q_tbl[qi]
        q_y2dc[s] = dc_q_tbl[max(0, min(127, qi + y2_dc_delta))] * 2
        q_y2ac[s] = max(8, (ac_q_tbl[max(0, min(127, qi + y2_ac_delta))] * 155) // 100)
        q_uvdc[s] = min(132, dc_q_tbl[max(0, min(127, qi + uv_dc_delta))])
        q_uvac[s] = ac_q_tbl[max(0, min(127, qi + uv_ac_delta))]

    # Coefficient probabilities (§9.7-9.10)
    _ = bd0.read_bit(data, 128)  # refresh_entropy_probs
    var def_cp = materialize[VP8_DEFAULT_COEFF_PROBS]()
    var upd_cp = materialize[VP8_COEFF_UPDATE_PROBS]()
    var coeff_probs = List[UInt8](capacity=1056)
    for k in range(1056):
        coeff_probs.append(def_cp[k])
    for k in range(1056):
        if bd0.read_bit(data, Int(upd_cp[k])) != 0:
            coeff_probs[k] = UInt8(bd0.read_uint(data, 8))

    var kf_bmode = materialize[VP8_KF_BMODE_PROBS]()
    var bands = materialize[VP8_COEFF_BANDS]()
    var zigzag = materialize[VP8_ZIGZAG]()
    var cat1 = materialize[VP8_CAT1_PROBS]()
    var cat2 = materialize[VP8_CAT2_PROBS]()
    var cat3 = materialize[VP8_CAT3_PROBS]()
    var cat4 = materialize[VP8_CAT4_PROBS]()
    var cat5 = materialize[VP8_CAT5_PROBS]()
    var cat6 = materialize[VP8_CAT6_PROBS]()

    var mb_no_skip_coeff = bd0.read_bit(data, 128)
    var prob_skip_false = bd0.read_uint(data, 8) if mb_no_skip_coeff != 0 else 0
    if not bd0.valid:
        return (False, 0, 0, empty_px^)

    var mb_cols = (width + 15) >> 4
    var mb_rows = (height + 15) >> 4
    var y_stride = mb_cols * 16
    var y_rows = mb_rows * 16
    var uv_stride = mb_cols * 8
    var uv_rows = mb_rows * 8

    var y_plane = List[UInt8](length=y_stride * y_rows, fill=128)
    var u_plane = List[UInt8](length=uv_stride * uv_rows, fill=128)
    var v_plane = List[UInt8](length=uv_stride * uv_rows, fill=128)

    var above_b_modes = List[Int](length=mb_cols * 4, fill=0)
    var above_y2_nz = List[Int](length=mb_cols, fill=0)
    var above_y_nz = List[Int](length=mb_cols * 4, fill=0)
    var above_u_nz = List[Int](length=mb_cols * 2, fill=0)
    var above_v_nz = List[Int](length=mb_cols * 2, fill=0)

    var total_mbs = mb_cols * mb_rows
    var mb_seg_id = List[UInt8](length=total_mbs, fill=0)
    var mb_y_mode = List[UInt8](length=total_mbs, fill=0)
    var mb_has_nz = List[UInt8](length=total_mbs, fill=0)

    var y2_coeffs = Array[Int, 16](fill=0)
    var y2_dc = Array[Int, 16](fill=0)
    var blk_coeffs = Array[Int, 16](fill=0)
    var y_block_coeffs = List[Int](length=16 * 16, fill=0)

    for mb_y in range(mb_rows):
        var left_b_modes = Array[Int, 4](fill=0)
        var left_y2_nz = 0
        var left_y_nz = Array[Int, 4](fill=0)
        var left_u_nz = Array[Int, 2](fill=0)
        var left_v_nz = Array[Int, 2](fill=0)
        var p_idx = mb_y & (num_parts - 1)

        for mb_x in range(mb_cols):
            var mb_idx = mb_y * mb_cols + mb_x
            var seg_id = 0
            if seg_enabled != 0 and seg_update_map != 0:
                seg_id = _vp8_read_seg_id(bd0, data, seg_probs)
            var mb_skip = bd0.read_bit(data, prob_skip_false) if mb_no_skip_coeff != 0 else 0
            var y_mode = _vp8_read_ymode(bd0, data)

            var b_modes = Array[Int, 16](fill=0)
            if y_mode == 4:
                for by in range(4):
                    for bx in range(4):
                        var am = above_b_modes[mb_x * 4 + bx]
                        var lm = left_b_modes[by]
                        var bm = _vp8_read_bmode(bd0, data, kf_bmode, am, lm)
                        b_modes[by * 4 + bx] = bm
                        above_b_modes[mb_x * 4 + bx] = bm
                        left_b_modes[by] = bm
            else:
                var mapped = 0
                if y_mode == 1:
                    mapped = 2  # B_VE_PRED
                elif y_mode == 2:
                    mapped = 3  # B_HE_PRED
                elif y_mode == 3:
                    mapped = 1  # B_TM_PRED
                for k in range(4):
                    above_b_modes[mb_x * 4 + k] = mapped
                    left_b_modes[k] = mapped

            var uv_mode = _vp8_read_uvmode(bd0, data)
            if not bd0.valid:
                return (False, 0, 0, empty_px^)

            mb_seg_id[mb_idx] = UInt8(seg_id)
            mb_y_mode[mb_idx] = UInt8(y_mode)

            var has_nz_coeffs = False
            if mb_skip != 0:
                for k in range(4):
                    above_y_nz[mb_x * 4 + k] = 0
                    left_y_nz[k] = 0
                for k in range(2):
                    above_u_nz[mb_x * 2 + k] = 0
                    left_u_nz[k] = 0
                    above_v_nz[mb_x * 2 + k] = 0
                    left_v_nz[k] = 0
                if y_mode != 4:
                    above_y2_nz[mb_x] = 0
                    left_y2_nz = 0
            else:
                if y_mode != 4:
                    var ctx_y2 = above_y2_nz[mb_x] + left_y2_nz
                    var y2_nz = _vp8_decode_block(
                        part_decoders[p_idx],
                        data,
                        coeff_probs,
                        bands,
                        zigzag,
                        cat1,
                        cat2,
                        cat3,
                        cat4,
                        cat5,
                        cat6,
                        1,
                        0,
                        ctx_y2,
                        q_y2dc[seg_id],
                        q_y2ac[seg_id],
                        y2_coeffs,
                    )
                    var y2_nz_i = 1 if y2_nz else 0
                    above_y2_nz[mb_x] = y2_nz_i
                    left_y2_nz = y2_nz_i
                    if y2_nz:
                        has_nz_coeffs = True
                    _vp8_wht4x4(y2_coeffs, y2_dc)

                    for by in range(4):
                        for bx in range(4):
                            var k = by * 4 + bx
                            var ctx_y = above_y_nz[mb_x * 4 + bx] + left_y_nz[by]
                            var y_nz = _vp8_decode_block(
                                part_decoders[p_idx],
                                data,
                                coeff_probs,
                                bands,
                                zigzag,
                                cat1,
                                cat2,
                                cat3,
                                cat4,
                                cat5,
                                cat6,
                                0,
                                1,
                                ctx_y,
                                q_ydc[seg_id],
                                q_yac[seg_id],
                                blk_coeffs,
                            )
                            var y_nz_i = 1 if y_nz else 0
                            above_y_nz[mb_x * 4 + bx] = y_nz_i
                            left_y_nz[by] = y_nz_i
                            if y_nz:
                                has_nz_coeffs = True
                            blk_coeffs[0] = y2_dc[k]
                            var bbase = k * 16
                            for ci in range(16):
                                y_block_coeffs[bbase + ci] = blk_coeffs[ci]
                else:
                    for by in range(4):
                        for bx in range(4):
                            var k = by * 4 + bx
                            var ctx_y = above_y_nz[mb_x * 4 + bx] + left_y_nz[by]
                            var y_nz = _vp8_decode_block(
                                part_decoders[p_idx],
                                data,
                                coeff_probs,
                                bands,
                                zigzag,
                                cat1,
                                cat2,
                                cat3,
                                cat4,
                                cat5,
                                cat6,
                                3,
                                0,
                                ctx_y,
                                q_ydc[seg_id],
                                q_yac[seg_id],
                                blk_coeffs,
                            )
                            var y_nz_i = 1 if y_nz else 0
                            above_y_nz[mb_x * 4 + bx] = y_nz_i
                            left_y_nz[by] = y_nz_i
                            if y_nz:
                                has_nz_coeffs = True
                            var bbase = k * 16
                            for ci in range(16):
                                y_block_coeffs[bbase + ci] = blk_coeffs[ci]

                # Luma prediction + reconstruction
                if y_mode != 4:
                    _vp8_predict_block_nxn(y_plane, y_stride, mb_x, mb_y, 16, 4, y_mode)
                    for by in range(4):
                        for bx in range(4):
                            var bbase = (by * 4 + bx) * 16
                            for ci in range(16):
                                blk_coeffs[ci] = y_block_coeffs[bbase + ci]
                            _vp8_add_idct4x4(blk_coeffs, y_plane, y_stride, mb_x * 16 + bx * 4, mb_y * 16 + by * 4)
                else:
                    for by in range(4):
                        for bx in range(4):
                            var k = by * 4 + bx
                            _vp8_predict_4x4(y_plane, y_stride, mb_x, mb_y, bx, by, b_modes[k])
                            var bbase = k * 16
                            for ci in range(16):
                                blk_coeffs[ci] = y_block_coeffs[bbase + ci]
                            _vp8_add_idct4x4(blk_coeffs, y_plane, y_stride, mb_x * 16 + bx * 4, mb_y * 16 + by * 4)

                # Chroma U & V
                _vp8_predict_block_nxn(u_plane, uv_stride, mb_x, mb_y, 8, 3, uv_mode)
                for by in range(2):
                    for bx in range(2):
                        var ctx_u = above_u_nz[mb_x * 2 + bx] + left_u_nz[by]
                        var u_nz = _vp8_decode_block(
                            part_decoders[p_idx],
                            data,
                            coeff_probs,
                            bands,
                            zigzag,
                            cat1,
                            cat2,
                            cat3,
                            cat4,
                            cat5,
                            cat6,
                            2,
                            0,
                            ctx_u,
                            q_uvdc[seg_id],
                            q_uvac[seg_id],
                            blk_coeffs,
                        )
                        var u_nz_i = 1 if u_nz else 0
                        above_u_nz[mb_x * 2 + bx] = u_nz_i
                        left_u_nz[by] = u_nz_i
                        if u_nz:
                            has_nz_coeffs = True
                        _vp8_add_idct4x4(blk_coeffs, u_plane, uv_stride, mb_x * 8 + bx * 4, mb_y * 8 + by * 4)

                _vp8_predict_block_nxn(v_plane, uv_stride, mb_x, mb_y, 8, 3, uv_mode)
                for by in range(2):
                    for bx in range(2):
                        var ctx_v = above_v_nz[mb_x * 2 + bx] + left_v_nz[by]
                        var v_nz = _vp8_decode_block(
                            part_decoders[p_idx],
                            data,
                            coeff_probs,
                            bands,
                            zigzag,
                            cat1,
                            cat2,
                            cat3,
                            cat4,
                            cat5,
                            cat6,
                            2,
                            0,
                            ctx_v,
                            q_uvdc[seg_id],
                            q_uvac[seg_id],
                            blk_coeffs,
                        )
                        var v_nz_i = 1 if v_nz else 0
                        above_v_nz[mb_x * 2 + bx] = v_nz_i
                        left_v_nz[by] = v_nz_i
                        if v_nz:
                            has_nz_coeffs = True
                        _vp8_add_idct4x4(blk_coeffs, v_plane, uv_stride, mb_x * 8 + bx * 4, mb_y * 8 + by * 4)

                if not part_decoders[p_idx].valid:
                    return (False, 0, 0, empty_px^)

            if mb_skip != 0:
                if y_mode != 4:
                    _vp8_predict_block_nxn(y_plane, y_stride, mb_x, mb_y, 16, 4, y_mode)
                else:
                    for by in range(4):
                        for bx in range(4):
                            _vp8_predict_4x4(y_plane, y_stride, mb_x, mb_y, bx, by, b_modes[by * 4 + bx])
                _vp8_predict_block_nxn(u_plane, uv_stride, mb_x, mb_y, 8, 3, uv_mode)
                _vp8_predict_block_nxn(v_plane, uv_stride, mb_x, mb_y, 8, 3, uv_mode)

            mb_has_nz[mb_idx] = UInt8(1) if has_nz_coeffs else UInt8(0)

    # Deblocking Loop Filter (§15)
    if version < 2:
        var simple = filter_type == 1
        for mb_y in range(mb_rows):
            for mb_x in range(mb_cols):
                var mb_idx = mb_y * mb_cols + mb_x
                var seg_id = Int(mb_seg_id[mb_idx])
                var y_mode = Int(mb_y_mode[mb_idx])
                var has_nz = mb_has_nz[mb_idx] != 0

                var lvl = loop_filter_level
                if seg_enabled != 0:
                    lvl = seg_lf[seg_id] if seg_abs_mode != 0 else loop_filter_level + seg_lf[seg_id]
                lvl = max(0, min(63, lvl))
                if mode_ref_lf_delta_enabled != 0:
                    lvl += ref_lf_deltas[0]
                    if y_mode == 4:
                        lvl += mode_lf_deltas[0]
                    lvl = max(0, min(63, lvl))
                if lvl == 0:
                    continue

                var interior = lvl
                if sharpness_level > 0:
                    interior >>= 2 if sharpness_level > 4 else 1
                    if interior > 9 - sharpness_level:
                        interior = 9 - sharpness_level
                if interior < 1:
                    interior = 1
                var hev_thresh = 2 if lvl >= 40 else (1 if lvl >= 15 else 0)
                var mb_lim = (lvl + 2) * 2 + interior
                var sub_lim = lvl * 2 + interior
                var do_sub = y_mode == 4 or has_nz

                var x0 = mb_x * 16
                var y0 = mb_y * 16
                var ux0 = mb_x * 8
                var uy0 = mb_y * 8

                if mb_x > 0:
                    _vp8_filter_edge_v(y_plane, y_stride, x0, y0, 16, interior, mb_lim, hev_thresh, True, simple)
                    if not simple:
                        _vp8_filter_edge_v(u_plane, uv_stride, ux0, uy0, 8, interior, mb_lim, hev_thresh, True, False)
                        _vp8_filter_edge_v(v_plane, uv_stride, ux0, uy0, 8, interior, mb_lim, hev_thresh, True, False)
                if do_sub:
                    _vp8_filter_edge_v(y_plane, y_stride, x0 + 4, y0, 16, interior, sub_lim, hev_thresh, False, simple)
                    _vp8_filter_edge_v(y_plane, y_stride, x0 + 8, y0, 16, interior, sub_lim, hev_thresh, False, simple)
                    _vp8_filter_edge_v(y_plane, y_stride, x0 + 12, y0, 16, interior, sub_lim, hev_thresh, False, simple)
                    if not simple:
                        _vp8_filter_edge_v(u_plane, uv_stride, ux0 + 4, uy0, 8, interior, sub_lim, hev_thresh, False, False)
                        _vp8_filter_edge_v(v_plane, uv_stride, ux0 + 4, uy0, 8, interior, sub_lim, hev_thresh, False, False)

                if mb_y > 0:
                    _vp8_filter_edge_h(y_plane, y_stride, x0, y0, 16, interior, mb_lim, hev_thresh, True, simple)
                    if not simple:
                        _vp8_filter_edge_h(u_plane, uv_stride, ux0, uy0, 8, interior, mb_lim, hev_thresh, True, False)
                        _vp8_filter_edge_h(v_plane, uv_stride, ux0, uy0, 8, interior, mb_lim, hev_thresh, True, False)
                if do_sub:
                    _vp8_filter_edge_h(y_plane, y_stride, x0, y0 + 4, 16, interior, sub_lim, hev_thresh, False, simple)
                    _vp8_filter_edge_h(y_plane, y_stride, x0, y0 + 8, 16, interior, sub_lim, hev_thresh, False, simple)
                    _vp8_filter_edge_h(y_plane, y_stride, x0, y0 + 12, 16, interior, sub_lim, hev_thresh, False, simple)
                    if not simple:
                        _vp8_filter_edge_h(u_plane, uv_stride, ux0, uy0 + 4, 8, interior, sub_lim, hev_thresh, False, False)
                        _vp8_filter_edge_h(v_plane, uv_stride, ux0, uy0 + 4, 8, interior, sub_lim, hev_thresh, False, False)

    var pixels = _vp8_yuv420_to_argb(y_plane, u_plane, v_plane, y_stride, uv_stride, width, height)
    return (True, width, height, pixels^)


# ============================================================================
# 3. RFC 9649 VP8L Lossless Decoder & VP8X / ALPH Container Support
# ============================================================================

comptime VP8L_CODE_LEN_ORDER: Array[Int, 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
]

comptime VP8L_DISTANCE_MAP: Array[UInt8, 120] = [
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1A,
    0x26, 0x2A, 0x38, 0x05, 0x37, 0x39, 0x15, 0x1B, 0x36, 0x3A,
    0x25, 0x2B, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1C, 0x35, 0x3B,
    0x46, 0x4A, 0x24, 0x2C, 0x58, 0x45, 0x4B, 0x34, 0x3C, 0x03,
    0x57, 0x59, 0x13, 0x1D, 0x56, 0x5A, 0x23, 0x2D, 0x44, 0x4C,
    0x55, 0x5B, 0x33, 0x3D, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1E,
    0x66, 0x6A, 0x22, 0x2E, 0x54, 0x5C, 0x43, 0x4D, 0x65, 0x6B,
    0x32, 0x3E, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5D, 0x11, 0x1F,
    0x64, 0x6C, 0x42, 0x4E, 0x76, 0x7A, 0x21, 0x2F, 0x75, 0x7B,
    0x31, 0x3F, 0x63, 0x6D, 0x52, 0x5E, 0x00, 0x74, 0x7C, 0x41,
    0x4F, 0x10, 0x20, 0x62, 0x6E, 0x30, 0x73, 0x7D, 0x51, 0x5F,
    0x40, 0x72, 0x7E, 0x61, 0x6F, 0x50, 0x71, 0x7F, 0x60, 0x70,
]


struct _Vp8lBitReader(Copyable, Movable):
    var pos: Int
    var end: Int
    var buf: UInt64
    var cnt: Int
    var valid: Bool

    def __init__(out self, start: Int, end: Int):
        self.pos = start
        self.end = end
        self.buf = 0
        self.cnt = 0
        self.valid = start >= 0 and start <= end

    @always_inline
    def refill(mut self, data: List[UInt8]):
        while self.cnt <= 56 and self.pos < self.end:
            self.buf |= UInt64(data[self.pos]) << UInt64(self.cnt)
            self.pos += 1
            self.cnt += 8

    @always_inline
    def read_bit(mut self, data: List[UInt8]) -> Int:
        if self.cnt == 0:
            self.refill(data)
            if self.cnt == 0:
                self.valid = False
                return 0
        var r = Int(self.buf & 1)
        self.buf >>= 1
        self.cnt -= 1
        return r

    @always_inline
    def read_bits(mut self, data: List[UInt8], n: Int) -> Int:
        if n == 0:
            return 0
        if n < 0 or n > 32:
            self.valid = False
            return 0
        if self.cnt < n:
            self.refill(data)
            if self.cnt < n:
                self.valid = False
                return 0
        var mask = (UInt64(1) << UInt64(n)) - 1
        var r = Int(self.buf & mask)
        self.buf >>= UInt64(n)
        self.cnt -= n
        return r


struct _Vp8lHuffman(Copyable, Movable):
    var single_sym: Int
    var counts: Array[Int, 16]
    var symbols: List[Int]
    var fast_sym: Array[Int16, 512]
    var fast_len: Array[UInt8, 512]
    var valid: Bool

    def __init__(out self):
        self.single_sym = -1
        self.counts = Array[Int, 16](fill=0)
        self.symbols = List[Int]()
        self.fast_sym = Array[Int16, 512](fill=-1)
        self.fast_len = Array[UInt8, 512](fill=0)
        self.valid = False

    def build(mut self, lengths: List[UInt8], check_single_len_one: Bool = False):
        self.single_sym = -1
        self.counts = Array[Int, 16](fill=0)
        self.fast_sym = Array[Int16, 512](fill=-1)
        self.fast_len = Array[UInt8, 512](fill=0)
        self.valid = False

        var nz_count = 0
        var last_nz_sym = 0
        var kraft = 0
        for sym in range(len(lengths)):
            var l = Int(lengths[sym])
            if l < 0 or l > 15:
                return
            if l > 0:
                nz_count += 1
                last_nz_sym = sym
                self.counts[l] += 1
                kraft += 1 << (15 - l)

        if nz_count == 0:
            return
        if nz_count == 1:
            if check_single_len_one and Int(lengths[last_nz_sym]) != 1:
                return
            self.single_sym = last_nz_sym
            self.valid = True
            return
        if kraft != 32768:
            return

        var offsets = Array[Int, 17](fill=0)
        var first_code = Array[Int, 16](fill=0)
        var code_acc = 0
        for i in range(1, 16):
            offsets[i + 1] = offsets[i] + self.counts[i]
            code_acc = (code_acc + self.counts[i - 1]) << 1
            first_code[i] = code_acc
        var next_code = first_code^
        self.symbols = List[Int](length=nz_count, fill=0)

        for sym in range(len(lengths)):
            var l = Int(lengths[sym])
            if l > 0:
                self.symbols[offsets[l]] = sym
                offsets[l] += 1
                var c = next_code[l]
                next_code[l] = c + 1
                if l <= 9:
                    var rev = 0
                    for b in range(l):
                        rev = (rev << 1) | ((c >> b) & 1)
                    var span = 1 << l
                    var entry = rev
                    while entry < 512:
                        self.fast_sym[entry] = Int16(sym)
                        self.fast_len[entry] = UInt8(l)
                        entry += span
        self.valid = True

    @always_inline
    def decode(self, mut br: _Vp8lBitReader, data: List[UInt8]) -> Int:
        if self.single_sym >= 0:
            return self.single_sym
        if br.cnt < 15:
            br.refill(data)
        if br.cnt >= 9:
            var idx9 = Int(br.buf & 511)
            var flen = Int(self.fast_len[idx9])
            if flen > 0:
                br.buf >>= UInt64(flen)
                br.cnt -= flen
                return Int(self.fast_sym[idx9])
        var code = 0
        var first = 0
        var index = 0
        for l in range(1, 16):
            code |= br.read_bit(data)
            if not br.valid:
                return 0
            var cnt = self.counts[l]
            if code >= first and code - first < cnt:
                return self.symbols[index + code - first]
            index += cnt
            first = (first + cnt) << 1
            code <<= 1
        br.valid = False
        return 0


def _vp8l_read_prefix_code(
    mut br: _Vp8lBitReader,
    data: List[UInt8],
    alpha_size: Int,
) -> _Vp8lHuffman:
    var h = _Vp8lHuffman()
    if alpha_size <= 0:
        return h^
    var is_simple = br.read_bit(data)
    if not br.valid:
        return h^

    var lengths = List[UInt8](length=alpha_size, fill=0)
    if is_simple == 1:
        var num_syms = br.read_bit(data) + 1
        var is_first_8 = br.read_bit(data)
        var s0 = br.read_bits(data, 8 if is_first_8 == 1 else 1)
        if not br.valid or s0 < 0 or s0 >= alpha_size:
            return h^
        lengths[s0] = 1
        if num_syms == 2:
            var s1 = br.read_bits(data, 8)
            if not br.valid or s1 < 0 or s1 >= alpha_size or s1 == s0:
                return h^
            lengths[s1] = 1
        h.build(lengths)
        return h^

    var num_cl = br.read_bits(data, 4) + 4
    if not br.valid or num_cl > 19:
        return h^
    var cl_order = materialize[VP8L_CODE_LEN_ORDER]()
    var cl_lens = List[UInt8](length=19, fill=0)
    for i in range(num_cl):
        cl_lens[cl_order[i]] = UInt8(br.read_bits(data, 3))
    if not br.valid:
        return h^

    var cl_huff = _Vp8lHuffman()
    cl_huff.build(cl_lens)
    if not cl_huff.valid:
        return h^

    var has_max = br.read_bit(data)
    var max_sym = alpha_size
    if has_max == 1:
        var len_nbits = 2 + 2 * br.read_bits(data, 3)
        max_sym = 2 + br.read_bits(data, len_nbits)
        if not br.valid or max_sym > alpha_size:
            return h^
    elif not br.valid:
        return h^

    var sym = 0
    var prev = 8
    var rem_tokens = max_sym
    while sym < alpha_size and rem_tokens > 0 and br.valid:
        rem_tokens -= 1
        var c = cl_huff.decode(br, data)
        if not br.valid:
            return h^
        if c < 16:
            lengths[sym] = UInt8(c)
            if c > 0:
                prev = c
            sym += 1
        elif c == 16:
            var rep = br.read_bits(data, 2) + 3
            if not br.valid or sym + rep > alpha_size:
                return h^
            for _ in range(rep):
                lengths[sym] = UInt8(prev)
                sym += 1
        elif c == 17:
            var rep = br.read_bits(data, 3) + 3
            if not br.valid or sym + rep > alpha_size:
                return h^
            sym += rep
        elif c == 18:
            var rep = br.read_bits(data, 7) + 11
            if not br.valid or sym + rep > alpha_size:
                return h^
            sym += rep
        else:
            return h^

    h.build(lengths, check_single_len_one=True)
    return h^


struct _Vp8lGroup(Copyable, Movable):
    var g: _Vp8lHuffman
    var r: _Vp8lHuffman
    var b: _Vp8lHuffman
    var a: _Vp8lHuffman
    var d: _Vp8lHuffman

    def __init__(out self):
        self.g = _Vp8lHuffman()
        self.r = _Vp8lHuffman()
        self.b = _Vp8lHuffman()
        self.a = _Vp8lHuffman()
        self.d = _Vp8lHuffman()


struct _Vp8lTransform(Copyable, Movable):
    var kind: Int
    var size_bits: Int
    var sub_w: Int
    var sub_h: Int
    var sub_pixels: List[UInt32]
    var color_table_size: Int
    var width_bits: Int
    var orig_w: Int
    var packed_w: Int

    def __init__(out self, kind: Int = 0):
        self.kind = kind
        self.size_bits = 0
        self.sub_w = 0
        self.sub_h = 0
        self.sub_pixels = List[UInt32]()
        self.color_table_size = 0
        self.width_bits = 0
        self.orig_w = 0
        self.packed_w = 0


@always_inline
def _vp8l_add_argb(a: UInt32, b: UInt32) -> UInt32:
    var aa = (((a >> 24) & 0xFF) + ((b >> 24) & 0xFF)) & 0xFF
    var rr = (((a >> 16) & 0xFF) + ((b >> 16) & 0xFF)) & 0xFF
    var gg = (((a >> 8) & 0xFF) + ((b >> 8) & 0xFF)) & 0xFF
    var bb = ((a & 0xFF) + (b & 0xFF)) & 0xFF
    return (aa << 24) | (rr << 16) | (gg << 8) | bb


@always_inline
def _vp8l_avg2_argb(a: UInt32, b: UInt32) -> UInt32:
    var aa = (((a >> 24) & 0xFF) + ((b >> 24) & 0xFF)) >> 1
    var rr = (((a >> 16) & 0xFF) + ((b >> 16) & 0xFF)) >> 1
    var gg = (((a >> 8) & 0xFF) + ((b >> 8) & 0xFF)) >> 1
    var bb = ((a & 0xFF) + (b & 0xFF)) >> 1
    return (aa << 24) | (rr << 16) | (gg << 8) | bb


@always_inline
def _vp8l_select_argb(l: UInt32, t: UInt32, tl: UInt32) -> UInt32:
    var la = Int((l >> 24) & 0xFF); var ta = Int((t >> 24) & 0xFF); var tla = Int((tl >> 24) & 0xFF)
    var lr = Int((l >> 16) & 0xFF); var tr = Int((t >> 16) & 0xFF); var tlr = Int((tl >> 16) & 0xFF)
    var lg = Int((l >> 8) & 0xFF); var tg = Int((t >> 8) & 0xFF); var tlg = Int((tl >> 8) & 0xFF)
    var lb = Int(l & 0xFF); var tb = Int(t & 0xFF); var tlb = Int(tl & 0xFF)
    var p_l = _iabs(ta - tla) + _iabs(tr - tlr) + _iabs(tg - tlg) + _iabs(tb - tlb)
    var p_t = _iabs(la - tla) + _iabs(lr - tlr) + _iabs(lg - tlg) + _iabs(lb - tlb)
    return l if p_l < p_t else t


@always_inline
def _vp8l_clamp_full_argb(l: UInt32, t: UInt32, tl: UInt32) -> UInt32:
    var aa = UInt32(_clamp255(Int((l >> 24) & 0xFF) + Int((t >> 24) & 0xFF) - Int((tl >> 24) & 0xFF)))
    var rr = UInt32(_clamp255(Int((l >> 16) & 0xFF) + Int((t >> 16) & 0xFF) - Int((tl >> 16) & 0xFF)))
    var gg = UInt32(_clamp255(Int((l >> 8) & 0xFF) + Int((t >> 8) & 0xFF) - Int((tl >> 8) & 0xFF)))
    var bb = UInt32(_clamp255(Int(l & 0xFF) + Int(t & 0xFF) - Int(tl & 0xFF)))
    return (aa << 24) | (rr << 16) | (gg << 8) | bb


@always_inline
def _vp8l_clamp_half_ch(a: Int, b: Int) -> UInt32:
    var d = a - b
    var half = d // 2 if d >= 0 else -((-d) // 2)
    return UInt32(_clamp255(a + half))


@always_inline
def _vp8l_clamp_half_argb(l: UInt32, t: UInt32, tl: UInt32) -> UInt32:
    var avg = _vp8l_avg2_argb(l, t)
    var aa = _vp8l_clamp_half_ch(Int((avg >> 24) & 0xFF), Int((tl >> 24) & 0xFF))
    var rr = _vp8l_clamp_half_ch(Int((avg >> 16) & 0xFF), Int((tl >> 16) & 0xFF))
    var gg = _vp8l_clamp_half_ch(Int((avg >> 8) & 0xFF), Int((tl >> 8) & 0xFF))
    var bb = _vp8l_clamp_half_ch(Int(avg & 0xFF), Int(tl & 0xFF))
    return (aa << 24) | (rr << 16) | (gg << 8) | bb


@always_inline
def _s8_from_u8(v: Int) -> Int:
    return v - 256 if v >= 128 else v


def _vp8l_decode_image_data(
    mut br: _Vp8lBitReader,
    data: List[UInt8],
    width: Int,
    height: Int,
    is_toplevel: Bool,
    depth: Int = 0,
) -> Tuple[Bool, List[UInt32]]:
    var empty = List[UInt32]()
    if depth > 4 or width <= 0 or height <= 0:
        return (False, empty^)

    var transforms = List[_Vp8lTransform]()
    var cur_w = width
    if is_toplevel:
        var seen_mask = 0
        while br.read_bit(data) == 1:
            if not br.valid or len(transforms) >= 4:
                return (False, empty^)
            var tkind = br.read_bits(data, 2)
            if not br.valid or (seen_mask & (1 << tkind)) != 0:
                return (False, empty^)
            seen_mask |= 1 << tkind
            var tr = _Vp8lTransform(tkind)
            if tkind == 0 or tkind == 1:  # PREDICTOR or CROSS_COLOR
                var sbits = br.read_bits(data, 3) + 2
                if not br.valid:
                    return (False, empty^)
                var tw = (cur_w + (1 << sbits) - 1) >> sbits
                var th = (height + (1 << sbits) - 1) >> sbits
                var sub = _vp8l_decode_image_data(br, data, tw, th, False, depth + 1)
                if not sub[0]:
                    return (False, empty^)
                tr.size_bits = sbits
                tr.sub_w = tw
                tr.sub_h = th
                tr.sub_pixels = sub[1].copy()
            elif tkind == 2:  # SUBTRACT_GREEN
                pass
            elif tkind == 3:  # COLOR_INDEXING
                var cts = br.read_bits(data, 8) + 1
                if not br.valid:
                    return (False, empty^)
                var pal_res = _vp8l_decode_image_data(br, data, cts, 1, False, depth + 1)
                if not pal_res[0]:
                    return (False, empty^)
                var pal = pal_res[1].copy()
                for pi in range(1, cts):
                    pal[pi] = _vp8l_add_argb(pal[pi], pal[pi - 1])
                var wb = 0
                if cts <= 2:
                    wb = 3
                elif cts <= 4:
                    wb = 2
                elif cts <= 16:
                    wb = 1
                tr.color_table_size = cts
                tr.width_bits = wb
                tr.orig_w = cur_w
                cur_w = (cur_w + (1 << wb) - 1) >> wb
                tr.packed_w = cur_w
                tr.sub_pixels = pal^
            transforms.append(tr^)
        if not br.valid:
            return (False, empty^)

    # Color Cache
    var use_cc = br.read_bit(data) == 1
    var cc_bits = 0
    var cc_size = 0
    if use_cc:
        cc_bits = br.read_bits(data, 4)
        if not br.valid or cc_bits < 1 or cc_bits > 11:
            return (False, empty^)
        cc_size = 1 << cc_bits
    elif not br.valid:
        return (False, empty^)
    var cc = List[UInt32](length=cc_size, fill=0)

    # Meta-Huffman
    var use_meta = False
    var huff_bits = 0
    var hw = 0
    var huff_img = List[UInt32]()
    var num_groups = 1
    if is_toplevel:
        if br.read_bit(data) == 1:
            use_meta = True
            huff_bits = br.read_bits(data, 3) + 2
            if not br.valid:
                return (False, empty^)
            hw = (cur_w + (1 << huff_bits) - 1) >> huff_bits
            var hh = (height + (1 << huff_bits) - 1) >> huff_bits
            var hres = _vp8l_decode_image_data(br, data, hw, hh, False, depth + 1)
            if not hres[0]:
                return (False, empty^)
            huff_img = hres[1].copy()
            var max_gid = 0
            for hi in range(len(huff_img)):
                var gid = Int((huff_img[hi] >> 8) & 0xFFFF)
                if gid > max_gid:
                    max_gid = gid
            num_groups = max_gid + 1
            if num_groups < 1 or num_groups > hw * hh:
                return (False, empty^)
        elif not br.valid:
            return (False, empty^)

    # Read 5 Huffman prefix codes per group
    var groups = List[_Vp8lGroup](capacity=num_groups)
    var g_alpha_size = 256 + 24 + cc_size
    for _ in range(num_groups):
        var grp = _Vp8lGroup()
        grp.g = _vp8l_read_prefix_code(br, data, g_alpha_size)
        if not grp.g.valid:
            return (False, empty^)
        grp.r = _vp8l_read_prefix_code(br, data, 256)
        if not grp.r.valid:
            return (False, empty^)
        grp.b = _vp8l_read_prefix_code(br, data, 256)
        if not grp.b.valid:
            return (False, empty^)
        grp.a = _vp8l_read_prefix_code(br, data, 256)
        if not grp.a.valid:
            return (False, empty^)
        grp.d = _vp8l_read_prefix_code(br, data, 40)
        if not grp.d.valid:
            return (False, empty^)
        groups.append(grp^)

    # LZ77 + Color Cache Pixel Loop
    var dist_map = materialize[VP8L_DISTANCE_MAP]()
    var total = cur_w * height
    var pixels = List[UInt32](length=total, fill=0)
    var cc_shift = UInt32(32 - cc_bits)
    var idx = 0
    while idx < total:
        var gi = 0
        if use_meta:
            var x = idx % cur_w
            var y = idx // cur_w
            gi = Int((huff_img[(y >> huff_bits) * hw + (x >> huff_bits)] >> 8) & 0xFFFF)
            if gi >= num_groups:
                return (False, empty^)

        var sym = groups[gi].g.decode(br, data)
        if not br.valid:
            return (False, empty^)

        if sym < 256:
            var r_v = groups[gi].r.decode(br, data)
            var b_v = groups[gi].b.decode(br, data)
            var a_v = groups[gi].a.decode(br, data)
            if not br.valid:
                return (False, empty^)
            var px = (UInt32(a_v) << 24) | (UInt32(r_v) << 16) | (UInt32(sym) << 8) | UInt32(b_v)
            pixels[idx] = px
            if use_cc:
                cc[Int((UInt32(0x1E35A7BD) * px) >> cc_shift)] = px
            idx += 1
        elif sym < 280:
            var lc = sym - 256
            var length: Int
            if lc < 4:
                length = lc + 1
            else:
                var eb = (lc - 2) >> 1
                length = ((2 + (lc & 1)) << eb) + br.read_bits(data, eb) + 1
            var dsym = groups[gi].d.decode(br, data)
            if not br.valid:
                return (False, empty^)
            var dc: Int
            if dsym < 4:
                dc = dsym + 1
            else:
                var eb = (dsym - 2) >> 1
                dc = ((2 + (dsym & 1)) << eb) + br.read_bits(data, eb) + 1
            if not br.valid:
                return (False, empty^)
            var dist: Int
            if dc <= 120:
                var dm = dist_map[dc - 1]
                var dx = 8 - Int(dm & 0x0F)
                var dy = Int(dm >> 4)
                dist = max(1, dx + dy * cur_w)
            else:
                dist = dc - 120
            if dist < 1 or dist > idx or idx + length > total:
                return (False, empty^)
            for _ in range(length):
                var px = pixels[idx - dist]
                pixels[idx] = px
                if use_cc:
                    cc[Int((UInt32(0x1E35A7BD) * px) >> cc_shift)] = px
                idx += 1
        else:
            var cidx = sym - 280
            if not use_cc or cidx < 0 or cidx >= cc_size:
                return (False, empty^)
            pixels[idx] = cc[cidx]
            idx += 1

    # Apply Inverse Transforms in Reverse Order
    if is_toplevel:
        var ti = len(transforms) - 1
        while ti >= 0:
            var tk = transforms[ti].kind
            if tk == 2:  # SUBTRACT_GREEN
                for i in range(cur_w * height):
                    var px = pixels[i]
                    var g = (px >> 8) & 0xFF
                    var r = ((px >> 16) + g) & 0xFF
                    var b = (px + g) & 0xFF
                    pixels[i] = (px & 0xFF00FF00) | (r << 16) | b
            elif tk == 1:  # CROSS_COLOR
                var sb = transforms[ti].size_bits
                var tw = transforms[ti].sub_w
                for y in range(height):
                    var trow = (y >> sb) * tw
                    var prow = y * cur_w
                    for x in range(cur_w):
                        var p = pixels[prow + x]
                        var t = transforms[ti].sub_pixels[trow + (x >> sb)]
                        var g_s8 = _s8_from_u8(Int((p >> 8) & 0xFF))
                        var g2r = _s8_from_u8(Int(t & 0xFF))
                        var g2b = _s8_from_u8(Int((t >> 8) & 0xFF))
                        var r2b = _s8_from_u8(Int((t >> 16) & 0xFF))
                        var r_new = (Int((p >> 16) & 0xFF) + ((g2r * g_s8) >> 5)) & 0xFF
                        var r_s8 = _s8_from_u8(r_new)
                        var b_new = (Int(p & 0xFF) + ((g2b * g_s8) >> 5) + ((r2b * r_s8) >> 5)) & 0xFF
                        pixels[prow + x] = (p & 0xFF00FF00) | (UInt32(r_new) << 16) | UInt32(b_new)
            elif tk == 0:  # PREDICTOR
                var sb = transforms[ti].size_bits
                var tw = transforms[ti].sub_w
                for y in range(height):
                    var trow = (y >> sb) * tw
                    var prow = y * cur_w
                    for x in range(cur_w):
                        var i = prow + x
                        var pred: UInt32
                        if x == 0 and y == 0:
                            pred = UInt32(0xFF000000)
                        elif y == 0:
                            pred = pixels[i - 1]
                        elif x == 0:
                            pred = pixels[i - cur_w]
                        else:
                            var mode = Int((transforms[ti].sub_pixels[trow + (x >> sb)] >> 8) & 0xFF)
                            if mode > 13:
                                return (False, empty^)
                            var l = pixels[i - 1]
                            var t = pixels[i - cur_w]
                            var tl = pixels[i - cur_w - 1]
                            var tr = pixels[prow] if x == cur_w - 1 else pixels[i - cur_w + 1]
                            if mode == 0:
                                pred = UInt32(0xFF000000)
                            elif mode == 1:
                                pred = l
                            elif mode == 2:
                                pred = t
                            elif mode == 3:
                                pred = tr
                            elif mode == 4:
                                pred = tl
                            elif mode == 5:
                                pred = _vp8l_avg2_argb(_vp8l_avg2_argb(l, tr), t)
                            elif mode == 6:
                                pred = _vp8l_avg2_argb(l, tl)
                            elif mode == 7:
                                pred = _vp8l_avg2_argb(l, t)
                            elif mode == 8:
                                pred = _vp8l_avg2_argb(tl, t)
                            elif mode == 9:
                                pred = _vp8l_avg2_argb(t, tr)
                            elif mode == 10:
                                pred = _vp8l_avg2_argb(_vp8l_avg2_argb(l, tl), _vp8l_avg2_argb(t, tr))
                            elif mode == 11:
                                pred = _vp8l_select_argb(l, t, tl)
                            elif mode == 12:
                                pred = _vp8l_clamp_full_argb(l, t, tl)
                            else:
                                pred = _vp8l_clamp_half_argb(l, t, tl)
                        pixels[i] = _vp8l_add_argb(pixels[i], pred)
            elif tk == 3:  # COLOR_INDEXING
                var cts = transforms[ti].color_table_size
                var wb = transforms[ti].width_bits
                var orig_w = transforms[ti].orig_w
                var bpp = 8 >> wb
                var mask = (1 << bpp) - 1
                var ppb = 1 << wb
                var out_px = List[UInt32](length=orig_w * height, fill=0)
                for y in range(height):
                    var srow = y * cur_w
                    var drow = y * orig_w
                    for x in range(orig_w):
                        var packed = Int((pixels[srow + (x >> wb)] >> 8) & 0xFF)
                        var pidx = (packed >> ((x & (ppb - 1)) * bpp)) & mask
                        out_px[drow + x] = transforms[ti].sub_pixels[pidx] if pidx < cts else UInt32(0)
                pixels = out_px^
                cur_w = orig_w
            ti -= 1

    return (True, pixels^)


def _decode_vp8l_chunk(
    data: List[UInt8],
    start: Int,
    end: Int,
) -> Tuple[Bool, Int, Int, List[UInt32]]:
    var empty = List[UInt32]()
    if start < 0 or end > len(data) or end - start < 5:
        return (False, 0, 0, empty^)
    if data[start] != 0x2F:
        return (False, 0, 0, empty^)
    var br = _Vp8lBitReader(start + 1, end)
    var width = br.read_bits(data, 14) + 1
    var height = br.read_bits(data, 14) + 1
    _ = br.read_bit(data)  # alpha_is_used
    var version = br.read_bits(data, 3)
    if not br.valid or version != 0 or not _valid_webp_dims(width, height):
        return (False, 0, 0, empty^)
    var res = _vp8l_decode_image_data(br, data, width, height, True)
    if not res[0]:
        return (False, 0, 0, empty^)
    return (True, width, height, res[1].copy())


def _decode_alph_chunk(
    data: List[UInt8],
    start: Int,
    end: Int,
    w: Int,
    h: Int,
) -> Tuple[Bool, List[UInt8]]:
    var empty = List[UInt8]()
    if start < 0 or end > len(data) or end - start < 1 or not _valid_webp_dims(w, h):
        return (False, empty^)
    var hdr = Int(data[start])
    var comp = hdr & 3
    var filt = (hdr >> 2) & 3
    var total = w * h
    var alpha = List[UInt8](length=total, fill=0)

    if comp == 0:
        if start + 1 + total > end:
            return (False, empty^)
        for i in range(total):
            alpha[i] = data[start + 1 + i]
    elif comp == 1:
        var br = _Vp8lBitReader(start + 1, end)
        var res = _vp8l_decode_image_data(br, data, w, h, True)
        if not res[0] or len(res[1]) != total:
            return (False, empty^)
        for i in range(total):
            alpha[i] = UInt8((res[1][i] >> 8) & 0xFF)
    else:
        return (False, empty^)

    if filt != 0:
        for y in range(h):
            var row = y * w
            for x in range(w):
                var i = row + x
                var pred: Int
                if filt == 1:
                    if x == 0 and y == 0:
                        pred = 0
                    elif x == 0:
                        pred = Int(alpha[(y - 1) * w])
                    else:
                        pred = Int(alpha[i - 1])
                elif filt == 2:
                    if x == 0 and y == 0:
                        pred = 0
                    elif y == 0:
                        pred = Int(alpha[x - 1])
                    else:
                        pred = Int(alpha[i - w])
                else:  # filt == 3 (Gradient)
                    if x == 0 and y == 0:
                        pred = 0
                    elif y == 0:
                        pred = Int(alpha[x - 1])
                    elif x == 0:
                        pred = Int(alpha[(y - 1) * w])
                    else:
                        pred = _clamp255(Int(alpha[i - 1]) + Int(alpha[i - w]) - Int(alpha[i - w - 1]))
                alpha[i] = UInt8((Int(alpha[i]) + pred) & 0xFF)

    return (True, alpha^)


# ============================================================================
# 4. Public WebP Container Entry Point
# ============================================================================

def decode_webp(data: List[UInt8], maximum_size: Int = 4096) -> NativeImage:
    """Decodes a WebP (`VP8 `, `VP8L`, `VP8X`+`ALPH`) byte stream into `NativeImage` (`0xAARRGGBB`)."""
    var empty = NativeImage()
    if maximum_size <= 0 or not is_webp_magic(data):
        return empty^

    var riff_size = _u32_le_u64(data, 4)
    if riff_size < 4 or riff_size > UInt64(len(data) - 8):
        return empty^
    var riff_end = 8 + Int(riff_size)

    var pos = 12
    if pos + 8 > riff_end:
        return empty^

    var chunk_sz_u = _u32_le_u64(data, pos + 4)
    if chunk_sz_u > UInt64(riff_end - (pos + 8)):
        return empty^
    var chunk_sz = Int(chunk_sz_u)
    var p_start = pos + 8
    var p_end = p_start + chunk_sz

    # Simple lossy `VP8 `
    if _fourcc_eq(data, pos, 0x56, 0x50, 0x38, 0x20):
        var res = _decode_vp8_frame(data, p_start, p_end)
        if not res[0]:
            return empty^
        return _finish_webp_image(res[3].copy(), res[1], res[2], maximum_size)

    # Simple lossless `VP8L`
    if _fourcc_eq(data, pos, 0x56, 0x50, 0x38, 0x4C):
        var res = _decode_vp8l_chunk(data, p_start, p_end)
        if not res[0]:
            return empty^
        return _finish_webp_image(res[3].copy(), res[1], res[2], maximum_size)

    # Extended `VP8X`
    if _fourcc_eq(data, pos, 0x56, 0x50, 0x38, 0x58):
        if chunk_sz != 10:
            return empty^
        var flags = Int(data[p_start])
        if (flags & 0x02) != 0:  # Reject animated WebP
            return empty^
        var canvas_w = 1 + _u24_le(data, p_start + 4)
        var canvas_h = 1 + _u24_le(data, p_start + 7)
        if not _valid_webp_dims(canvas_w, canvas_h):
            return empty^

        pos = p_end + (chunk_sz & 1)
        var has_alph = False
        var alph_start = -1
        var alph_end = -1
        var seen_image = False
        var is_vp8_lossy = False
        var full_pixels = List[UInt32]()

        while pos + 8 <= riff_end:
            var sub_sz_u = _u32_le_u64(data, pos + 4)
            if sub_sz_u > UInt64(riff_end - (pos + 8)):
                return empty^
            var sub_sz = Int(sub_sz_u)
            var s_start = pos + 8
            var s_end = s_start + sub_sz
            var next_pos = s_end + (sub_sz & 1)

            if _fourcc_eq(data, pos, 0x41, 0x4E, 0x49, 0x4D) or _fourcc_eq(data, pos, 0x41, 0x4E, 0x4D, 0x46):
                return empty^
            elif _fourcc_eq(data, pos, 0x41, 0x4C, 0x50, 0x48):  # ALPH
                if seen_image or has_alph:
                    return empty^
                has_alph = True
                alph_start = s_start
                alph_end = s_end
            elif _fourcc_eq(data, pos, 0x56, 0x50, 0x38, 0x20):  # VP8
                if seen_image:
                    return empty^
                var res = _decode_vp8_frame(data, s_start, s_end)
                if not res[0] or res[1] != canvas_w or res[2] != canvas_h:
                    return empty^
                seen_image = True
                is_vp8_lossy = True
                full_pixels = res[3].copy()
            elif _fourcc_eq(data, pos, 0x56, 0x50, 0x38, 0x4C):  # VP8L
                if seen_image or has_alph:
                    return empty^
                var res = _decode_vp8l_chunk(data, s_start, s_end)
                if not res[0] or res[1] != canvas_w or res[2] != canvas_h:
                    return empty^
                seen_image = True
                is_vp8_lossy = False
                full_pixels = res[3].copy()

            pos = next_pos

        if not seen_image:
            return empty^
        if has_alph and not is_vp8_lossy:
            return empty^
        if has_alph and is_vp8_lossy:
            var ares = _decode_alph_chunk(data, alph_start, alph_end, canvas_w, canvas_h)
            if not ares[0] or len(ares[1]) != canvas_w * canvas_h:
                return empty^
            for i in range(canvas_w * canvas_h):
                full_pixels[i] = (UInt32(ares[1][i]) << 24) | (full_pixels[i] & UInt32(0x00FFFFFF))
        return _finish_webp_image(full_pixels^, canvas_w, canvas_h, maximum_size)

    return empty^
