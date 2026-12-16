"""Our own TrueType / OpenType font reader (package 3.12).

Reads the tables a UI needs straight from the file bytes, with no library:

- the table directory, `head`, `hhea`, `maxp`, `OS/2` (cap and x height),
- `cmap` formats 4 and 12 (Unicode BMP and full range),
- `hmtx`, `loca` and `glyf`: simple glyphs (on and off curve points,
  repeated flags, short and long coordinates) and composite glyphs
  (offsets, scales, 2x2 transforms, USE_MY_METRICS), resolved recursively,
- kerning from `GPOS` pair adjustment (lookup type 2, formats 1 and 2,
  through type 9 extensions, every lookup of the `kern` feature) and from
  the old `kern` table (format 0),
- variable fonts: `fvar` axes, `avar` maps, `gvar` glyph deltas (shared and
  private point numbers, packed deltas, intermediate regions, the IUP
  interpolation of untouched points, phantom points for advances) and the
  `GDEF` item variation store for GPOS device deltas, so a weight such as
  Atkinson Hyperlegible Next SemiBold (wght 600) is an instance we compute.

- CFF/OpenType (`OTTO`) outlines with Type 2 charstrings, `GDEF` glyph classes
  and mark filtering sets, and `GSUB` substitutions (LookupTypes 1-7).
Everything is in font units; `text/sdf_bake.mojo` scales.

References: the OpenType specification 1.9 (Microsoft), chapters cmap,
glyf, gvar, avar, fvar, GPOS, GDEF and "OpenType font variations overview".
"""
from std.collections import Dict
from std.math import isfinite
from flint.platform.os import read_bytes


comptime TAG_OTTO: Int = 0x4F54544F
comptime TAG_TTCF: Int = 0x74746366


def ttc_face_count(data: List[UInt8]) -> Int:
    """Returns the number of font faces in a TrueType Collection (`.ttc` `ttcf`) buffer, or `0` if not a `.ttc`."""
    if len(data) < 12:
        return 0
    var tag = (Int(data[0]) << 24) | (Int(data[1]) << 16) | (Int(data[2]) << 8) | Int(data[3])
    if tag != TAG_TTCF:
        return 0
    var num_fonts = (Int(data[8]) << 24) | (Int(data[9]) << 16) | (Int(data[10]) << 8) | Int(data[11])
    if num_fonts <= 0 or 12 + num_fonts * 4 > len(data):
        return 0
    return num_fonts
comptime MAX_COMPONENT_DEPTH: Int = 8
comptime MAX_OUTLINE_CALLS: Int = 4096
comptime MAX_OUTLINE_POINTS: Int = 65536

# OpenType GSUB Feature Bitmasks (used by TextShaper / TrueTypeFont.apply_gsub)
comptime FEAT_LOCL: UInt32 = 1 << 0
comptime FEAT_CCMP: UInt32 = 1 << 1
comptime FEAT_ISOL: UInt32 = 1 << 2
comptime FEAT_INIT: UInt32 = 1 << 3
comptime FEAT_MEDI: UInt32 = 1 << 4
comptime FEAT_FINA: UInt32 = 1 << 5
comptime FEAT_RLIG: UInt32 = 1 << 6
comptime FEAT_LIGA: UInt32 = 1 << 7
comptime FEAT_CLIG: UInt32 = 1 << 8
comptime FEAT_CALT: UInt32 = 1 << 9
comptime FEAT_NUKT: UInt32 = 1 << 10
comptime FEAT_AKHN: UInt32 = 1 << 11
comptime FEAT_RPHF: UInt32 = 1 << 12
comptime FEAT_RKRF: UInt32 = 1 << 13
comptime FEAT_PREF: UInt32 = 1 << 14
comptime FEAT_BLWF: UInt32 = 1 << 15
comptime FEAT_ABVF: UInt32 = 1 << 16
comptime FEAT_HALF: UInt32 = 1 << 17
comptime FEAT_PSTF: UInt32 = 1 << 18
comptime FEAT_VATU: UInt32 = 1 << 19
comptime FEAT_CJCT: UInt32 = 1 << 20
comptime FEAT_PRES: UInt32 = 1 << 21
comptime FEAT_ABVS: UInt32 = 1 << 22
comptime FEAT_BLWS: UInt32 = 1 << 23
comptime FEAT_PSTS: UInt32 = 1 << 24
comptime FEAT_HALN: UInt32 = 1 << 25
comptime FEAT_DEFAULT: UInt32 = FEAT_LOCL | FEAT_CCMP | FEAT_RLIG | FEAT_LIGA | FEAT_CLIG | FEAT_CALT
comptime FEAT_INDIC_PRESENTATION: UInt32 = (
    FEAT_NUKT | FEAT_AKHN | FEAT_RKRF | FEAT_CJCT | FEAT_VATU | FEAT_PRES | FEAT_ABVS | FEAT_BLWS | FEAT_PSTS | FEAT_HALN
)

# GDEF GlyphClassDef values & LookupFlag bits
comptime GDEF_CLASS_BASE: Int = 1
comptime GDEF_CLASS_LIGATURE: Int = 2
comptime GDEF_CLASS_MARK: Int = 3
comptime GDEF_CLASS_COMPONENT: Int = 4
comptime LOOKUP_FLAG_RIGHT_TO_LEFT: Int = 0x0001
comptime LOOKUP_FLAG_IGNORE_BASE: Int = 0x0002
comptime LOOKUP_FLAG_IGNORE_LIGATURES: Int = 0x0004
comptime LOOKUP_FLAG_IGNORE_MARKS: Int = 0x0008
comptime LOOKUP_FLAG_USE_MARK_FILTERING_SET: Int = 0x0010
comptime LOOKUP_FLAG_MARK_ATTACHMENT_MASK: Int = 0xFF00


@fieldwise_init
struct GsubSequenceLookup(Copyable, ImplicitlyCopyable, Movable):
    var sequence_index: Int
    var lookup_index: Int


struct GsubGlyph(Copyable, ImplicitlyCopyable, Movable):
    var glyph_id: Int
    var cluster: Int
    var mask: UInt32
    var alt_choice: Int

    def __init__(out self, glyph_id: Int, cluster: Int = 0, mask: UInt32 = FEAT_DEFAULT, alt_choice: Int = 0):
        self.glyph_id = glyph_id
        self.cluster = cluster
        self.mask = mask
        self.alt_choice = alt_choice


@fieldwise_init
struct CffSlice(Copyable, ImplicitlyCopyable, Movable):
    var offset: Int
    var length: Int


struct CffPrivateDict(Copyable, Movable):
    var default_width: Float32
    var nominal_width: Float32
    var local_subrs: List[CffSlice]
    var local_subrs_idx: Int

    def __init__(out self):
        self.default_width = 0.0
        self.nominal_width = 0.0
        self.local_subrs = List[CffSlice]()
        self.local_subrs_idx = -1


struct _T2State(Movable):
    var stack: List[Float32]
    var trans: List[Float32]
    var cur_x: Float32
    var cur_y: Float32
    var stem_count: Int
    var have_width: Bool
    var width: Float32
    var contour_open: Bool
    var contour_start: Int
    var done: Bool
    var aborted: Bool
    var op_count: Int
    var subr_call_count: Int

    def __init__(out self, default_width: Float32):
        self.stack = List[Float32]()
        self.trans = List[Float32](length=32, fill=0.0)
        self.cur_x = 0.0
        self.cur_y = 0.0
        self.stem_count = 0
        self.have_width = False
        self.width = default_width
        self.contour_open = False
        self.contour_start = 0
        self.done = False
        self.aborted = False
        self.op_count = 0
        self.subr_call_count = 0


def tag_value(tag: String) -> Int:
    var bytes = tag.as_bytes()
    var value = 0
    for index in range(4):
        value = (value << 8) | (Int(bytes[index]) if index < len(bytes) else 32)
    return value


struct GlyphOutline(Copyable, Movable):
    """Points of one glyph in font units, y up. `ends` holds the index of
    the last point of each contour. `advance` and `lsb` are the
    horizontal metrics after variations (from the phantom points)."""
    var xs: List[Float32]
    var ys: List[Float32]
    var on: List[Bool]
    var ends: List[Int]
    var advance: Float32
    var lsb: Float32
    var is_cubic: Bool

    def __init__(out self):
        self.xs = List[Float32]()
        self.ys = List[Float32]()
        self.on = List[Bool]()
        self.ends = List[Int]()
        self.advance = 0
        self.lsb = 0
        self.is_cubic = False

    def point_count(self) -> Int:
        return len(self.xs)

    def bounds(self) -> Tuple[Float32, Float32, Float32, Float32]:
        """(x_min, y_min, x_max, y_max) over all points (the control
        points bound a quadratic curve, so this holds the ink)."""
        if len(self.xs) == 0:
            return (Float32(0), Float32(0), Float32(0), Float32(0))
        var x0 = self.xs[0]
        var y0 = self.ys[0]
        if not (isfinite(x0) and isfinite(y0)):
            return (Float32(0), Float32(0), Float32(0), Float32(0))
        var x1 = x0
        var y1 = y0
        for index in range(len(self.xs)):
            var px = self.xs[index]
            var py = self.ys[index]
            if not (isfinite(px) and isfinite(py)):
                return (Float32(0), Float32(0), Float32(0), Float32(0))
            x0 = min(x0, px)
            x1 = max(x1, px)
            y0 = min(y0, py)
            y1 = max(y1, py)
        return (x0, y0, x1, y1)


struct VariationAxis(Copyable, ImplicitlyCopyable, Movable):
    var tag: Int
    var minimum: Float32
    var default: Float32
    var maximum: Float32

    def __init__(out self, tag: Int, minimum: Float32, default: Float32, maximum: Float32):
        self.tag = tag
        self.minimum = minimum
        self.default = default
        self.maximum = maximum


comptime MAX_COLR_LAYERS: Int = 256


@fieldwise_init
struct ColorGlyphLayer(Copyable, ImplicitlyCopyable, Movable):
    """One paint layer decoded from OpenType `COLR` v0 + `CPAL` color emoji tables."""
    var glyph_id: Int
    var palette_index: Int
    var r: UInt8
    var g: UInt8
    var b: UInt8
    var a: UInt8
    var use_foreground: Bool

    def __init__(out self):
        self.glyph_id = 0
        self.palette_index = 0xFFFF
        self.r = 255
        self.g = 255
        self.b = 255
        self.a = 255
        self.use_foreground = True


@always_inline
def _ttf_u16_at(data: List[UInt8], off: Int) -> Int:
    if off < 0 or off + 2 > len(data):
        return 0
    return (Int(data[off]) << 8) | Int(data[off + 1])


@always_inline
def _ttf_u32_at(data: List[UInt8], off: Int) -> Int:
    if off < 0 or off + 4 > len(data):
        return 0
    return (
        (Int(data[off]) << 24)
        | (Int(data[off + 1]) << 16)
        | (Int(data[off + 2]) << 8)
        | Int(data[off + 3])
    )


def cpal_lookup_rgba(
    cpal_data: List[UInt8],
    cpal_off: Int,
    cpal_len: Int,
    entry_index: Int,
    palette_index: Int = 0,
) -> Tuple[UInt8, UInt8, UInt8, UInt8]:
    """Resolves a `(palette_index, entry_index)` color record from an OpenType `CPAL` table (BGRA -> RGBA)."""
    if cpal_off < 0 or cpal_len < 14 or cpal_off + cpal_len > len(cpal_data):
        return (UInt8(255), UInt8(255), UInt8(255), UInt8(255))
    var version = _ttf_u16_at(cpal_data, cpal_off)
    if version != 0 and version != 1:
        return (UInt8(255), UInt8(255), UInt8(255), UInt8(255))
    var num_entries = _ttf_u16_at(cpal_data, cpal_off + 2)
    var num_palettes = _ttf_u16_at(cpal_data, cpal_off + 4)
    var num_records = _ttf_u16_at(cpal_data, cpal_off + 6)
    var records_rel_u = UInt64(_ttf_u32_at(cpal_data, cpal_off + 8)) & UInt64(0xFFFFFFFF)
    var cpal_len_u = UInt64(cpal_len)
    if num_entries <= 0 or num_palettes <= 0 or entry_index < 0 or entry_index >= num_entries:
        return (UInt8(255), UInt8(255), UInt8(255), UInt8(255))
    var min_records_rel = UInt64(12) + UInt64(num_palettes) * UInt64(2)
    if records_rel_u < min_records_rel or records_rel_u > cpal_len_u:
        return (UInt8(255), UInt8(255), UInt8(255), UInt8(255))
    var pal = max(0, min(num_palettes - 1, palette_index))
    var idx_rel_u = UInt64(12) + UInt64(pal) * UInt64(2)
    if idx_rel_u + UInt64(2) > cpal_len_u:
        return (UInt8(255), UInt8(255), UInt8(255), UInt8(255))
    var first_rec = _ttf_u16_at(cpal_data, cpal_off + Int(idx_rel_u))
    var rec_idx = first_rec + entry_index
    if rec_idx < 0 or rec_idx >= num_records:
        return (UInt8(255), UInt8(255), UInt8(255), UInt8(255))
    var rec_bytes_u = UInt64(rec_idx) * UInt64(4)
    if rec_bytes_u + UInt64(4) > cpal_len_u - records_rel_u:
        return (UInt8(255), UInt8(255), UInt8(255), UInt8(255))
    var rec_off = cpal_off + Int(records_rel_u + rec_bytes_u)
    # OpenType CPAL ColorRecord byte order is BGRA
    var b = cpal_data[rec_off]
    var g = cpal_data[rec_off + 1]
    var r = cpal_data[rec_off + 2]
    var a = cpal_data[rec_off + 3]
    return (r, g, b, a)


def colr_find_base_glyph_record(
    data: List[UInt8], colr_off: Int, colr_len: Int, glyph_id: Int
) -> Tuple[Bool, Int, Int]:
    """Binary-searches `COLR` v0 `BaseGlyphRecord`s for `glyph_id`. Returns `(found, first_layer, num_layers)`."""
    if glyph_id < 0 or colr_off < 0 or colr_len < 14 or colr_off + colr_len > len(data):
        return (False, 0, 0)
    var version = _ttf_u16_at(data, colr_off)
    if version != 0:
        return (False, 0, 0)
    var num_base = _ttf_u16_at(data, colr_off + 2)
    var base_rel_u = UInt64(_ttf_u32_at(data, colr_off + 4)) & UInt64(0xFFFFFFFF)
    var colr_len_u = UInt64(colr_len)
    if num_base <= 0 or base_rel_u < UInt64(14) or base_rel_u > colr_len_u:
        return (False, 0, 0)
    if UInt64(num_base) * UInt64(6) > colr_len_u - base_rel_u:
        return (False, 0, 0)
    var base_rel = Int(base_rel_u)
    var lo = 0
    var hi = num_base - 1
    while lo <= hi:
        var mid = (lo + hi) >> 1
        var rec = colr_off + base_rel + mid * 6
        var gid = _ttf_u16_at(data, rec)
        if gid == glyph_id:
            return (True, _ttf_u16_at(data, rec + 2), _ttf_u16_at(data, rec + 4))
        elif gid < glyph_id:
            lo = mid + 1
        else:
            hi = mid - 1
    return (False, 0, 0)


def parse_colr_cpal_layers(
    colr_data: List[UInt8],
    cpal_data: List[UInt8],
    glyph_id: Int,
    palette_index: Int = 0,
    colr_off: Int = 0,
    colr_len: Int = -1,
    cpal_off: Int = 0,
    cpal_len: Int = -1,
) -> List[ColorGlyphLayer]:
    """Decodes `COLR` v0 layers for `glyph_id` and resolves their RGBA colors via `CPAL`."""
    var out = List[ColorGlyphLayer]()
    var clen = len(colr_data) - colr_off if colr_len < 0 else colr_len
    var plen = len(cpal_data) - cpal_off if cpal_len < 0 else cpal_len
    var rec = colr_find_base_glyph_record(colr_data, colr_off, clen, glyph_id)
    if not rec[0] or rec[2] <= 0:
        return out^
    var layer_rel_u = UInt64(_ttf_u32_at(colr_data, colr_off + 8)) & UInt64(0xFFFFFFFF)
    var clen_u = UInt64(clen)
    var num_layers_total = _ttf_u16_at(colr_data, colr_off + 12)
    var first = rec[1]
    var count = rec[2]
    if first < 0 or first + count > num_layers_total:
        return out^
    if layer_rel_u < UInt64(14) or layer_rel_u > clen_u:
        return out^
    if UInt64(first + count) * UInt64(4) > clen_u - layer_rel_u:
        return out^
    var emit_count = min(count, MAX_COLR_LAYERS)
    var layer_rel = Int(layer_rel_u)
    for i in range(emit_count):
        var l_off = colr_off + layer_rel + (first + i) * 4
        var lgid = _ttf_u16_at(colr_data, l_off)
        var p_entry = _ttf_u16_at(colr_data, l_off + 2)
        if p_entry == 0xFFFF:
            out.append(ColorGlyphLayer(lgid, p_entry, 255, 255, 255, 255, True))
        else:
            var rgba = cpal_lookup_rgba(cpal_data, cpal_off, plen, p_entry, palette_index)
            out.append(ColorGlyphLayer(lgid, p_entry, rgba[0], rgba[1], rgba[2], rgba[3], False))
    return out^


struct TrueTypeFont(Copyable, Movable):
    var data: List[UInt8]
    var valid: Bool
    var error: String
    var tables: Dict[Int, Int]       # tag -> offset
    var lengths: Dict[Int, Int]
    var units_per_em: Int
    var index_to_loc: Int
    var glyph_count: Int
    var ascender: Int
    var descender: Int
    var line_gap: Int
    var cap_height: Int
    var x_height: Int
    var metric_count: Int
    var cmap_offset: Int
    var cmap_format: Int
    var axes: List[VariationAxis]
    var coords: List[Float32]        # normalized, after avar, rounded to F2Dot14
    var kern_lookups: List[Int]      # GPOS lookup offsets (absolute) of the kern/dist features
    var mark_lookups: List[Int]      # GPOS lookup offsets (absolute) of the mark/abvm/blwm features
    var mkmk_lookups: List[Int]      # GPOS lookup offsets (absolute) of the mkmk feature
    var single_pos_lookups: List[Int] # GPOS LookupType 1 SinglePos offsets
    var ttc_face_index: Int
    var ttc_num_faces: Int
    # CFF / OTF (OTTO) state
    var is_cff: Bool
    var cff_base: Int
    var cff_end: Int
    var cff_charstrings: List[CffSlice]
    var cff_gsubrs: List[CffSlice]
    var cff_private: CffPrivateDict
    var cff_fd_privates: List[CffPrivateDict]
    var cff_local_subr_pools: List[List[CffSlice]]
    var cff_fd_select_off: Int
    var cff_encoding_off: Int
    var cff_charset_off: Int
    var cff_units_per_em: Int
    var has_hmtx: Bool
    # GDEF / GSUB / COLR / CPAL cached table offsets
    var gdef_offset: Int
    var gsub_offset: Int
    var colr_offset: Int
    var colr_length: Int
    var cpal_offset: Int
    var cpal_length: Int

    def __init__(out self):
        self.data = List[UInt8]()
        self.valid = False
        self.error = String()
        self.tables = Dict[Int, Int]()
        self.lengths = Dict[Int, Int]()
        self.units_per_em = 1000
        self.index_to_loc = 0
        self.glyph_count = 0
        self.ascender = 0
        self.descender = 0
        self.line_gap = 0
        self.cap_height = 0
        self.x_height = 0
        self.metric_count = 0
        self.cmap_offset = -1
        self.cmap_format = 0
        self.axes = List[VariationAxis]()
        self.coords = List[Float32]()
        self.kern_lookups = List[Int]()
        self.mark_lookups = List[Int]()
        self.mkmk_lookups = List[Int]()
        self.single_pos_lookups = List[Int]()
        self.ttc_face_index = 0
        self.ttc_num_faces = 1
        self.is_cff = False
        self.cff_base = -1
        self.cff_end = -1
        self.cff_charstrings = List[CffSlice]()
        self.cff_gsubrs = List[CffSlice]()
        self.cff_private = CffPrivateDict()
        self.cff_fd_privates = List[CffPrivateDict]()
        self.cff_local_subr_pools = List[List[CffSlice]]()
        self.cff_fd_select_off = -1
        self.cff_encoding_off = -1
        self.cff_charset_off = -1
        self.cff_units_per_em = 1000
        self.has_hmtx = False
        self.gdef_offset = -1
        self.gsub_offset = -1
        self.colr_offset = -1
        self.colr_length = 0
        self.cpal_offset = -1
        self.cpal_length = 0

    # ---- bytes ----

    def u8(self, offset: Int) -> Int:
        if offset < 0 or offset >= len(self.data):
            return 0
        return Int(self.data[offset])

    def u16(self, offset: Int) -> Int:
        return (self.u8(offset) << 8) | self.u8(offset + 1)

    def i16(self, offset: Int) -> Int:
        var value = self.u16(offset)
        return value - 65536 if value >= 32768 else value

    def u32(self, offset: Int) -> Int:
        return (self.u16(offset) << 16) | self.u16(offset + 2)

    def i32(self, offset: Int) -> Int:
        var value = self.u32(offset)
        return value - 0x100000000 if value >= 0x80000000 else value

    def f2dot14(self, offset: Int) -> Float32:
        return Float32(self.i16(offset)) / 16384.0

    def fixed(self, offset: Int) -> Float32:
        return Float32(Float64(self.i32(offset)) / 65536.0)

    def table(self, tag: String) -> Int:
        var found = self.tables.get(tag_value(tag))
        if found:
            return found.value()
        return -1

    def table_length(self, tag: String) -> Int:
        var found = self.lengths.get(tag_value(tag))
        if found:
            return found.value()
        return 0

    # ---- loading ----

    def load(mut self, path: String, face_index: Int = 0) -> Bool:
        return self.load_bytes(read_bytes(path), face_index=face_index)

    def load_ttc_face(mut self, var data: List[UInt8], face_index: Int = 0) -> Bool:
        """Loads face `face_index` from a TrueType Collection (`.ttc` `ttcf`) byte buffer."""
        return self.load_bytes(data^, face_index=face_index)

    def load_bytes(mut self, var data: List[UInt8], face_index: Int = 0) -> Bool:
        self.data = data^
        self.valid = False
        self.tables = Dict[Int, Int]()
        self.lengths = Dict[Int, Int]()
        self.cmap_offset = -1
        self.cmap_format = 0
        self.kern_lookups = List[Int]()
        self.mark_lookups = List[Int]()
        self.mkmk_lookups = List[Int]()
        self.single_pos_lookups = List[Int]()
        self.ttc_face_index = 0
        self.ttc_num_faces = 1
        self.is_cff = False
        self.cff_base = -1
        self.cff_end = -1
        self.cff_charstrings = List[CffSlice]()
        self.cff_gsubrs = List[CffSlice]()
        self.cff_private = CffPrivateDict()
        self.cff_fd_privates = List[CffPrivateDict]()
        self.cff_local_subr_pools = List[List[CffSlice]]()
        self.cff_fd_select_off = -1
        self.cff_encoding_off = -1
        self.cff_charset_off = -1
        self.cff_units_per_em = 1000
        self.has_hmtx = False
        self.gdef_offset = -1
        self.gsub_offset = -1
        self.colr_offset = -1
        self.colr_length = 0
        self.cpal_offset = -1
        self.cpal_length = 0
        if len(self.data) < 12:
            self.error = "not a font file (too short)"
            return False
        var sfnt_offset = 0
        var header_tag = self.u32(0)
        if header_tag == TAG_TTCF:
            var num_fonts = self.u32(8)
            if num_fonts <= 0 or 12 + num_fonts * 4 > len(self.data):
                self.error = "invalid TrueType Collection (.ttc) header"
                return False
            if face_index < 0 or face_index >= num_fonts:
                self.error = "ttc face_index out of range"
                return False
            self.ttc_num_faces = num_fonts
            self.ttc_face_index = face_index
            sfnt_offset = self.u32(12 + face_index * 4)
            if sfnt_offset < 0 or sfnt_offset + 12 > len(self.data):
                self.error = "ttc face offset out of range"
                return False
        var version = self.u32(sfnt_offset)
        if version != TAG_OTTO and version != 0x00010000 and version != tag_value("true"):
            self.error = "not a TrueType/OpenType font (version " + String(version) + ")"
            return False
        self.is_cff = (version == TAG_OTTO)
        var count = self.u16(sfnt_offset + 4)
        if sfnt_offset + 12 + count * 16 > len(self.data):
            self.error = "table directory runs past the end of the file"
            return False
        for index in range(count):
            var record = sfnt_offset + 12 + index * 16
            var offset = self.u32(record + 8)
            var length = self.u32(record + 12)
            if offset < 0 or length < 0 or offset > len(self.data) or length > len(self.data) - offset:
                self.error = "a table runs past the end of the file"
                return False
            self.tables[self.u32(record)] = offset
            self.lengths[self.u32(record)] = length
        if self.is_cff:
            if self.table("CFF ") < 0:
                self.error = "missing table CFF "
                return False
            if not self.parse_cff():
                return False
            var head = self.table("head")
            if head >= 0 and self.table_length("head") >= 52:
                self.units_per_em = self.u16(head + 18)
                self.index_to_loc = self.i16(head + 50)
            else:
                self.units_per_em = self.cff_units_per_em
                self.index_to_loc = 0
            if self.units_per_em < 16 or self.units_per_em > 16384:
                self.error = "bad unitsPerEm"
                return False
            var maxp = self.table("maxp")
            if maxp >= 0 and self.table_length("maxp") >= 6:
                self.glyph_count = self.u16(maxp + 4)
            else:
                self.glyph_count = len(self.cff_charstrings)
            var hhea = self.table("hhea")
            if hhea >= 0 and self.table_length("hhea") >= 36:
                self.ascender = self.i16(hhea + 4)
                self.descender = self.i16(hhea + 6)
                self.line_gap = self.i16(hhea + 8)
                self.metric_count = self.u16(hhea + 34)
            else:
                self.ascender = Int(Float32(self.units_per_em) * 0.8)
                self.descender = -Int(Float32(self.units_per_em) * 0.2)
                self.line_gap = 0
                self.metric_count = max(1, self.glyph_count)
            self.has_hmtx = self.table("hmtx") >= 0
            var os2 = self.table("OS/2")
            self.cap_height = Int(Float32(self.units_per_em) * 0.7)
            self.x_height = Int(Float32(self.units_per_em) * 0.5)
            if os2 >= 0 and self.table_length("OS/2") >= 90 and self.u16(os2) >= 2:
                self.x_height = self.i16(os2 + 86)
                self.cap_height = self.i16(os2 + 88)
            if self.table("cmap") >= 0:
                if not self.pick_cmap():
                    self.error = "no Unicode cmap (format 4 or 12)"
                    return False
        else:
            for name in ["head", "hhea", "maxp", "cmap", "hmtx", "loca", "glyf"]:
                if self.table(name) < 0:
                    self.error = "missing table " + name
                    return False
            var head = self.table("head")
            if self.table_length("head") < 52 or self.table_length("maxp") < 6 or self.table_length("hhea") < 36:
                self.error = "truncated font header tables"
                return False
            self.units_per_em = self.u16(head + 18)
            self.index_to_loc = self.i16(head + 50)
            if self.units_per_em < 16 or self.units_per_em > 16384:
                self.error = "bad unitsPerEm"
                return False
            self.glyph_count = self.u16(self.table("maxp") + 4)
            var hhea = self.table("hhea")
            self.ascender = self.i16(hhea + 4)
            self.descender = self.i16(hhea + 6)
            self.line_gap = self.i16(hhea + 8)
            self.metric_count = self.u16(hhea + 34)
            if self.metric_count < 1:
                self.error = "no horizontal metrics"
                return False
            self.has_hmtx = True
            var os2 = self.table("OS/2")
            self.cap_height = Int(Float32(self.units_per_em) * 0.7)
            self.x_height = Int(Float32(self.units_per_em) * 0.5)
            if os2 >= 0 and self.table_length("OS/2") >= 90 and self.u16(os2) >= 2:
                self.x_height = self.i16(os2 + 86)
                self.cap_height = self.i16(os2 + 88)
            if not self.pick_cmap():
                self.error = "no Unicode cmap (format 4 or 12)"
                return False
        self.gdef_offset = self.table("GDEF")
        self.gsub_offset = self.table("GSUB")
        self.colr_offset = self.table("COLR")
        self.colr_length = self.table_length("COLR")
        self.cpal_offset = self.table("CPAL")
        self.cpal_length = self.table_length("CPAL")
        self.read_axes()
        self._populate_default_gpos_caches()
        self.valid = True
        return True

    def has_colr_table(self) -> Bool:
        """True when both `COLR` and `CPAL` color emoji tables are present in this font."""
        return self.colr_offset >= 0 and self.colr_length >= 14 and self.cpal_offset >= 0 and self.cpal_length >= 14

    def cpal_palette_count(self) -> Int:
        """Returns the number of color palettes declared in the `CPAL` table."""
        if self.cpal_offset < 0 or self.cpal_length < 14:
            return 0
        return self.u16(self.cpal_offset + 4)

    def has_color_glyph(self, glyph_id: Int) -> Bool:
        """Returns True if `glyph_id` has a `COLR` v0 multi-layer color glyph definition."""
        if not self.has_colr_table():
            return False
        return colr_find_base_glyph_record(self.data, self.colr_offset, self.colr_length, glyph_id)[0]

    def lookup_colr_layers(self, glyph_id: Int, palette_index: Int = 0) -> List[ColorGlyphLayer]:
        """Returns ordered `COLR` v0 + `CPAL` color layers for `glyph_id` (bottom-to-top paint order)."""
        if not self.has_colr_table():
            return List[ColorGlyphLayer]()
        return parse_colr_cpal_layers(
            self.data,
            self.data,
            glyph_id,
            palette_index,
            self.colr_offset,
            self.colr_length,
            self.cpal_offset,
            self.cpal_length,
        )

    def pick_cmap(mut self) -> Bool:
        var cmap = self.table("cmap")
        var cmap_len = self.table_length("cmap")
        if cmap < 0 or cmap_len < 4 or cmap + cmap_len > len(self.data):
            return False
        var count = min(self.u16(cmap + 2), (cmap_len - 4) // 8)
        var best = -1
        var best_score = 0
        for index in range(count):
            var record = cmap + 4 + index * 8
            var platform = self.u16(record)
            var encoding = self.u16(record + 2)
            var sub_rel = self.u32(record + 4)
            if sub_rel < 4 or sub_rel + 4 > cmap_len:
                continue
            var sub = cmap + sub_rel
            var format = self.u16(sub)
            var score = 0
            if format == 12 and (platform == 3 and encoding == 10 or platform == 0):
                score = 3
            elif format == 4 and (platform == 3 and encoding == 1 or platform == 0):
                score = 2
            if score > best_score:
                best_score = score
                best = sub
        if best < 0:
            return False
        self.cmap_offset = best
        self.cmap_format = self.u16(best)
        return True

    def glyph_id(self, code: Int) -> Int:
        """The glyph for a codepoint, 0 (.notdef) when the font has none."""
        if not self.valid or code < 0:
            return 0
        if self.cmap_offset < 0:
            if self.is_cff and self.cff_encoding_off > 0 and code >= 0 and code <= 255:
                var enc_fmt = self.u8(self.cff_encoding_off) & 0x7F
                if enc_fmt == 0:
                    var n_codes = self.u8(self.cff_encoding_off + 1)
                    for gid in range(1, n_codes + 1):
                        if self.u8(self.cff_encoding_off + 1 + gid) == code:
                            return gid
                elif enc_fmt == 1:
                    var n_ranges = self.u8(self.cff_encoding_off + 1)
                    var gid = 1
                    for r in range(n_ranges):
                        var first = self.u8(self.cff_encoding_off + 2 + r * 2)
                        var n_left = self.u8(self.cff_encoding_off + 3 + r * 2)
                        if code >= first and code <= first + n_left:
                            return gid + (code - first)
                        gid += n_left + 1
            return 0
        var sub = self.cmap_offset
        if self.cmap_format == 12:
            var groups = self.u32(sub + 12)
            var low = 0
            var high = groups - 1
            while low <= high:
                var middle = (low + high) // 2
                var group = sub + 16 + middle * 12
                var start = self.u32(group)
                var end = self.u32(group + 4)
                if code < start:
                    high = middle - 1
                elif code > end:
                    low = middle + 1
                else:
                    return self.u32(group + 8) + (code - start)
            return 0
        if code > 0xFFFF:
            return 0
        var segments = self.u16(sub + 6) // 2
        var ends = sub + 14
        var starts = ends + segments * 2 + 2
        var deltas = starts + segments * 2
        var ranges = deltas + segments * 2
        var low = 0
        var high = segments - 1
        while low <= high:
            var middle = (low + high) // 2
            var end = self.u16(ends + middle * 2)
            var start = self.u16(starts + middle * 2)
            if code > end:
                low = middle + 1
            elif code < start:
                high = middle - 1
            else:
                var delta = self.i16(deltas + middle * 2)
                var range_offset = self.u16(ranges + middle * 2)
                if range_offset == 0:
                    return (code + delta) & 0xFFFF
                var at = ranges + middle * 2 + range_offset + (code - start) * 2
                var glyph = self.u16(at)
                if glyph == 0:
                    return 0
                return (glyph + delta) & 0xFFFF
        return 0

    def has_glyph(self, code: Int) -> Bool:
        return self.glyph_id(code) != 0

    # ---- metrics ----

    def default_advance(self, glyph: Int) -> Int:
        if not self.has_hmtx or self.metric_count < 1:
            return 0
        var hmtx = self.table("hmtx")
        if hmtx < 0:
            return 0
        var index = min(max(0, glyph), self.metric_count - 1)
        return self.u16(hmtx + index * 4)

    def default_lsb(self, glyph: Int) -> Int:
        if not self.has_hmtx or self.metric_count < 1:
            return 0
        var hmtx = self.table("hmtx")
        if hmtx < 0:
            return 0
        if glyph < self.metric_count:
            return self.i16(hmtx + glyph * 4 + 2)
        return self.i16(hmtx + self.metric_count * 4 + (glyph - self.metric_count) * 2)

    def advance(self, glyph: Int) -> Float32:
        """Advance width in font units at the current instance."""
        if self.is_cff and not self.has_hmtx:
            return self.outline(glyph).advance
        if len(self.coords) == 0:
            return Float32(self.default_advance(glyph))
        return self.outline(glyph).advance

    # ---- variations ----

    def read_axes(mut self):
        self.axes = List[VariationAxis]()
        self.coords = List[Float32]()
        var fvar = self.table("fvar")
        var fvar_len = self.table_length("fvar")
        if fvar < 0 or fvar_len < 16 or fvar + fvar_len > len(self.data):
            return
        var axes_rel = self.u16(fvar + 4)
        var count = self.u16(fvar + 8)
        var size = self.u16(fvar + 10)
        if size < 16 or axes_rel < 16 or axes_rel > fvar_len:
            return
        if count > (fvar_len - axes_rel) // size:
            return
        var axes_offset = fvar + axes_rel
        for index in range(count):
            var at = axes_offset + index * size
            self.axes.append(VariationAxis(self.u32(at), self.fixed(at + 4), self.fixed(at + 8), self.fixed(at + 12)))
        for _ in range(count):
            self.coords.append(0)

    def is_variable(self) -> Bool:
        return len(self.axes) > 0 and self.table("gvar") >= 0

    def set_variation(mut self, tag: String, value: Float32) -> Bool:
        """Set one axis in user units (wght 600). Normalizes, applies avar
        and rounds to F2Dot14 as the specification orders."""
        var wanted = tag_value(tag)
        for index in range(len(self.axes)):
            var axis = self.axes[index]
            if axis.tag != wanted:
                continue
            var v = max(axis.minimum, min(axis.maximum, value))
            var n: Float32 = 0
            if v < axis.default:
                n = -(axis.default - v) / max(Float32(1e-6), axis.default - axis.minimum)
            elif v > axis.default:
                n = (v - axis.default) / max(Float32(1e-6), axis.maximum - axis.default)
            n = self.avar_map(index, n)
            self.coords[index] = Float32(Int(round_half_up(n * 16384.0))) / 16384.0
            return True
        return False

    def avar_map(self, axis: Int, value: Float32) -> Float32:
        var avar = self.table("avar")
        var avar_len = self.table_length("avar")
        if avar < 0 or avar_len < 8 or avar + avar_len > len(self.data):
            return value
        var avar_end = avar + avar_len
        var count = self.u16(avar + 6)
        var at = avar + 8
        for index in range(count):
            if at + 2 > avar_end:
                return value
            var pairs = self.u16(at)
            if at + 2 + pairs * 4 > avar_end:
                return value
            if index == axis and pairs > 0:
                var previous_from = self.f2dot14(at + 2)
                var previous_to = self.f2dot14(at + 4)
                if value <= previous_from:
                    return previous_to
                for pair in range(1, pairs):
                    var from_value = self.f2dot14(at + 2 + pair * 4)
                    var to_value = self.f2dot14(at + 4 + pair * 4)
                    if value <= from_value:
                        if from_value == previous_from:
                            return to_value
                        return previous_to + (to_value - previous_to) * (value - previous_from) / (from_value - previous_from)
                    previous_from = from_value
                    previous_to = to_value
                return previous_to
            at += 2 + pairs * 4
        return value

    def region_scalar(self, peaks: List[Float32], starts: List[Float32], ends: List[Float32], intermediate: Bool) -> Float32:
        """How much of one tuple's deltas apply at the current instance."""
        var n_axes = len(self.coords)
        if len(peaks) < n_axes:
            return 0
        if intermediate and (len(starts) < n_axes or len(ends) < n_axes):
            return 0
        var scalar: Float32 = 1
        for axis in range(n_axes):
            var peak = peaks[axis]
            if peak == 0:
                continue
            var coord = self.coords[axis]
            if coord == peak:
                continue
            if intermediate:
                var start = starts[axis]
                var end = ends[axis]
                if start > peak or peak > end or (start < 0 and end > 0):
                    continue
                if coord < start or coord > end:
                    return 0
                if coord < peak:
                    scalar *= (coord - start) / (peak - start)
                else:
                    scalar *= (end - coord) / (end - peak)
            else:
                if coord == 0 or coord < min(Float32(0), peak) or coord > max(Float32(0), peak):
                    return 0
                scalar *= coord / peak
        return scalar

    # ---- CFF / Type2 CharString ----

    def cff_uint(self, at: Int, off_size: Int) -> Int:
        var v = 0
        for i in range(off_size):
            v = (v << 8) | self.u8(at + i)
        return v

    def cff_read_index(self, at: Int) -> Tuple[Bool, List[CffSlice], Int]:
        var slices = List[CffSlice]()
        if at < 0 or at + 2 > self.cff_end:
            return (False, slices^, at)
        var count = self.u16(at)
        if count == 0:
            return (True, slices^, at + 2)
        if at + 3 > self.cff_end:
            return (False, slices^, at)
        var off_size = self.u8(at + 2)
        if off_size < 1 or off_size > 4:
            return (False, slices^, at)
        var off_arr = at + 3
        var data_base = off_arr + (count + 1) * off_size - 1
        if data_base < 0 or data_base + 1 > self.cff_end:
            return (False, slices^, at)
        for i in range(count):
            var o0 = self.cff_uint(off_arr + i * off_size, off_size)
            var o1 = self.cff_uint(off_arr + (i + 1) * off_size, off_size)
            if o0 < 1 or o1 < o0 or data_base + o1 > self.cff_end:
                return (False, List[CffSlice](), at)
            slices.append(CffSlice(data_base + o0, o1 - o0))
        var last_off = self.cff_uint(off_arr + count * off_size, off_size)
        var next_at = data_base + last_off
        if next_at > self.cff_end:
            return (False, List[CffSlice](), at)
        return (True, slices^, next_at)

    def cff_decode_real(self, mut at: Int, end: Int) -> Float32:
        var s = String()
        var done = False
        while at < end and not done:
            var b = self.u8(at)
            at += 1
            for half in range(2):
                var nib = (b >> 4) if half == 0 else (b & 0xF)
                if nib <= 9:
                    s += String(nib)
                elif nib == 0xA:
                    s += "."
                elif nib == 0xB:
                    s += "e"
                elif nib == 0xC:
                    s += "e-"
                elif nib == 0xE:
                    s += "-"
                elif nib == 0xF:
                    done = True
                    break
        if s.byte_length() == 0:
            return 0.0
        try:
            var v = Float32(Float64(s))
            return v if isfinite(v) else Float32(0.0)
        except:
            return 0.0

    @staticmethod
    def _cff_int(v: Float32) -> Int:
        if not isfinite(v) or v < Float32(-2147483648.0) or v > Float32(2147483647.0):
            return -1
        return Int(v)

    def cff_parse_dict(
        mut self,
        start: Int,
        length: Int,
        mut priv: CffPrivateDict,
        is_top: Bool,
        mut charstrings_off: Int,
        mut encoding_off: Int,
        mut charset_off: Int,
        mut priv_size: Int,
        mut priv_off: Int,
        mut fd_array_off: Int,
        mut fd_select_off: Int,
        mut subrs_rel_off: Int,
    ):
        var end = min(self.cff_end, start + length)
        var at = start
        var ops = List[Float32]()
        while at < end:
            var b0 = self.u8(at)
            if b0 == 28:
                if at + 3 > end:
                    break
                ops.append(Float32(self.i16(at + 1)))
                at += 3
            elif b0 == 29:
                if at + 5 > end:
                    break
                ops.append(Float32(self.i32(at + 1)))
                at += 5
            elif b0 == 30:
                at += 1
                ops.append(self.cff_decode_real(at, end))
            elif b0 >= 32 and b0 <= 246:
                ops.append(Float32(b0 - 139))
                at += 1
            elif b0 >= 247 and b0 <= 250:
                if at + 2 > end:
                    break
                var b1 = self.u8(at + 1)
                ops.append(Float32((b0 - 247) * 256 + b1 + 108))
                at += 2
            elif b0 >= 251 and b0 <= 254:
                if at + 2 > end:
                    break
                var b1 = self.u8(at + 1)
                ops.append(Float32(-(b0 - 251) * 256 - b1 - 108))
                at += 2
            elif b0 == 12:
                if at + 2 > end:
                    break
                var op2 = self.u8(at + 1)
                at += 2
                if is_top:
                    if op2 == 7 and len(ops) >= 4:
                        var sy = abs(ops[3])
                        if isfinite(sy) and sy > Float32(1.0e-7):
                            var inv_sy = Float32(1.0) / sy
                            if isfinite(inv_sy):
                                var clamped_upm = max(Float32(16.0), min(Float32(16384.0), inv_sy))
                                self.cff_units_per_em = max(16, min(16384, Int(round_half_up(clamped_upm))))
                    elif op2 == 36 and len(ops) >= 1:
                        fd_array_off = Self._cff_int(ops[0])
                    elif op2 == 37 and len(ops) >= 1:
                        fd_select_off = Self._cff_int(ops[0])
                ops.clear()
            elif b0 <= 21:
                at += 1
                if is_top:
                    if b0 == 15 and len(ops) >= 1:
                        charset_off = Self._cff_int(ops[0])
                    elif b0 == 16 and len(ops) >= 1:
                        encoding_off = Self._cff_int(ops[0])
                    elif b0 == 17 and len(ops) >= 1:
                        charstrings_off = Self._cff_int(ops[0])
                    elif b0 == 18 and len(ops) >= 2:
                        priv_size = Self._cff_int(ops[0])
                        priv_off = Self._cff_int(ops[1])
                else:
                    if b0 == 19 and len(ops) >= 1:
                        subrs_rel_off = Self._cff_int(ops[0])
                    elif b0 == 20 and len(ops) >= 1:
                        priv.default_width = ops[0] if isfinite(ops[0]) else Float32(0.0)
                    elif b0 == 21 and len(ops) >= 1:
                        priv.nominal_width = ops[0] if isfinite(ops[0]) else Float32(0.0)
                ops.clear()
            else:
                at += 1
                ops.clear()

    def parse_cff(mut self) -> Bool:
        var cff = self.table("CFF ")
        var cff_len = self.table_length("CFF ")
        if cff < 0 or cff_len < 4 or cff + cff_len > len(self.data):
            self.error = "invalid CFF table"
            return False
        self.cff_base = cff
        self.cff_end = cff + cff_len
        var major = self.u8(cff)
        var hdr_size = self.u8(cff + 2)
        if major != 1 or hdr_size < 4 or cff + hdr_size > self.cff_end:
            self.error = "unsupported CFF header"
            return False
        var pos = cff + hdr_size
        # Allow minimal CFF v1.0 header-only containers (e.g. 8-byte CFF stub)
        if pos == self.cff_end:
            return True
        var name_res = self.cff_read_index(pos)
        if not name_res[0]:
            self.error = "invalid CFF Name INDEX"
            return False
        if len(name_res[1]) == 0:
            return True
        pos = name_res[2]
        var top_res = self.cff_read_index(pos)
        if not top_res[0] or len(top_res[1]) == 0:
            self.error = "invalid CFF Top DICT INDEX"
            return False
        pos = top_res[2]
        var str_res = self.cff_read_index(pos)
        if not str_res[0]:
            self.error = "invalid CFF String INDEX"
            return False
        pos = str_res[2]
        var gsubr_res = self.cff_read_index(pos)
        if not gsubr_res[0]:
            self.error = "invalid CFF Global Subr INDEX"
            return False
        self.cff_gsubrs = gsubr_res[1].copy()

        var top_slice = top_res[1][0]
        var charstrings_off = -1
        var encoding_off = -1
        var charset_off = -1
        var priv_size = 0
        var priv_off = 0
        var fd_array_off = -1
        var fd_select_off = -1
        var unused_subr = -1
        var dummy_priv = CffPrivateDict()
        self.cff_parse_dict(
            top_slice.offset,
            top_slice.length,
            dummy_priv,
            True,
            charstrings_off,
            encoding_off,
            charset_off,
            priv_size,
            priv_off,
            fd_array_off,
            fd_select_off,
            unused_subr,
        )
        if encoding_off > 1 and cff + encoding_off < self.cff_end:
            self.cff_encoding_off = cff + encoding_off
        if charset_off > 0 and cff + charset_off < self.cff_end:
            self.cff_charset_off = cff + charset_off
        if charstrings_off > 0:
            var cs_res = self.cff_read_index(cff + charstrings_off)
            if not cs_res[0]:
                self.error = "invalid CFF CharStrings INDEX"
                return False
            self.cff_charstrings = cs_res[1].copy()
        var subr_pool_by_off = Dict[Int, Int]()
        var total_local_subr_slices = 0
        comptime MAX_CFF_TOTAL_LOCAL_SUBRS: Int = 131072
        if priv_size > 0 and priv_off > 0 and cff + priv_off + priv_size <= self.cff_end:
            var subr_rel = -1
            var u1 = 0; var u2 = 0; var u3 = 0; var u4 = 0; var u5 = 0; var u6 = 0; var u7 = 0
            var priv = CffPrivateDict()
            self.cff_parse_dict(
                cff + priv_off,
                priv_size,
                priv,
                False,
                u1, u2, u3, u4, u5, u6, u7, subr_rel,
            )
            if subr_rel > 0 and cff + priv_off + subr_rel + 2 <= self.cff_end:
                var subr_abs = cff + priv_off + subr_rel
                var existing = subr_pool_by_off.get(subr_abs)
                if existing:
                    priv.local_subrs_idx = existing.value()
                else:
                    var cnt_peek = self.u16(subr_abs)
                    if total_local_subr_slices + cnt_peek > MAX_CFF_TOTAL_LOCAL_SUBRS:
                        self.error = "CFF local subr count exceeds limit"
                        return False
                    var ls_res = self.cff_read_index(subr_abs)
                    if ls_res[0]:
                        var pool_idx = len(self.cff_local_subr_pools)
                        total_local_subr_slices += len(ls_res[1])
                        self.cff_local_subr_pools.append(ls_res[1].copy())
                        subr_pool_by_off[subr_abs] = pool_idx
                        priv.local_subrs_idx = pool_idx
            self.cff_private = priv^
        if fd_array_off > 0 and fd_select_off > 0 and cff + fd_array_off < self.cff_end:
            self.cff_fd_select_off = cff + fd_select_off
            var fd_res = self.cff_read_index(cff + fd_array_off)
            if fd_res[0]:
                for fd_slice in fd_res[1]:
                    var fd_priv = CffPrivateDict()
                    var f_psize = 0
                    var f_poff = 0
                    var u1 = 0; var u2 = 0; var u3 = 0; var u4 = 0; var u5 = 0; var u6 = 0
                    self.cff_parse_dict(
                        fd_slice.offset,
                        fd_slice.length,
                        fd_priv,
                        True,
                        u1, u2, u3, f_psize, f_poff, u4, u5, u6,
                    )
                    if f_psize > 0 and f_poff > 0 and cff + f_poff + f_psize <= self.cff_end:
                        var s_rel = -1
                        var v1 = 0; var v2 = 0; var v3 = 0; var v4 = 0; var v5 = 0; var v6 = 0; var v7 = 0
                        self.cff_parse_dict(
                            cff + f_poff,
                            f_psize,
                            fd_priv,
                            False,
                            v1, v2, v3, v4, v5, v6, v7, s_rel,
                        )
                        if s_rel > 0 and cff + f_poff + s_rel + 2 <= self.cff_end:
                            var subr_abs = cff + f_poff + s_rel
                            var existing = subr_pool_by_off.get(subr_abs)
                            if existing:
                                fd_priv.local_subrs_idx = existing.value()
                            else:
                                var cnt_peek = self.u16(subr_abs)
                                if total_local_subr_slices + cnt_peek > MAX_CFF_TOTAL_LOCAL_SUBRS:
                                    self.error = "CFF local subr count exceeds limit"
                                    return False
                                var fls_res = self.cff_read_index(subr_abs)
                                if fls_res[0]:
                                    var pool_idx = len(self.cff_local_subr_pools)
                                    total_local_subr_slices += len(fls_res[1])
                                    self.cff_local_subr_pools.append(fls_res[1].copy())
                                    subr_pool_by_off[subr_abs] = pool_idx
                                    fd_priv.local_subrs_idx = pool_idx
                    self.cff_fd_privates.append(fd_priv^)
        return True

    def cff_fd_for_glyph(self, glyph: Int) -> Int:
        if self.cff_fd_select_off < 0 or self.cff_fd_select_off >= self.cff_end:
            return 0
        var off = self.cff_fd_select_off
        var fmt = self.u8(off)
        if fmt == 0:
            if off + 1 + glyph < self.cff_end:
                return self.u8(off + 1 + glyph)
            return 0
        if fmt == 3:
            var n_ranges = self.u16(off + 1)
            var low = 0
            var high = n_ranges - 1
            while low <= high:
                var mid = (low + high) // 2
                var rec = off + 3 + mid * 3
                var first = self.u16(rec)
                var next_first = self.u16(rec + 3)
                if glyph < first:
                    high = mid - 1
                elif glyph >= next_first:
                    low = mid + 1
                else:
                    return self.u8(rec + 2)
        return 0

    @staticmethod
    def cff_subr_bias(count: Int) -> Int:
        if count < 1240:
            return 107
        if count < 33900:
            return 1131
        return 32768

    @staticmethod
    def _t2_close_contour(mut state: _T2State, mut out: GlyphOutline):
        if not state.contour_open:
            return
        var n = len(out.xs)
        if n > state.contour_start + 1:
            out.ends.append(n - 1)
        elif n == state.contour_start + 1:
            _ = out.xs.pop()
            _ = out.ys.pop()
            _ = out.on.pop()
        state.contour_open = False

    @staticmethod
    def _t2_moveto(mut state: _T2State, mut out: GlyphOutline, dx: Float32, dy: Float32):
        if not (isfinite(dx) and isfinite(dy)):
            state.aborted = True
            state.done = True
            return
        var nx = state.cur_x + dx
        var ny = state.cur_y + dy
        if not (isfinite(nx) and isfinite(ny)):
            state.aborted = True
            state.done = True
            return
        TrueTypeFont._t2_close_contour(state, out)
        state.cur_x = nx
        state.cur_y = ny
        state.contour_start = len(out.xs)
        state.contour_open = True
        out.xs.append(state.cur_x)
        out.ys.append(state.cur_y)
        out.on.append(True)

    @staticmethod
    def _t2_lineto(mut state: _T2State, mut out: GlyphOutline, dx: Float32, dy: Float32):
        if not (isfinite(dx) and isfinite(dy)):
            state.aborted = True
            state.done = True
            return
        var nx = state.cur_x + dx
        var ny = state.cur_y + dy
        if not (isfinite(nx) and isfinite(ny)):
            state.aborted = True
            state.done = True
            return
        state.cur_x = nx
        state.cur_y = ny
        out.xs.append(state.cur_x)
        out.ys.append(state.cur_y)
        out.on.append(True)

    @staticmethod
    def _t2_curveto(
        mut state: _T2State,
        mut out: GlyphOutline,
        dx1: Float32,
        dy1: Float32,
        dx2: Float32,
        dy2: Float32,
        dx3: Float32,
        dy3: Float32,
    ):
        if not (
            isfinite(dx1) and isfinite(dy1)
            and isfinite(dx2) and isfinite(dy2)
            and isfinite(dx3) and isfinite(dy3)
        ):
            state.aborted = True
            state.done = True
            return
        var c1x = state.cur_x + dx1
        var c1y = state.cur_y + dy1
        var c2x = c1x + dx2
        var c2y = c1y + dy2
        var p1x = c2x + dx3
        var p1y = c2y + dy3
        if not (
            isfinite(c1x) and isfinite(c1y)
            and isfinite(c2x) and isfinite(c2y)
            and isfinite(p1x) and isfinite(p1y)
        ):
            state.aborted = True
            state.done = True
            return
        out.xs.append(c1x); out.ys.append(c1y); out.on.append(False)
        out.xs.append(c2x); out.ys.append(c2y); out.on.append(False)
        out.xs.append(p1x); out.ys.append(p1y); out.on.append(True)
        state.cur_x = p1x
        state.cur_y = p1y

    def _exec_t2_slice(
        self,
        slice: CffSlice,
        priv: CffPrivateDict,
        mut state: _T2State,
        mut out: GlyphOutline,
        depth: Int,
    ):
        if depth > 16:
            state.aborted = True
            state.done = True
            return
        if state.done:
            return
        var pc = slice.offset
        var end = min(self.cff_end, slice.offset + slice.length)
        while pc < end and not state.done:
            state.op_count += 1
            if state.op_count > 65536:
                state.aborted = True
                state.done = True
                return
            var b0 = self.u8(pc)
            if b0 == 28:
                if pc + 3 > end:
                    break
                state.stack.append(Float32(self.i16(pc + 1)))
                pc += 3
            elif b0 >= 32 and b0 <= 246:
                state.stack.append(Float32(b0 - 139))
                pc += 1
            elif b0 >= 247 and b0 <= 250:
                if pc + 2 > end:
                    break
                var b1 = self.u8(pc + 1)
                state.stack.append(Float32((b0 - 247) * 256 + b1 + 108))
                pc += 2
            elif b0 >= 251 and b0 <= 254:
                if pc + 2 > end:
                    break
                var b1 = self.u8(pc + 1)
                state.stack.append(Float32(-(b0 - 251) * 256 - b1 - 108))
                pc += 2
            elif b0 == 255:
                if pc + 5 > end:
                    break
                state.stack.append(Float32(Float64(self.i32(pc + 1)) / 65536.0))
                pc += 5
            elif b0 == 12:
                if pc + 2 > end:
                    break
                var op2 = self.u8(pc + 1)
                pc += 2
                var n = len(state.stack)
                if op2 == 34 and n >= 7:  # hflex
                    var base = n - 7
                    var dx1 = state.stack[base]; var dx2 = state.stack[base + 1]; var dy2 = state.stack[base + 2]
                    var dx3 = state.stack[base + 3]; var dx4 = state.stack[base + 4]; var dx5 = state.stack[base + 5]
                    var dx6 = state.stack[base + 6]
                    Self._t2_curveto(state, out, dx1, 0.0, dx2, dy2, dx3, 0.0)
                    Self._t2_curveto(state, out, dx4, 0.0, dx5, -dy2, dx6, 0.0)
                    state.stack.clear()
                elif op2 == 35 and n >= 13:  # flex
                    var base = n - 13
                    Self._t2_curveto(
                        state, out,
                        state.stack[base], state.stack[base + 1],
                        state.stack[base + 2], state.stack[base + 3],
                        state.stack[base + 4], state.stack[base + 5],
                    )
                    Self._t2_curveto(
                        state, out,
                        state.stack[base + 6], state.stack[base + 7],
                        state.stack[base + 8], state.stack[base + 9],
                        state.stack[base + 10], state.stack[base + 11],
                    )
                    state.stack.clear()
                elif op2 == 36 and n >= 9:  # hflex1
                    var base = n - 9
                    var dx1 = state.stack[base]; var dy1 = state.stack[base + 1]
                    var dx2 = state.stack[base + 2]; var dy2 = state.stack[base + 3]
                    var dx3 = state.stack[base + 4]; var dx4 = state.stack[base + 5]
                    var dx5 = state.stack[base + 6]; var dy5 = state.stack[base + 7]
                    var dx6 = state.stack[base + 8]
                    Self._t2_curveto(state, out, dx1, dy1, dx2, dy2, dx3, 0.0)
                    Self._t2_curveto(state, out, dx4, 0.0, dx5, dy5, dx6, -(dy1 + dy2 + dy5))
                    state.stack.clear()
                elif op2 == 37 and n >= 11:  # flex1
                    var base = n - 11
                    var dx1 = state.stack[base]; var dy1 = state.stack[base + 1]
                    var dx2 = state.stack[base + 2]; var dy2 = state.stack[base + 3]
                    var dx3 = state.stack[base + 4]; var dy3 = state.stack[base + 5]
                    var dx4 = state.stack[base + 6]; var dy4 = state.stack[base + 7]
                    var dx5 = state.stack[base + 8]; var dy5 = state.stack[base + 9]
                    var d6 = state.stack[base + 10]
                    var sum_dx = dx1 + dx2 + dx3 + dx4 + dx5
                    var sum_dy = dy1 + dy2 + dy3 + dy4 + dy5
                    Self._t2_curveto(state, out, dx1, dy1, dx2, dy2, dx3, dy3)
                    if abs(sum_dx) > abs(sum_dy):
                        Self._t2_curveto(state, out, dx4, dy4, dx5, dy5, d6, -sum_dy)
                    else:
                        Self._t2_curveto(state, out, dx4, dy4, dx5, dy5, -sum_dx, d6)
                    state.stack.clear()
                elif op2 == 3 and n >= 2:  # and
                    var b = state.stack.pop(); var a = state.stack.pop()
                    state.stack.append(Float32(1.0) if (a != 0.0 and b != 0.0) else Float32(0.0))
                elif op2 == 4 and n >= 2:  # or
                    var b = state.stack.pop(); var a = state.stack.pop()
                    state.stack.append(Float32(1.0) if (a != 0.0 or b != 0.0) else Float32(0.0))
                elif op2 == 5 and n >= 1:  # not
                    var a = state.stack.pop()
                    state.stack.append(Float32(1.0) if a == 0.0 else Float32(0.0))
                elif op2 == 9 and n >= 1:  # abs
                    var r = abs(state.stack.pop())
                    if not isfinite(r):
                        state.aborted = True; state.done = True; return
                    state.stack.append(r)
                elif op2 == 10 and n >= 2:  # add
                    var b = state.stack.pop(); var a = state.stack.pop()
                    var r = a + b
                    if not isfinite(r):
                        state.aborted = True; state.done = True; return
                    state.stack.append(r)
                elif op2 == 11 and n >= 2:  # sub
                    var b = state.stack.pop(); var a = state.stack.pop()
                    var r = a - b
                    if not isfinite(r):
                        state.aborted = True; state.done = True; return
                    state.stack.append(r)
                elif op2 == 12 and n >= 2:  # div
                    var b = state.stack.pop(); var a = state.stack.pop()
                    var r = a / b if b != 0.0 else Float32(0.0)
                    if not isfinite(r):
                        state.aborted = True; state.done = True; return
                    state.stack.append(r)
                elif op2 == 14 and n >= 1:  # neg
                    var r = -state.stack.pop()
                    if not isfinite(r):
                        state.aborted = True; state.done = True; return
                    state.stack.append(r)
                elif op2 == 15 and n >= 2:  # eq
                    var b = state.stack.pop(); var a = state.stack.pop()
                    state.stack.append(Float32(1.0) if a == b else Float32(0.0))
                elif op2 == 18 and n >= 1:  # drop
                    _ = state.stack.pop()
                elif op2 == 20 and n >= 2:  # put
                    var idx_f = state.stack.pop(); var val = state.stack.pop()
                    if isfinite(idx_f) and abs(idx_f) <= Float32(1.0e6):
                        var idx = Int(idx_f)
                        if idx >= 0 and idx < len(state.trans):
                            state.trans[idx] = val
                elif op2 == 21 and n >= 1:  # get
                    var idx_f = state.stack.pop()
                    var idx = Int(idx_f) if (isfinite(idx_f) and abs(idx_f) <= Float32(1.0e6)) else -1
                    state.stack.append(state.trans[idx] if (idx >= 0 and idx < len(state.trans)) else Float32(0.0))
                elif op2 == 22 and n >= 4:  # ifelse
                    var v2 = state.stack.pop(); var v1 = state.stack.pop()
                    var s2 = state.stack.pop(); var s1 = state.stack.pop()
                    state.stack.append(s1 if v1 <= v2 else s2)
                elif op2 == 24 and n >= 2:  # mul
                    var b = state.stack.pop(); var a = state.stack.pop()
                    var r = a * b
                    if not isfinite(r):
                        state.aborted = True; state.done = True; return
                    state.stack.append(r)
                elif op2 == 26 and n >= 1:  # sqrt
                    var a = state.stack.pop()
                    var r = a ** 0.5 if (isfinite(a) and a > 0.0) else Float32(0.0)
                    if not isfinite(r):
                        state.aborted = True; state.done = True; return
                    state.stack.append(r)
                elif op2 == 27 and n >= 1:  # dup
                    state.stack.append(state.stack[n - 1])
                elif op2 == 28 and n >= 2:  # exch
                    var a = state.stack[n - 1]; var b = state.stack[n - 2]
                    state.stack[n - 1] = b; state.stack[n - 2] = a
                elif op2 == 29 and n >= 1:  # index
                    var i_f = state.stack.pop()
                    var i = Int(i_f) if (isfinite(i_f) and abs(i_f) <= Float32(1.0e6)) else 0
                    var m = len(state.stack)
                    if m > 0:
                        var pick = max(0, min(m - 1, m - 1 - max(0, i)))
                        state.stack.append(state.stack[pick])
                elif op2 == 30 and n >= 2:  # roll
                    var j_f = state.stack.pop()
                    var k_f = state.stack.pop()
                    if isfinite(j_f) and isfinite(k_f) and abs(j_f) <= Float32(1.0e6) and abs(k_f) <= Float32(1.0e6):
                        var j = Int(j_f)
                        var k = Int(k_f)
                        var m = len(state.stack)
                        if k > 0 and k <= m:
                            var shift = ((j % k) + k) % k
                            if shift != 0:
                                var tmp = List[Float32](capacity=k)
                                var start_idx = m - k
                                for idx in range(k):
                                    tmp.append(state.stack[start_idx + (idx + k - shift) % k])
                                for idx in range(k):
                                    state.stack[start_idx + idx] = tmp[idx]
                else:
                    state.stack.clear()
            else:
                pc += 1
                if b0 == 1 or b0 == 3 or b0 == 18 or b0 == 23:  # hstem, vstem, hstemhm, vstemhm
                    if not state.have_width:
                        if (len(state.stack) & 1) == 1:
                            state.width = priv.nominal_width + state.stack[0]
                            _ = state.stack.pop(0)
                        state.have_width = True
                    state.stem_count += len(state.stack) // 2
                    state.stack.clear()
                elif b0 == 19 or b0 == 20:  # hintmask, cntrmask
                    if not state.have_width:
                        if (len(state.stack) & 1) == 1:
                            state.width = priv.nominal_width + state.stack[0]
                            _ = state.stack.pop(0)
                        state.have_width = True
                    state.stem_count += len(state.stack) // 2
                    state.stack.clear()
                    var mask_bytes = (state.stem_count + 7) // 8
                    pc = min(end, pc + mask_bytes)
                elif b0 == 10:  # callsubr
                    if len(state.stack) >= 1:
                        var has_pool = priv.local_subrs_idx >= 0 and priv.local_subrs_idx < len(self.cff_local_subr_pools)
                        var n_subrs = len(self.cff_local_subr_pools[priv.local_subrs_idx]) if has_pool else len(priv.local_subrs)
                        if n_subrs > 0:
                            var bias = Self.cff_subr_bias(n_subrs)
                            var subr_arg = state.stack.pop()
                            var idx = (Int(subr_arg) + bias) if (isfinite(subr_arg) and abs(subr_arg) <= Float32(1.0e6)) else -1
                            if idx >= 0 and idx < n_subrs:
                                state.subr_call_count += 1
                                if state.subr_call_count > 4096:
                                    state.aborted = True
                                    state.done = True
                                    return
                                var subr_slice = self.cff_local_subr_pools[priv.local_subrs_idx][idx] if has_pool else priv.local_subrs[idx]
                                self._exec_t2_slice(subr_slice, priv, state, out, depth + 1)
                elif b0 == 29:  # callgsubr
                    if len(state.stack) >= 1 and len(self.cff_gsubrs) > 0:
                        var bias = Self.cff_subr_bias(len(self.cff_gsubrs))
                        var gsubr_arg = state.stack.pop()
                        var idx = (Int(gsubr_arg) + bias) if (isfinite(gsubr_arg) and abs(gsubr_arg) <= Float32(1.0e6)) else -1
                        if idx >= 0 and idx < len(self.cff_gsubrs):
                            state.subr_call_count += 1
                            if state.subr_call_count > 4096:
                                state.aborted = True
                                state.done = True
                                return
                            self._exec_t2_slice(self.cff_gsubrs[idx], priv, state, out, depth + 1)
                elif b0 == 11:  # return
                    return
                elif b0 == 14:  # endchar
                    if not state.have_width:
                        if len(state.stack) > 0:
                            state.width = priv.nominal_width + state.stack[0]
                        state.have_width = True
                    state.stack.clear()
                    state.done = True
                    return
                elif b0 == 21:  # rmoveto
                    if not state.have_width:
                        if len(state.stack) > 2:
                            state.width = priv.nominal_width + state.stack[0]
                            _ = state.stack.pop(0)
                        state.have_width = True
                    if len(state.stack) >= 2:
                        Self._t2_moveto(state, out, state.stack[0], state.stack[1])
                    state.stack.clear()
                elif b0 == 22:  # hmoveto
                    if not state.have_width:
                        if len(state.stack) > 1:
                            state.width = priv.nominal_width + state.stack[0]
                            _ = state.stack.pop(0)
                        state.have_width = True
                    if len(state.stack) >= 1:
                        Self._t2_moveto(state, out, state.stack[0], 0.0)
                    state.stack.clear()
                elif b0 == 4:  # vmoveto
                    if not state.have_width:
                        if len(state.stack) > 1:
                            state.width = priv.nominal_width + state.stack[0]
                            _ = state.stack.pop(0)
                        state.have_width = True
                    if len(state.stack) >= 1:
                        Self._t2_moveto(state, out, 0.0, state.stack[0])
                    state.stack.clear()
                elif b0 == 5:  # rlineto
                    var i = 0
                    while i + 1 < len(state.stack):
                        Self._t2_lineto(state, out, state.stack[i], state.stack[i + 1])
                        i += 2
                    state.stack.clear()
                elif b0 == 6 or b0 == 7:  # hlineto / vlineto
                    var horiz = (b0 == 6)
                    for i in range(len(state.stack)):
                        if horiz:
                            Self._t2_lineto(state, out, state.stack[i], 0.0)
                        else:
                            Self._t2_lineto(state, out, 0.0, state.stack[i])
                        horiz = not horiz
                    state.stack.clear()
                elif b0 == 8:  # rrcurveto
                    var i = 0
                    while i + 5 < len(state.stack):
                        Self._t2_curveto(
                            state, out,
                            state.stack[i], state.stack[i + 1],
                            state.stack[i + 2], state.stack[i + 3],
                            state.stack[i + 4], state.stack[i + 5],
                        )
                        i += 6
                    state.stack.clear()
                elif b0 == 24:  # rcurveline
                    var n = len(state.stack)
                    var i = 0
                    while i + 7 < n:
                        Self._t2_curveto(
                            state, out,
                            state.stack[i], state.stack[i + 1],
                            state.stack[i + 2], state.stack[i + 3],
                            state.stack[i + 4], state.stack[i + 5],
                        )
                        i += 6
                    if i + 1 < n:
                        Self._t2_lineto(state, out, state.stack[i], state.stack[i + 1])
                    state.stack.clear()
                elif b0 == 25:  # rlinecurve
                    var n = len(state.stack)
                    var i = 0
                    while i + 7 < n:
                        Self._t2_lineto(state, out, state.stack[i], state.stack[i + 1])
                        i += 2
                    if i + 5 < n:
                        Self._t2_curveto(
                            state, out,
                            state.stack[i], state.stack[i + 1],
                            state.stack[i + 2], state.stack[i + 3],
                            state.stack[i + 4], state.stack[i + 5],
                        )
                    state.stack.clear()
                elif b0 == 26:  # vvcurveto
                    var n = len(state.stack)
                    var i = 0
                    var dx1: Float32 = 0.0
                    if (n & 3) == 1 and n >= 1:
                        dx1 = state.stack[0]
                        i = 1
                    while i + 3 < n:
                        Self._t2_curveto(
                            state, out,
                            dx1, state.stack[i],
                            state.stack[i + 1], state.stack[i + 2],
                            0.0, state.stack[i + 3],
                        )
                        dx1 = 0.0
                        i += 4
                    state.stack.clear()
                elif b0 == 27:  # hhcurveto
                    var n = len(state.stack)
                    var i = 0
                    var dy1: Float32 = 0.0
                    if (n & 3) == 1 and n >= 1:
                        dy1 = state.stack[0]
                        i = 1
                    while i + 3 < n:
                        Self._t2_curveto(
                            state, out,
                            state.stack[i], dy1,
                            state.stack[i + 1], state.stack[i + 2],
                            state.stack[i + 3], 0.0,
                        )
                        dy1 = 0.0
                        i += 4
                    state.stack.clear()
                elif b0 == 30 or b0 == 31:  # vhcurveto / hvcurveto
                    var vert = (b0 == 30)
                    var n = len(state.stack)
                    var i = 0
                    while i + 3 < n:
                        var a = state.stack[i]
                        var b = state.stack[i + 1]
                        var c = state.stack[i + 2]
                        var d = state.stack[i + 3]
                        var extra: Float32 = 0.0
                        if i + 5 == n:
                            extra = state.stack[i + 4]
                            i += 5
                        else:
                            i += 4
                        if vert:
                            Self._t2_curveto(state, out, 0.0, a, b, c, d, extra)
                        else:
                            Self._t2_curveto(state, out, a, 0.0, b, c, extra, d)
                        vert = not vert
                    state.stack.clear()
                else:
                    state.stack.clear()

    def cff_outline(self, glyph: Int) -> GlyphOutline:
        var result = GlyphOutline()
        result.is_cubic = True
        if glyph < 0 or glyph >= len(self.cff_charstrings):
            return result^
        var fd = 0
        var use_fd = len(self.cff_fd_privates) > 0 and self.cff_fd_select_off >= 0
        if use_fd:
            fd = self.cff_fd_for_glyph(glyph)
            if fd < 0 or fd >= len(self.cff_fd_privates):
                fd = 0
        var priv = self.cff_fd_privates[fd].copy() if use_fd else self.cff_private.copy()
        var state = _T2State(priv.default_width)
        self._exec_t2_slice(self.cff_charstrings[glyph], priv, state, result, 0)
        if state.aborted:
            result.xs.clear()
            result.ys.clear()
            result.on.clear()
            result.ends.clear()
        else:
            Self._t2_close_contour(state, result)
        if self.has_hmtx:
            result.advance = Float32(self.default_advance(glyph))
            result.lsb = Float32(self.default_lsb(glyph))
        else:
            result.advance = state.width
            result.lsb = result.bounds()[0]
        return result^

    # ---- outlines ----

    def glyph_range(self, glyph: Int) -> Tuple[Int, Int]:
        var loca = self.table("loca")
        var glyf = self.table("glyf")
        if glyph < 0 or glyph >= self.glyph_count:
            return (0, 0)
        if self.index_to_loc == 0:
            return (glyf + self.u16(loca + glyph * 2) * 2, glyf + self.u16(loca + glyph * 2 + 2) * 2)
        return (glyf + self.u32(loca + glyph * 4), glyf + self.u32(loca + glyph * 4 + 4))

    def outline(self, glyph: Int) -> GlyphOutline:
        var call_budget = MAX_OUTLINE_CALLS
        var point_budget = MAX_OUTLINE_POINTS
        return self._outline_at(glyph, 0, call_budget, point_budget)

    def outline_at(self, glyph: Int, depth: Int) -> GlyphOutline:
        var call_budget = MAX_OUTLINE_CALLS
        var point_budget = MAX_OUTLINE_POINTS
        return self._outline_at(glyph, depth, call_budget, point_budget)

    def _outline_at(
        self,
        glyph: Int,
        depth: Int,
        mut call_budget: Int,
        mut point_budget: Int,
    ) -> GlyphOutline:
        if self.is_cff:
            return self.cff_outline(glyph)
        if call_budget <= 0 or point_budget <= 0:
            return GlyphOutline()
        call_budget -= 1
        var result = GlyphOutline()
        var span = self.glyph_range(glyph)
        var start = span[0]
        var end = span[1]
        var x_min = 0
        if end - start >= 10:
            x_min = self.i16(start + 2)
        # Phantom points (horizontal pair; the vertical pair is not used).
        var lsb = self.default_lsb(glyph)
        var advance = self.default_advance(glyph)
        var phantom_x0 = Float32(x_min - lsb)
        var phantom_x1 = phantom_x0 + Float32(advance)
        if end - start < 10:
            # An empty glyph (a space): only the phantom points vary.
            var px: List[Float32] = [phantom_x0, phantom_x1, Float32(0), Float32(0)]
            var py: List[Float32] = [Float32(0), Float32(0), Float32(0), Float32(0)]
            var none = List[Int]()
            self.apply_gvar(glyph, px, py, none, False)
            result.advance = px[1] - px[0]
            result.lsb = -px[0]
            return result^
        var contours = self.i16(start)
        if contours >= 0:
            self.read_simple(start, contours, result)
            var n = len(result.xs)
            if n > point_budget:
                point_budget = 0
                return GlyphOutline()
            point_budget -= n
            result.xs.append(phantom_x0)
            result.ys.append(0)
            result.xs.append(phantom_x1)
            result.ys.append(0)
            result.xs.append(0)
            result.ys.append(0)
            result.xs.append(0)
            result.ys.append(0)
            self.apply_gvar(glyph, result.xs, result.ys, result.ends, True)
            result.advance = result.xs[n + 1] - result.xs[n]
            var shift = result.xs[n]
            for index in range(n):
                result.xs[index] -= shift
            result.lsb = -shift
            result.xs.resize(n, 0)
            result.ys.resize(n, 0)
            return result^
        if depth >= MAX_COMPONENT_DEPTH:
            return result^
        # Composite: each component's offset is a point for gvar, then the phantoms.
        var at = start + 10
        var limit = min(end, len(self.data))
        var flags_list = List[Int]()
        var components = List[Int]()
        var dx = List[Float32]()
        var dy = List[Float32]()
        var matrices = List[Float32]()
        var use_metrics = -1
        while True:
            if at + 6 > limit or call_budget <= 0:
                call_budget = 0
                return GlyphOutline()
            call_budget -= 1
            var flags = self.u16(at)
            var component = self.u16(at + 2)
            at += 4
            var arg1: Int
            var arg2: Int
            if flags & 0x0001 != 0:
                arg1 = self.i16(at)
                arg2 = self.i16(at + 2)
                at += 4
            else:
                arg1 = self.u8(at)
                arg2 = self.u8(at + 1)
                if arg1 >= 128:
                    arg1 -= 256
                if arg2 >= 128:
                    arg2 -= 256
                at += 2
            var a: Float32 = 1
            var b: Float32 = 0
            var c: Float32 = 0
            var d: Float32 = 1
            if flags & 0x0008 != 0:
                a = self.f2dot14(at)
                d = a
                at += 2
            elif flags & 0x0040 != 0:
                a = self.f2dot14(at)
                d = self.f2dot14(at + 2)
                at += 4
            elif flags & 0x0080 != 0:
                a = self.f2dot14(at)
                b = self.f2dot14(at + 2)
                c = self.f2dot14(at + 4)
                d = self.f2dot14(at + 6)
                at += 8
            if at > limit:
                call_budget = 0
                return GlyphOutline()
            if flags & 0x0002 == 0:
                # Point matching: rare in UI faces; placed at the origin.
                arg1 = 0
                arg2 = 0
            if flags & 0x0200 != 0:
                use_metrics = len(components)
            flags_list.append(flags)
            components.append(component)
            dx.append(Float32(arg1))
            dy.append(Float32(arg2))
            matrices.append(a)
            matrices.append(b)
            matrices.append(c)
            matrices.append(d)
            if flags & 0x0020 == 0:
                break
        var count = len(components)
        dx.append(phantom_x0)
        dy.append(0)
        dx.append(phantom_x1)
        dy.append(0)
        dx.append(0)
        dy.append(0)
        dx.append(0)
        dy.append(0)
        var no_contours = List[Int]()
        self.apply_gvar(glyph, dx, dy, no_contours, False)
        var shift = dx[count]
        result.advance = dx[count + 1] - dx[count]
        result.lsb = -shift
        for index in range(count):
            if call_budget <= 0 or point_budget <= 0:
                return GlyphOutline()
            var part = self._outline_at(components[index], depth + 1, call_budget, point_budget)
            if call_budget <= 0 or point_budget <= 0:
                return GlyphOutline()
            if len(result.xs) + len(part.xs) > MAX_OUTLINE_POINTS:
                point_budget = 0
                return GlyphOutline()
            if index == use_metrics:
                result.advance = part.advance
            var a = matrices[index * 4]
            var b = matrices[index * 4 + 1]
            var c = matrices[index * 4 + 2]
            var d = matrices[index * 4 + 3]
            var base = len(result.xs)
            for p in range(len(part.xs)):
                var x = part.xs[p]
                var y = part.ys[p]
                result.xs.append(a * x + c * y + dx[index] - shift)
                result.ys.append(b * x + d * y + dy[index])
                result.on.append(part.on[p])
            for e in range(len(part.ends)):
                result.ends.append(part.ends[e] + base)
        return result^

    def read_simple(self, start: Int, contours: Int, mut result: GlyphOutline):
        var at = start + 10
        var prev_end = -1
        for _ in range(contours):
            if at + 2 > len(self.data):
                result.ends.clear()
                return
            var end_pt = self.u16(at)
            if end_pt < prev_end:
                result.ends.clear()
                return
            result.ends.append(end_pt)
            prev_end = end_pt
            at += 2
        var count = max(0, prev_end + 1)
        if at + 2 > len(self.data):
            result.ends.clear()
            return
        var instructions = self.u16(at)
        at += 2 + instructions
        var flags = List[Int]()
        while len(flags) < count:
            if at >= len(self.data):
                result.ends.clear()
                return
            var flag = self.u8(at)
            at += 1
            flags.append(flag)
            if flag & 0x08 != 0:
                if at >= len(self.data):
                    result.ends.clear()
                    return
                var repeat = self.u8(at)
                at += 1
                for _ in range(repeat):
                    if len(flags) < count:
                        flags.append(flag)
        var x = 0
        for index in range(count):
            var flag = flags[index]
            if flag & 0x02 != 0:
                var step = self.u8(at)
                at += 1
                x += step if flag & 0x10 != 0 else -step
            elif flag & 0x10 == 0:
                x += self.i16(at)
                at += 2
            result.xs.append(Float32(x))
            result.on.append(flag & 0x01 != 0)
        var y = 0
        for index in range(count):
            var flag = flags[index]
            if flag & 0x04 != 0:
                var step = self.u8(at)
                at += 1
                y += step if flag & 0x20 != 0 else -step
            elif flag & 0x20 == 0:
                y += self.i16(at)
                at += 2
            result.ys.append(Float32(y))

    def packed_points(self, mut at: Int, total: Int) -> List[Int]:
        """Packed point numbers; an empty list means every point."""
        var points = List[Int]()
        var count = self.u8(at)
        at += 1
        if count == 0:
            return points^
        if count & 0x80 != 0:
            count = ((count & 0x7F) << 8) | self.u8(at)
            at += 1
        var point = 0
        while len(points) < count:
            var control = self.u8(at)
            at += 1
            var run = (control & 0x7F) + 1
            for _ in range(run):
                if len(points) >= count:
                    break
                if control & 0x80 != 0:
                    point += self.u16(at)
                    at += 2
                else:
                    point += self.u8(at)
                    at += 1
                points.append(point)
        _ = total
        return points^

    def packed_deltas(self, mut at: Int, count: Int) -> List[Float32]:
        var deltas = List[Float32]()
        while len(deltas) < count:
            var control = self.u8(at)
            at += 1
            var run = (control & 0x3F) + 1
            for _ in range(run):
                if len(deltas) >= count:
                    break
                if control & 0x80 != 0:
                    deltas.append(0)
                elif control & 0x40 != 0:
                    deltas.append(Float32(self.i16(at)))
                    at += 2
                else:
                    var b = self.u8(at)
                    deltas.append(Float32(b - 256 if b >= 128 else b))
                    at += 1
        return deltas^

    def apply_gvar(self, glyph: Int, mut xs: List[Float32], mut ys: List[Float32], ends: List[Int], interpolate: Bool):
        """Add this instance's deltas to the glyph's points (the last four
        are the phantom points). `interpolate`: untouched points of simple
        glyphs follow their touched neighbours (IUP)."""
        if len(self.coords) == 0:
            return
        var gvar = self.table("gvar")
        var gvar_len = self.table_length("gvar")
        if gvar < 0 or gvar_len < 20 or gvar + gvar_len > len(self.data):
            return
        var gvar_end = gvar + gvar_len
        var axis_count = self.u16(gvar + 4)
        var shared_count = self.u16(gvar + 6)
        var shared_offset = gvar + self.u32(gvar + 8)
        var glyphs = self.u16(gvar + 12)
        var long_offsets = self.u16(gvar + 14) & 1 != 0
        var array = gvar + self.u32(gvar + 16)
        if glyph < 0 or glyph >= glyphs or axis_count != len(self.coords):
            return
        if long_offsets:
            if gvar + 20 + (glyph + 2) * 4 > gvar_end:
                return
        else:
            if gvar + 20 + (glyph + 2) * 2 > gvar_end:
                return
        var begin: Int
        var finish: Int
        if long_offsets:
            begin = self.u32(gvar + 20 + glyph * 4)
            finish = self.u32(gvar + 24 + glyph * 4)
        else:
            begin = self.u16(gvar + 20 + glyph * 2) * 2
            finish = self.u16(gvar + 22 + glyph * 2) * 2
        if finish <= begin:
            return
        var base = array + begin
        if base < gvar or base + 4 > gvar_end or array + finish > gvar_end:
            return
        if shared_count > 0 and (shared_offset < gvar or shared_offset + shared_count * axis_count * 2 > gvar_end):
            return
        var tuple_word = self.u16(base)
        var tuple_count = tuple_word & 0x0FFF
        var data = base + self.u16(base + 2)
        var header = base + 4
        if data < base or data > array + finish:
            return
        var total = len(xs)
        var shared_points = List[Int]()
        var have_shared = False
        if tuple_word & 0x8000 != 0:
            shared_points = self.packed_points(data, total)
            have_shared = True
        # Original positions for IUP: deltas interpolate against them.
        var original_x = xs.copy()
        var original_y = ys.copy()
        for _ in range(tuple_count):
            if header + 4 > gvar_end:
                return
            var size = self.u16(header)
            var index = self.u16(header + 2)
            header += 4
            var peaks = List[Float32]()
            if index & 0x8000 != 0:
                if header + axis_count * 2 > gvar_end:
                    return
                for axis in range(axis_count):
                    peaks.append(self.f2dot14(header + axis * 2))
                header += axis_count * 2
            else:
                var shared = index & 0x0FFF
                if shared >= shared_count:
                    return
                for axis in range(axis_count):
                    peaks.append(self.f2dot14(shared_offset + (shared * axis_count + axis) * 2))
            var starts = List[Float32]()
            var stops = List[Float32]()
            var intermediate = index & 0x4000 != 0
            if intermediate:
                if header + axis_count * 4 > gvar_end:
                    return
                for axis in range(axis_count):
                    starts.append(self.f2dot14(header + axis * 2))
                    stops.append(self.f2dot14(header + (axis_count + axis) * 2))
                header += axis_count * 4
            var next_data = data + size
            var scalar = self.region_scalar(peaks, starts, stops, intermediate)
            if scalar == 0:
                data = next_data
                continue
            var at = data
            var points: List[Int]
            if index & 0x2000 != 0:
                points = self.packed_points(at, total)
            elif have_shared:
                points = shared_points.copy()
            else:
                points = List[Int]()
            var all_points = len(points) == 0
            var count = total if all_points else len(points)
            var delta_x = self.packed_deltas(at, count)
            var delta_y = self.packed_deltas(at, count)
            data = next_data
            if all_points:
                for p in range(total):
                    xs[p] += delta_x[p] * scalar
                    ys[p] += delta_y[p] * scalar
                continue
            var touched = List[Bool](length=total, fill=False)
            var tx = List[Float32](length=total, fill=0)
            var ty = List[Float32](length=total, fill=0)
            for k in range(len(points)):
                var p = points[k]
                if p < total:
                    touched[p] = True
                    tx[p] += delta_x[k]
                    ty[p] += delta_y[k]
            if interpolate:
                interpolate_untouched(original_x, touched, tx, ends)
                interpolate_untouched(original_y, touched, ty, ends)
            for p in range(total):
                xs[p] += tx[p] * scalar
                ys[p] += ty[p] * scalar

    # ---- kerning & default GPOS cache (populated via canonical `find_gpos_lookups`) ----

    def _populate_default_gpos_caches(mut self):
        """Populates `kern_lookups`, `single_pos_lookups`, `mark_lookups`, and `mkmk_lookups`
        from the single canonical `find_gpos_lookups` walker (zero duplicate table parsing)."""
        self.kern_lookups = List[Int]()
        self.mark_lookups = List[Int]()
        self.mkmk_lookups = List[Int]()
        self.single_pos_lookups = List[Int]()
        var entries = self.find_gpos_lookups("DFLT", "")
        if len(entries) == 0:
            entries = self.find_gpos_lookups("latn", "")
        var tag_kern = tag_value("kern")
        var tag_dist = tag_value("dist")
        var tag_mark = tag_value("mark")
        var tag_abvm = tag_value("abvm")
        var tag_blwm = tag_value("blwm")
        var tag_mkmk = tag_value("mkmk")
        var seen_kern = Dict[Int, Bool]()
        var seen_single = Dict[Int, Bool]()
        var seen_mark = Dict[Int, Bool]()
        var seen_mkmk = Dict[Int, Bool]()
        for e in entries:
            var l_off = e[0]
            var ftag = e[1]
            var kind = self.u16(l_off)
            if ftag == tag_kern or ftag == tag_dist:
                if kind == 1 and l_off not in seen_single:
                    seen_single[l_off] = True
                    self.single_pos_lookups.append(l_off)
                if l_off not in seen_kern:
                    seen_kern[l_off] = True
                    self.kern_lookups.append(l_off)
            elif ftag == tag_mark or ftag == tag_abvm or ftag == tag_blwm:
                if l_off not in seen_mark:
                    seen_mark[l_off] = True
                    self.mark_lookups.append(l_off)
            elif ftag == tag_mkmk:
                if l_off not in seen_mkmk:
                    seen_mkmk[l_off] = True
                    self.mkmk_lookups.append(l_off)

    def coverage_index(self, coverage: Int, glyph: Int) -> Int:
        var format = self.u16(coverage)
        if format == 1:
            var count = self.u16(coverage + 2)
            var low = 0
            var high = count - 1
            while low <= high:
                var middle = (low + high) // 2
                var value = self.u16(coverage + 4 + middle * 2)
                if value < glyph:
                    low = middle + 1
                elif value > glyph:
                    high = middle - 1
                else:
                    return middle
            return -1
        if format == 2:
            var count = self.u16(coverage + 2)
            var low = 0
            var high = count - 1
            while low <= high:
                var middle = (low + high) // 2
                var record = coverage + 4 + middle * 6
                var first = self.u16(record)
                var last = self.u16(record + 2)
                if glyph < first:
                    high = middle - 1
                elif glyph > last:
                    low = middle + 1
                else:
                    return self.u16(record + 4) + glyph - first
            return -1
        return -1

    def class_of(self, table: Int, glyph: Int) -> Int:
        var format = self.u16(table)
        if format == 1:
            var first = self.u16(table + 2)
            var count = self.u16(table + 4)
            if glyph >= first and glyph < first + count:
                return self.u16(table + 6 + (glyph - first) * 2)
            return 0
        if format == 2:
            var count = self.u16(table + 2)
            var low = 0
            var high = count - 1
            while low <= high:
                var middle = (low + high) // 2
                var record = table + 4 + middle * 6
                if glyph < self.u16(record):
                    high = middle - 1
                elif glyph > self.u16(record + 2):
                    low = middle + 1
                else:
                    return self.u16(record + 4)
            return 0
        return 0

    def value_x_advance(self, record: Int, format: Int, subtable: Int) -> Float32:
        """XAdvance of a ValueRecord plus its variation delta, if any."""
        if format & 0x0004 == 0:
            return 0
        var at = record
        if format & 0x0001 != 0:
            at += 2
        if format & 0x0002 != 0:
            at += 2
        var value = Float32(self.i16(at))
        at += 2
        if format & 0x0008 != 0:
            at += 2
        if format & 0x0010 != 0:
            at += 2
        if format & 0x0020 != 0:
            at += 2
        if format & 0x0040 != 0:
            var device = self.u16(at)
            if device != 0 and len(self.coords) > 0:
                var table = subtable + device
                if self.u16(table + 4) == 0x8000:
                    value += self.item_delta(self.u16(table), self.u16(table + 2))
        return value

    def item_delta(self, outer: Int, inner: Int) -> Float32:
        """A delta from GDEF's item variation store at this instance."""
        var gdef = self.table("GDEF")
        var gdef_len = self.table_length("GDEF")
        if gdef < 0 or gdef_len < 18 or gdef + gdef_len > len(self.data):
            return 0
        var gdef_end = gdef + gdef_len
        if self.u16(gdef + 2) < 3:
            return 0
        var store_offset = self.u32(gdef + 14)
        if store_offset == 0 or store_offset > gdef_len - 8:
            return 0
        var store = gdef + store_offset
        var regions_rel = self.u32(store + 2)
        var data_count = self.u16(store + 6)
        if outer < 0 or outer >= data_count or store + 8 + (outer + 1) * 4 > gdef_end:
            return 0
        var regions = store + regions_rel
        if regions < store or regions + 4 > gdef_end:
            return 0
        var axis_count = self.u16(regions)
        var region_total = self.u16(regions + 2)
        if axis_count <= 0 or axis_count != len(self.coords):
            return 0
        var data_rel = self.u32(store + 8 + outer * 4)
        var data = store + data_rel
        if data < store or data + 6 > gdef_end:
            return 0
        var items = self.u16(data)
        var word_word = self.u16(data + 2)
        var long_words = word_word & 0x8000 != 0
        var word_count = word_word & 0x7FFF
        var region_count = self.u16(data + 4)
        if inner < 0 or inner >= items or word_count > region_count:
            return 0
        if data + 6 + region_count * 2 > gdef_end:
            return 0
        var word_size = 4 if long_words else 2
        var small_size = 2 if long_words else 1
        var row_size = word_count * word_size + (region_count - word_count) * small_size
        var row = data + 6 + region_count * 2 + inner * row_size
        if row < data or row + row_size > gdef_end:
            return 0
        var total: Float32 = 0
        var at = row
        for r in range(region_count):
            var delta: Int
            if r < word_count:
                delta = self.i32(at) if long_words else self.i16(at)
                at += word_size
            else:
                if long_words:
                    delta = self.i16(at)
                else:
                    var b = self.u8(at)
                    delta = b - 256 if b >= 128 else b
                at += small_size
            var region = self.u16(data + 6 + r * 2)
            if region >= region_total or regions + 4 + (region + 1) * axis_count * 6 > gdef_end:
                return 0
            var peaks = List[Float32](capacity=axis_count)
            var starts = List[Float32](capacity=axis_count)
            var stops = List[Float32](capacity=axis_count)
            for axis in range(axis_count):
                var axis_at = regions + 4 + (region * axis_count + axis) * 6
                starts.append(self.f2dot14(axis_at))
                peaks.append(self.f2dot14(axis_at + 2))
                stops.append(self.f2dot14(axis_at + 4))
            total += Float32(delta) * self.region_scalar(peaks, starts, stops, True)
        return total

    def pair_kern(self, subtable: Int, left: Int, right: Int) -> Tuple[Bool, Float32]:
        var format = self.u16(subtable)
        var covered = self.coverage_index(subtable + self.u16(subtable + 2), left)
        if covered < 0:
            return (False, Float32(0))
        var format1 = self.u16(subtable + 4)
        var format2 = self.u16(subtable + 6)
        var size1 = bit_count(format1) * 2
        var size2 = bit_count(format2) * 2
        if format == 1:
            var sets = self.u16(subtable + 8)
            if covered >= sets:
                return (False, Float32(0))
            var pair_set = subtable + self.u16(subtable + 10 + covered * 2)
            var count = self.u16(pair_set)
            var record_size = 2 + size1 + size2
            var low = 0
            var high = count - 1
            while low <= high:
                var middle = (low + high) // 2
                var record = pair_set + 2 + middle * record_size
                var second = self.u16(record)
                if second < right:
                    low = middle + 1
                elif second > right:
                    high = middle - 1
                else:
                    return (True, self.value_x_advance(record + 2, format1, subtable))
            return (False, Float32(0))
        if format == 2:
            var class1 = self.class_of(subtable + self.u16(subtable + 8), left)
            var class2 = self.class_of(subtable + self.u16(subtable + 10), right)
            var class1_count = self.u16(subtable + 12)
            var class2_count = self.u16(subtable + 14)
            if class1 >= class1_count or class2 >= class2_count:
                return (False, Float32(0))
            var record = subtable + 16 + (class1 * class2_count + class2) * (size1 + size2)
            return (True, self.value_x_advance(record, format1, subtable))
        return (False, Float32(0))

    def kerning(self, left: Int, right: Int) -> Float32:
        """Pair adjustment between two glyphs in font units (negative pulls
        them together): GPOS `kern` lookups summed in lookup order, the
        first subtable that covers the pair inside each; else `kern`."""
        var total: Float32 = 0
        var found = False
        var gpos = self.table("GPOS")
        var gpos_len = self.table_length("GPOS")
        var gpos_end = min(len(self.data), gpos + gpos_len) if (gpos >= 0 and gpos_len >= 10) else 0
        var budget = 65536
        for lookup in self.kern_lookups:
            if budget <= 0 or lookup < gpos or lookup + 6 > gpos_end:
                continue
            budget -= 1
            var kind = self.u16(lookup)
            var count = min(self.u16(lookup + 4), (gpos_end - lookup - 6) // 2)
            for index in range(count):
                if budget <= 0:
                    break
                budget -= 1
                var subtable = lookup + self.u16(lookup + 6 + index * 2)
                if subtable < gpos or subtable + 2 > gpos_end:
                    continue
                var sub_kind = kind
                if kind == 9:
                    if subtable + 8 > gpos_end or self.u16(subtable) != 1:
                        continue
                    sub_kind = self.u16(subtable + 2)
                    subtable = subtable + self.u32(subtable + 4)
                    if subtable < gpos or subtable + 2 > gpos_end:
                        continue
                if sub_kind != 2:
                    continue
                var hit = self.pair_kern(subtable, left, right)
                if hit[0]:
                    total += hit[1]
                    found = True
                    break
        if found or len(self.kern_lookups) > 0:
            return total
        return self.old_kern(left, right)

    def _read_anchor(self, anchor_off: Int, gpos: Int, gpos_end: Int) -> Tuple[Bool, Float32, Float32]:
        if anchor_off < gpos or anchor_off + 6 > gpos_end:
            return (False, Float32(0.0), Float32(0.0))
        var fmt = self.u16(anchor_off)
        if fmt < 1 or fmt > 3:
            return (False, Float32(0.0), Float32(0.0))
        var x = Float32(self.i16(anchor_off + 2))
        var y = Float32(self.i16(anchor_off + 4))
        if fmt == 3 and anchor_off + 10 <= gpos_end:
            var x_dev_rel = self.u16(anchor_off + 6)
            var y_dev_rel = self.u16(anchor_off + 8)
            if x_dev_rel != 0:
                var xd = anchor_off + x_dev_rel
                if xd >= gpos and xd + 6 <= gpos_end and self.u16(xd + 4) == 0x8000:
                    x += self.item_delta(self.u16(xd), self.u16(xd + 2))
            if y_dev_rel != 0:
                var yd = anchor_off + y_dev_rel
                if yd >= gpos and yd + 6 <= gpos_end and self.u16(yd + 4) == 0x8000:
                    y += self.item_delta(self.u16(yd), self.u16(yd + 2))
        return (True, x, y)

    def mark_base_offset(self, base_gid: Int, mark_gid: Int) -> Tuple[Bool, Float32, Float32]:
        """Evaluates OpenType GPOS Mark-to-Base (`LookupType 4`, Format 1) anchor offset `(dx, dy)` in font units."""
        if len(self.mark_lookups) == 0:
            return (False, Float32(0.0), Float32(0.0))
        var gpos = self.table("GPOS")
        var gpos_len = self.table_length("GPOS")
        if gpos < 0 or gpos_len < 10 or gpos + gpos_len > len(self.data):
            return (False, Float32(0.0), Float32(0.0))
        var gpos_end = min(len(self.data), gpos + gpos_len)
        var budget = 16384
        for lookup in self.mark_lookups:
            if budget <= 0 or lookup < gpos or lookup + 6 > gpos_end:
                continue
            budget -= 1
            var kind = self.u16(lookup)
            var count = min(self.u16(lookup + 4), (gpos_end - lookup - 6) // 2)
            for index in range(count):
                if budget <= 0:
                    break
                budget -= 1
                var subtable = lookup + self.u16(lookup + 6 + index * 2)
                if subtable < gpos or subtable + 12 > gpos_end:
                    continue
                var sub_kind = kind
                if kind == 9:
                    if subtable + 8 > gpos_end or self.u16(subtable) != 1:
                        continue
                    sub_kind = self.u16(subtable + 2)
                    subtable = subtable + self.u32(subtable + 4)
                    if subtable < gpos or subtable + 12 > gpos_end:
                        continue
                if sub_kind != 4 or self.u16(subtable) != 1:
                    continue
                var mark_cov = subtable + self.u16(subtable + 2)
                var base_cov = subtable + self.u16(subtable + 4)
                var class_count = self.u16(subtable + 6)
                var mark_arr = subtable + self.u16(subtable + 8)
                var base_arr = subtable + self.u16(subtable + 10)
                if class_count == 0 or mark_cov >= gpos_end or base_cov >= gpos_end or mark_arr + 2 > gpos_end or base_arr + 2 > gpos_end:
                    continue
                var mark_idx = self.coverage_index(mark_cov, mark_gid)
                if mark_idx < 0:
                    continue
                var base_idx = self.coverage_index(base_cov, base_gid)
                if base_idx < 0:
                    continue
                var mark_count = self.u16(mark_arr)
                var base_count = self.u16(base_arr)
                if mark_idx >= mark_count or base_idx >= base_count:
                    continue
                var mrec = mark_arr + 2 + mark_idx * 4
                if mrec + 4 > gpos_end:
                    continue
                var mark_class = self.u16(mrec)
                var mark_anchor_rel = self.u16(mrec + 2)
                if mark_class >= class_count or mark_anchor_rel == 0:
                    continue
                var brec = base_arr + 2 + (base_idx * class_count + mark_class) * 2
                if brec + 2 > gpos_end:
                    continue
                var base_anchor_rel = self.u16(brec)
                if base_anchor_rel == 0:
                    continue
                var ma = self._read_anchor(mark_arr + mark_anchor_rel, gpos, gpos_end)
                var ba = self._read_anchor(base_arr + base_anchor_rel, gpos, gpos_end)
                if ma[0] and ba[0]:
                    return (True, ba[1] - ma[1], ba[2] - ma[2])
        return (False, Float32(0.0), Float32(0.0))

    def _read_value_record_xy_adv(
        self,
        record: Int,
        value_format: Int,
        subtable_off: Int = 0,
        gpos_end: Int = 0,
    ) -> Tuple[Float32, Float32, Float32]:
        """Reads `(x_placement, y_placement, x_advance)` from a GPOS ValueRecord,
        applying variable-font `GDEF` `ItemVariationStore` `item_delta` when Device/VariationIndex
        offsets (`0x10`, `0x20`, `0x40`) carry `deltaFormat == 0x8000`."""
        var at = record
        var xp = Float32(0.0)
        var yp = Float32(0.0)
        var xa = Float32(0.0)
        if (value_format & 1) != 0:
            xp = Float32(self.i16(at))
            at += 2
        if (value_format & 2) != 0:
            yp = Float32(self.i16(at))
            at += 2
        if (value_format & 4) != 0:
            xa = Float32(self.i16(at))
            at += 2
        if (value_format & 8) != 0:
            at += 2  # yAdvance
        var end_lim = gpos_end if gpos_end > 0 else len(self.data)
        if (value_format & 16) != 0:
            var dev_rel = self.u16(at)
            at += 2
            if subtable_off > 0 and dev_rel != 0:
                var dt = subtable_off + dev_rel
                if dt + 6 <= end_lim and self.u16(dt + 4) == 0x8000:
                    xp += self.item_delta(self.u16(dt), self.u16(dt + 2))
        if (value_format & 32) != 0:
            var dev_rel = self.u16(at)
            at += 2
            if subtable_off > 0 and dev_rel != 0:
                var dt = subtable_off + dev_rel
                if dt + 6 <= end_lim and self.u16(dt + 4) == 0x8000:
                    yp += self.item_delta(self.u16(dt), self.u16(dt + 2))
        if (value_format & 64) != 0:
            var dev_rel = self.u16(at)
            at += 2
            if subtable_off > 0 and dev_rel != 0:
                var dt = subtable_off + dev_rel
                if dt + 6 <= end_lim and self.u16(dt + 4) == 0x8000:
                    xa += self.item_delta(self.u16(dt), self.u16(dt + 2))
        return (xp, yp, xa)

    def single_pos_offset(self, gid: Int) -> Tuple[Bool, Float32, Float32, Float32]:
        """Evaluates OpenType GPOS SinglePos (`LookupType 1`, Formats 1 & 2): `(hit, x_off, y_off, x_adv)`."""
        if len(self.single_pos_lookups) == 0:
            return (False, Float32(0.0), Float32(0.0), Float32(0.0))
        var gpos = self.table("GPOS")
        var gpos_len = self.table_length("GPOS")
        if gpos < 0 or gpos_len < 10 or gpos + gpos_len > len(self.data):
            return (False, Float32(0.0), Float32(0.0), Float32(0.0))
        var gpos_end = min(len(self.data), gpos + gpos_len)
        var found = False
        var tx = Float32(0.0)
        var ty = Float32(0.0)
        var ta = Float32(0.0)
        for lookup in self.single_pos_lookups:
            if lookup < gpos or lookup + 6 > gpos_end:
                continue
            var kind = self.u16(lookup)
            var count = min(self.u16(lookup + 4), (gpos_end - lookup - 6) // 2)
            for index in range(count):
                var subtable = lookup + self.u16(lookup + 6 + index * 2)
                if subtable < gpos or subtable + 6 > gpos_end:
                    continue
                var sub_kind = kind
                if kind == 9:
                    if subtable + 8 > gpos_end or self.u16(subtable) != 1:
                        continue
                    sub_kind = self.u16(subtable + 2)
                    subtable = subtable + self.u32(subtable + 4)
                    if subtable < gpos or subtable + 6 > gpos_end:
                        continue
                if sub_kind != 1:
                    continue
                var fmt = self.u16(subtable)
                var cov = subtable + self.u16(subtable + 2)
                var vfmt = self.u16(subtable + 4)
                var cov_idx = self.coverage_index(cov, gid)
                if cov_idx < 0:
                    continue
                if fmt == 1:
                    var v = self._read_value_record_xy_adv(subtable + 6, vfmt)
                    tx += v[0]; ty += v[1]; ta += v[2]
                    found = True
                    break
                elif fmt == 2 and subtable + 8 <= gpos_end:
                    var vcnt = self.u16(subtable + 6)
                    if cov_idx < vcnt:
                        var rec_bits = 0
                        for b in range(8):
                            if (vfmt & (1 << b)) != 0:
                                rec_bits += 1
                        var rec_sz = rec_bits * 2
                        var v = self._read_value_record_xy_adv(subtable + 8 + cov_idx * rec_sz, vfmt)
                        tx += v[0]; ty += v[1]; ta += v[2]
                        found = True
                        break
        return (found, tx, ty, ta)

    def mark_mark_offset(self, base_mark_gid: Int, mark_gid: Int) -> Tuple[Bool, Float32, Float32]:
        """Evaluates OpenType GPOS Mark-to-Mark (`LookupType 6`, Format 1) anchor offset `(dx, dy)`."""
        if len(self.mkmk_lookups) == 0:
            return (False, Float32(0.0), Float32(0.0))
        var gpos = self.table("GPOS")
        var gpos_len = self.table_length("GPOS")
        if gpos < 0 or gpos_len < 10 or gpos + gpos_len > len(self.data):
            return (False, Float32(0.0), Float32(0.0))
        var gpos_end = min(len(self.data), gpos + gpos_len)
        for lookup in self.mkmk_lookups:
            if lookup < gpos or lookup + 6 > gpos_end:
                continue
            var kind = self.u16(lookup)
            var count = min(self.u16(lookup + 4), (gpos_end - lookup - 6) // 2)
            for index in range(count):
                var subtable = lookup + self.u16(lookup + 6 + index * 2)
                if subtable < gpos or subtable + 12 > gpos_end:
                    continue
                var sub_kind = kind
                if kind == 9:
                    if subtable + 8 > gpos_end or self.u16(subtable) != 1:
                        continue
                    sub_kind = self.u16(subtable + 2)
                    subtable = subtable + self.u32(subtable + 4)
                    if subtable < gpos or subtable + 12 > gpos_end:
                        continue
                if sub_kind != 6 or self.u16(subtable) != 1:
                    continue
                var mark1_cov = subtable + self.u16(subtable + 2)
                var mark2_cov = subtable + self.u16(subtable + 4)
                var class_count = self.u16(subtable + 6)
                var mark1_arr = subtable + self.u16(subtable + 8)
                var mark2_arr = subtable + self.u16(subtable + 10)
                if class_count == 0 or mark1_cov >= gpos_end or mark2_cov >= gpos_end or mark1_arr + 2 > gpos_end or mark2_arr + 2 > gpos_end:
                    continue
                var m1_idx = self.coverage_index(mark1_cov, mark_gid)
                if m1_idx < 0:
                    continue
                var m2_idx = self.coverage_index(mark2_cov, base_mark_gid)
                if m2_idx < 0:
                    continue
                var m1_cnt = self.u16(mark1_arr)
                var m2_cnt = self.u16(mark2_arr)
                if m1_idx >= m1_cnt or m2_idx >= m2_cnt:
                    continue
                var mrec = mark1_arr + 2 + m1_idx * 4
                if mrec + 4 > gpos_end:
                    continue
                var mclass = self.u16(mrec)
                var m1_anchor_rel = self.u16(mrec + 2)
                if mclass >= class_count or m1_anchor_rel == 0:
                    continue
                var m2rec = mark2_arr + 2 + (m2_idx * class_count + mclass) * 2
                if m2rec + 2 > gpos_end:
                    continue
                var m2_anchor_rel = self.u16(m2rec)
                if m2_anchor_rel == 0:
                    continue
                var ma1 = self._read_anchor(mark1_arr + m1_anchor_rel, gpos, gpos_end)
                var ma2 = self._read_anchor(mark2_arr + m2_anchor_rel, gpos, gpos_end)
                if ma1[0] and ma2[0]:
                    return (True, ma2[1] - ma1[1], ma2[2] - ma1[2])
        return (False, Float32(0.0), Float32(0.0))

    def old_kern(self, left: Int, right: Int) -> Float32:
        var kern = self.table("kern")
        var kern_len = self.table_length("kern")
        if kern < 0 or kern_len < 4 or kern + kern_len > len(self.data) or self.u16(kern) != 0:
            return 0
        var kern_end = kern + kern_len
        var tables = self.u16(kern + 2)
        var at = kern + 4
        var total: Float32 = 0
        for _ in range(tables):
            if at + 6 > kern_end:
                break
            var length = self.u16(at + 2)
            if length < 6 or at + length > kern_end:
                break
            var coverage = self.u16(at + 4)
            if coverage >> 8 == 0 and coverage & 1 != 0 and at + 14 <= kern_end:
                var pairs = min(self.u16(at + 6), (kern_end - at - 14) // 6)
                var key = (left << 16) | right
                var low = 0
                var high = pairs - 1
                while low <= high:
                    var middle = (low + high) // 2
                    var record = at + 14 + middle * 6
                    var value = self.u32(record)
                    if value < key:
                        low = middle + 1
                    elif value > key:
                        high = middle - 1
                    else:
                        total += Float32(self.i16(record + 4))
                        break
            at += length
        return total

    # ---- GDEF glyph classification & lookup filtering ----

    def gdef_glyph_class(self, glyph: Int) -> Int:
        if self.gdef_offset < 0:
            return 0
        var off = self.u16(self.gdef_offset + 4)
        if off == 0:
            return 0
        return self.class_of(self.gdef_offset + off, glyph)

    def gdef_mark_attach_class(self, glyph: Int) -> Int:
        if self.gdef_offset < 0:
            return 0
        var off = self.u16(self.gdef_offset + 10)
        if off == 0:
            return 0
        return self.class_of(self.gdef_offset + off, glyph)

    def gdef_mark_glyph_set_contains(self, set_index: Int, glyph: Int) -> Bool:
        if self.gdef_offset < 0 or self.u16(self.gdef_offset + 2) < 2:
            return False
        var mgs_off = self.u16(self.gdef_offset + 12)
        if mgs_off == 0:
            return False
        var mgs = self.gdef_offset + mgs_off
        var count = self.u16(mgs + 2)
        if set_index < 0 or set_index >= count:
            return False
        var cov_off = self.u32(mgs + 4 + set_index * 4)
        if cov_off == 0:
            return False
        return self.coverage_index(mgs + cov_off, glyph) >= 0

    def should_ignore_glyph(self, glyph: Int, lookup_flag: Int, mark_filtering_set: Int = -1) -> Bool:
        if (lookup_flag & (LOOKUP_FLAG_IGNORE_BASE | LOOKUP_FLAG_IGNORE_LIGATURES | LOOKUP_FLAG_IGNORE_MARKS | LOOKUP_FLAG_USE_MARK_FILTERING_SET | LOOKUP_FLAG_MARK_ATTACHMENT_MASK)) == 0:
            return False
        var cls = self.gdef_glyph_class(glyph)
        if (lookup_flag & LOOKUP_FLAG_IGNORE_BASE) != 0 and cls == GDEF_CLASS_BASE:
            return True
        if (lookup_flag & LOOKUP_FLAG_IGNORE_LIGATURES) != 0 and cls == GDEF_CLASS_LIGATURE:
            return True
        if (lookup_flag & LOOKUP_FLAG_IGNORE_MARKS) != 0 and cls == GDEF_CLASS_MARK:
            return True
        if cls == GDEF_CLASS_MARK:
            if (lookup_flag & LOOKUP_FLAG_USE_MARK_FILTERING_SET) != 0 and mark_filtering_set >= 0:
                if not self.gdef_mark_glyph_set_contains(mark_filtering_set, glyph):
                    return True
            var mtype = (lookup_flag & LOOKUP_FLAG_MARK_ATTACHMENT_MASK) >> 8
            if mtype != 0 and self.gdef_mark_attach_class(glyph) != mtype:
                return True
        return False

    # ---- GSUB ----

    def has_gsub(self) -> Bool:
        return self.gsub_offset >= 0

    @staticmethod
    def _gsub_feature_mask(tag_val: Int) -> UInt32:
        if tag_val == tag_value("locl"):
            return FEAT_LOCL
        if tag_val == tag_value("ccmp"):
            return FEAT_CCMP
        if tag_val == tag_value("isol"):
            return FEAT_ISOL
        if tag_val == tag_value("init"):
            return FEAT_INIT
        if tag_val == tag_value("medi"):
            return FEAT_MEDI
        if tag_val == tag_value("fina"):
            return FEAT_FINA
        if tag_val == tag_value("rlig"):
            return FEAT_RLIG
        if tag_val == tag_value("liga"):
            return FEAT_LIGA
        if tag_val == tag_value("clig"):
            return FEAT_CLIG
        if tag_val == tag_value("calt"):
            return FEAT_CALT
        if tag_val == tag_value("nukt"):
            return FEAT_NUKT
        if tag_val == tag_value("akhn"):
            return FEAT_AKHN
        if tag_val == tag_value("rphf"):
            return FEAT_RPHF
        if tag_val == tag_value("rkrf"):
            return FEAT_RKRF
        if tag_val == tag_value("pref"):
            return FEAT_PREF
        if tag_val == tag_value("blwf"):
            return FEAT_BLWF
        if tag_val == tag_value("abvf"):
            return FEAT_ABVF
        if tag_val == tag_value("half"):
            return FEAT_HALF
        if tag_val == tag_value("pstf"):
            return FEAT_PSTF
        if tag_val == tag_value("vatu"):
            return FEAT_VATU
        if tag_val == tag_value("cjct"):
            return FEAT_CJCT
        if tag_val == tag_value("pres"):
            return FEAT_PRES
        if tag_val == tag_value("abvs"):
            return FEAT_ABVS
        if tag_val == tag_value("blws"):
            return FEAT_BLWS
        if tag_val == tag_value("psts"):
            return FEAT_PSTS
        if tag_val == tag_value("haln"):
            return FEAT_HALN
        return 0

    def _find_table_script(self, table_end: Int, script_list: Int, wanted_tag: Int) -> Int:
        if script_list < 0 or script_list + 2 > table_end:
            return -1
        var count = min(self.u16(script_list), (table_end - script_list - 2) // 6)
        for i in range(count):
            var rec = script_list + 2 + i * 6
            if self.u32(rec) == wanted_tag:
                return script_list + self.u16(rec + 4)
        return -1

    def _resolve_script_offset(self, table_end: Int, script_list: Int, script_tag: String) -> Int:
        """Resolves OpenType ScriptList entry with Indic/SEA v2->v1 tag fallback and DFLT/latn fallback."""
        var v2_tag = String("")
        if script_tag == "deva":
            v2_tag = "dev2"
        elif script_tag == "beng":
            v2_tag = "bng2"
        elif script_tag == "taml":
            v2_tag = "tml2"
        elif script_tag == "mymr":
            v2_tag = "mym2"
        var off = -1
        if v2_tag.byte_length() == 4:
            off = self._find_table_script(table_end, script_list, tag_value(v2_tag))
        if off < 0:
            off = self._find_table_script(table_end, script_list, tag_value(script_tag))
        if off < 0:
            off = self._find_table_script(table_end, script_list, tag_value("DFLT"))
        if off < 0 and (script_tag == "latn" or script_tag == "DFLT"):
            off = self._find_table_script(table_end, script_list, tag_value("latn"))
        return off

    def _find_gsub_script(self, script_list: Int, wanted_tag: Int) -> Int:
        var gsub_len = self.table_length("GSUB")
        var gsub_end = self.gsub_offset + gsub_len
        return self._find_table_script(gsub_end, script_list, wanted_tag)

    def find_gpos_lookups(self, script_tag: String, lang_tag: String = "") -> List[Tuple[Int, Int]]:
        """Resolves GPOS `(lookup_offset, feature_tag)` entries scoped by `ScriptList` and `LangSys`."""
        var out = List[Tuple[Int, Int]]()
        var gpos = self.table("GPOS")
        var gpos_len = self.table_length("GPOS")
        if gpos < 0 or gpos_len < 10 or gpos + gpos_len > len(self.data):
            return out^
        var gpos_end = gpos + gpos_len
        var script_list = gpos + self.u16(gpos + 4)
        var feature_list = gpos + self.u16(gpos + 6)
        var lookup_list = gpos + self.u16(gpos + 8)
        if script_list + 2 > gpos_end or feature_list + 2 > gpos_end or lookup_list + 2 > gpos_end:
            return out^
        var feat_count = min(self.u16(feature_list), (gpos_end - feature_list - 2) // 6)
        var lookup_count = min(self.u16(lookup_list), (gpos_end - lookup_list - 2) // 2)
        var f_indices = List[Int]()
        var script_off = self._resolve_script_offset(gpos_end, script_list, script_tag)
        if script_off >= 0 and script_off + 4 <= gpos_end:
            var lang_off = -1
            var lang_count = min(self.u16(script_off + 2), (gpos_end - script_off - 4) // 6)
            if lang_tag.byte_length() == 4:
                var want_lang = tag_value(lang_tag)
                for i in range(lang_count):
                    var lrec = script_off + 4 + i * 6
                    if self.u32(lrec) == want_lang:
                        lang_off = script_off + self.u16(lrec + 4)
                        break
            if lang_off < 0:
                var def_off = self.u16(script_off)
                if def_off != 0:
                    lang_off = script_off + def_off
                elif lang_count > 0:
                    lang_off = script_off + self.u16(script_off + 4 + 4)
            if lang_off >= 0 and lang_off + 6 <= gpos_end:
                var req_idx = self.u16(lang_off + 2)
                if req_idx != 0xFFFF and req_idx < feat_count:
                    f_indices.append(req_idx)
                var lang_fc = min(self.u16(lang_off + 4), (gpos_end - lang_off - 6) // 2)
                for i in range(lang_fc):
                    var fi = self.u16(lang_off + 6 + i * 2)
                    if fi < feat_count:
                        f_indices.append(fi)
        elif self.u16(script_list) == 0:
            # Minimal GPOS tables with an empty ScriptList still expose FeatureList records directly.
            for fi in range(feat_count):
                f_indices.append(fi)
        if len(f_indices) == 0:
            return out^
        var seen = Dict[Int, Int]()
        var lookup_ids = List[Int]()
        for fi in f_indices:
            var frec = feature_list + 2 + fi * 6
            var ftag = self.u32(frec)
            var ftab = feature_list + self.u16(frec + 4)
            if ftab + 4 > gpos_end:
                continue
            var lcnt = min(self.u16(ftab + 2), (gpos_end - ftab - 4) // 2)
            for k in range(lcnt):
                var li = self.u16(ftab + 4 + k * 2)
                if li < lookup_count and li not in seen:
                    seen[li] = ftag
                    lookup_ids.append(li)
        sort_ints(lookup_ids)
        for li in lookup_ids:
            var l_off = lookup_list + self.u16(lookup_list + 2 + li * 2)
            if l_off >= gpos and l_off + 6 <= gpos_end:
                var ft_opt = seen.get(li)
                out.append((l_off, ft_opt.value() if ft_opt else 0))
        return out^

    def _value_record_byte_size(self, value_format: Int) -> Int:
        var cnt = 0
        for b in range(8):
            if (value_format & (1 << b)) != 0:
                cnt += 1
        return cnt * 2

    def _gpos_next_non_ignored(
        self, gids: List[Int], start_idx: Int, lookup_flag: Int, mfs: Int
    ) -> Int:
        var j = start_idx
        while j < len(gids):
            if not self.should_ignore_glyph(gids[j], lookup_flag, mfs):
                return j
            j += 1
        return -1

    def _gpos_prev_non_ignored(
        self, gids: List[Int], start_idx: Int, lookup_flag: Int, mfs: Int
    ) -> Int:
        var j = start_idx
        while j >= 0:
            if not self.should_ignore_glyph(gids[j], lookup_flag, mfs):
                return j
            j -= 1
        return -1

    def _apply_gpos_lookup_at(
        self,
        lookup: Int,
        gpos: Int,
        gpos_end: Int,
        lookup_list: Int,
        lookup_count: Int,
        gids: List[Int],
        mut x_adv: List[Float32],
        mut x_off: List[Float32],
        mut y_off: List[Float32],
        pos_start: Int,
        pos_end: Int,
        depth: Int,
        rtl: Bool = False,
    ):
        if depth > 4 or lookup < gpos or lookup + 6 > gpos_end:
            return
        var kind = self.u16(lookup)
        var lookup_flag = self.u16(lookup + 2)
        var is_rtl_marks = rtl or ((lookup_flag & LOOKUP_FLAG_RIGHT_TO_LEFT) != 0)
        var count = min(self.u16(lookup + 4), (gpos_end - lookup - 6) // 2)
        var mfs = -1
        if (lookup_flag & LOOKUP_FLAG_USE_MARK_FILTERING_SET) != 0:
            var mfs_off = lookup + 6 + count * 2
            if mfs_off + 2 <= gpos_end:
                mfs = self.u16(mfs_off)
        var n = len(gids)
        var lo = max(0, pos_start)
        var hi = min(n, pos_end)
        for i in range(lo, hi):
            var gid = gids[i]
            if self.should_ignore_glyph(gid, lookup_flag, mfs):
                continue
            for si in range(count):
                var sub = lookup + self.u16(lookup + 6 + si * 2)
                if sub < gpos or sub + 6 > gpos_end:
                    continue
                var sub_kind = kind
                if kind == 9:
                    if sub + 8 > gpos_end or self.u16(sub) != 1:
                        continue
                    sub_kind = self.u16(sub + 2)
                    sub = sub + self.u32(sub + 4)
                    if sub < gpos or sub + 6 > gpos_end:
                        continue

                if sub_kind == 1:
                    # SinglePos (Formats 1 & 2)
                    var fmt = self.u16(sub)
                    var cov = sub + self.u16(sub + 2)
                    var vfmt = self.u16(sub + 4)
                    var cidx = self.coverage_index(cov, gid)
                    if cidx < 0:
                        continue
                    if fmt == 1:
                        var v = self._read_value_record_xy_adv(sub + 6, vfmt, sub, gpos_end)
                        x_off[i] += v[0]
                        y_off[i] += v[1]
                        x_adv[i] += v[2]
                        break
                    elif fmt == 2 and sub + 8 <= gpos_end:
                        var vcnt = self.u16(sub + 6)
                        if cidx < vcnt:
                            var rsz = self._value_record_byte_size(vfmt)
                            var rec_off = sub + 8 + cidx * rsz
                            if rec_off + rsz <= gpos_end:
                                var v = self._read_value_record_xy_adv(rec_off, vfmt, sub, gpos_end)
                                x_off[i] += v[0]
                                y_off[i] += v[1]
                                x_adv[i] += v[2]
                                break

                elif sub_kind == 2:
                    # PairPos (Formats 1 & 2) with GDEF mark-skipping
                    var j = self._gpos_next_non_ignored(gids, i + 1, lookup_flag, mfs)
                    if j < 0:
                        continue
                    var right = gids[j]
                    var fmt = self.u16(sub)
                    var cov = sub + self.u16(sub + 2)
                    var cidx = self.coverage_index(cov, gid)
                    if cidx < 0 or sub + 10 > gpos_end:
                        continue
                    var vf1 = self.u16(sub + 4)
                    var vf2 = self.u16(sub + 6)
                    var sz1 = self._value_record_byte_size(vf1)
                    var sz2 = self._value_record_byte_size(vf2)
                    var hit = False
                    if fmt == 1:
                        var psc = self.u16(sub + 8)
                        if cidx < psc and sub + 10 + cidx * 2 + 2 <= gpos_end:
                            var pset = sub + self.u16(sub + 10 + cidx * 2)
                            if pset >= gpos and pset + 2 <= gpos_end:
                                var pvc = self.u16(pset)
                                var stride = 2 + sz1 + sz2
                                for pi in range(pvc):
                                    var rec = pset + 2 + pi * stride
                                    if rec + stride > gpos_end:
                                        break
                                    if self.u16(rec) == right:
                                        if sz1 > 0:
                                            var v1 = self._read_value_record_xy_adv(rec + 2, vf1, sub, gpos_end)
                                            x_off[i] += v1[0]; y_off[i] += v1[1]; x_adv[i] += v1[2]
                                        if sz2 > 0:
                                            var v2 = self._read_value_record_xy_adv(rec + 2 + sz1, vf2, sub, gpos_end)
                                            x_off[j] += v2[0]; y_off[j] += v2[1]; x_adv[j] += v2[2]
                                        hit = True
                                        break
                    elif fmt == 2 and sub + 16 <= gpos_end:
                        var cdef1 = sub + self.u16(sub + 8)
                        var cdef2 = sub + self.u16(sub + 10)
                        var cc1 = self.u16(sub + 12)
                        var cc2 = self.u16(sub + 14)
                        var cl1 = self.class_of(cdef1, gid)
                        var cl2 = self.class_of(cdef2, right)
                        if cl1 < cc1 and cl2 < cc2:
                            var rec = sub + 16 + (cl1 * cc2 + cl2) * (sz1 + sz2)
                            if rec + sz1 + sz2 <= gpos_end:
                                if sz1 > 0:
                                    var v1 = self._read_value_record_xy_adv(rec, vf1, sub, gpos_end)
                                    x_off[i] += v1[0]; y_off[i] += v1[1]; x_adv[i] += v1[2]
                                if sz2 > 0:
                                    var v2 = self._read_value_record_xy_adv(rec + sz1, vf2, sub, gpos_end)
                                    x_off[j] += v2[0]; y_off[j] += v2[1]; x_adv[j] += v2[2]
                                hit = True
                    if hit:
                        break

                elif sub_kind == 3:
                    # CursivePos (LookupType 3, Format 1): honor LOOKUP_FLAG_RIGHT_TO_LEFT (0x0001)
                    if self.u16(sub) != 1 or sub + 6 > gpos_end:
                        continue
                    var j = self._gpos_next_non_ignored(gids, i + 1, lookup_flag, mfs)
                    if j < 0:
                        continue
                    var cov = sub + self.u16(sub + 2)
                    var ecnt = self.u16(sub + 4)
                    var idx_i = self.coverage_index(cov, gid)
                    var idx_j = self.coverage_index(cov, gids[j])
                    if idx_i < 0 or idx_j < 0 or idx_i >= ecnt or idx_j >= ecnt:
                        continue
                    var rec_i = sub + 6 + idx_i * 4
                    var rec_j = sub + 6 + idx_j * 4
                    if rec_i + 4 > gpos_end or rec_j + 4 > gpos_end:
                        continue
                    var exit_rel = self.u16(rec_i + 2)
                    var entry_rel = self.u16(rec_j)
                    if exit_rel == 0 or entry_rel == 0:
                        continue
                    var ex = self._read_anchor(sub + exit_rel, gpos, gpos_end)
                    var en = self._read_anchor(sub + entry_rel, gpos, gpos_end)
                    if ex[0] and en[0]:
                        if (lookup_flag & LOOKUP_FLAG_RIGHT_TO_LEFT) != 0:
                            # RTL cursive attachment: glyph i's exit aligns to glyph j's entry
                            y_off[i] += (y_off[j] + en[2]) - ex[2]
                            x_adv[i] = x_adv[i] - ex[1]
                            x_adv[j] = en[1]
                        else:
                            # LTR cursive attachment: glyph j's entry aligns to glyph i's exit
                            y_off[j] += (y_off[i] + ex[2]) - en[2]
                            x_adv[i] = ex[1] - en[1]
                        break

                elif sub_kind == 4:
                    # MarkBasePos (LookupType 4, Format 1): v11-E `#098` RTL visual-order compensation
                    if self.u16(sub) != 1 or sub + 12 > gpos_end:
                        continue
                    var mark_cov = sub + self.u16(sub + 2)
                    var base_cov = sub + self.u16(sub + 4)
                    var cc = self.u16(sub + 6)
                    var mark_arr = sub + self.u16(sub + 8)
                    var base_arr = sub + self.u16(sub + 10)
                    var midx = self.coverage_index(mark_cov, gid)
                    if midx < 0 or cc == 0 or mark_arr + 2 > gpos_end or base_arr + 2 > gpos_end:
                        continue
                    # Find preceding base glyph (skip intervening marks and LookupFlag-ignored glyphs)
                    var bi = i - 1
                    var sum_adv = Float32(0.0)
                    while bi >= 0:
                        var cls_b = self.gdef_glyph_class(gids[bi])
                        if cls_b == GDEF_CLASS_MARK or self.should_ignore_glyph(gids[bi], lookup_flag, mfs):
                            sum_adv += x_adv[bi]
                            bi -= 1
                            continue
                        break
                    if bi < 0:
                        continue
                    var bidx = self.coverage_index(base_cov, gids[bi])
                    if bidx < 0:
                        continue
                    if midx >= self.u16(mark_arr) or bidx >= self.u16(base_arr):
                        continue
                    var mrec = mark_arr + 2 + midx * 4
                    if mrec + 4 > gpos_end:
                        continue
                    var mcls = self.u16(mrec)
                    var ma_rel = self.u16(mrec + 2)
                    if mcls >= cc or ma_rel == 0:
                        continue
                    var brec = base_arr + 2 + (bidx * cc + mcls) * 2
                    if brec + 2 > gpos_end:
                        continue
                    var ba_rel = self.u16(brec)
                    if ba_rel == 0:
                        continue
                    var ma = self._read_anchor(mark_arr + ma_rel, gpos, gpos_end)
                    var ba = self._read_anchor(base_arr + ba_rel, gpos, gpos_end)
                    if ma[0] and ba[0]:
                        if is_rtl_marks:
                            # Visual RTL reversal places mark before base: strip LTR `-x_adv[bi]` shift
                            x_off[i] = x_off[bi] + (ba[1] - ma[1]) + sum_adv
                        else:
                            x_off[i] = x_off[bi] + (ba[1] - ma[1]) - x_adv[bi] - sum_adv
                        y_off[i] = y_off[bi] + (ba[2] - ma[2])
                        x_adv[i] = Float32(0.0)
                        break

                elif sub_kind == 5:
                    # MarkLigPos (LookupType 5, Format 1): v11-E `#098` RTL visual-order compensation
                    if self.u16(sub) != 1 or sub + 12 > gpos_end:
                        continue
                    var mark_cov = sub + self.u16(sub + 2)
                    var lig_cov = sub + self.u16(sub + 4)
                    var cc = self.u16(sub + 6)
                    var mark_arr = sub + self.u16(sub + 8)
                    var lig_arr = sub + self.u16(sub + 10)
                    var midx = self.coverage_index(mark_cov, gid)
                    if midx < 0 or cc == 0 or mark_arr + 2 > gpos_end or lig_arr + 2 > gpos_end:
                        continue
                    var li = i - 1
                    var mark_seq = 0
                    var sum_adv = Float32(0.0)
                    while li >= 0:
                        var cls_l = self.gdef_glyph_class(gids[li])
                        if cls_l == GDEF_CLASS_MARK:
                            sum_adv += x_adv[li]
                            mark_seq += 1
                            li -= 1
                            continue
                        if self.should_ignore_glyph(gids[li], lookup_flag, mfs):
                            sum_adv += x_adv[li]
                            li -= 1
                            continue
                        break
                    if li < 0:
                        continue
                    var lidx = self.coverage_index(lig_cov, gids[li])
                    if lidx < 0 or midx >= self.u16(mark_arr) or lidx >= self.u16(lig_arr):
                        continue
                    var mrec = mark_arr + 2 + midx * 4
                    var lat_rel_off = lig_arr + 2 + lidx * 2
                    if mrec + 4 > gpos_end or lat_rel_off + 2 > gpos_end:
                        continue
                    var mcls = self.u16(mrec)
                    var ma_rel = self.u16(mrec + 2)
                    var lat = lig_arr + self.u16(lat_rel_off)
                    if mcls >= cc or ma_rel == 0 or lat < gpos or lat + 2 > gpos_end:
                        continue
                    var comp_cnt = self.u16(lat)
                    if comp_cnt == 0:
                        continue
                    var comp_idx = min(mark_seq, comp_cnt - 1)
                    var crec = lat + 2 + (comp_idx * cc + mcls) * 2
                    if crec + 2 > gpos_end:
                        continue
                    var la_rel = self.u16(crec)
                    if la_rel == 0:
                        continue
                    var ma = self._read_anchor(mark_arr + ma_rel, gpos, gpos_end)
                    var la = self._read_anchor(lat + la_rel, gpos, gpos_end)
                    if ma[0] and la[0]:
                        if is_rtl_marks:
                            # Visual RTL reversal places mark before ligature: strip LTR `-x_adv[li]` shift
                            x_off[i] = x_off[li] + (la[1] - ma[1]) + sum_adv
                        else:
                            x_off[i] = x_off[li] + (la[1] - ma[1]) - x_adv[li] - sum_adv
                        y_off[i] = y_off[li] + (la[2] - ma[2])
                        x_adv[i] = Float32(0.0)
                        break

                elif sub_kind == 6:
                    # MarkMarkPos (LookupType 6, Format 1): v11-E `#098` RTL visual-order compensation
                    if self.u16(sub) != 1 or sub + 12 > gpos_end:
                        continue
                    var m1_cov = sub + self.u16(sub + 2)
                    var m2_cov = sub + self.u16(sub + 4)
                    var cc = self.u16(sub + 6)
                    var m1_arr = sub + self.u16(sub + 8)
                    var m2_arr = sub + self.u16(sub + 10)
                    var m1i = self.coverage_index(m1_cov, gid)
                    if m1i < 0 or cc == 0 or m1_arr + 2 > gpos_end or m2_arr + 2 > gpos_end:
                        continue
                    var prev_m = self._gpos_prev_non_ignored(gids, i - 1, lookup_flag, mfs)
                    if prev_m < 0:
                        continue
                    var m2i = self.coverage_index(m2_cov, gids[prev_m])
                    if m2i < 0 or m1i >= self.u16(m1_arr) or m2i >= self.u16(m2_arr):
                        continue
                    var mrec = m1_arr + 2 + m1i * 4
                    if mrec + 4 > gpos_end:
                        continue
                    var mcls = self.u16(mrec)
                    var ma1_rel = self.u16(mrec + 2)
                    if mcls >= cc or ma1_rel == 0:
                        continue
                    var m2rec = m2_arr + 2 + (m2i * cc + mcls) * 2
                    if m2rec + 2 > gpos_end:
                        continue
                    var ma2_rel = self.u16(m2rec)
                    if ma2_rel == 0:
                        continue
                    var ma1 = self._read_anchor(m1_arr + ma1_rel, gpos, gpos_end)
                    var ma2 = self._read_anchor(m2_arr + ma2_rel, gpos, gpos_end)
                    if ma1[0] and ma2[0]:
                        var sum_adv_mm = Float32(0.0)
                        for k_mm in range(prev_m + 1, i):
                            sum_adv_mm += x_adv[k_mm]
                        if is_rtl_marks:
                            # Visual RTL reversal places mark `i` before `prev_m`: strip LTR `-x_adv[prev_m]` shift
                            x_off[i] = x_off[prev_m] + (ma2[1] - ma1[1]) + sum_adv_mm
                        else:
                            x_off[i] = x_off[prev_m] + (ma2[1] - ma1[1]) - x_adv[prev_m] - sum_adv_mm
                        y_off[i] = y_off[prev_m] + (ma2[2] - ma1[2])
                        x_adv[i] = Float32(0.0)
                        break

                elif sub_kind == 7:
                    # ContextPos (LookupType 7, Formats 1, 2 & 3)
                    var fmt = self.u16(sub)
                    if (fmt == 1 or fmt == 2) and sub + 6 <= gpos_end:
                        var cov = sub + self.u16(sub + 2)
                        var cidx = self.coverage_index(cov, gid)
                        if cidx >= 0:
                            var class_def = 0
                            var set_cnt: Int
                            var set_arr: Int
                            var set_idx = cidx
                            if fmt == 1:
                                set_cnt = self.u16(sub + 4)
                                set_arr = sub + 6
                            else:
                                if sub + 8 > gpos_end:
                                    continue
                                class_def = sub + self.u16(sub + 4)
                                set_cnt = self.u16(sub + 6)
                                set_arr = sub + 8
                                set_idx = self.class_of(class_def, gid)
                            if set_idx >= 0 and set_idx < set_cnt and set_arr + set_idx * 2 + 2 <= gpos_end:
                                var rset_rel = self.u16(set_arr + set_idx * 2)
                                if rset_rel != 0:
                                    var rset = sub + rset_rel
                                    if rset >= gpos and rset + 2 <= gpos_end:
                                        var rcnt = self.u16(rset)
                                        var matched_rule = False
                                        for ri in range(rcnt):
                                            if rset + 2 + ri * 2 + 2 > gpos_end:
                                                break
                                            var rule = rset + self.u16(rset + 2 + ri * 2)
                                            if rule < gpos or rule + 4 > gpos_end:
                                                continue
                                            var gcnt = self.u16(rule)
                                            var pcnt = self.u16(rule + 2)
                                            if gcnt < 1 or rule + 4 + (gcnt - 1) * 2 + pcnt * 4 > gpos_end:
                                                continue
                                            var matched_pos = List[Int](capacity=gcnt)
                                            matched_pos.append(i)
                                            var cur_idx = i
                                            var ok = True
                                            for k in range(1, gcnt):
                                                cur_idx = self._gpos_next_non_ignored(gids, cur_idx + 1, lookup_flag, mfs)
                                                if cur_idx < 0 or cur_idx >= n:
                                                    ok = False
                                                    break
                                                var want = self.u16(rule + 4 + (k - 1) * 2)
                                                var got = gids[cur_idx] if fmt == 1 else self.class_of(class_def, gids[cur_idx])
                                                if got != want:
                                                    ok = False
                                                    break
                                                matched_pos.append(cur_idx)
                                            if ok:
                                                var rec_base = rule + 4 + (gcnt - 1) * 2
                                                for pi in range(pcnt):
                                                    var seq_idx = self.u16(rec_base + pi * 4)
                                                    var l_idx = self.u16(rec_base + pi * 4 + 2)
                                                    if seq_idx < len(matched_pos) and l_idx < lookup_count:
                                                        var target_pos = matched_pos[seq_idx]
                                                        var nested = lookup_list + self.u16(lookup_list + 2 + l_idx * 2)
                                                        self._apply_gpos_lookup_at(
                                                            nested, gpos, gpos_end, lookup_list, lookup_count,
                                                            gids, x_adv, x_off, y_off, target_pos, target_pos + 1, depth + 1, rtl,
                                                        )
                                                matched_rule = True
                                                break
                                        if matched_rule:
                                            break
                    elif fmt == 3 and sub + 6 <= gpos_end:
                        var gcnt = self.u16(sub + 2)
                        var pcnt = self.u16(sub + 4)
                        if gcnt > 0 and sub + 6 + gcnt * 2 + pcnt * 4 <= gpos_end:
                            var matched_pos = List[Int](capacity=gcnt)
                            var cur_idx = i
                            var ok = True
                            for k in range(gcnt):
                                if cur_idx < 0 or cur_idx >= n:
                                    ok = False
                                    break
                                var cov_k = sub + self.u16(sub + 6 + k * 2)
                                if self.coverage_index(cov_k, gids[cur_idx]) < 0:
                                    ok = False
                                    break
                                matched_pos.append(cur_idx)
                                if k + 1 < gcnt:
                                    cur_idx = self._gpos_next_non_ignored(gids, cur_idx + 1, lookup_flag, mfs)
                            if ok:
                                var rec_base = sub + 6 + gcnt * 2
                                for pi in range(pcnt):
                                    var seq_idx = self.u16(rec_base + pi * 4)
                                    var l_idx = self.u16(rec_base + pi * 4 + 2)
                                    if seq_idx < len(matched_pos) and l_idx < lookup_count:
                                        var target_pos = matched_pos[seq_idx]
                                        var nested = lookup_list + self.u16(lookup_list + 2 + l_idx * 2)
                                        self._apply_gpos_lookup_at(
                                            nested,
                                            gpos,
                                            gpos_end,
                                            lookup_list,
                                            lookup_count,
                                            gids,
                                            x_adv,
                                            x_off,
                                            y_off,
                                            target_pos,
                                            target_pos + 1,
                                            depth + 1,
                                            rtl,
                                        )
                                break

                elif sub_kind == 8:
                    # ChainContextPos (LookupType 8, Formats 1, 2 & 3)
                    var fmt = self.u16(sub)
                    if (fmt == 1 or fmt == 2) and sub + 6 <= gpos_end:
                        var cov = sub + self.u16(sub + 2)
                        var cidx = self.coverage_index(cov, gid)
                        if cidx >= 0:
                            var bt_cdef = 0
                            var in_cdef = 0
                            var la_cdef = 0
                            var set_cnt: Int
                            var set_arr: Int
                            var set_idx = cidx
                            if fmt == 1:
                                set_cnt = self.u16(sub + 4)
                                set_arr = sub + 6
                            else:
                                if sub + 12 > gpos_end:
                                    continue
                                bt_cdef = sub + self.u16(sub + 4)
                                in_cdef = sub + self.u16(sub + 6)
                                la_cdef = sub + self.u16(sub + 8)
                                set_cnt = self.u16(sub + 10)
                                set_arr = sub + 12
                                set_idx = self.class_of(in_cdef, gid)
                            if set_idx >= 0 and set_idx < set_cnt and set_arr + set_idx * 2 + 2 <= gpos_end:
                                var rset_rel = self.u16(set_arr + set_idx * 2)
                                if rset_rel != 0:
                                    var rset = sub + rset_rel
                                    if rset >= gpos and rset + 2 <= gpos_end:
                                        var rcnt = self.u16(rset)
                                        var matched_rule = False
                                        for ri in range(rcnt):
                                            if rset + 2 + ri * 2 + 2 > gpos_end:
                                                break
                                            var rule = rset + self.u16(rset + 2 + ri * 2)
                                            if rule < gpos or rule + 8 > gpos_end:
                                                continue
                                            var roff = rule
                                            var bt_cnt = self.u16(roff); roff += 2
                                            if roff + bt_cnt * 2 + 2 > gpos_end:
                                                continue
                                            var bt_seq = roff; roff += bt_cnt * 2
                                            var in_cnt = self.u16(roff); roff += 2
                                            if in_cnt < 1 or roff + (in_cnt - 1) * 2 + 2 > gpos_end:
                                                continue
                                            var in_seq = roff; roff += (in_cnt - 1) * 2
                                            var la_cnt = self.u16(roff); roff += 2
                                            if roff + la_cnt * 2 + 2 > gpos_end:
                                                continue
                                            var la_seq = roff; roff += la_cnt * 2
                                            var pcnt = self.u16(roff); roff += 2
                                            if roff + pcnt * 4 > gpos_end:
                                                continue
                                            var ok = True
                                            var matched_pos = List[Int](capacity=in_cnt)
                                            matched_pos.append(i)
                                            var cur_idx = i
                                            for k in range(1, in_cnt):
                                                cur_idx = self._gpos_next_non_ignored(gids, cur_idx + 1, lookup_flag, mfs)
                                                if cur_idx < 0 or cur_idx >= n:
                                                    ok = False; break
                                                var want = self.u16(in_seq + (k - 1) * 2)
                                                var got = gids[cur_idx] if fmt == 1 else self.class_of(in_cdef, gids[cur_idx])
                                                if got != want:
                                                    ok = False; break
                                                matched_pos.append(cur_idx)
                                            if ok and bt_cnt > 0:
                                                var b_idx = self._gpos_prev_non_ignored(gids, i - 1, lookup_flag, mfs)
                                                for k in range(bt_cnt):
                                                    if b_idx < 0:
                                                        ok = False; break
                                                    var want = self.u16(bt_seq + k * 2)
                                                    var got = gids[b_idx] if fmt == 1 else self.class_of(bt_cdef, gids[b_idx])
                                                    if got != want:
                                                        ok = False; break
                                                    if k + 1 < bt_cnt:
                                                        b_idx = self._gpos_prev_non_ignored(gids, b_idx - 1, lookup_flag, mfs)
                                            if ok and la_cnt > 0:
                                                var l_idx = self._gpos_next_non_ignored(
                                                    gids, matched_pos[len(matched_pos) - 1] + 1, lookup_flag, mfs
                                                )
                                                for k in range(la_cnt):
                                                    if l_idx < 0:
                                                        ok = False; break
                                                    var want = self.u16(la_seq + k * 2)
                                                    var got = gids[l_idx] if fmt == 1 else self.class_of(la_cdef, gids[l_idx])
                                                    if got != want:
                                                        ok = False; break
                                                    if k + 1 < la_cnt:
                                                        l_idx = self._gpos_next_non_ignored(gids, l_idx + 1, lookup_flag, mfs)
                                            if ok:
                                                for pi in range(pcnt):
                                                    var seq_idx = self.u16(roff + pi * 4)
                                                    var lk_idx = self.u16(roff + pi * 4 + 2)
                                                    if seq_idx < len(matched_pos) and lk_idx < lookup_count:
                                                        var target_pos = matched_pos[seq_idx]
                                                        var nested = lookup_list + self.u16(lookup_list + 2 + lk_idx * 2)
                                                        self._apply_gpos_lookup_at(
                                                            nested, gpos, gpos_end, lookup_list, lookup_count,
                                                            gids, x_adv, x_off, y_off, target_pos, target_pos + 1, depth + 1, rtl,
                                                        )
                                                matched_rule = True
                                                break
                                        if matched_rule:
                                            break
                    elif fmt == 3 and sub + 4 <= gpos_end:
                        var off = sub + 2
                        var bt_cnt = self.u16(off); off += 2
                        if off + bt_cnt * 2 + 2 > gpos_end:
                            continue
                        var bt_off = off; off += bt_cnt * 2
                        var in_cnt = self.u16(off); off += 2
                        if in_cnt == 0 or off + in_cnt * 2 + 2 > gpos_end:
                            continue
                        var in_off = off; off += in_cnt * 2
                        var la_cnt = self.u16(off); off += 2
                        if off + la_cnt * 2 + 2 > gpos_end:
                            continue
                        var la_off = off; off += la_cnt * 2
                        var pcnt = self.u16(off); off += 2
                        if off + pcnt * 4 > gpos_end:
                            continue

                        var ok = True
                        # Match input
                        var matched_pos = List[Int](capacity=in_cnt)
                        var cur_idx = i
                        for k in range(in_cnt):
                            if cur_idx < 0 or cur_idx >= n:
                                ok = False; break
                            if self.coverage_index(sub + self.u16(in_off + k * 2), gids[cur_idx]) < 0:
                                ok = False; break
                            matched_pos.append(cur_idx)
                            if k + 1 < in_cnt:
                                cur_idx = self._gpos_next_non_ignored(gids, cur_idx + 1, lookup_flag, mfs)
                        # Match backtrack (reverse order from i - 1)
                        if ok and bt_cnt > 0:
                            var b_idx = self._gpos_prev_non_ignored(gids, i - 1, lookup_flag, mfs)
                            for k in range(bt_cnt):
                                if b_idx < 0:
                                    ok = False; break
                                if self.coverage_index(sub + self.u16(bt_off + k * 2), gids[b_idx]) < 0:
                                    ok = False; break
                                if k + 1 < bt_cnt:
                                    b_idx = self._gpos_prev_non_ignored(gids, b_idx - 1, lookup_flag, mfs)
                        # Match lookahead (forward from last matched input)
                        if ok and la_cnt > 0:
                            var l_idx = self._gpos_next_non_ignored(
                                gids, matched_pos[len(matched_pos) - 1] + 1, lookup_flag, mfs
                            )
                            for k in range(la_cnt):
                                if l_idx < 0:
                                    ok = False; break
                                if self.coverage_index(sub + self.u16(la_off + k * 2), gids[l_idx]) < 0:
                                    ok = False; break
                                if k + 1 < la_cnt:
                                    l_idx = self._gpos_next_non_ignored(gids, l_idx + 1, lookup_flag, mfs)
                        if ok:
                            for pi in range(pcnt):
                                var seq_idx = self.u16(off + pi * 4)
                                var lk_idx = self.u16(off + pi * 4 + 2)
                                if seq_idx < len(matched_pos) and lk_idx < lookup_count:
                                    var target_pos = matched_pos[seq_idx]
                                    var nested = lookup_list + self.u16(lookup_list + 2 + lk_idx * 2)
                                    self._apply_gpos_lookup_at(
                                        nested,
                                        gpos,
                                        gpos_end,
                                        lookup_list,
                                        lookup_count,
                                        gids,
                                        x_adv,
                                        x_off,
                                        y_off,
                                        target_pos,
                                        target_pos + 1,
                                        depth + 1,
                                        rtl,
                                    )
                            break

    def apply_gpos(
        self,
        gids: List[Int],
        mut x_adv: List[Float32],
        mut x_off: List[Float32],
        mut y_off: List[Float32],
        script_tag: String,
        lang_tag: String = "",
        rtl: Bool = False,
    ):
        """Unified OpenType GPOS positioning engine driven by `find_gpos_lookups(script_tag, lang_tag)`
        covering LookupTypes 1–9 (Single, Pair, Cursive, MarkBase, MarkLig, MarkMark, Context,
        ChainContext, Extension) with GDEF `LookupFlag` mark-skipping, RTL visual-order mark
        compensation (`rtl=True` / `LOOKUP_FLAG_RIGHT_TO_LEFT`), and legacy `kern` fallback."""
        var n = len(gids)
        if n == 0:
            return
        var gpos = self.table("GPOS")
        var gpos_len = self.table_length("GPOS")
        if gpos < 0 or gpos_len < 10 or gpos + gpos_len > len(self.data):
            # Fallback to TrueType legacy `kern` table when no GPOS table exists
            for i in range(n - 1):
                x_adv[i] += self.old_kern(gids[i], gids[i + 1])
            return
        var gpos_end = gpos + gpos_len
        var lookup_list = gpos + self.u16(gpos + 8)
        if lookup_list + 2 > gpos_end:
            return
        var lookup_count = min(self.u16(lookup_list), (gpos_end - lookup_list - 2) // 2)
        var lookups = self.find_gpos_lookups(script_tag, lang_tag)
        if len(lookups) == 0:
            for i in range(n - 1):
                x_adv[i] += self.kerning(gids[i], gids[i + 1])
            return
        for li in range(len(lookups)):
            var l_off = lookups[li][0]
            self._apply_gpos_lookup_at(
                l_off,
                gpos,
                gpos_end,
                lookup_list,
                lookup_count,
                gids,
                x_adv,
                x_off,
                y_off,
                0,
                n,
                0,
                rtl,
            )

    def find_gsub_lookups(self, script_tag: String, lang_tag: String = "") -> List[Tuple[Int, UInt32]]:
        var out = List[Tuple[Int, UInt32]]()
        var gsub_len = self.table_length("GSUB")
        if self.gsub_offset < 0 or gsub_len < 10 or self.gsub_offset + gsub_len > len(self.data):
            return out^
        var gsub = self.gsub_offset
        var gsub_end = gsub + gsub_len
        var script_list = gsub + self.u16(gsub + 4)
        var feature_list = gsub + self.u16(gsub + 6)
        if script_list + 2 > gsub_end or feature_list + 2 > gsub_end:
            return out^

        var script_off = self._resolve_script_offset(gsub_end, script_list, script_tag)
        if script_off < 0 or script_off + 4 > gsub_end:
            return out^

        var lang_off = -1
        var def_lang = self.u16(script_off)
        if lang_tag.byte_length() > 0:
            var ltag_val = tag_value(lang_tag)
            var lcount = min(self.u16(script_off + 2), (gsub_end - script_off - 4) // 6)
            for i in range(lcount):
                var rec = script_off + 4 + i * 6
                if self.u32(rec) == ltag_val:
                    lang_off = script_off + self.u16(rec + 4)
                    break
        if lang_off < 0 and def_lang != 0:
            lang_off = script_off + def_lang
        if lang_off < 0 or lang_off + 6 > gsub_end:
            return out^

        var feat_indices = List[Int]()
        var req_feat = self.u16(lang_off + 2)
        if req_feat != 0xFFFF:
            feat_indices.append(req_feat)
        var fcount = min(self.u16(lang_off + 4), (gsub_end - lang_off - 6) // 2)
        for i in range(fcount):
            feat_indices.append(self.u16(lang_off + 6 + i * 2))

        var total_features = min(self.u16(feature_list), (gsub_end - feature_list - 2) // 6)
        var lookup_masks = Dict[Int, UInt32]()
        var lookup_ids = List[Int]()
        var seen_feats = Dict[Int, Bool]()
        for fidx in feat_indices:
            if fidx < 0 or fidx >= total_features or fidx in seen_feats:
                continue
            seen_feats[fidx] = True
            var rec = feature_list + 2 + fidx * 6
            var mask = Self._gsub_feature_mask(self.u32(rec))
            if mask == 0:
                continue
            var feat = feature_list + self.u16(rec + 4)
            if feat + 4 > gsub_end:
                continue
            var lcnt = min(self.u16(feat + 2), (gsub_end - feat - 4) // 2)
            for k in range(lcnt):
                var lidx = self.u16(feat + 4 + k * 2)
                var prev = lookup_masks.get(lidx)
                if prev:
                    lookup_masks[lidx] = prev.value() | mask
                else:
                    lookup_masks[lidx] = mask
                    lookup_ids.append(lidx)
        sort_ints(lookup_ids)
        for lidx in lookup_ids:
            var m = lookup_masks.get(lidx)
            out.append((lidx, m.value() if m else UInt32(0)))
        return out^

    def apply_gsub(
        self,
        mut glyphs: List[GsubGlyph],
        script_tag: String,
        lang_tag: String = "",
        stage_mask: UInt32 = UInt32(0xFFFFFFFF),
    ):
        if self.gsub_offset < 0 or len(glyphs) == 0:
            return
        var lookups = self.find_gsub_lookups(script_tag, lang_tag)
        if len(lookups) == 0:
            return
        var gsub_len = self.table_length("GSUB")
        var gsub_end = min(len(self.data), self.gsub_offset + gsub_len)
        var lookup_list = self.gsub_offset + self.u16(self.gsub_offset + 8)
        if lookup_list < self.gsub_offset or lookup_list + 2 > gsub_end:
            return
        var lookup_count = min(self.u16(lookup_list), (gsub_end - lookup_list - 2) // 2)
        var max_glyphs = max(len(glyphs), min(65536, max(4096, len(glyphs) * 8)))
        var budget: Int = 65536
        for entry in lookups:
            if len(glyphs) >= max_glyphs or budget <= 0:
                break
            budget -= 1
            var lidx = entry[0]
            var fmask = entry[1] & stage_mask
            if fmask == 0:
                continue
            if lidx >= 0 and lidx < lookup_count:
                var l_off = lookup_list + self.u16(lookup_list + 2 + lidx * 2)
                self._apply_gsub_lookup(glyphs, l_off, fmask, lookup_list, lookup_count, 0, gsub_end, budget, max_glyphs)

    def _next_non_ignored(self, glyphs: List[GsubGlyph], start: Int, lflag: Int, mfs: Int, mut budget: Int) -> Int:
        var p = start
        while p < len(glyphs) and budget > 0:
            budget -= 1
            if not self.should_ignore_glyph(glyphs[p].glyph_id, lflag, mfs):
                return p
            p += 1
        return -1

    def _prev_non_ignored(self, glyphs: List[GsubGlyph], start: Int, lflag: Int, mfs: Int, mut budget: Int) -> Int:
        var p = start
        while p >= 0 and budget > 0:
            budget -= 1
            if not self.should_ignore_glyph(glyphs[p].glyph_id, lflag, mfs):
                return p
            p -= 1
        return -1

    def _apply_gsub_lookup(
        self,
        mut glyphs: List[GsubGlyph],
        lookup_off: Int,
        feat_mask: UInt32,
        lookup_list: Int,
        lookup_count: Int,
        depth: Int,
        gsub_end: Int,
        mut budget: Int,
        max_glyphs: Int = 65536,
    ):
        if depth >= 8 or budget <= 0 or lookup_off < 0 or lookup_off + 6 > gsub_end or len(glyphs) >= max_glyphs:
            return
        budget -= 1
        var ltype = self.u16(lookup_off)
        var lflag = self.u16(lookup_off + 2)
        var sub_count = self.u16(lookup_off + 4)
        if sub_count > (gsub_end - lookup_off - 6) // 2:
            return
        var mfs = self.u16(lookup_off + 6 + sub_count * 2) if (lflag & LOOKUP_FLAG_USE_MARK_FILTERING_SET) != 0 and lookup_off + 8 + sub_count * 2 <= gsub_end else -1
        var all_multiple = (ltype == 2)
        if ltype == 7 and sub_count > 0:
            all_multiple = True
            for s_idx in range(sub_count):
                if budget <= 0:
                    return
                budget -= 1
                var ext_sub = lookup_off + self.u16(lookup_off + 6 + s_idx * 2)
                if ext_sub + 8 > gsub_end or self.u16(ext_sub) != 1 or self.u16(ext_sub + 2) != 2:
                    all_multiple = False
                    break
        if all_multiple:
            var out = List[GsubGlyph](capacity=len(glyphs))
            var any_changed = False
            var n_in = len(glyphs)
            for i in range(n_in):
                if budget <= 0:
                    for k in range(i, n_in):
                        out.append(glyphs[k])
                    if any_changed:
                        glyphs = out^
                    return
                budget -= 1
                var g = glyphs[i]
                if (g.mask & feat_mask) == 0 or self.should_ignore_glyph(g.glyph_id, lflag, mfs):
                    out.append(g)
                    continue
                var expanded = False
                for s_idx in range(sub_count):
                    if budget <= 0:
                        break
                    budget -= 1
                    var sub = lookup_off + self.u16(lookup_off + 6 + s_idx * 2)
                    if ltype == 7:
                        if sub < 0 or sub + 8 > gsub_end or self.u16(sub) != 1:
                            continue
                        sub = sub + self.u32(sub + 4)
                    if sub < 0 or sub + 6 > gsub_end or self.u16(sub) != 1:
                        continue
                    var cov_idx = self.coverage_index(sub + self.u16(sub + 2), g.glyph_id)
                    var seq_cnt = self.u16(sub + 4)
                    if cov_idx < 0 or cov_idx >= seq_cnt or sub + 8 + cov_idx * 2 > gsub_end:
                        continue
                    var seq = sub + self.u16(sub + 6 + cov_idx * 2)
                    if seq < 0 or seq + 2 > gsub_end:
                        continue
                    var gcnt = self.u16(seq)
                    if gcnt > (gsub_end - seq - 2) // 2:
                        continue
                    var rem_tail = n_in - 1 - i
                    if len(out) + gcnt + rem_tail > max_glyphs:
                        for k in range(i, n_in):
                            out.append(glyphs[k])
                        if any_changed:
                            glyphs = out^
                        return
                    for k in range(gcnt):
                        out.append(GsubGlyph(self.u16(seq + 2 + k * 2), g.cluster, g.mask, g.alt_choice))
                    expanded = True
                    any_changed = True
                    break
                if not expanded:
                    out.append(g)
            if any_changed:
                glyphs = out^
            return
        var i = 0
        while i < len(glyphs) and budget > 0:
            budget -= 1
            if (glyphs[i].mask & feat_mask) == 0 or self.should_ignore_glyph(glyphs[i].glyph_id, lflag, mfs):
                i += 1
                continue
            var matched = False
            var next_i = i + 1
            for s_idx in range(sub_count):
                if budget <= 0:
                    break
                budget -= 1
                var sub = lookup_off + self.u16(lookup_off + 6 + s_idx * 2)
                var sub_type = ltype
                if sub_type == 7:
                    if sub < 0 or sub + 8 > gsub_end or self.u16(sub) != 1:
                        continue
                    sub_type = self.u16(sub + 2)
                    sub = sub + self.u32(sub + 4)
                var res = self._apply_gsub_subtable(
                    glyphs, i, sub_type, sub, lflag, mfs, lookup_list, lookup_count, depth, gsub_end, budget, max_glyphs
                )
                if res[0]:
                    matched = True
                    next_i = res[1]
                    break
            if matched:
                i = max(0, next_i)
            else:
                i += 1

    def _apply_gsub_at(
        self,
        mut glyphs: List[GsubGlyph],
        pos: Int,
        lookup_idx: Int,
        lookup_list: Int,
        lookup_count: Int,
        depth: Int,
        gsub_end: Int,
        mut budget: Int,
        max_glyphs: Int = 65536,
    ) -> Bool:
        if budget <= 0 or depth >= 8 or lookup_idx < 0 or lookup_idx >= lookup_count or pos < 0 or pos >= len(glyphs):
            return False
        budget -= 1
        var lookup_off = lookup_list + self.u16(lookup_list + 2 + lookup_idx * 2)
        if lookup_off < 0 or lookup_off + 6 > gsub_end:
            return False
        var ltype = self.u16(lookup_off)
        var lflag = self.u16(lookup_off + 2)
        var sub_count = self.u16(lookup_off + 4)
        if sub_count > (gsub_end - lookup_off - 6) // 2:
            return False
        var mfs = self.u16(lookup_off + 6 + sub_count * 2) if (lflag & LOOKUP_FLAG_USE_MARK_FILTERING_SET) != 0 and lookup_off + 8 + sub_count * 2 <= gsub_end else -1
        if self.should_ignore_glyph(glyphs[pos].glyph_id, lflag, mfs):
            return False
        for s_idx in range(sub_count):
            if budget <= 0:
                return False
            budget -= 1
            var sub = lookup_off + self.u16(lookup_off + 6 + s_idx * 2)
            var sub_type = ltype
            if sub_type == 7:
                if sub < 0 or sub + 8 > gsub_end or self.u16(sub) != 1:
                    continue
                sub_type = self.u16(sub + 2)
                sub = sub + self.u32(sub + 4)
            var res = self._apply_gsub_subtable(
                glyphs, pos, sub_type, sub, lflag, mfs, lookup_list, lookup_count, depth + 1, gsub_end, budget, max_glyphs
            )
            if res[0]:
                return True
        return False

    def _apply_seq_lookups(
        self,
        mut glyphs: List[GsubGlyph],
        mut match_pos: List[Int],
        seq_records: List[GsubSequenceLookup],
        lookup_list: Int,
        lookup_count: Int,
        depth: Int,
        gsub_end: Int,
        mut budget: Int,
        max_glyphs: Int = 65536,
    ):
        for rec in seq_records:
            if budget <= 0:
                return
            budget -= 1
            if rec.sequence_index < 0 or rec.sequence_index >= len(match_pos):
                continue
            var p = match_pos[rec.sequence_index]
            var old_len = len(glyphs)
            if self._apply_gsub_at(glyphs, p, rec.lookup_index, lookup_list, lookup_count, depth, gsub_end, budget, max_glyphs):
                var delta = len(glyphs) - old_len
                if delta != 0:
                    for k in range(rec.sequence_index + 1, len(match_pos)):
                        match_pos[k] += delta

    def _read_seq_lookups(self, at: Int, count: Int, gsub_end: Int) -> List[GsubSequenceLookup]:
        if count <= 0 or at < 0 or at > gsub_end or count > (gsub_end - at) // 4:
            return List[GsubSequenceLookup]()
        var recs = List[GsubSequenceLookup](capacity=count)
        for k in range(count):
            recs.append(GsubSequenceLookup(self.u16(at + k * 4), self.u16(at + k * 4 + 2)))
        return recs^

    def _apply_gsub_subtable(
        self,
        mut glyphs: List[GsubGlyph],
        i: Int,
        sub_type: Int,
        sub: Int,
        lflag: Int,
        mfs: Int,
        lookup_list: Int,
        lookup_count: Int,
        depth: Int,
        gsub_end: Int,
        mut budget: Int,
        max_glyphs: Int = 65536,
    ) -> Tuple[Bool, Int]:
        if budget <= 0 or sub < 0 or sub + 4 > gsub_end or i < 0 or i >= len(glyphs):
            return (False, i + 1)
        budget -= 1
        var fmt = self.u16(sub)
        var gid = glyphs[i].glyph_id

        if sub_type == 1:  # SingleSubst
            var cov_idx = self.coverage_index(sub + self.u16(sub + 2), gid)
            if cov_idx < 0:
                return (False, i + 1)
            if fmt == 1:
                if sub + 6 > gsub_end:
                    return (False, i + 1)
                glyphs[i].glyph_id = (gid + self.i16(sub + 4)) & 0xFFFF
                return (True, i + 1)
            if fmt == 2:
                if sub + 6 > gsub_end:
                    return (False, i + 1)
                var cnt = self.u16(sub + 4)
                if cov_idx < cnt and cnt <= (gsub_end - sub - 6) // 2:
                    glyphs[i].glyph_id = self.u16(sub + 6 + cov_idx * 2)
                    return (True, i + 1)
            return (False, i + 1)

        if sub_type == 2:  # MultipleSubst
            if fmt != 1 or sub + 6 > gsub_end:
                return (False, i + 1)
            var cov_idx = self.coverage_index(sub + self.u16(sub + 2), gid)
            var seq_cnt = self.u16(sub + 4)
            if cov_idx < 0 or cov_idx >= seq_cnt or sub + 8 + cov_idx * 2 > gsub_end:
                return (False, i + 1)
            var seq = sub + self.u16(sub + 6 + cov_idx * 2)
            if seq < 0 or seq + 2 > gsub_end:
                return (False, i + 1)
            var gcnt = self.u16(seq)
            if gcnt > (gsub_end - seq - 2) // 2:
                return (False, i + 1)
            if len(glyphs) - 1 + gcnt > max_glyphs:
                return (False, len(glyphs))
            var orig = glyphs[i]
            var next_glyphs = List[GsubGlyph](capacity=len(glyphs) - 1 + gcnt)
            for k in range(i):
                next_glyphs.append(glyphs[k])
            for k in range(gcnt):
                next_glyphs.append(GsubGlyph(self.u16(seq + 2 + k * 2), orig.cluster, orig.mask, orig.alt_choice))
            for k in range(i + 1, len(glyphs)):
                next_glyphs.append(glyphs[k])
            glyphs = next_glyphs^
            return (True, i + gcnt)

        if sub_type == 3:  # AlternateSubst
            if fmt != 1 or sub + 6 > gsub_end:
                return (False, i + 1)
            var cov_idx = self.coverage_index(sub + self.u16(sub + 2), gid)
            var aset_cnt = self.u16(sub + 4)
            if cov_idx < 0 or cov_idx >= aset_cnt or sub + 8 + cov_idx * 2 > gsub_end:
                return (False, i + 1)
            var aset = sub + self.u16(sub + 6 + cov_idx * 2)
            if aset < 0 or aset + 2 > gsub_end:
                return (False, i + 1)
            var acnt = self.u16(aset)
            if acnt <= 0 or acnt > (gsub_end - aset - 2) // 2:
                return (False, i + 1)
            var choice = max(0, min(acnt - 1, glyphs[i].alt_choice))
            glyphs[i].glyph_id = self.u16(aset + 2 + choice * 2)
            return (True, i + 1)

        if sub_type == 4:  # LigatureSubst
            if fmt != 1 or sub + 6 > gsub_end:
                return (False, i + 1)
            var cov_idx = self.coverage_index(sub + self.u16(sub + 2), gid)
            var lset_cnt = self.u16(sub + 4)
            if cov_idx < 0 or cov_idx >= lset_cnt or sub + 8 + cov_idx * 2 > gsub_end:
                return (False, i + 1)
            var lset = sub + self.u16(sub + 6 + cov_idx * 2)
            if lset < 0 or lset + 2 > gsub_end:
                return (False, i + 1)
            var lig_cnt = self.u16(lset)
            if lig_cnt > (gsub_end - lset - 2) // 2:
                return (False, i + 1)
            for li in range(lig_cnt):
                if budget <= 0:
                    break
                budget -= 1
                var lig = lset + self.u16(lset + 2 + li * 2)
                if lig < 0 or lig + 4 > gsub_end:
                    continue
                var lig_gid = self.u16(lig)
                var comp_cnt = self.u16(lig + 2)
                if comp_cnt < 1 or comp_cnt - 1 > (gsub_end - lig - 4) // 2:
                    continue
                var comp_pos = List[Int](capacity=comp_cnt - 1)
                var cur = i
                var ok = True
                for c in range(comp_cnt - 1):
                    if budget <= 0:
                        ok = False
                        break
                    budget -= 1
                    var nxt = self._next_non_ignored(glyphs, cur + 1, lflag, mfs, budget)
                    if nxt < 0 or glyphs[nxt].glyph_id != self.u16(lig + 4 + c * 2):
                        ok = False
                        break
                    comp_pos.append(nxt)
                    cur = nxt
                if ok:
                    glyphs[i].glyph_id = lig_gid
                    var k = len(comp_pos) - 1
                    while k >= 0:
                        _ = glyphs.pop(comp_pos[k])
                        k -= 1
                    return (True, i + 1)
            return (False, i + 1)

        if sub_type == 5:  # ContextualSubst
            if fmt == 1:
                if sub + 6 > gsub_end:
                    return (False, i + 1)
                var cov_idx = self.coverage_index(sub + self.u16(sub + 2), gid)
                var rset_cnt = self.u16(sub + 4)
                if cov_idx < 0 or cov_idx >= rset_cnt or sub + 8 + cov_idx * 2 > gsub_end:
                    return (False, i + 1)
                var rset = sub + self.u16(sub + 6 + cov_idx * 2)
                if rset < 0 or rset + 2 > gsub_end:
                    return (False, i + 1)
                var rcnt = self.u16(rset)
                if rcnt > (gsub_end - rset - 2) // 2:
                    return (False, i + 1)
                for ri in range(rcnt):
                    if budget <= 0:
                        break
                    budget -= 1
                    var rule = rset + self.u16(rset + 2 + ri * 2)
                    if rule < 0 or rule + 4 > gsub_end:
                        continue
                    var gcnt = self.u16(rule)
                    var scnt = self.u16(rule + 2)
                    if gcnt < 1 or gcnt - 1 > (gsub_end - rule - 4) // 2:
                        continue
                    var seq_at = rule + 4 + (gcnt - 1) * 2
                    if scnt > (gsub_end - seq_at) // 4:
                        continue
                    var match_pos = List[Int](capacity=gcnt)
                    match_pos.append(i)
                    var cur = i
                    var ok = True
                    for k in range(gcnt - 1):
                        if budget <= 0:
                            ok = False
                            break
                        budget -= 1
                        var nxt = self._next_non_ignored(glyphs, cur + 1, lflag, mfs, budget)
                        if nxt < 0 or glyphs[nxt].glyph_id != self.u16(rule + 4 + k * 2):
                            ok = False
                            break
                        match_pos.append(nxt)
                        cur = nxt
                    if ok:
                        var recs = self._read_seq_lookups(seq_at, scnt, gsub_end)
                        self._apply_seq_lookups(glyphs, match_pos, recs, lookup_list, lookup_count, depth, gsub_end, budget, max_glyphs)
                        return (True, max(i + 1, match_pos[len(match_pos) - 1] + 1))
                return (False, i + 1)
            if fmt == 2:
                if sub + 8 > gsub_end:
                    return (False, i + 1)
                var cov_idx = self.coverage_index(sub + self.u16(sub + 2), gid)
                if cov_idx < 0:
                    return (False, i + 1)
                var cdef = sub + self.u16(sub + 4)
                var cset_cnt = self.u16(sub + 6)
                var cls0 = self.class_of(cdef, gid)
                if cls0 < 0 or cls0 >= cset_cnt or sub + 10 + cls0 * 2 > gsub_end:
                    return (False, i + 1)
                var cset_rel = self.u16(sub + 8 + cls0 * 2)
                if cset_rel == 0:
                    return (False, i + 1)
                var cset = sub + cset_rel
                if cset < 0 or cset + 2 > gsub_end:
                    return (False, i + 1)
                var rcnt = self.u16(cset)
                if rcnt > (gsub_end - cset - 2) // 2:
                    return (False, i + 1)
                for ri in range(rcnt):
                    if budget <= 0:
                        break
                    budget -= 1
                    var rule = cset + self.u16(cset + 2 + ri * 2)
                    if rule < 0 or rule + 4 > gsub_end:
                        continue
                    var gcnt = self.u16(rule)
                    var scnt = self.u16(rule + 2)
                    if gcnt < 1 or gcnt - 1 > (gsub_end - rule - 4) // 2:
                        continue
                    var seq_at = rule + 4 + (gcnt - 1) * 2
                    if scnt > (gsub_end - seq_at) // 4:
                        continue
                    var match_pos = List[Int](capacity=gcnt)
                    match_pos.append(i)
                    var cur = i
                    var ok = True
                    for k in range(gcnt - 1):
                        if budget <= 0:
                            ok = False
                            break
                        budget -= 1
                        var nxt = self._next_non_ignored(glyphs, cur + 1, lflag, mfs, budget)
                        if nxt < 0 or self.class_of(cdef, glyphs[nxt].glyph_id) != self.u16(rule + 4 + k * 2):
                            ok = False
                            break
                        match_pos.append(nxt)
                        cur = nxt
                    if ok:
                        var recs = self._read_seq_lookups(seq_at, scnt, gsub_end)
                        self._apply_seq_lookups(glyphs, match_pos, recs, lookup_list, lookup_count, depth, gsub_end, budget, max_glyphs)
                        return (True, max(i + 1, match_pos[len(match_pos) - 1] + 1))
                return (False, i + 1)
            if fmt == 3:
                if sub + 6 > gsub_end:
                    return (False, i + 1)
                var gcnt = self.u16(sub + 2)
                var scnt = self.u16(sub + 4)
                if gcnt <= 0 or gcnt > (gsub_end - sub - 6) // 2:
                    return (False, i + 1)
                var seq_at = sub + 6 + gcnt * 2
                if scnt > (gsub_end - seq_at) // 4:
                    return (False, i + 1)
                if self.coverage_index(sub + self.u16(sub + 6), gid) < 0:
                    return (False, i + 1)
                var match_pos = List[Int](capacity=gcnt)
                match_pos.append(i)
                var cur = i
                var ok = True
                for k in range(1, gcnt):
                    if budget <= 0:
                        ok = False
                        break
                    budget -= 1
                    var nxt = self._next_non_ignored(glyphs, cur + 1, lflag, mfs, budget)
                    if nxt < 0 or self.coverage_index(sub + self.u16(sub + 6 + k * 2), glyphs[nxt].glyph_id) < 0:
                        ok = False
                        break
                    match_pos.append(nxt)
                    cur = nxt
                if ok:
                    var recs = self._read_seq_lookups(seq_at, scnt, gsub_end)
                    self._apply_seq_lookups(glyphs, match_pos, recs, lookup_list, lookup_count, depth, gsub_end, budget, max_glyphs)
                    return (True, max(i + 1, match_pos[len(match_pos) - 1] + 1))
                return (False, i + 1)
            return (False, i + 1)

        if sub_type == 6:  # ChainingContextualSubst
            if fmt == 1:
                if sub + 6 > gsub_end:
                    return (False, i + 1)
                var cov_idx = self.coverage_index(sub + self.u16(sub + 2), gid)
                var rset_cnt = self.u16(sub + 4)
                if cov_idx < 0 or cov_idx >= rset_cnt or sub + 8 + cov_idx * 2 > gsub_end:
                    return (False, i + 1)
                var rset = sub + self.u16(sub + 6 + cov_idx * 2)
                if rset < 0 or rset + 2 > gsub_end:
                    return (False, i + 1)
                var rcnt = self.u16(rset)
                if rcnt > (gsub_end - rset - 2) // 2:
                    return (False, i + 1)
                for ri in range(rcnt):
                    if budget <= 0:
                        break
                    budget -= 1
                    var rule = rset + self.u16(rset + 2 + ri * 2)
                    if rule < 0 or rule + 2 > gsub_end:
                        continue
                    var nb = self.u16(rule)
                    var at = rule + 2
                    if nb > (gsub_end - at) // 2:
                        continue
                    var ok = True
                    var bcur = i
                    for k in range(nb):
                        if budget <= 0:
                            ok = False
                            break
                        budget -= 1
                        var prev = self._prev_non_ignored(glyphs, bcur - 1, lflag, mfs, budget)
                        if prev < 0 or glyphs[prev].glyph_id != self.u16(at + k * 2):
                            ok = False
                            break
                        bcur = prev
                    at += nb * 2
                    if at + 2 > gsub_end:
                        continue
                    var ni = self.u16(at)
                    at += 2
                    if ni < 1 or ni - 1 > (gsub_end - at) // 2:
                        continue
                    var match_pos = List[Int](capacity=ni)
                    match_pos.append(i)
                    var fcur = i
                    if ok:
                        for k in range(ni - 1):
                            if budget <= 0:
                                ok = False
                                break
                            budget -= 1
                            var nxt = self._next_non_ignored(glyphs, fcur + 1, lflag, mfs, budget)
                            if nxt < 0 or glyphs[nxt].glyph_id != self.u16(at + k * 2):
                                ok = False
                                break
                            match_pos.append(nxt)
                            fcur = nxt
                    at += (ni - 1) * 2
                    if at + 2 > gsub_end:
                        continue
                    var nl = self.u16(at)
                    at += 2
                    if nl > (gsub_end - at) // 2:
                        continue
                    if ok:
                        var lcur = fcur
                        for k in range(nl):
                            if budget <= 0:
                                ok = False
                                break
                            budget -= 1
                            var nxt = self._next_non_ignored(glyphs, lcur + 1, lflag, mfs, budget)
                            if nxt < 0 or glyphs[nxt].glyph_id != self.u16(at + k * 2):
                                ok = False
                                break
                            lcur = nxt
                    at += nl * 2
                    if at + 2 > gsub_end:
                        continue
                    var scnt = self.u16(at)
                    if scnt > (gsub_end - at - 2) // 4:
                        continue
                    if ok:
                        var recs = self._read_seq_lookups(at + 2, scnt, gsub_end)
                        self._apply_seq_lookups(glyphs, match_pos, recs, lookup_list, lookup_count, depth, gsub_end, budget, max_glyphs)
                        return (True, max(i + 1, match_pos[len(match_pos) - 1] + 1))
                return (False, i + 1)
            if fmt == 2:
                if sub + 12 > gsub_end:
                    return (False, i + 1)
                var cov_idx = self.coverage_index(sub + self.u16(sub + 2), gid)
                if cov_idx < 0:
                    return (False, i + 1)
                var back_cdef = sub + self.u16(sub + 4)
                var in_cdef = sub + self.u16(sub + 6)
                var look_cdef = sub + self.u16(sub + 8)
                var cset_cnt = self.u16(sub + 10)
                var cls0 = self.class_of(in_cdef, gid)
                if cls0 < 0 or cls0 >= cset_cnt or sub + 14 + cls0 * 2 > gsub_end:
                    return (False, i + 1)
                var cset_rel = self.u16(sub + 12 + cls0 * 2)
                if cset_rel == 0:
                    return (False, i + 1)
                var cset = sub + cset_rel
                if cset < 0 or cset + 2 > gsub_end:
                    return (False, i + 1)
                var rcnt = self.u16(cset)
                if rcnt > (gsub_end - cset - 2) // 2:
                    return (False, i + 1)
                for ri in range(rcnt):
                    if budget <= 0:
                        break
                    budget -= 1
                    var rule = cset + self.u16(cset + 2 + ri * 2)
                    if rule < 0 or rule + 2 > gsub_end:
                        continue
                    var nb = self.u16(rule)
                    var at = rule + 2
                    if nb > (gsub_end - at) // 2:
                        continue
                    var ok = True
                    var bcur = i
                    for k in range(nb):
                        if budget <= 0:
                            ok = False
                            break
                        budget -= 1
                        var prev = self._prev_non_ignored(glyphs, bcur - 1, lflag, mfs, budget)
                        if prev < 0 or self.class_of(back_cdef, glyphs[prev].glyph_id) != self.u16(at + k * 2):
                            ok = False
                            break
                        bcur = prev
                    at += nb * 2
                    if at + 2 > gsub_end:
                        continue
                    var ni = self.u16(at)
                    at += 2
                    if ni < 1 or ni - 1 > (gsub_end - at) // 2:
                        continue
                    var match_pos = List[Int](capacity=ni)
                    match_pos.append(i)
                    var fcur = i
                    if ok:
                        for k in range(ni - 1):
                            if budget <= 0:
                                ok = False
                                break
                            budget -= 1
                            var nxt = self._next_non_ignored(glyphs, fcur + 1, lflag, mfs, budget)
                            if nxt < 0 or self.class_of(in_cdef, glyphs[nxt].glyph_id) != self.u16(at + k * 2):
                                ok = False
                                break
                            match_pos.append(nxt)
                            fcur = nxt
                    at += (ni - 1) * 2
                    if at + 2 > gsub_end:
                        continue
                    var nl = self.u16(at)
                    at += 2
                    if nl > (gsub_end - at) // 2:
                        continue
                    if ok:
                        var lcur = fcur
                        for k in range(nl):
                            if budget <= 0:
                                ok = False
                                break
                            budget -= 1
                            var nxt = self._next_non_ignored(glyphs, lcur + 1, lflag, mfs, budget)
                            if nxt < 0 or self.class_of(look_cdef, glyphs[nxt].glyph_id) != self.u16(at + k * 2):
                                ok = False
                                break
                            lcur = nxt
                    at += nl * 2
                    if at + 2 > gsub_end:
                        continue
                    var scnt = self.u16(at)
                    if scnt > (gsub_end - at - 2) // 4:
                        continue
                    if ok:
                        var recs = self._read_seq_lookups(at + 2, scnt, gsub_end)
                        self._apply_seq_lookups(glyphs, match_pos, recs, lookup_list, lookup_count, depth, gsub_end, budget, max_glyphs)
                        return (True, max(i + 1, match_pos[len(match_pos) - 1] + 1))
                return (False, i + 1)
            if fmt == 3:
                if sub + 4 > gsub_end:
                    return (False, i + 1)
                var nb = self.u16(sub + 2)
                var at = sub + 4
                if nb > (gsub_end - at) // 2:
                    return (False, i + 1)
                var ok = True
                var bcur = i
                for k in range(nb):
                    if budget <= 0:
                        ok = False
                        break
                    budget -= 1
                    var prev = self._prev_non_ignored(glyphs, bcur - 1, lflag, mfs, budget)
                    if prev < 0 or self.coverage_index(sub + self.u16(at + k * 2), glyphs[prev].glyph_id) < 0:
                        ok = False
                        break
                    bcur = prev
                at += nb * 2
                if at + 2 > gsub_end:
                    return (False, i + 1)
                var ni = self.u16(at)
                at += 2
                if ni <= 0 or ni > (gsub_end - at) // 2:
                    return (False, i + 1)
                var match_pos = List[Int](capacity=ni)
                match_pos.append(i)
                var fcur = i
                if ok:
                    if self.coverage_index(sub + self.u16(at), gid) < 0:
                        ok = False
                    else:
                        for k in range(1, ni):
                            if budget <= 0:
                                ok = False
                                break
                            budget -= 1
                            var nxt = self._next_non_ignored(glyphs, fcur + 1, lflag, mfs, budget)
                            if nxt < 0 or self.coverage_index(sub + self.u16(at + k * 2), glyphs[nxt].glyph_id) < 0:
                                ok = False
                                break
                            match_pos.append(nxt)
                            fcur = nxt
                at += ni * 2
                if at + 2 > gsub_end:
                    return (False, i + 1)
                var nl = self.u16(at)
                at += 2
                if nl > (gsub_end - at) // 2:
                    return (False, i + 1)
                if ok:
                    var lcur = fcur
                    for k in range(nl):
                        if budget <= 0:
                            ok = False
                            break
                        budget -= 1
                        var nxt = self._next_non_ignored(glyphs, lcur + 1, lflag, mfs, budget)
                        if nxt < 0 or self.coverage_index(sub + self.u16(at + k * 2), glyphs[nxt].glyph_id) < 0:
                            ok = False
                            break
                        lcur = nxt
                at += nl * 2
                if at + 2 > gsub_end:
                    return (False, i + 1)
                var scnt = self.u16(at)
                if scnt > (gsub_end - at - 2) // 4:
                    return (False, i + 1)
                if ok:
                    var recs = self._read_seq_lookups(at + 2, scnt, gsub_end)
                    self._apply_seq_lookups(glyphs, match_pos, recs, lookup_list, lookup_count, depth, gsub_end, budget, max_glyphs)
                    return (True, max(i + 1, match_pos[len(match_pos) - 1] + 1))
                return (False, i + 1)
        return (False, i + 1)


def bit_count(value: Int) -> Int:
    var count = 0
    var v = value
    while v != 0:
        count += v & 1
        v >>= 1
    return count


def round_half_up(value: Float32) -> Float32:
    var whole = Float32(Int(value))
    if value >= 0:
        return whole + (Float32(1) if value - whole >= 0.5 else Float32(0))
    return whole - (Float32(1) if whole - value > 0.5 else Float32(0))


def sort_ints(mut values: List[Int]):
    for i in range(1, len(values)):
        var v = values[i]
        var j = i - 1
        while j >= 0 and values[j] > v:
            values[j + 1] = values[j]
            j -= 1
        values[j + 1] = v


def interpolate_untouched(original: List[Float32], touched: List[Bool], mut deltas: List[Float32], ends: List[Int]):
    """IUP along one axis, contour by contour (gvar, "Inferred deltas for
    un-referenced point numbers")."""
    var start = 0
    for contour in range(len(ends)):
        var end = ends[contour]
        if end >= len(original) - 4 or end < start:
            break
        var first_touched = -1
        for p in range(start, end + 1):
            if touched[p]:
                first_touched = p
                break
        if first_touched < 0:
            start = end + 1
            continue
        var span = end - start + 1
        var p = first_touched
        for _ in range(span):
            # Find the next touched point after p (cyclically).
            var q = p
            var gap = 0
            while True:
                q = start + (q - start + 1) % span
                gap += 1
                if touched[q] or gap > span:
                    break
            if gap > 1:
                var u = start + (p - start + 1) % span
                while u != q:
                    deltas[u] = infer_delta(original[u], original[p], original[q], deltas[p], deltas[q])
                    u = start + (u - start + 1) % span
            p = q
            if p == first_touched:
                break
        start = end + 1


def infer_delta(value: Float32, a: Float32, b: Float32, da: Float32, db: Float32) -> Float32:
    var low = a
    var high = b
    var dl = da
    var dh = db
    if low > high:
        low = b
        high = a
        dl = db
        dh = da
    if value <= low:
        return dl
    if value >= high:
        return dh
    if high == low:
        return dl if da == db else Float32(0)
    return dl + (dh - dl) * (value - low) / (high - low)
