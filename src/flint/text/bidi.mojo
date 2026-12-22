"""Unicode Bidirectional Algorithm (UAX #9) & Arabic Contextual Joining (`flint.text.bidi`).

Provides:
- `bidi_class(code)` & `bidi_mirror(code)`
- `resolve_bidi(codes, base_dir=BIDI_AUTO)` implementing P2/P3, X1-X10, W1-W7, N0 paired brackets, N1-N2, I1-I2
- `reorder_line(resolved, line_start, line_end)` implementing L1 trailing whitespace reset & L2 level reversal
- `arabic_joining_type(code)` & `compute_arabic_forms(codes)` implementing Unicode Arabic joining R1-R7
"""

# Paragraph base direction hints
comptime BIDI_AUTO: Int = -1
comptime BIDI_LTR: Int = 0
comptime BIDI_RTL: Int = 1

# UAX #9 Bidirectional character classes
comptime BIDI_L: Int = 0
comptime BIDI_R: Int = 1
comptime BIDI_AL: Int = 2
comptime BIDI_EN: Int = 3
comptime BIDI_ES: Int = 4
comptime BIDI_ET: Int = 5
comptime BIDI_AN: Int = 6
comptime BIDI_CS: Int = 7
comptime BIDI_NSM: Int = 8
comptime BIDI_BN: Int = 9
comptime BIDI_B: Int = 10
comptime BIDI_S: Int = 11
comptime BIDI_WS: Int = 12
comptime BIDI_ON: Int = 13
comptime BIDI_LRE: Int = 14
comptime BIDI_LRO: Int = 15
comptime BIDI_RLE: Int = 16
comptime BIDI_RLO: Int = 17
comptime BIDI_PDF: Int = 18
comptime BIDI_LRI: Int = 19
comptime BIDI_RLI: Int = 20
comptime BIDI_FSI: Int = 21
comptime BIDI_PDI: Int = 22

# Arabic contextual joining types & forms
comptime ARABIC_JOIN_U: Int = 0
comptime ARABIC_JOIN_R: Int = 1
comptime ARABIC_JOIN_D: Int = 2
comptime ARABIC_JOIN_L: Int = 3
comptime ARABIC_JOIN_C: Int = 4
comptime ARABIC_JOIN_T: Int = 5

comptime FORM_ISOL: Int = 0
comptime FORM_INIT: Int = 1
comptime FORM_MEDI: Int = 2
comptime FORM_FINA: Int = 3

# UAX #29 Grapheme Cluster Break classes (4 bits: 0..15)
comptime GCB_OTHER: Int = 0
comptime GCB_CR: Int = 1
comptime GCB_LF: Int = 2
comptime GCB_CONTROL: Int = 3
comptime GCB_EXTEND: Int = 4
comptime GCB_ZWJ: Int = 5
comptime GCB_RI: Int = 6
comptime GCB_PREPEND: Int = 7
comptime GCB_SPACING_MARK: Int = 8
comptime GCB_L: Int = 9
comptime GCB_V: Int = 10
comptime GCB_T: Int = 11
comptime GCB_LV: Int = 12
comptime GCB_LVT: Int = 13

# UAX #14 Line Break classes (5 bits: 0..31)
comptime LB_AL: Int = 0   # Alphabetic
comptime LB_BK: Int = 1   # Mandatory break
comptime LB_CR: Int = 2   # Carriage return
comptime LB_LF: Int = 3   # Line feed
comptime LB_CM: Int = 4   # Combining mark
comptime LB_GL: Int = 5   # Glue (NBSP, WJ)
comptime LB_SP: Int = 6   # Space
comptime LB_BA: Int = 7   # Break after (hyphen/dash/en-dash/em-dash)
comptime LB_OP: Int = 8   # Open punctuation
comptime LB_CL: Int = 9   # Close punctuation
comptime LB_EX: Int = 10  # Exclamation / interrogation
comptime LB_ID: Int = 11  # Ideographic (CJK)
comptime LB_NS: Int = 12  # Nonstarter (CJK kinsoku)
comptime LB_ZW: Int = 13  # Zero-width space
comptime LB_ZWJ: Int = 14 # Zero-width joiner
comptime LB_RI: Int = 15  # Regional indicator
comptime LB_EB: Int = 16  # Emoji base
comptime LB_EM: Int = 17  # Emoji modifier
comptime LB_NU: Int = 18  # Numeric

# UAX #24 Compact Script IDs (5 bits: 0..31)
comptime SCRIPT_COMMON: Int = 0
comptime SCRIPT_INHERITED: Int = 1
comptime SCRIPT_LATN: Int = 2
comptime SCRIPT_GREK: Int = 3
comptime SCRIPT_CYRL: Int = 4
comptime SCRIPT_HEBR: Int = 5
comptime SCRIPT_ARAB: Int = 6
comptime SCRIPT_DEVA: Int = 7
comptime SCRIPT_BENG: Int = 8
comptime SCRIPT_TAML: Int = 9
comptime SCRIPT_THAI: Int = 10
comptime SCRIPT_KHMR: Int = 11
comptime SCRIPT_MYMR: Int = 12
comptime SCRIPT_KANA: Int = 13
comptime SCRIPT_HANG: Int = 14
comptime SCRIPT_HANI: Int = 15

# Bitpacked UInt32 Unicode property layout:
#   bits  0.. 4 (5): UAX #9 BiDi class
#   bits  5.. 8 (4): UAX #29 GCB class
#   bits  9..13 (5): UAX #14 Line Break class
#   bits 14..18 (5): UAX #24 Script ID
#   bits 19..21 (3): Arabic Joining Type
#   bit  22     (1): Extended_Pictographic
#   bit  23     (1): Indic Virama / Halant / Coeng (InCB=Linker)
comptime _PROP_BIDI_MASK: UInt32 = 0x1F
comptime _PROP_GCB_SHIFT: UInt32 = 5
comptime _PROP_GCB_MASK: UInt32 = 0x0F
comptime _PROP_LB_SHIFT: UInt32 = 9
comptime _PROP_LB_MASK: UInt32 = 0x1F
comptime _PROP_SCRIPT_SHIFT: UInt32 = 14
comptime _PROP_SCRIPT_MASK: UInt32 = 0x1F
comptime _PROP_JOIN_SHIFT: UInt32 = 19
comptime _PROP_JOIN_MASK: UInt32 = 0x07
comptime _PROP_EXT_PICT_BIT: UInt32 = 1 << 22
comptime _PROP_VIRAMA_BIT: UInt32 = 1 << 23


@always_inline
def _pack_unicode_prop(
    bidi: Int,
    gcb: Int,
    lb: Int,
    script: Int,
    join: Int,
    ext_pict: Bool,
    virama: Bool,
) -> UInt32:
    var w = UInt32(bidi & 0x1F)
    w |= UInt32(gcb & 0x0F) << _PROP_GCB_SHIFT
    w |= UInt32(lb & 0x1F) << _PROP_LB_SHIFT
    w |= UInt32(script & 0x1F) << _PROP_SCRIPT_SHIFT
    w |= UInt32(join & 0x07) << _PROP_JOIN_SHIFT
    if ext_pict:
        w |= _PROP_EXT_PICT_BIT
    if virama:
        w |= _PROP_VIRAMA_BIT
    return w


@always_inline
def is_indic_virama(code: Int) -> Bool:
    """Returns True for Indic Halant/Virama/Coeng/Asat conjunct linkers."""
    return (
        code == 0x094D      # Devanagari Virama
        or code == 0x09CD   # Bengali Virama
        or code == 0x0A4D   # Gurmukhi Virama
        or code == 0x0ACD   # Gujarati Virama
        or code == 0x0B4D   # Oriya Virama
        or code == 0x0BCD   # Tamil Virama
        or code == 0x0C4D   # Telugu Virama
        or code == 0x0CCD   # Kannada Virama
        or code == 0x0D4D   # Malayalam Virama
        or code == 0x1039   # Myanmar Virama
        or code == 0x17D2   # Khmer Coeng
    )


@always_inline
def is_indic_consonant(code: Int) -> Bool:
    """Returns True for Indic/SEA consonant bases participating in Virama conjuncts."""
    return (
        (code >= 0x0915 and code <= 0x0939) or (code >= 0x0958 and code <= 0x095F)  # Devanagari
        or (code >= 0x0995 and code <= 0x09B9) or (code >= 0x09DC and code <= 0x09DF)  # Bengali
        or (code >= 0x0B95 and code <= 0x0BB9)  # Tamil
        or (code >= 0x1000 and code <= 0x1021)  # Myanmar
        or (code >= 0x1780 and code <= 0x17A2)  # Khmer
    )


@always_inline
def is_extended_pictographic(code: Int) -> Bool:
    """Compact Unicode Extended_Pictographic predicate (emoji bases for UAX #29 GB11)."""
    if code == 0x00A9 or code == 0x00AE or code == 0x203C or code == 0x2049 or code == 0x2122 or code == 0x2139:
        return True
    if (code >= 0x2194 and code <= 0x2199) or (code >= 0x21A9 and code <= 0x21AA):
        return True
    if (code >= 0x231A and code <= 0x231B) or code == 0x2328 or code == 0x23CF or (code >= 0x23E9 and code <= 0x23F3) or (code >= 0x23F8 and code <= 0x23FA):
        return True
    if code == 0x24C2 or (code >= 0x25AA and code <= 0x25AB) or code == 0x25B6 or code == 0x25C0 or (code >= 0x25FB and code <= 0x25FE):
        return True
    if (code >= 0x2600 and code <= 0x27BF) or (code >= 0x2934 and code <= 0x2935) or (code >= 0x2B05 and code <= 0x2B07) or (code >= 0x2B1B and code <= 0x2B1C) or code == 0x2B50 or code == 0x2B55:
        return True
    if code == 0x3030 or code == 0x303D or code == 0x3297 or code == 0x3299:
        return True
    if code >= 0x1F000 and code <= 0x1FAFF:
        return True
    return False


def _compute_gcb(code: Int) -> Int:
    if code == 0x0D:
        return GCB_CR
    if code == 0x0A:
        return GCB_LF
    if code == 0x200D:
        return GCB_ZWJ
    if code >= 0x1F1E6 and code <= 0x1F1FF:
        return GCB_RI
    if (code >= 0x0000 and code <= 0x001F) or (code >= 0x007F and code <= 0x009F) or code == 0x00AD or code == 0x200B or code == 0x2028 or code == 0x2029 or code == 0x2060 or (code >= 0x2066 and code <= 0x2069) or code == 0xFEFF:
        return GCB_CONTROL
    if code == 0x200C or (code >= 0x1F3FB and code <= 0x1F3FF):  # ZWNJ + Emoji skin-tone modifiers
        return GCB_EXTEND
    if _is_nsm(code) or is_indic_virama(code):
        return GCB_EXTEND
    # Combining marks & variation selectors across BMP + Plane 14 tags
    if (
        (code >= 0x0900 and code <= 0x0902) or code == 0x093A or code == 0x093C
        or (code >= 0x0941 and code <= 0x0948) or (code >= 0x0951 and code <= 0x0957)
        or (code >= 0x0962 and code <= 0x0963)
        or (code >= 0x0981 and code <= 0x0983) or code == 0x09BC
        or (code >= 0x09C1 and code <= 0x09C4) or code == 0x09D7
        or code == 0x0B82 or code == 0x0BC0 or code == 0x0BD7
        or code == 0x0E31 or (code >= 0x0E34 and code <= 0x0E3A) or (code >= 0x0E47 and code <= 0x0E4E)
        or (code >= 0x102D and code <= 0x1030) or (code >= 0x1032 and code <= 0x1037) or code == 0x103A
        or (code >= 0x17B7 and code <= 0x17BD) or code == 0x17C6 or (code >= 0x17C9 and code <= 0x17D3) or code == 0x17DD
        or (code >= 0x1AB0 and code <= 0x1AFF) or (code >= 0x1DC0 and code <= 0x1DFF)
        or (code >= 0xE0100 and code <= 0xE01EF) or (code >= 0xE0020 and code <= 0xE007F)
    ):
        return GCB_EXTEND
    # Indic / SEA SpacingMark (dependent vowel signs that stay glued to base consonant)
    if (
        code == 0x0903 or (code >= 0x093B and code <= 0x0940 and code != 0x093C)
        or (code >= 0x0949 and code <= 0x094C) or (code >= 0x094E and code <= 0x094F)
        or (code >= 0x09BE and code <= 0x09C0) or (code >= 0x09C7 and code <= 0x09CC)
        or (code >= 0x0BBE and code <= 0x0BBF) or (code >= 0x0BC1 and code <= 0x0BCC)
        or code == 0x102B or code == 0x102C or code == 0x1031 or (code >= 0x103B and code <= 0x103E)
        or code == 0x17B6 or (code >= 0x17BE and code <= 0x17C5) or code == 0x17C7 or code == 0x17C8
    ):
        return GCB_SPACING_MARK
    # Prepend characters (Arabic signs, etc.)
    if (code >= 0x0600 and code <= 0x0605) or code == 0x06DD or code == 0x070F:
        return GCB_PREPEND
    # Hangul Jamo & Syllables
    if (code >= 0x1100 and code <= 0x115F) or (code >= 0xA960 and code <= 0xA97C):
        return GCB_L
    if (code >= 0x1160 and code <= 0x11A7) or (code >= 0xD7B0 and code <= 0xD7C6):
        return GCB_V
    if (code >= 0x11A8 and code <= 0x11FF) or (code >= 0xD7CB and code <= 0xD7FB):
        return GCB_T
    if code >= 0xAC00 and code <= 0xD7A3:
        if (code - 0xAC00) % 28 == 0:
            return GCB_LV
        return GCB_LVT
    return GCB_OTHER


def _compute_lb(code: Int, gcb: Int) -> Int:
    if code == 0x0A:
        return LB_LF
    if code == 0x0D:
        return LB_CR
    if code == 0x0B or code == 0x0C or code == 0x85 or code == 0x2028 or code == 0x2029:
        return LB_BK
    if code == 0x200B:
        return LB_ZW
    if code == 0x200D:
        return LB_ZWJ
    if code == 0xA0 or code == 0x2060 or code == 0x202F or code == 0xFEFF:
        return LB_GL
    if code == 0x20 or code == 0x09 or code == 0x3000:
        return LB_SP
    if gcb == GCB_EXTEND or gcb == GCB_SPACING_MARK:
        return LB_CM
    if gcb == GCB_RI:
        return LB_RI
    if code >= 0x1F3FB and code <= 0x1F3FF:
        return LB_EM
    if code == 0x2D or code == 0x2010 or code == 0x2013 or code == 0x2014:
        return LB_BA
    if code == 0x21 or code == 0x3F or code == 0xFF01 or code == 0xFF1F:
        return LB_EX
    if (
        code == 0x28 or code == 0x5B or code == 0x7B or code == 0xAB or code == 0xBF
        or code == 0xA1 or code == 0x2018 or code == 0x201C or code == 0x3008 or code == 0x300A
        or code == 0x300C or code == 0x300E or code == 0x3010 or code == 0x3014 or code == 0x3016
        or code == 0x3018 or code == 0x301A or code == 0xFF08 or code == 0xFF3B or code == 0xFF5B
        or code == 0xFF62
    ):
        return LB_OP
    if (
        code == 0x2E or code == 0x2C or code == 0x3B or code == 0x3A or code == 0x29
        or code == 0x5D or code == 0x7D or code == 0xBB or code == 0x2026 or code == 0x2019
        or code == 0x201D or code == 0x060C or code == 0x061B or code == 0x061F
        or code == 0x3001 or code == 0x3002 or code == 0x3009 or code == 0x300B
        or code == 0x300D or code == 0x300F or code == 0x3011 or code == 0x3015
        or code == 0x3017 or code == 0x3019 or code == 0x301B or code == 0xFF09
        or code == 0xFF0C or code == 0xFF0E or code == 0xFF1A or code == 0xFF1B
        or code == 0xFF3D or code == 0xFF5D or code == 0xFF61 or code == 0xFF63 or code == 0xFF64
    ):
        return LB_CL
    if code == 0x30FB or code == 0x30FC:
        return LB_NS
    if (code >= 0x30 and code <= 0x39) or (code >= 0x0660 and code <= 0x0669) or (code >= 0x06F0 and code <= 0x06F9):
        return LB_NU
    if (
        (code >= 0x1100 and code <= 0x11FF)
        or (code >= 0x2E80 and code <= 0x2FDF)
        or (code >= 0x3040 and code <= 0x31FF)
        or (code >= 0x3400 and code <= 0x9FFF)
        or (code >= 0xAC00 and code <= 0xD7AF)
        or (code >= 0xF900 and code <= 0xFAFF)
        or (code >= 0xFF65 and code <= 0xFF9F)
        or (code >= 0x20000 and code <= 0x2FA1F)
    ):
        return LB_ID
    if is_extended_pictographic(code):
        return LB_EB
    return LB_AL


def _compute_script_id(code: Int) -> Int:
    if (code >= 0x0600 and code <= 0x06FF) or (code >= 0x0750 and code <= 0x077F) or (code >= 0x08A0 and code <= 0x08FF) or (code >= 0xFB50 and code <= 0xFDFF) or (code >= 0xFE70 and code <= 0xFEFF):
        return SCRIPT_ARAB
    if (code >= 0x0590 and code <= 0x05FF) or (code >= 0xFB1D and code <= 0xFB4F):
        return SCRIPT_HEBR
    if (code >= 0x0900 and code <= 0x097F) or (code >= 0xA8E0 and code <= 0xA8FF):
        return SCRIPT_DEVA
    if code >= 0x0980 and code <= 0x09FF:
        return SCRIPT_BENG
    if code >= 0x0B80 and code <= 0x0BFF:
        return SCRIPT_TAML
    if code >= 0x0E00 and code <= 0x0E7F:
        return SCRIPT_THAI
    if (code >= 0x1780 and code <= 0x17FF) or (code >= 0x19E0 and code <= 0x19FF):
        return SCRIPT_KHMR
    if (code >= 0x1000 and code <= 0x109F) or (code >= 0xAA60 and code <= 0xAA7F):
        return SCRIPT_MYMR
    if (code >= 0x3040 and code <= 0x30FF) or (code >= 0x31F0 and code <= 0x31FF):
        return SCRIPT_KANA
    if (code >= 0xAC00 and code <= 0xD7AF) or (code >= 0x1100 and code <= 0x11FF):
        return SCRIPT_HANG
    if (code >= 0x4E00 and code <= 0x9FFF) or (code >= 0x3400 and code <= 0x4DBF) or (code >= 0xF900 and code <= 0xFAFF):
        return SCRIPT_HANI
    if code >= 0x0400 and code <= 0x052F:
        return SCRIPT_CYRL
    if (code >= 0x0370 and code <= 0x03FF) or (code >= 0x1F00 and code <= 0x1FFF):
        return SCRIPT_GREK
    if (code >= 0x0041 and code <= 0x024F) or (code >= 0x1E00 and code <= 0x1EFF):
        return SCRIPT_LATN
    if _is_nsm(code) or (code >= 0x200C and code <= 0x200D):
        return SCRIPT_INHERITED
    return SCRIPT_COMMON


# Compact 2-stage bitpacked LUT for fast ASCII + Latin-1 + Arabic/Hebrew/Combining blocks (0..0x06FF)
comptime _UNI_FAST_PAGES: Int = 7   # 7 * 256 = 1792 codepoints (0x0000..0x06FF: ASCII, Latin, Greek, Cyrillic, Hebrew, Arabic)
comptime _UNI_FAST_LIMIT: Int = _UNI_FAST_PAGES * 256


def _build_fast_prop_table() -> Array[UInt32, _UNI_FAST_LIMIT]:
    var tbl = Array[UInt32, _UNI_FAST_LIMIT](fill=UInt32(0))
    for cp in range(_UNI_FAST_LIMIT):
        var bc = _bidi_class_uncached(cp)
        var gcb = _compute_gcb(cp)
        var lb = _compute_lb(cp, gcb)
        var sc = _compute_script_id(cp)
        var jt = _arabic_joining_type_uncached(cp)
        tbl[cp] = _pack_unicode_prop(bc, gcb, lb, sc, jt, is_extended_pictographic(cp), is_indic_virama(cp))
    return tbl^


comptime _UNI_FAST_TABLE: Array[UInt32, _UNI_FAST_LIMIT] = _build_fast_prop_table()


def unicode_prop_word(code: Int) -> UInt32:
    """Returns the bitpacked UAX #9/#14/#24/#29 + Arabic joining property word for `code`."""
    if code >= 0 and code < _UNI_FAST_LIMIT:
        var fast = materialize[_UNI_FAST_TABLE]()
        return fast[code]
    var bc = _bidi_class_uncached(code)
    var gcb = _compute_gcb(code)
    var lb = _compute_lb(code, gcb)
    var sc = _compute_script_id(code)
    var jt = _arabic_joining_type_uncached(code)
    return _pack_unicode_prop(bc, gcb, lb, sc, jt, is_extended_pictographic(code), is_indic_virama(code))


@always_inline
def grapheme_break_class(code: Int) -> Int:
    """Returns UAX #29 `GCB_*` class from the bitpacked Unicode table."""
    return Int((unicode_prop_word(code) >> _PROP_GCB_SHIFT) & _PROP_GCB_MASK)


@always_inline
def line_break_class(code: Int) -> Int:
    """Returns UAX #14 `LB_*` class from the bitpacked Unicode table."""
    return Int((unicode_prop_word(code) >> _PROP_LB_SHIFT) & _PROP_LB_MASK)


@always_inline
def unicode_script_id(code: Int) -> Int:
    """Returns UAX #24 `SCRIPT_*` ID from the bitpacked Unicode table."""
    return Int((unicode_prop_word(code) >> _PROP_SCRIPT_SHIFT) & _PROP_SCRIPT_MASK)


def is_grapheme_boundary(codes: List[Int], index: Int) -> Bool:
    """Full UAX #29 extended grapheme cluster boundary check at `index` (`0 <= index <= len(codes)`).
    Never splits CRLF, combining marks, variation selectors, Hangul Jamo syllables, Regional Indicator
    flag pairs, Extended_Pictographic ZWJ emoji sequences (GB11), or Indic Virama conjuncts (GB9c)."""
    var n = len(codes)
    if index <= 0 or index >= n:
        return True
    var c_prev = codes[index - 1]
    var c_cur = codes[index]
    var p_prev = unicode_prop_word(c_prev)
    var p_cur = unicode_prop_word(c_cur)
    var g_prev = Int((p_prev >> _PROP_GCB_SHIFT) & _PROP_GCB_MASK)
    var g_cur = Int((p_cur >> _PROP_GCB_SHIFT) & _PROP_GCB_MASK)

    # GB3: CR x LF
    if g_prev == GCB_CR and g_cur == GCB_LF:
        return False
    # GB4 / GB5: (Control|CR|LF) ÷ / ÷ (Control|CR|LF)
    if g_prev == GCB_CONTROL or g_prev == GCB_CR or g_prev == GCB_LF:
        return True
    if g_cur == GCB_CONTROL or g_cur == GCB_CR or g_cur == GCB_LF:
        return True
    # GB6..GB8: Hangul syllable sequences
    if g_prev == GCB_L and (g_cur == GCB_L or g_cur == GCB_V or g_cur == GCB_LV or g_cur == GCB_LVT):
        return False
    if (g_prev == GCB_LV or g_prev == GCB_V) and (g_cur == GCB_V or g_cur == GCB_T):
        return False
    if (g_prev == GCB_LVT or g_prev == GCB_T) and g_cur == GCB_T:
        return False
    # GB9: x (Extend | ZWJ)
    if g_cur == GCB_EXTEND or g_cur == GCB_ZWJ:
        return False
    # GB9a: x SpacingMark
    if g_cur == GCB_SPACING_MARK:
        return False
    # GB9b: Prepend x
    if g_prev == GCB_PREPEND:
        return False
    # GB9c: Indic conjunct clusters (Consonant + Extend* + Virama + Extend* x Consonant)
    if is_indic_consonant(c_cur):
        var k = index - 1
        var saw_virama = False
        while k >= 0:
            var ck = codes[k]
            if is_indic_virama(ck):
                saw_virama = True
                k -= 1
                continue
            var gk = grapheme_break_class(ck)
            if gk == GCB_EXTEND or gk == GCB_ZWJ:
                k -= 1
                continue
            if saw_virama and is_indic_consonant(ck):
                return False
            break
    # GB11: Extended_Pictographic Extend* ZWJ x Extended_Pictographic
    if g_prev == GCB_ZWJ and (p_cur & _PROP_EXT_PICT_BIT) != 0:
        var k = index - 2
        while k >= 0 and grapheme_break_class(codes[k]) == GCB_EXTEND:
            k -= 1
        if k >= 0 and (unicode_prop_word(codes[k]) & _PROP_EXT_PICT_BIT) != 0:
            return False
    # GB12 / GB13: sot (RI RI)* RI x RI
    if g_prev == GCB_RI and g_cur == GCB_RI:
        var ri_run = 0
        var k = index - 1
        while k >= 0 and grapheme_break_class(codes[k]) == GCB_RI:
            ri_run += 1
            k -= 1
        if (ri_run & 1) == 1:
            return False
    return True


def next_grapheme_boundary(codes: List[Int], index: Int) -> Int:
    """Advances `index` to the next UAX #29 grapheme cluster boundary."""
    var n = len(codes)
    if index >= n:
        return n
    var pos = max(0, index) + 1
    while pos < n and not is_grapheme_boundary(codes, pos):
        pos += 1
    return pos


def prev_grapheme_boundary(codes: List[Int], index: Int) -> Int:
    """Moves `index` backward to the previous UAX #29 grapheme cluster boundary."""
    var n = len(codes)
    if index <= 0:
        return 0
    var pos = min(n, index) - 1
    while pos > 0 and not is_grapheme_boundary(codes, pos):
        pos -= 1
    return pos


@fieldwise_init
struct BidiRun(Copyable, ImplicitlyCopyable, Movable):
    var start: Int
    var end: Int
    var level: Int

    def is_rtl(self) -> Bool:
        return (self.level & 1) == 1


struct BidiResolved(Copyable, Movable):
    var base_level: Int
    var types: List[Int]
    var levels: List[Int]

    def __init__(out self, base_level: Int = 0):
        self.base_level = base_level
        self.types = List[Int]()
        self.levels = List[Int]()


def _is_nsm(code: Int) -> Bool:
    if code >= 0x0300 and code <= 0x036F:
        return True
    if code >= 0x0483 and code <= 0x0489:
        return True
    if (code >= 0x0591 and code <= 0x05BD) or code == 0x05BF or (code >= 0x05C1 and code <= 0x05C2) or (code >= 0x05C4 and code <= 0x05C5) or code == 0x05C7:
        return True
    if (code >= 0x0610 and code <= 0x061A) or (code >= 0x064B and code <= 0x065F) or code == 0x0670:
        return True
    if (code >= 0x06D6 and code <= 0x06DC) or (code >= 0x06DF and code <= 0x06E4) or (code >= 0x06E7 and code <= 0x06E8) or (code >= 0x06EA and code <= 0x06ED):
        return True
    if (code >= 0x20D0 and code <= 0x20FF) or (code >= 0xFE00 and code <= 0xFE0F) or (code >= 0xFE20 and code <= 0xFE2F):
        return True
    return False


def bidi_class(code: Int) -> Int:
    return Int(unicode_prop_word(code) & _PROP_BIDI_MASK)


def _bidi_class_uncached(code: Int) -> Int:
    if code == 0x202A: return BIDI_LRE
    if code == 0x202B: return BIDI_RLE
    if code == 0x202C: return BIDI_PDF
    if code == 0x202D: return BIDI_LRO
    if code == 0x202E: return BIDI_RLO
    if code == 0x2066: return BIDI_LRI
    if code == 0x2067: return BIDI_RLI
    if code == 0x2068: return BIDI_FSI
    if code == 0x2069: return BIDI_PDI
    if code == 0x200E: return BIDI_L
    if code == 0x200F: return BIDI_R
    if code == 0x061C: return BIDI_AL
    if code == 0x0A or code == 0x0D or (code >= 0x1C and code <= 0x1E) or code == 0x85 or code == 0x2029:
        return BIDI_B
    if code == 0x09 or code == 0x0B or code == 0x1F:
        return BIDI_S
    if code == 0x20 or code == 0x0C or code == 0x1680 or (code >= 0x2000 and code <= 0x200A) or code == 0x2028 or code == 0x205F or code == 0x3000:
        return BIDI_WS
    if code == 0xAD or (code >= 0x200B and code <= 0x200D) or (code >= 0x2060 and code <= 0x2064) or code == 0xFEFF:
        return BIDI_BN
    if code >= 0 and code < 0x20:
        return BIDI_BN
    if _is_nsm(code):
        return BIDI_NSM
    if code == 0x2C or code == 0x2E or code == 0x2F or code == 0x3A or code == 0xA0 or code == 0x060C or code == 0x2044 or code == 0xFF0C or code == 0xFF0E or code == 0xFF0F or code == 0xFF1A:
        return BIDI_CS
    if code == 0x2B or code == 0x2D or code == 0x2212 or code == 0xFF0B or code == 0xFF0D:
        return BIDI_ES
    if (code >= 0x23 and code <= 0x25) or (code >= 0xA2 and code <= 0xA5) or code == 0xB0 or code == 0xB1 or code == 0x0609 or code == 0x060A or code == 0x066A or (code >= 0x2030 and code <= 0x2034) or (code >= 0x20A0 and code <= 0x20CF) or code == 0xFF03 or code == 0xFF04 or code == 0xFF05:
        return BIDI_ET
    if (code >= 0x30 and code <= 0x39) or code == 0xB2 or code == 0xB3 or code == 0xB9 or (code >= 0x06F0 and code <= 0x06F9) or (code >= 0xFF10 and code <= 0xFF19):
        return BIDI_EN
    if (code >= 0x0660 and code <= 0x0669) or code == 0x066B or code == 0x066C:
        return BIDI_AN
    if (code >= 0x0600 and code <= 0x06FF) or (code >= 0x0750 and code <= 0x077F) or (code >= 0x0870 and code <= 0x08FF) or (code >= 0xFB50 and code <= 0xFDFF) or (code >= 0xFE70 and code <= 0xFEFF) or (code >= 0x1EE00 and code <= 0x1EEFF):
        if code == 0x060E or code == 0x060F or code == 0x06DE or code == 0x06E9 or code == 0xFD3E or code == 0xFD3F:
            return BIDI_ON
        return BIDI_AL
    if (code >= 0x0590 and code <= 0x05FF) or (code >= 0x0700 and code <= 0x074F) or (code >= 0x0780 and code <= 0x085F) or (code >= 0xFB1D and code <= 0xFB4F) or (code >= 0x10800 and code <= 0x10FFF) or (code >= 0x1E800 and code <= 0x1EFFF):
        return BIDI_R
    if (code >= 0x21 and code <= 0x2F) or (code >= 0x3A and code <= 0x40) or (code >= 0x5B and code <= 0x60) or (code >= 0x7B and code <= 0x7E) or (code >= 0xA1 and code <= 0xBF) or (code >= 0x2010 and code <= 0x2027) or (code >= 0x2035 and code <= 0x205E) or (code >= 0x2190 and code <= 0x2BFF) or (code >= 0x3001 and code <= 0x303F) or (code >= 0xFE10 and code <= 0xFE1F) or (code >= 0xFF01 and code <= 0xFF0F) or (code >= 0xFF1A and code <= 0xFF20) or (code >= 0xFF3B and code <= 0xFF40) or (code >= 0xFF5B and code <= 0xFF65) or (code >= 0x1F000 and code <= 0x1FAFF):
        return BIDI_ON
    return BIDI_L


def bidi_mirror(code: Int) -> Int:
    match code:
        case 0x0028: return 0x0029  # ( -> )
        case 0x0029: return 0x0028  # ) -> (
        case 0x003C: return 0x003E  # < -> >
        case 0x003E: return 0x003C  # > -> <
        case 0x005B: return 0x005D  # [ -> ]
        case 0x005D: return 0x005B  # ] -> [
        case 0x007B: return 0x007D  # { -> }
        case 0x007D: return 0x007B  # } -> {
        case 0x00AB: return 0x00BB  # « -> »
        case 0x00BB: return 0x00AB  # » -> «
        case 0x2039: return 0x203A  # ‹ -> ›
        case 0x203A: return 0x2039  # › -> ‹
        case 0x27E8: return 0x27E9  # ⟨ -> ⟩
        case 0x27E9: return 0x27E8  # ⟩ -> ⟨
        case 0x27EA: return 0x27EB  # ⟪ -> ⟫
        case 0x27EB: return 0x27EA  # ⟫ -> ⟪
        case 0x300C: return 0x300D  # 「 -> 」
        case 0x300D: return 0x300C  # 」 -> 「
        case 0x300E: return 0x300F  # 『 -> 』
        case 0x300F: return 0x300E  # 』 -> 『
        case 0xFF08: return 0xFF09  # （ -> ）
        case 0xFF09: return 0xFF08  # ） -> （
        case 0xFF3B: return 0xFF3D  # ［ -> ］
        case 0xFF3D: return 0xFF3B  # ］ -> ［
        case 0xFF5B: return 0xFF5D  # ｛ -> ｝
        case 0xFF5D: return 0xFF5B  # ｝ -> ｛
        case _: return code


def _bracket_info(code: Int) -> Tuple[Int, Int]:
    """Returns (canonical_key, role) where role 1 = open, 2 = close, 0 = none."""
    match code:
        case 0x0028: return (0x0028, 1)
        case 0x0029: return (0x0028, 2)
        case 0x005B: return (0x005B, 1)
        case 0x005D: return (0x005B, 2)
        case 0x007B: return (0x007B, 1)
        case 0x007D: return (0x007B, 2)
        case 0x00AB: return (0x00AB, 1)
        case 0x00BB: return (0x00AB, 2)
        case 0x2039: return (0x2039, 1)
        case 0x203A: return (0x2039, 2)
        case 0x27E8: return (0x27E8, 1)
        case 0x27E9: return (0x27E8, 2)
        case 0x27EA: return (0x27EA, 1)
        case 0x27EB: return (0x27EA, 2)
        case 0x300C: return (0x300C, 1)
        case 0x300D: return (0x300C, 2)
        case 0x300E: return (0x300E, 1)
        case 0x300F: return (0x300E, 2)
        case 0xFF08: return (0xFF08, 1)
        case 0xFF09: return (0xFF08, 2)
        case 0xFF3B: return (0xFF3B, 1)
        case 0xFF3D: return (0xFF3B, 2)
        case 0xFF5B: return (0xFF5B, 1)
        case 0xFF5D: return (0xFF5B, 2)
        case _: return (0, 0)


def _detect_paragraph_level(types: List[Int], start: Int, end: Int) -> Int:
    var isolate_depth = 0
    for i in range(start, end):
        var t = types[i]
        if t == BIDI_LRI or t == BIDI_RLI or t == BIDI_FSI:
            isolate_depth += 1
        elif t == BIDI_PDI:
            if isolate_depth > 0:
                isolate_depth -= 1
        elif isolate_depth == 0:
            if t == BIDI_L:
                return 0
            if t == BIDI_R or t == BIDI_AL:
                return 1
    return 0


@always_inline
def _is_neutral_or_isolate(t: Int) -> Bool:
    return (
        t == BIDI_B or t == BIDI_S or t == BIDI_WS or t == BIDI_ON
        or t == BIDI_FSI or t == BIDI_LRI or t == BIDI_RLI or t == BIDI_PDI
    )


@always_inline
def _is_explicit_removed(t: Int) -> Bool:
    return (
        t == BIDI_LRE or t == BIDI_RLE or t == BIDI_LRO
        or t == BIDI_RLO or t == BIDI_PDF or t == BIDI_BN
    )


def _resolve_sequence(
    codes: List[Int],
    indices: List[Int],
    seq_level: Int,
    sos: Int,
    eos: Int,
    mut work_types: List[Int],
    mut levels: List[Int],
):
    var n = len(indices)
    if n == 0:
        return
    var emb_dir = BIDI_RTL if (seq_level & 1) == 1 else BIDI_LTR
    var emb_strong = BIDI_R if emb_dir == BIDI_RTL else BIDI_L

    # W1: NSM takes previous non-NSM type (or sos), or ON after LRI/RLI/FSI/PDI
    var prev_w1 = sos
    for k in range(n):
        var idx = indices[k]
        var t = work_types[idx]
        if t == BIDI_NSM:
            work_types[idx] = prev_w1
        elif t == BIDI_LRI or t == BIDI_RLI or t == BIDI_FSI or t == BIDI_PDI:
            prev_w1 = BIDI_ON
        else:
            prev_w1 = t

    # W2: EN -> AN when preceded by AL
    var last_strong_w2 = sos
    for k in range(n):
        var idx = indices[k]
        var t = work_types[idx]
        if t == BIDI_L or t == BIDI_R or t == BIDI_AL:
            last_strong_w2 = t
        elif t == BIDI_EN and last_strong_w2 == BIDI_AL:
            work_types[idx] = BIDI_AN

    # W3: AL -> R
    for k in range(n):
        var idx = indices[k]
        if work_types[idx] == BIDI_AL:
            work_types[idx] = BIDI_R

    # W4: single ES between EN, single CS between EN or AN
    for k in range(1, n - 1):
        var idx = indices[k]
        var t = work_types[idx]
        var prev_t = work_types[indices[k - 1]]
        var next_t = work_types[indices[k + 1]]
        if t == BIDI_ES and prev_t == BIDI_EN and next_t == BIDI_EN:
            work_types[idx] = BIDI_EN
        elif t == BIDI_CS and prev_t == next_t and (prev_t == BIDI_EN or prev_t == BIDI_AN):
            work_types[idx] = prev_t

    # W5: ET adjacent to EN -> EN
    for k in range(n):
        if work_types[indices[k]] == BIDI_ET:
            var adj_en = False
            var j = k - 1
            while j >= 0 and work_types[indices[j]] == BIDI_ET:
                j -= 1
            if j >= 0 and work_types[indices[j]] == BIDI_EN:
                adj_en = True
            if not adj_en:
                j = k + 1
                while j < n and work_types[indices[j]] == BIDI_ET:
                    j += 1
                if j < n and work_types[indices[j]] == BIDI_EN:
                    adj_en = True
            if adj_en:
                work_types[indices[k]] = BIDI_EN

    # W6: remaining ES, ET, CS -> ON
    for k in range(n):
        var idx = indices[k]
        var t = work_types[idx]
        if t == BIDI_ES or t == BIDI_ET or t == BIDI_CS:
            work_types[idx] = BIDI_ON

    # W7: EN -> L if last strong was L
    var last_strong_w7 = sos
    for k in range(n):
        var idx = indices[k]
        var t = work_types[idx]
        if t == BIDI_L or t == BIDI_R:
            last_strong_w7 = t
        elif t == BIDI_EN and last_strong_w7 == BIDI_L:
            work_types[idx] = BIDI_L

    # N0: Paired brackets
    var open_pos = List[Int]()
    var open_key = List[Int]()
    var pair_a = List[Int]()
    var pair_b = List[Int]()
    for k in range(n):
        var idx = indices[k]
        if work_types[idx] != BIDI_ON:
            continue
        var bi = _bracket_info(codes[idx])
        if bi[1] == 1:
            if len(open_pos) < 63:
                open_pos.append(k)
                open_key.append(bi[0])
        elif bi[1] == 2:
            var m = len(open_pos) - 1
            while m >= 0:
                if open_key[m] == bi[0]:
                    pair_a.append(open_pos[m])
                    pair_b.append(k)
                    while len(open_pos) > m:
                        _ = open_pos.pop()
                        _ = open_key.pop()
                    break
                m -= 1
    # Sort pairs by opening position ascending
    for p in range(1, len(pair_a)):
        var ka = pair_a[p]
        var kb = pair_b[p]
        var q = p - 1
        while q >= 0 and pair_a[q] > ka:
            pair_a[q + 1] = pair_a[q]
            pair_b[q + 1] = pair_b[q]
            q -= 1
        pair_a[q + 1] = ka
        pair_b[q + 1] = kb
    for p in range(len(pair_a)):
        var ka = pair_a[p]
        var kb = pair_b[p]
        var has_emb = False
        var has_opp = False
        for m in range(ka + 1, kb):
            var mt = work_types[indices[m]]
            var st = mt
            if mt == BIDI_EN or mt == BIDI_AN:
                st = BIDI_R
            if st == emb_strong:
                has_emb = True
                break
            elif st == BIDI_L or st == BIDI_R:
                has_opp = True
        if has_emb:
            work_types[indices[ka]] = emb_strong
            work_types[indices[kb]] = emb_strong
        elif has_opp:
            var prev_strong = sos
            var m = ka - 1
            while m >= 0:
                var mt = work_types[indices[m]]
                if mt == BIDI_L:
                    prev_strong = BIDI_L
                    break
                elif mt == BIDI_R or mt == BIDI_EN or mt == BIDI_AN:
                    prev_strong = BIDI_R
                    break
                m -= 1
            var target = prev_strong if (prev_strong == BIDI_L or prev_strong == BIDI_R) else emb_strong
            work_types[indices[ka]] = target
            work_types[indices[kb]] = target

    # N1 & N2: Neutrals and isolate initiators/terminators
    var k = 0
    while k < n:
        if not _is_neutral_or_isolate(work_types[indices[k]]):
            k += 1
            continue
        var run_start = k
        while k < n and _is_neutral_or_isolate(work_types[indices[k]]):
            k += 1
        var run_end = k
        var prev_s = sos
        if run_start > 0:
            var pt = work_types[indices[run_start - 1]]
            prev_s = BIDI_R if (pt == BIDI_EN or pt == BIDI_AN) else pt
        var next_s = eos
        if run_end < n:
            var nt = work_types[indices[run_end]]
            next_s = BIDI_R if (nt == BIDI_EN or nt == BIDI_AN) else nt
        var resolved_n = prev_s if prev_s == next_s else emb_strong
        for m in range(run_start, run_end):
            work_types[indices[m]] = resolved_n

    # I1 & I2: Implicit levels
    for idx_k in range(n):
        var idx = indices[idx_k]
        var t = work_types[idx]
        if (seq_level & 1) == 0:
            if t == BIDI_R:
                levels[idx] = seq_level + 1
            elif t == BIDI_AN or t == BIDI_EN:
                levels[idx] = seq_level + 2
            else:
                levels[idx] = seq_level
        else:
            if t == BIDI_L or t == BIDI_EN or t == BIDI_AN:
                levels[idx] = seq_level + 1
            else:
                levels[idx] = seq_level


def resolve_bidi(codes: List[Int], base_dir: Int = BIDI_AUTO) -> BidiResolved:
    """Resolve per-codepoint UAX #9 embedding levels."""
    var n = len(codes)
    var out = BidiResolved(0)
    if n == 0:
        out.base_level = 1 if base_dir == BIDI_RTL else 0
        return out^

    var orig_types = List[Int](capacity=n)
    for c in codes:
        orig_types.append(bidi_class(c))

    var base_level: Int
    if base_dir == BIDI_LTR:
        base_level = 0
    elif base_dir == BIDI_RTL:
        base_level = 1
    else:
        base_level = _detect_paragraph_level(orig_types, 0, n)

    out.base_level = base_level
    out.types = orig_types.copy()
    var work_types = orig_types.copy()
    var levels = List[Int](length=n, fill=base_level)

    # X1-X8: Directional stack
    var stack_lvl = List[Int]()
    var stack_ovr = List[Int]()  # 0=none, 1=L, 2=R
    var stack_iso = List[Bool]()
    stack_lvl.append(base_level)
    stack_ovr.append(0)
    stack_iso.append(False)
    var overflow_iso = 0
    var overflow_emb = 0
    var valid_iso = 0
    comptime MAX_DEPTH: Int = 125

    for i in range(n):
        var t = orig_types[i]
        var cur_lvl = stack_lvl[len(stack_lvl) - 1]
        var cur_ovr = stack_ovr[len(stack_ovr) - 1]
        if t == BIDI_B:
            levels[i] = base_level
            while len(stack_lvl) > 1:
                _ = stack_lvl.pop(); _ = stack_ovr.pop(); _ = stack_iso.pop()
            overflow_iso = 0
            overflow_emb = 0
            valid_iso = 0
            continue
        if t == BIDI_RLE or t == BIDI_LRE or t == BIDI_RLO or t == BIDI_LRO:
            var is_r = (t == BIDI_RLE or t == BIDI_RLO)
            var is_ovr = (t == BIDI_RLO or t == BIDI_LRO)
            var new_lvl = (cur_lvl + 1) | 1 if is_r else (cur_lvl + 2) & ~1
            if new_lvl <= MAX_DEPTH and overflow_iso == 0 and overflow_emb == 0:
                stack_lvl.append(new_lvl)
                stack_ovr.append((2 if is_r else 1) if is_ovr else 0)
                stack_iso.append(False)
            elif overflow_iso == 0:
                overflow_emb += 1
            levels[i] = cur_lvl
        elif t == BIDI_RLI or t == BIDI_LRI or t == BIDI_FSI:
            levels[i] = cur_lvl
            if cur_ovr == 1:
                work_types[i] = BIDI_L
            elif cur_ovr == 2:
                work_types[i] = BIDI_R
            var is_r = (t == BIDI_RLI)
            if t == BIDI_FSI:
                var iso_d = 0
                var sub_r = False
                for j in range(i + 1, n):
                    var tj = orig_types[j]
                    if tj == BIDI_LRI or tj == BIDI_RLI or tj == BIDI_FSI:
                        iso_d += 1
                    elif tj == BIDI_PDI:
                        if iso_d == 0:
                            break
                        iso_d -= 1
                    elif iso_d == 0:
                        if tj == BIDI_L:
                            break
                        if tj == BIDI_R or tj == BIDI_AL:
                            sub_r = True
                            break
                is_r = sub_r
            var new_lvl = (cur_lvl + 1) | 1 if is_r else (cur_lvl + 2) & ~1
            if new_lvl <= MAX_DEPTH and overflow_iso == 0 and overflow_emb == 0:
                valid_iso += 1
                stack_lvl.append(new_lvl)
                stack_ovr.append(0)
                stack_iso.append(True)
            else:
                overflow_iso += 1
        elif t == BIDI_PDI:
            if overflow_iso > 0:
                overflow_iso -= 1
            elif valid_iso > 0:
                overflow_emb = 0
                while len(stack_lvl) > 1 and not stack_iso[len(stack_iso) - 1]:
                    _ = stack_lvl.pop(); _ = stack_ovr.pop(); _ = stack_iso.pop()
                if len(stack_lvl) > 1:
                    _ = stack_lvl.pop(); _ = stack_ovr.pop(); _ = stack_iso.pop()
                    valid_iso -= 1
            levels[i] = stack_lvl[len(stack_lvl) - 1]
            var p_ovr = stack_ovr[len(stack_ovr) - 1]
            if p_ovr == 1:
                work_types[i] = BIDI_L
            elif p_ovr == 2:
                work_types[i] = BIDI_R
        elif t == BIDI_PDF:
            levels[i] = cur_lvl
            if overflow_iso == 0:
                if overflow_emb > 0:
                    overflow_emb -= 1
                elif len(stack_lvl) > 1 and not stack_iso[len(stack_iso) - 1]:
                    _ = stack_lvl.pop(); _ = stack_ovr.pop(); _ = stack_iso.pop()
        elif t == BIDI_BN:
            levels[i] = cur_lvl
        else:
            levels[i] = cur_lvl
            if cur_ovr == 1:
                work_types[i] = BIDI_L
            elif cur_ovr == 2:
                work_types[i] = BIDI_R

    # X10: Partition non-BN/explicit characters into level runs & resolve each run
    var i = 0
    var prev_non_removed_level = base_level
    while i < n:
        if _is_explicit_removed(orig_types[i]):
            i += 1
            continue
        var run_lvl = levels[i]
        var seq_indices = List[Int]()
        var j = i
        while j < n:
            if _is_explicit_removed(orig_types[j]):
                j += 1
                continue
            if levels[j] != run_lvl:
                break
            seq_indices.append(j)
            j += 1
        var next_lvl = base_level
        var k = j
        while k < n:
            if not _is_explicit_removed(orig_types[k]):
                next_lvl = levels[k]
                break
            k += 1
        var sos = BIDI_R if (max(prev_non_removed_level, run_lvl) & 1) == 1 else BIDI_L
        var eos = BIDI_R if (max(run_lvl, next_lvl) & 1) == 1 else BIDI_L
        _resolve_sequence(codes, seq_indices, run_lvl, sos, eos, work_types, levels)
        prev_non_removed_level = run_lvl
        i = j

    # Assign BN/explicit characters level of neighbor for clean run grouping
    for idx in range(n):
        if _is_explicit_removed(orig_types[idx]):
            levels[idx] = levels[idx - 1] if idx > 0 else base_level

    out.levels = levels^
    return out^


def reorder_line(resolved: BidiResolved, line_start: Int, line_end: Int) -> List[BidiRun]:
    """UAX #9 L1 + L2 per-line visual reordering. Returns runs in visual L-to-R order."""
    var runs = List[BidiRun]()
    var n = len(resolved.levels)
    var s = max(0, line_start)
    var e = min(n, line_end)
    if e <= s:
        return runs^

    var count = e - s
    var line_levels = List[Int](capacity=count)
    for i in range(s, e):
        line_levels.append(resolved.levels[i])

    # L1: Reset B, S, and trailing whitespace/isolate chars to base_level
    for i in range(count):
        var t = resolved.types[s + i]
        if t == BIDI_B or t == BIDI_S:
            line_levels[i] = resolved.base_level
            var b = i - 1
            while b >= 0:
                var bt = resolved.types[s + b]
                if bt == BIDI_WS or bt == BIDI_FSI or bt == BIDI_LRI or bt == BIDI_RLI or bt == BIDI_PDI or _is_explicit_removed(bt):
                    line_levels[b] = resolved.base_level
                    b -= 1
                else:
                    break
    var tail = count - 1
    while tail >= 0:
        var tt = resolved.types[s + tail]
        if tt == BIDI_WS or tt == BIDI_FSI or tt == BIDI_LRI or tt == BIDI_RLI or tt == BIDI_PDI or _is_explicit_removed(tt):
            line_levels[tail] = resolved.base_level
            tail -= 1
        else:
            break

    # Group contiguous equal-level segments into runs
    var idx = 0
    var max_lvl = 0
    var min_odd = 999
    while idx < count:
        var lvl = line_levels[idx]
        max_lvl = max(max_lvl, lvl)
        if (lvl & 1) == 1:
            min_odd = min(min_odd, lvl)
        var r_start = s + idx
        while idx < count and line_levels[idx] == lvl:
            idx += 1
        runs.append(BidiRun(r_start, s + idx, lvl))

    # L2: Reverse contiguous runs with level >= lvl from max_lvl down to min_odd
    if min_odd <= max_lvl:
        var lvl = max_lvl
        while lvl >= min_odd:
            var r = 0
            while r < len(runs):
                if runs[r].level < lvl:
                    r += 1
                    continue
                var r_end = r + 1
                while r_end < len(runs) and runs[r_end].level >= lvl:
                    r_end += 1
                var lo = r
                var hi = r_end - 1
                while lo < hi:
                    var tmp = runs[lo]
                    runs[lo] = runs[hi]
                    runs[hi] = tmp
                    lo += 1
                    hi -= 1
                r = r_end
            lvl -= 1
    return runs^


def arabic_joining_type(code: Int) -> Int:
    return Int((unicode_prop_word(code) >> _PROP_JOIN_SHIFT) & _PROP_JOIN_MASK)


def _arabic_joining_type_uncached(code: Int) -> Int:
    if code == 0x0640 or code == 0x200D:
        return ARABIC_JOIN_C
    if code == 0x200C or code == 0x0621:
        return ARABIC_JOIN_U
    if _is_nsm(code):
        return ARABIC_JOIN_T
    # Right-joining Arabic letters (do not join to the following letter)
    if (
        (code >= 0x0622 and code <= 0x0625)
        or code == 0x0627
        or code == 0x0629
        or (code >= 0x062F and code <= 0x0632)
        or code == 0x0648
        or (code >= 0x0671 and code <= 0x0677)
        or (code >= 0x0688 and code <= 0x0699)
        or code == 0x06C0
        or (code >= 0x06C3 and code <= 0x06CB)
        or code == 0x06CD
        or code == 0x06CF
        or (code >= 0x06D2 and code <= 0x06D3)
        or code == 0x06D5
    ):
        return ARABIC_JOIN_R
    # Dual-joining Arabic letters (join both sides)
    if (
        code == 0x0620
        or code == 0x0626
        or code == 0x0628
        or (code >= 0x062A and code <= 0x062E)
        or (code >= 0x0633 and code <= 0x063F)
        or (code >= 0x0641 and code <= 0x0647)
        or (code >= 0x0649 and code <= 0x064A)
        or (code >= 0x0678 and code <= 0x0687)
        or (code >= 0x069A and code <= 0x06BF)
        or code == 0x06C1
        or code == 0x06C2
        or code == 0x06CC
        or code == 0x06CE
        or (code >= 0x06D0 and code <= 0x06D1)
        or (code >= 0x06FA and code <= 0x06FC)
        or code == 0x06FF
    ):
        return ARABIC_JOIN_D
    return ARABIC_JOIN_U


def compute_arabic_forms(codes: List[Int]) -> List[Int]:
    """Compute contextual joining forms (FORM_ISOL..FORM_FINA) per Unicode rules R1-R7."""
    var n = len(codes)
    var forms = List[Int](length=n, fill=FORM_ISOL)
    var jtypes = List[Int](capacity=n)
    for c in codes:
        jtypes.append(arabic_joining_type(c))
    for i in range(n):
        var cur = jtypes[i]
        if cur != ARABIC_JOIN_R and cur != ARABIC_JOIN_D and cur != ARABIC_JOIN_L:
            forms[i] = FORM_ISOL
            continue
        var prev_j = ARABIC_JOIN_U
        var p = i - 1
        while p >= 0:
            if jtypes[p] != ARABIC_JOIN_T:
                prev_j = jtypes[p]
                break
            p -= 1
        var next_j = ARABIC_JOIN_U
        var q = i + 1
        while q < n:
            if jtypes[q] != ARABIC_JOIN_T:
                next_j = jtypes[q]
                break
            q += 1
        var joins_prev = (cur == ARABIC_JOIN_R or cur == ARABIC_JOIN_D) and (
            prev_j == ARABIC_JOIN_D or prev_j == ARABIC_JOIN_L or prev_j == ARABIC_JOIN_C
        )
        var joins_next = (cur == ARABIC_JOIN_L or cur == ARABIC_JOIN_D) and (
            next_j == ARABIC_JOIN_R or next_j == ARABIC_JOIN_D or next_j == ARABIC_JOIN_C
        )
        if joins_prev and joins_next:
            forms[i] = FORM_MEDI
        elif joins_prev:
            forms[i] = FORM_FINA
        elif joins_next:
            forms[i] = FORM_INIT
        else:
            forms[i] = FORM_ISOL
    return forms^
