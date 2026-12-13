"""OpenType Text Shaper & Multi-Font Fallback Chain (`flint.text.shaper`).

Combines:
- UAX #9 BiDi level resolution & per-line visual reordering (`flint.text.bidi`)
- Unicode Arabic contextual joining (`isol`, `init`, `medi`, `fina`)
- OpenType `GSUB` (LookupTypes 1-7 + `GDEF` lookup flags) and `GPOS`/`kern` kerning
- Multi-font `FontFallbackChain` (`List[TrueTypeFont]`) with per-font `units_per_em` / ascent scaling
"""
from std.collections import Dict
from std.math import isfinite
from std.sys.info import CompilationTarget
from flint.text.utf8 import decode_utf8
from flint.text.ttf import (
    TrueTypeFont,
    GsubGlyph,
    FEAT_LOCL,
    FEAT_CCMP,
    FEAT_ISOL,
    FEAT_INIT,
    FEAT_MEDI,
    FEAT_FINA,
    FEAT_RLIG,
    FEAT_LIGA,
    FEAT_CLIG,
    FEAT_CALT,
    FEAT_NUKT,
    FEAT_AKHN,
    FEAT_RPHF,
    FEAT_RKRF,
    FEAT_PREF,
    FEAT_BLWF,
    FEAT_ABVF,
    FEAT_HALF,
    FEAT_PSTF,
    FEAT_VATU,
    FEAT_CJCT,
    FEAT_PRES,
    FEAT_ABVS,
    FEAT_BLWS,
    FEAT_PSTS,
    FEAT_HALN,
    FEAT_INDIC_PRESENTATION,
    FEAT_DEFAULT,
)
from flint.text.bidi import (
    BIDI_AUTO,
    BIDI_LTR,
    BIDI_RTL,
    BidiResolved,
    BidiRun,
    FORM_ISOL,
    FORM_INIT,
    FORM_MEDI,
    FORM_FINA,
    resolve_bidi,
    reorder_line,
    bidi_mirror,
    compute_arabic_forms,
)


def system_font_fallback_dirs() -> List[String]:
    """Returns canonical OS font directories for the active `CompilationTarget`."""
    var dirs = List[String]()
    comptime if CompilationTarget.is_macos():
        dirs.append(String("/System/Library/Fonts"))
        dirs.append(String("/Library/Fonts"))
        dirs.append(String("/System/Library/Fonts/Supplemental"))
    elif CompilationTarget.is_linux():
        dirs.append(String("/usr/share/fonts"))
        dirs.append(String("/usr/local/share/fonts"))
    else:
        dirs.append(String("C:\\Windows\\Fonts"))
    return dirs^


def system_font_fallback_candidates() -> List[String]:
    """Returns ordered OS fallback font file paths (Latin/CJK/Arabic/Emoji/Symbols)."""
    var paths = List[String]()
    comptime if CompilationTarget.is_macos():
        paths.append(String("/System/Library/Fonts/SFNS.ttf"))
        paths.append(String("/System/Library/Fonts/Helvetica.ttc"))
        paths.append(String("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"))
        paths.append(String("/System/Library/Fonts/GeezaPro.ttc"))
    elif CompilationTarget.is_linux():
        paths.append(String("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
        paths.append(String("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"))
        paths.append(String("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"))
        paths.append(String("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"))
        paths.append(String("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
        paths.append(String("/usr/share/fonts/truetype/freefont/FreeSans.ttf"))
    else:
        paths.append(String("C:\\Windows\\Fonts\\segoeui.ttf"))
        paths.append(String("C:\\Windows\\Fonts\\arial.ttf"))
        paths.append(String("C:\\Windows\\Fonts\\malgun.ttf"))
        paths.append(String("C:\\Windows\\Fonts\\meiryo.ttc"))
    return paths^


@always_inline
def _is_combining_mark(cp: Int) -> Bool:
    return (
        (cp >= 0x0300 and cp <= 0x036F)      # Combining Diacritical Marks
        or (cp >= 0x0483 and cp <= 0x0489)   # Cyrillic combining
        or (cp >= 0x0591 and cp <= 0x05BD)   # Hebrew points
        or (cp >= 0x0610 and cp <= 0x061A)   # Arabic honorifics
        or (cp >= 0x064B and cp <= 0x065F)   # Arabic harakat (fatha, kasra, damma, shadda...)
        or (cp == 0x0670)
        or (cp >= 0x0900 and cp <= 0x0903)   # Devanagari signs
        or (cp == 0x093A or cp == 0x093C)    # Devanagari nukta / vowel sign
        or (cp >= 0x0941 and cp <= 0x0948)   # Devanagari non-spacing matras
        or (cp == 0x094D)                    # Devanagari virama
        or (cp >= 0x0951 and cp <= 0x0957)   # Devanagari stress / vowel signs
        or (cp >= 0x0962 and cp <= 0x0963)
        or (cp == 0x0E31)                    # Thai Mai Han-Akat
        or (cp >= 0x0E34 and cp <= 0x0E3A)   # Thai above/below vowels & phinthu
        or (cp >= 0x0E47 and cp <= 0x0E4E)   # Thai tone marks & signs
        or (cp >= 0x102D and cp <= 0x1030)   # Myanmar combining vowels
        or (cp >= 0x1032 and cp <= 0x1037)   # Myanmar tones/marks
        or (cp >= 0x17B7 and cp <= 0x17BD)   # Khmer dependent vowels
        or (cp == 0x17C6)                    # Khmer nikahit
        or (cp >= 0x17C9 and cp <= 0x17D3)   # Khmer signs & coeng
        or (cp == 0x17DD)
        or (cp >= 0x1AB0 and cp <= 0x1AFF)
        or (cp >= 0x1DC0 and cp <= 0x1DFF)
        or (cp >= 0x20D0 and cp <= 0x20FF)
        or (cp >= 0xFE20 and cp <= 0xFE2F)
    )


@fieldwise_init
struct ShapedGlyph(Copyable, ImplicitlyCopyable, Movable):
    var codepoint: Int
    var glyph_id: Int
    var font_index: Int
    var cluster: Int
    var x_advance: Float32
    var y_advance: Float32
    var x_offset: Float32
    var y_offset: Float32
    var rtl: Bool


struct ShapedRun(Copyable, Movable):
    var glyphs: List[ShapedGlyph]
    var level: Int
    var script: String
    var width: Float32

    def __init__(out self, level: Int = 0, script: String = "latn"):
        self.glyphs = List[ShapedGlyph]()
        self.level = level
        self.script = script
        self.width = 0.0


struct ShapedLine(Copyable, Movable):
    var start: Int
    var end: Int
    var width: Float32
    var glyphs: List[ShapedGlyph]

    def __init__(out self, start: Int = 0, end: Int = 0, width: Float32 = 0.0):
        self.start = start
        self.end = end
        self.width = width
        self.glyphs = List[ShapedGlyph]()


struct FontFallbackChain(Copyable, Movable):
    var fonts: List[TrueTypeFont]
    var metric_scales: List[Float32]
    var has_baked_primary: Bool
    var baked_bake_px: Float32
    var baked_cp_to_gid: Dict[Int, Int]
    var baked_advances: List[Float32]
    var baked_kerning: Dict[Int, Float32]

    def __init__(out self):
        self.fonts = List[TrueTypeFont]()
        self.metric_scales = List[Float32]()
        self.has_baked_primary = False
        self.baked_bake_px = 1.0
        self.baked_cp_to_gid = Dict[Int, Int]()
        self.baked_advances = List[Float32]()
        self.baked_kerning = Dict[Int, Float32]()

    def set_primary(mut self, var font: TrueTypeFont):
        if len(self.fonts) == 0:
            self.fonts.append(font^)
            self.metric_scales.append(1.0)
        else:
            self.fonts[0] = font^
            self.metric_scales[0] = 1.0

    def set_baked_primary(
        mut self,
        bake_px: Float32,
        var cp_to_gid: Dict[Int, Int],
        var advances: List[Float32],
        var kerning: Dict[Int, Float32],
    ):
        self.has_baked_primary = True
        self.baked_bake_px = bake_px if (isfinite(bake_px) and bake_px > Float32(0.0)) else Float32(1.0)
        self.baked_cp_to_gid = cp_to_gid^
        self.baked_advances = advances^
        self.baked_kerning = kerning^

    def add_fallback_scaled(mut self, var font: TrueTypeFont, metric_scale: Float32):
        var safe_scale = metric_scale if (isfinite(metric_scale) and metric_scale > Float32(0.0)) else Float32(1.0)
        self.fonts.append(font^)
        self.metric_scales.append(safe_scale)

    def add_fallback(mut self, var font: TrueTypeFont, match_ascent: Bool = False):
        var mscale: Float32 = 1.0
        if match_ascent and len(self.fonts) > 0 and self.fonts[0].valid and font.valid:
            var p_asc = Float32(max(1, self.fonts[0].ascender)) / Float32(max(1, self.fonts[0].units_per_em))
            var f_asc = Float32(max(1, font.ascender)) / Float32(max(1, font.units_per_em))
            if f_asc > Float32(1.0e-5):
                var cand = p_asc / f_asc
                if isfinite(cand) and cand > Float32(0.0):
                    mscale = cand
        self.fonts.append(font^)
        self.metric_scales.append(mscale)

    def clear_fallbacks(mut self):
        if len(self.fonts) > 1:
            self.fonts.resize(1, TrueTypeFont())
            self.metric_scales.resize(1, Float32(1.0))

    def load_system_fallbacks(mut self, max_fonts: Int = 4, match_ascent: Bool = True) -> Int:
        """Probes OS system font fallback paths and appends up to `max_fonts` valid `TrueTypeFont`s."""
        var candidates = system_font_fallback_candidates()
        var added = 0
        for i in range(len(candidates)):
            if added >= max_fonts:
                break
            var f = TrueTypeFont()
            if f.load(candidates[i]):
                self.add_fallback(f^, match_ascent=match_ascent)
                added += 1
        return added

    def count(self) -> Int:
        return len(self.fonts)

    def resolve_codepoint(self, code: Int) -> Tuple[Int, Int]:
        """Returns `(font_index, glyph_id)`. Falls back across `fonts[0..N-1]`."""
        for i in range(len(self.fonts)):
            if i == 0 and not self.fonts[0].valid and self.has_baked_primary:
                var found = self.baked_cp_to_gid.get(code)
                if found:
                    return (0, found.value())
                continue
            if not self.fonts[i].valid:
                continue
            var gid = self.fonts[i].glyph_id(code)
            if gid != 0:
                return (i, gid)
        return (0, 0)

    def scale_for(self, font_idx: Int, px: Float32) -> Float32:
        if font_idx < 0 or font_idx >= len(self.fonts) or not isfinite(px) or px <= Float32(0.0):
            return 0.0
        var upem = max(1, self.fonts[font_idx].units_per_em)
        var mscale = self.metric_scales[font_idx]
        if not isfinite(mscale) or mscale <= Float32(0.0):
            return 0.0
        var s = (px * mscale) / Float32(upem)
        return s if isfinite(s) else Float32(0.0)


def is_bidi_format_code(code: Int) -> Bool:
    return (
        code == 0x200E
        or code == 0x200F
        or code == 0x061C
        or (code >= 0x202A and code <= 0x202E)
        or (code >= 0x2066 and code <= 0x2069)
        or code == 0xFEFF
    )


def _is_invisible_or_control(code: Int) -> Bool:
    return (
        is_bidi_format_code(code)
        or code == 0x09
        or code == 0x0A
        or code == 0x0D
        or code == 0xAD
        or (code >= 0x200B and code <= 0x200D)
        or code == 0x2060
    )


def _is_script_common_or_inherited(code: Int) -> Bool:
    if code <= 0x40 or (code >= 0x5B and code <= 0x60) or (code >= 0x7B and code <= 0xBF):
        return True
    if (code >= 0x0300 and code <= 0x036F) or (code >= 0x2000 and code <= 0x206F) or (code >= 0x20A0 and code <= 0x20CF):
        return True
    if (code >= 0x2190 and code <= 0x2BFF) or (code >= 0xFE00 and code <= 0xFE0F) or (code >= 0xFE20 and code <= 0xFE2F):
        return True
    return False


def script_of(code: Int) -> String:
    if (code >= 0x0600 and code <= 0x06FF) or (code >= 0x0750 and code <= 0x077F) or (code >= 0x08A0 and code <= 0x08FF) or (code >= 0xFB50 and code <= 0xFDFF) or (code >= 0xFE70 and code <= 0xFEFF):
        return "arab"
    if (code >= 0x0590 and code <= 0x05FF) or (code >= 0xFB1D and code <= 0xFB4F):
        return "hebr"
    if (code >= 0x0900 and code <= 0x097F) or (code >= 0xA8E0 and code <= 0xA8FF):
        return "deva"
    if code >= 0x0980 and code <= 0x09FF:
        return "beng"
    if code >= 0x0B80 and code <= 0x0BFF:
        return "taml"
    if code >= 0x0E00 and code <= 0x0E7F:
        return "thai"
    if (code >= 0x1780 and code <= 0x17FF) or (code >= 0x19E0 and code <= 0x19FF):
        return "khmr"
    if (code >= 0x1000 and code <= 0x109F) or (code >= 0xAA60 and code <= 0xAA7F):
        return "mymr"
    if (code >= 0x3040 and code <= 0x30FF) or (code >= 0x31F0 and code <= 0x31FF):
        return "kana"
    if (code >= 0xAC00 and code <= 0xD7AF) or (code >= 0x1100 and code <= 0x11FF):
        return "hang"
    if (code >= 0x4E00 and code <= 0x9FFF) or (code >= 0x3400 and code <= 0x4DBF) or (code >= 0xF900 and code <= 0xFAFF):
        return "hani"
    if code >= 0x0400 and code <= 0x052F:
        return "cyrl"
    if (code >= 0x0370 and code <= 0x03FF) or (code >= 0x1F00 and code <= 0x1FFF):
        return "grek"
    if (code >= 0x0041 and code <= 0x024F) or (code >= 0x1E00 and code <= 0x1EFF):
        return "latn"
    return "DFLT"


@always_inline
def _is_deva_consonant(cp: Int) -> Bool:
    return (cp >= 0x0915 and cp <= 0x0939) or (cp >= 0x0958 and cp <= 0x095F)


@always_inline
def _is_deva_prebase_matra(cp: Int) -> Bool:
    return cp == 0x093F or cp == 0x094E


@always_inline
def _is_khmr_consonant(cp: Int) -> Bool:
    return cp >= 0x1780 and cp <= 0x17A2


@always_inline
def _is_khmr_prebase_vowel(cp: Int) -> Bool:
    return cp >= 0x17C1 and cp <= 0x17C3


@always_inline
def _is_thai_prebase_vowel(cp: Int) -> Bool:
    return cp >= 0x0E40 and cp <= 0x0E44


@always_inline
def _is_thai_consonant(cp: Int) -> Bool:
    return cp >= 0x0E01 and cp <= 0x0E2E


@fieldwise_init
struct UseClusterGlyph(Copyable, ImplicitlyCopyable, Movable):
    """Single glyph element entering the Universal Shaping Engine (USE) / Indic / SEA reorderer."""
    var codepoint: Int
    var glyph_id: Int
    var cluster: Int
    var feature_mask: UInt32


def reorder_indic_sea_clusters(
    items: List[UseClusterGlyph],
    script: String,
) -> List[UseClusterGlyph]:
    """Universal Shaping Engine (USE) / Indic & Southeast Asian syllable cluster reorderer.

    Handles:
      - Devanagari (`deva`):
          * Reph reordering (`Ra U+0930 + Virama U+094D + C...` -> moves `Ra+Virama` after the
            base consonant/conjunct so Reph attaches above the final base consonant).
          * Pre-base matra reordering (`C (+ Virama + C)* + U+093F` -> moves `U+093F` before
            the consonant/conjunct cluster while unifying cluster IDs).
      - Khmer (`khmr`):
          * Coeng (`U+17D2`) conjunct clustering and pre-base vowel reordering (`U+17C1..U+17C3`
            moves before the base consonant).
      - Thai (`thai`):
          * Groups pre-base visual vowels (`U+0E40..U+0E44`) with their following consonant and
            combining marks under a unified syllable cluster boundary, and orders tone marks
            after above-base vowels when both are present.
    """
    var n = len(items)
    if n <= 1:
        return items.copy()
    if script != "deva" and script != "khmr" and script != "thai" and script != "beng" and script != "taml" and script != "mymr":
        return items.copy()

    var out = List[UseClusterGlyph](capacity=n)
    var i = 0
    if script == "deva":
        while i < n:
            if not _is_deva_consonant(items[i].codepoint):
                out.append(items[i])
                i += 1
                continue
            # Segment one Devanagari orthographic syllable: C (Nukta? Virama C)* Matras/Marks
            var s_start = i
            var base_cluster = items[s_start].cluster
            i += 1
            while i < n:
                var cp = items[i].codepoint
                if cp == 0x093C:  # Nukta
                    i += 1
                elif cp == 0x094D:  # Virama
                    i += 1
                    if i < n and _is_deva_consonant(items[i].codepoint):
                        i += 1
                    else:
                        break
                else:
                    break
            var cons_end = i
            # Consume trailing dependent vowels, signs & marks belonging to this syllable
            while i < n:
                var cp = items[i].codepoint
                if (
                    (cp >= 0x0900 and cp <= 0x0903)
                    or (cp >= 0x093A and cp <= 0x094F and cp != 0x094D)
                    or (cp >= 0x0951 and cp <= 0x0957)
                    or (cp >= 0x0962 and cp <= 0x0963)
                ):
                    i += 1
                else:
                    break
            var s_end = i

            # Build syllable slice with unified cluster ID & OpenType Indic feature mask
            var syl = List[UseClusterGlyph](capacity=s_end - s_start)
            for k in range(s_start, s_end):
                var it = items[k]
                it.cluster = base_cluster
                it.feature_mask |= FEAT_INDIC_PRESENTATION
                if k < cons_end - 1 and k + 1 < s_end and items[k + 1].codepoint == 0x094D:
                    it.feature_mask |= FEAT_HALF
                elif it.codepoint == 0x094D:
                    it.feature_mask |= FEAT_HALF | FEAT_BLWF | FEAT_HALN
                syl.append(it)

            # 1) Pre-base matra (U+093F / U+094E) moves to start of consonant cluster
            var pre_idx = -1
            for k in range(cons_end - s_start, len(syl)):
                if _is_deva_prebase_matra(syl[k].codepoint):
                    pre_idx = k
                    break
            if pre_idx > 0:
                var mv = syl.pop(pre_idx)
                mv.feature_mask |= FEAT_PREF
                syl.insert(0, mv)

            # 2) Reph: leading Ra (0x0930) + Virama (0x094D) before another consonant moves after base
            var offset = 1 if pre_idx > 0 else 0
            if (
                len(syl) >= offset + 3
                and syl[offset].codepoint == 0x0930
                and syl[offset + 1].codepoint == 0x094D
                and _is_deva_consonant(syl[offset + 2].codepoint)
            ):
                var ra = syl.pop(offset)
                var vir = syl.pop(offset)
                ra.feature_mask |= FEAT_RPHF
                vir.feature_mask |= FEAT_RPHF
                # Insert after base consonant/conjunct sequence
                var ins = offset
                while ins < len(syl) and (_is_deva_consonant(syl[ins].codepoint) or syl[ins].codepoint == 0x094D or syl[ins].codepoint == 0x093C):
                    ins += 1
                syl.insert(ins, ra)
                syl.insert(ins + 1, vir)

            for k in range(len(syl)):
                out.append(syl[k])
        return out^

    if script == "khmr":
        while i < n:
            if not _is_khmr_consonant(items[i].codepoint):
                out.append(items[i])
                i += 1
                continue
            var s_start = i
            var base_cluster = items[s_start].cluster
            i += 1
            while i < n:
                var cp = items[i].codepoint
                if cp == 0x17D2:  # Coeng
                    i += 1
                    if i < n and _is_khmr_consonant(items[i].codepoint):
                        i += 1
                    else:
                        break
                elif (cp >= 0x17B6 and cp <= 0x17D3) or cp == 0x17DD:
                    i += 1
                else:
                    break
            var syl = List[UseClusterGlyph](capacity=i - s_start)
            for k in range(s_start, i):
                var it = items[k]
                it.cluster = base_cluster
                it.feature_mask |= FEAT_INDIC_PRESENTATION | FEAT_BLWF | FEAT_ABVF | FEAT_PSTF | FEAT_PREF
                syl.append(it)
            # Move Khmer pre-base vowel (0x17C1..0x17C3) before base consonant
            var pre_idx = -1
            for k in range(1, len(syl)):
                if _is_khmr_prebase_vowel(syl[k].codepoint):
                    pre_idx = k
                    break
            if pre_idx > 0:
                var mv = syl.pop(pre_idx)
                mv.feature_mask |= FEAT_PREF
                syl.insert(0, mv)
            for k in range(len(syl)):
                out.append(syl[k])
        return out^

    if script == "thai":
        while i < n:
            var s_start = i
            var base_cluster = items[s_start].cluster
            if _is_thai_prebase_vowel(items[i].codepoint) and i + 1 < n and _is_thai_consonant(items[i + 1].codepoint):
                i += 2
            elif _is_thai_consonant(items[i].codepoint):
                i += 1
            else:
                out.append(items[i])
                i += 1
                continue
            while i < n and _is_combining_mark(items[i].codepoint):
                i += 1
            var syl = List[UseClusterGlyph](capacity=i - s_start)
            for k in range(s_start, i):
                var it = items[k]
                it.cluster = base_cluster
                it.feature_mask |= FEAT_CCMP | FEAT_ABVS | FEAT_BLWS
                syl.append(it)
            # Canonical Thai mark ordering: above/below vowel (0x0E31, 0x0E34..0x0E3A) before tone (0x0E48..0x0E4B)
            for k in range(1, len(syl) - 1):
                var c0 = syl[k].codepoint
                var c1 = syl[k + 1].codepoint
                if (c0 >= 0x0E48 and c0 <= 0x0E4B) and (c1 == 0x0E31 or (c1 >= 0x0E34 and c1 <= 0x0E3A)):
                    var tmp = syl[k]
                    syl[k] = syl[k + 1]
                    syl[k + 1] = tmp
            for k in range(len(syl)):
                out.append(syl[k])
        return out^

    # Bengali (`beng`), Tamil (`taml`), Myanmar (`mymr`): pre-base matra/medial reordering + OpenType tags
    if script == "beng" or script == "taml" or script == "mymr":
        var virama_cp = 0x09CD if script == "beng" else (0x0BCD if script == "taml" else 0x1039)
        while i < n:
            var cp0 = items[i].codepoint
            var is_cons = (
                (script == "beng" and ((cp0 >= 0x0995 and cp0 <= 0x09B9) or (cp0 >= 0x09DC and cp0 <= 0x09DF)))
                or (script == "taml" and (cp0 >= 0x0B95 and cp0 <= 0x0BB9))
                or (script == "mymr" and (cp0 >= 0x1000 and cp0 <= 0x1021))
            )
            if not is_cons:
                var it = items[i]
                it.feature_mask |= FEAT_INDIC_PRESENTATION
                out.append(it)
                i += 1
                continue
            var s_start = i
            var base_cluster = items[s_start].cluster
            i += 1
            while i < n:
                var cp = items[i].codepoint
                if cp == virama_cp:
                    i += 1
                    if i < n:
                        i += 1
                elif (
                    (script == "beng" and ((cp >= 0x09BC and cp <= 0x09CC) or cp == 0x09D7))
                    or (script == "taml" and ((cp >= 0x0BBE and cp <= 0x0BCC) or cp == 0x0BD7))
                    or (script == "mymr" and ((cp >= 0x102B and cp <= 0x103E) and cp != 0x1039))
                ):
                    i += 1
                else:
                    break
            var syl = List[UseClusterGlyph](capacity=i - s_start)
            for k in range(s_start, i):
                var it = items[k]
                it.cluster = base_cluster
                it.feature_mask |= FEAT_INDIC_PRESENTATION | FEAT_HALF | FEAT_BLWF | FEAT_ABVF | FEAT_PSTF | FEAT_PREF
                syl.append(it)
            # Reorder pre-base vowel/medial to start of syllable
            var pre_idx = -1
            for k in range(1, len(syl)):
                var c = syl[k].codepoint
                var is_pre = (
                    (script == "beng" and (c == 0x09BF or c == 0x09C7 or c == 0x09C8))
                    or (script == "taml" and (c == 0x0BC6 or c == 0x0BC7 or c == 0x0BC8))
                    or (script == "mymr" and (c == 0x1031 or c == 0x103C))
                )
                if is_pre:
                    pre_idx = k
                    break
            if pre_idx > 0:
                var mv = syl.pop(pre_idx)
                mv.feature_mask |= FEAT_PREF
                syl.insert(0, mv)
            for k in range(len(syl)):
                out.append(syl[k])
        return out^

    return items.copy()


struct TextShaper(Copyable, Movable):
    var chain: FontFallbackChain
    var lang_tag: String
    var alt_choice: Int

    def __init__(out self):
        self.chain = FontFallbackChain()
        self.lang_tag = ""
        self.alt_choice = 0

    def __init__(out self, var chain: FontFallbackChain, lang_tag: String = "", alt_choice: Int = 0):
        self.chain = chain^
        self.lang_tag = lang_tag
        self.alt_choice = alt_choice

    def shape_run_slice(
        self,
        codes: List[Int],
        arabic_forms: List[Int],
        start: Int,
        end: Int,
        level: Int,
        px: Float32,
        cluster_offset: Int = 0,
    ) -> List[ShapedRun]:
        """Shape a single BiDi level slice `[start, end)` in logical order, then
        reverse shaped glyphs if `level` is odd (RTL) to produce visual L-to-R runs."""
        var runs = List[ShapedRun]()
        if end <= start or self.chain.count() == 0 or not isfinite(px) or px <= Float32(0.0):
            return runs^

        var rtl = (level & 1) == 1
        # Resolve effective codepoints, font_index, and script per logical position
        var n = end - start
        var eff_codes = List[Int](capacity=n)
        var f_idxs = List[Int](capacity=n)
        var gids = List[Int](capacity=n)
        var scripts = List[String](capacity=n)

        var last_strong_script = String("DFLT")
        for i in range(start, end):
            var c = codes[i]
            var ec = bidi_mirror(c) if rtl else c
            eff_codes.append(ec)
            if is_bidi_format_code(c) or c == 0x0A or c == 0x0D:
                f_idxs.append(-1)
                gids.append(0)
                scripts.append(last_strong_script)
                continue
            var res = self.chain.resolve_codepoint(ec)
            if res[1] == 0 and ec == 0xA0:
                res = self.chain.resolve_codepoint(32)
            f_idxs.append(res[0])
            gids.append(res[1])
            if _is_script_common_or_inherited(ec):
                scripts.append(last_strong_script)
            else:
                var sc = script_of(ec)
                if sc != "DFLT":
                    last_strong_script = sc
                scripts.append(sc)

        # Back-fill leading common scripts with the first strong script in the slice
        var first_strong = String("latn")
        for k in range(n):
            if scripts[k] != "DFLT":
                first_strong = scripts[k]
                break
        for k in range(n):
            if scripts[k] == "DFLT":
                scripts[k] = first_strong

        # Prevent ZWJ/ZWNJ from fragmenting fallback-font GSUB runs
        for k in range(n):
            var c = eff_codes[k]
            if c == 0x200C or c == 0x200D:
                if gids[k] == 0:
                    f_idxs[k] = -1
                else:
                    var nb_fi = -1
                    var p = k - 1
                    while p >= 0:
                        if f_idxs[p] >= 0:
                            nb_fi = f_idxs[p]
                            break
                        p -= 1
                    if nb_fi < 0:
                        var q = k + 1
                        while q < n:
                            if f_idxs[q] >= 0:
                                nb_fi = f_idxs[q]
                                break
                            q += 1
                    if nb_fi >= 0 and nb_fi != f_idxs[k]:
                        var nb_gid = 0
                        if nb_fi == 0 and not self.chain.fonts[0].valid and self.chain.has_baked_primary:
                            var found = self.chain.baked_cp_to_gid.get(c)
                            nb_gid = found.value() if found else 0
                        elif nb_fi < self.chain.count() and self.chain.fonts[nb_fi].valid:
                            nb_gid = self.chain.fonts[nb_fi].glyph_id(c)
                        if nb_gid != 0:
                            f_idxs[k] = nb_fi
                            gids[k] = nb_gid
                        else:
                            f_idxs[k] = -1
                            gids[k] = 0

        # Split into contiguous (font_index, script) runs in logical order
        var sub_runs = List[ShapedRun]()
        var pos = 0
        while pos < n:
            if f_idxs[pos] < 0:
                pos += 1
                continue
            var fi = f_idxs[pos]
            var sc = scripts[pos]
            var r_start = pos
            while pos < n and (f_idxs[pos] < 0 or (f_idxs[pos] == fi and scripts[pos] == sc)):
                pos += 1

            var scale = self.chain.scale_for(fi, px)
            var use_items = List[UseClusterGlyph]()
            var orig_codes_for_cluster = Dict[Int, Int]()
            for k in range(r_start, pos):
                var logical_i = start + k
                var c = eff_codes[k]
                if f_idxs[k] < 0:
                    # ZWNJ inside a run blocks ligatures across it without emitting a glyph
                    if c == 0x200C and len(use_items) > 0:
                        use_items.append(UseClusterGlyph(c, -1, cluster_offset + logical_i, FEAT_DEFAULT))
                    continue
                if (c == 0x200C or c == 0x200D) and gids[k] == 0:
                    continue
                var mask = FEAT_DEFAULT
                if sc == "arab":
                    var form = arabic_forms[logical_i]
                    if form == FORM_INIT:
                        mask |= FEAT_INIT
                    elif form == FORM_MEDI:
                        mask |= FEAT_MEDI
                    elif form == FORM_FINA:
                        mask |= FEAT_FINA
                    else:
                        mask |= FEAT_ISOL
                var cl = cluster_offset + logical_i
                orig_codes_for_cluster[cl] = c
                use_items.append(UseClusterGlyph(c, gids[k], cl, mask))

            if len(use_items) == 0:
                continue

            var ordered_items = reorder_indic_sea_clusters(use_items, sc)
            var gsub_list = List[GsubGlyph](capacity=len(ordered_items))
            var ordered_cps = List[Int](capacity=len(ordered_items))
            for ui in range(len(ordered_items)):
                gsub_list.append(
                    GsubGlyph(
                        ordered_items[ui].glyph_id,
                        ordered_items[ui].cluster,
                        ordered_items[ui].feature_mask,
                        self.alt_choice,
                    )
                )
                ordered_cps.append(ordered_items[ui].codepoint)

            if fi >= 0 and fi < self.chain.count() and self.chain.fonts[fi].valid:
                var is_indic_or_use = (
                    sc == "deva"
                    or sc == "beng"
                    or sc == "taml"
                    or sc == "khmr"
                    or sc == "mymr"
                    or sc == "thai"
                )
                if is_indic_or_use:
                    # Stage 1: Indic / USE Basic & Syllable-forming GSUB features
                    var stage1_mask = (
                        FEAT_LOCL
                        | FEAT_CCMP
                        | FEAT_NUKT
                        | FEAT_AKHN
                        | FEAT_RPHF
                        | FEAT_RKRF
                        | FEAT_PREF
                        | FEAT_BLWF
                        | FEAT_ABVF
                        | FEAT_HALF
                        | FEAT_PSTF
                        | FEAT_VATU
                        | FEAT_CJCT
                    )
                    # Stage 2: Indic / USE Presentation & Contextual Ligature GSUB features
                    var stage2_mask = (
                        FEAT_PRES
                        | FEAT_ABVS
                        | FEAT_BLWS
                        | FEAT_PSTS
                        | FEAT_HALN
                        | FEAT_RLIG
                        | FEAT_LIGA
                        | FEAT_CLIG
                        | FEAT_CALT
                    )
                    self.chain.fonts[fi].apply_gsub(gsub_list, sc, self.lang_tag, stage1_mask)
                    self.chain.fonts[fi].apply_gsub(gsub_list, sc, self.lang_tag, stage2_mask)
                else:
                    self.chain.fonts[fi].apply_gsub(gsub_list, sc, self.lang_tag)

            var final_gsub = List[GsubGlyph](capacity=len(gsub_list))
            var final_cps = List[Int](capacity=len(gsub_list))
            var preserve_cps = (len(gsub_list) == len(ordered_cps))
            for gi in range(len(gsub_list)):
                if gsub_list[gi].glyph_id >= 0:
                    final_gsub.append(gsub_list[gi])
                    if preserve_cps:
                        final_cps.append(ordered_cps[gi])
                    else:
                        var cp_opt = orig_codes_for_cluster.get(gsub_list[gi].cluster)
                        final_cps.append(cp_opt.value() if cp_opt else 0)

            var srun = ShapedRun(level, sc)
            var m = len(final_gsub)
            var use_baked_primary = (fi == 0 and (fi >= self.chain.count() or not self.chain.fonts[0].valid) and self.chain.has_baked_primary)
            var safe_bake_px = self.chain.baked_bake_px if (isfinite(self.chain.baked_bake_px) and self.chain.baked_bake_px >= Float32(1.0)) else Float32(1.0)
            var b_scale = px / safe_bake_px
            if not isfinite(b_scale):
                b_scale = Float32(0.0)

            var run_gids = List[Int](capacity=m)
            var raw_adv = List[Float32](capacity=m)
            var raw_xoff = List[Float32](length=m, fill=Float32(0.0))
            var raw_yoff = List[Float32](length=m, fill=Float32(0.0))
            if not use_baked_primary and fi >= 0 and fi < self.chain.count():
                for g_i in range(m):
                    var gid = final_gsub[g_i].glyph_id
                    run_gids.append(gid)
                    raw_adv.append(self.chain.fonts[fi].advance(gid))
                # Unified script/lang-scoped GPOS (LookupTypes 1..9 + GDEF mark-skipping + RTL visual-order mark compensation)
                self.chain.fonts[fi].apply_gpos(
                    run_gids, raw_adv, raw_xoff, raw_yoff, sc, self.lang_tag, rtl=rtl
                )

            for g_i in range(m):
                var gid = final_gsub[g_i].glyph_id
                var cl = final_gsub[g_i].cluster
                var cp = final_cps[g_i]
                var adv: Float32 = 0.0
                var x_off: Float32 = 0.0
                var y_off: Float32 = 0.0
                if use_baked_primary:
                    var ds_idx = gid - 1
                    if ds_idx >= 0 and ds_idx < len(self.chain.baked_advances):
                        adv = self.chain.baked_advances[ds_idx] * b_scale
                    elif gid == 0 and cp > 0 and not _is_invisible_or_control(cp):
                        var fb_opt = self.chain.baked_cp_to_gid.get(63)
                        var fb_gid = fb_opt.value() if fb_opt else 0
                        if fb_gid > 0 and fb_gid - 1 < len(self.chain.baked_advances):
                            adv = self.chain.baked_advances[fb_gid - 1] * b_scale
                        else:
                            var fb_res = self.chain.resolve_codepoint(63)
                            if fb_res[1] != 0 and fb_res[0] > 0 and fb_res[0] < self.chain.count() and self.chain.fonts[fb_res[0]].valid:
                                adv = self.chain.fonts[fb_res[0]].advance(fb_res[1]) * self.chain.scale_for(fb_res[0], px)
                    if g_i + 1 < m:
                        var k_opt = self.chain.baked_kerning.get(cp * 65536 + final_cps[g_i + 1])
                        if k_opt:
                            adv += k_opt.value() * b_scale
                elif fi >= 0 and fi < self.chain.count():
                    adv = raw_adv[g_i] * scale
                    x_off = raw_xoff[g_i] * scale
                    y_off = raw_yoff[g_i] * scale
                if not isfinite(adv):
                    adv = Float32(0.0)
                if not isfinite(x_off):
                    x_off = Float32(0.0)
                if not isfinite(y_off):
                    y_off = Float32(0.0)
                srun.glyphs.append(ShapedGlyph(cp, gid, fi, cl, adv, 0.0, x_off, y_off, rtl))
                srun.width += adv

            if rtl and len(srun.glyphs) > 1:
                var lo = 0
                var hi = len(srun.glyphs) - 1
                while lo < hi:
                    var tmp = srun.glyphs[lo]
                    srun.glyphs[lo] = srun.glyphs[hi]
                    srun.glyphs[hi] = tmp
                    lo += 1
                    hi -= 1
            sub_runs.append(srun^)

        if rtl and len(sub_runs) > 1:
            var lo = 0
            var hi = len(sub_runs) - 1
            while lo < hi:
                var tmp = sub_runs[lo].copy()
                sub_runs[lo] = sub_runs[hi].copy()
                sub_runs[hi] = tmp^
                lo += 1
                hi -= 1
        for sr in sub_runs:
            runs.append(sr.copy())
        return runs^

    def shape_runs(
        self,
        text: String,
        px: Float32,
        base_dir: Int = BIDI_AUTO,
    ) -> List[ShapedRun]:
        var codes = decode_utf8(text)
        return self.shape_codes_runs(codes, px, base_dir)

    def shape_codes_runs(
        self,
        codes: List[Int],
        px: Float32,
        base_dir: Int = BIDI_AUTO,
    ) -> List[ShapedRun]:
        var out = List[ShapedRun]()
        if len(codes) == 0 or self.chain.count() == 0 or not isfinite(px) or px <= Float32(0.0):
            return out^
        var resolved = resolve_bidi(codes, base_dir)
        var arabic_forms = compute_arabic_forms(codes)
        var bidi_runs = reorder_line(resolved, 0, len(codes))
        for br in bidi_runs:
            var sr_list = self.shape_run_slice(codes, arabic_forms, br.start, br.end, br.level, px)
            for sr in sr_list:
                out.append(sr.copy())
        return out^

    def shape_text(
        self,
        text: String,
        px: Float32,
        base_dir: Int = BIDI_AUTO,
    ) -> List[ShapedGlyph]:
        var glyphs = List[ShapedGlyph]()
        var runs = self.shape_runs(text, px, base_dir)
        for r in runs:
            for g in r.glyphs:
                glyphs.append(g)
        return glyphs^


def shape_text(
    chain: FontFallbackChain,
    text: String,
    px: Float32,
    base_dir: Int = BIDI_AUTO,
    lang_tag: String = "",
    alt_choice: Int = 0,
) -> List[ShapedGlyph]:
    var shaper = TextShaper(chain.copy(), lang_tag, alt_choice)
    return shaper.shape_text(text, px, base_dir)
