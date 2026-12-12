"""Pure-Mojo XKB (`xkb_keymap` text v1) & X11 keysym-to-UTF-8 translator (`flint.platform.xkb`).

Parses `wl_keyboard.keymap` (`XKB_KEYMAP_FORMAT_TEXT_V1`) strings received via memfd
with zero `libxkbcommon` C dependency, maintains modifier/group state from
`wl_keyboard.modifiers`, and provides a complete US QWERTY fallback plus X11 keysym
codepoint resolution for `X11Window`.
"""
from std.collections import Dict, List
from flint.text.utf8 import encode_codepoint

comptime MAX_EVDEV_KEYS: Int = 256
comptime MAX_XKB_GROUPS: Int = 4
comptime MAX_XKB_LEVELS: Int = 8

comptime XKB_MOD_SHIFT: Int = 1
comptime XKB_MOD_LOCK: Int = 2
comptime XKB_MOD_CONTROL: Int = 4
comptime XKB_MOD_MOD1: Int = 8
comptime XKB_MOD_MOD2: Int = 16
comptime XKB_MOD_MOD3: Int = 32
comptime XKB_MOD_MOD4: Int = 64
comptime XKB_MOD_MOD5: Int = 128

comptime XKB_TYPE_ONE_LEVEL: Int = 1
comptime XKB_TYPE_TWO_LEVEL: Int = 2
comptime XKB_TYPE_ALPHABETIC: Int = 3
comptime XKB_TYPE_FOUR_LEVEL: Int = 4
comptime XKB_TYPE_FOUR_LEVEL_ALPHABETIC: Int = 5
comptime XKB_TYPE_FOUR_LEVEL_SEMIALPHABETIC: Int = 6
comptime XKB_TYPE_KEYPAD: Int = 7
comptime XKB_TYPE_FOUR_LEVEL_PLUS_LOCK: Int = 8
comptime XKB_PARSED_TYPE_BASE: Int = 100


def _real_mod_name_to_bit(name: String) -> Int:
    if name == "Shift" or name == "shift":
        return XKB_MOD_SHIFT
    if name == "Lock" or name == "lock" or name == "CapsLock":
        return XKB_MOD_LOCK
    if name == "Control" or name == "control" or name == "Ctrl":
        return XKB_MOD_CONTROL
    if name == "Mod1" or name == "mod1":
        return XKB_MOD_MOD1
    if name == "Mod2" or name == "mod2":
        return XKB_MOD_MOD2
    if name == "Mod3" or name == "mod3":
        return XKB_MOD_MOD3
    if name == "Mod4" or name == "mod4":
        return XKB_MOD_MOD4
    if name == "Mod5" or name == "mod5":
        return XKB_MOD_MOD5
    return 0


def _parse_level_token(tok: String) -> Int:
    """Parses `Level1`..`Level8` (or `1`..`8`) into 0-based level index, or -1."""
    if tok.byte_length() >= 6 and (tok.startswith("Level") or tok.startswith("level")):
        var lv = _parse_dec_or_hex(String(tok[byte=5:]))
        if lv >= 1 and lv <= MAX_XKB_LEVELS:
            return lv - 1
    var raw = _parse_dec_or_hex(tok)
    if raw >= 1 and raw <= MAX_XKB_LEVELS:
        return raw - 1
    return -1


def _unquote_xkb_str(tok: String) -> String:
    if tok.byte_length() >= 2 and tok.startswith('"'):
        return String(tok[byte=1 : tok.byte_length() - 1])
    return tok


struct XkbKeyTypeDef(Copyable, Movable):
    """Parsed `xkb_types` entry (`modifiers = ...; map[mods] = LevelN;`) resolved against `modifier_map`."""
    var name: String
    var mod_tokens: List[String]
    var map_token_lists: List[List[String]]
    var map_levels: List[Int]
    var mod_mask: Int
    var map_mods: List[Int]

    def __init__(out self, name: String = ""):
        self.name = name
        self.mod_tokens = List[String]()
        self.map_token_lists = List[List[String]]()
        self.map_levels = List[Int]()
        self.mod_mask = 0
        self.map_mods = List[Int]()

    def resolve_masks(mut self, vmod_masks: Dict[String, Int]):
        var mask = 0
        for i in range(len(self.mod_tokens)):
            var tok = self.mod_tokens[i]
            var bit = _real_mod_name_to_bit(tok)
            if bit != 0:
                mask |= bit
            elif tok in vmod_masks:
                try:
                    mask |= vmod_masks[tok]
                except:
                    pass
        self.mod_mask = mask
        self.map_mods.clear()
        for m in range(len(self.map_token_lists)):
            var mm = 0
            ref toks = self.map_token_lists[m]
            for k in range(len(toks)):
                var t = toks[k]
                if t == "None" or t == "none":
                    continue
                var b = _real_mod_name_to_bit(t)
                if b != 0:
                    mm |= b
                elif t in vmod_masks:
                    try:
                        mm |= vmod_masks[t]
                    except:
                        pass
            self.map_mods.append(mm & mask)

    def lookup_level(self, mods_eff: Int) -> Int:
        var relevant = mods_eff & self.mod_mask
        for i in range(len(self.map_mods)):
            if self.map_mods[i] == relevant:
                return self.map_levels[i]
        return 0


def _hex_val(b: UInt8) -> Int:
    if b >= 48 and b <= 57:
        return Int(b - 48)
    if b >= 65 and b <= 70:
        return Int(b - 55)
    if b >= 97 and b <= 102:
        return Int(b - 87)
    return -1


def _parse_hex_str(s: String) -> Int:
    var bytes = s.as_bytes()
    if len(bytes) == 0:
        return -1
    var acc = 0
    for i in range(len(bytes)):
        var d = _hex_val(bytes[i])
        if d < 0:
            return -1
        acc = (acc << 4) | d
    return acc


def _parse_dec_or_hex(s: String) -> Int:
    var bytes = s.as_bytes()
    if len(bytes) == 0:
        return -1
    if len(bytes) > 2 and bytes[0] == 48 and (bytes[1] == 120 or bytes[1] == 88):
        return _parse_hex_str(String(s[byte=2:]))
    var acc = 0
    for i in range(len(bytes)):
        var b = bytes[i]
        if b < 48 or b > 57:
            return -1
        acc = acc * 10 + Int(b - 48)
    return acc


def _parse_group_index(g_tok: String) -> Int:
    """Parses case-insensitive `GroupN` / `groupN` (1..MAX_XKB_GROUPS) -> 0-based index, or -1."""
    if g_tok.byte_length() < 6:
        return -1
    var b = g_tok.as_bytes()
    # "group" ASCII case-insensitive check
    if (
        (b[0] != 103 and b[0] != 71)
        or (b[1] != 114 and b[1] != 82)
        or (b[2] != 111 and b[2] != 79)
        or (b[3] != 117 and b[3] != 85)
        or (b[4] != 112 and b[4] != 80)
    ):
        return -1
    var gn = _parse_dec_or_hex(String(g_tok[byte=5:]))
    if gn >= 1 and gn <= MAX_XKB_GROUPS:
        return gn - 1
    return -1


def _is_alpha_cp(cp: Int) -> Bool:
    if cp >= 65 and cp <= 90:
        return True
    if cp >= 97 and cp <= 122:
        return True
    if (cp >= 0xC0 and cp <= 0xD6) or (cp >= 0xD8 and cp <= 0xDE):
        return True
    if (cp >= 0xE0 and cp <= 0xF6) or (cp >= 0xF8 and cp <= 0xFE):
        return True
    return False


def x11_keysym_to_codepoint(keysym: Int) -> Int:
    """Converts a numeric X11/XKB keysym to a printable Unicode codepoint (0 if non-printable)."""
    if keysym <= 0:
        return 0
    # Standard ASCII & Latin-1 direct mapping (0x0020..0x00FF excluding DEL/C1 control)
    if (keysym >= 0x0020 and keysym <= 0x007E) or (keysym >= 0x00A0 and keysym <= 0x00FF):
        return keysym
    # Modern Unicode keysym encoding: 0x01000000 | codepoint
    if keysym >= 0x01000020 and keysym <= 0x0110FFFF:
        var cp = keysym - 0x01000000
        if cp >= 0x20 and cp != 0x7F and not (cp >= 0xD800 and cp <= 0xDFFF):
            return cp
        return 0
    # Currency & common legacy keysyms
    if keysym == 0x20AC:
        return 0x20AC  # EuroSign
    if keysym == 0x0AA2:
        return 0x2013  # endash (approx legacy)
    if keysym == 0x0AAE:
        return 0x2026  # ellipsis
    # Keypad printable keysyms (0xFF80..0xFFB9)
    if keysym == 0xFF80:  # KP_Space
        return 32
    if keysym == 0xFFAA:  # KP_Multiply
        return 42
    if keysym == 0xFFAB:  # KP_Add
        return 43
    if keysym == 0xFFAC:  # KP_Separator
        return 44
    if keysym == 0xFFAD:  # KP_Subtract
        return 45
    if keysym == 0xFFAE:  # KP_Decimal
        return 46
    if keysym == 0xFFAF:  # KP_Divide
        return 47
    if keysym >= 0xFFB0 and keysym <= 0xFFB9:  # KP_0..KP_9
        return 48 + (keysym - 0xFFB0)
    if keysym == 0xFFBD:  # KP_Equal
        return 61
    # Extended Latin-2/3/4/9 common letters
    if keysym == 0x13BC:
        return 0x0152  # OE
    if keysym == 0x13BD:
        return 0x0153  # oe
    if keysym == 0x13BE:
        return 0x0178  # Ydiaeresis
    if keysym == 0x01A9:
        return 0x0160  # Scaron
    if keysym == 0x01B9:
        return 0x0161  # scaron
    if keysym == 0x01AE:
        return 0x017D  # Zcaron
    if keysym == 0x01BE:
        return 0x017E  # zcaron
    return 0


def xkb_keysym_name_to_codepoint(name: String) -> Int:
    """Resolves an XKB keysym name (`a`, `exclam`, `ssharp`, `EuroSign`, `U1E9E`, `0x...`) to Unicode."""
    var n = name.byte_length()
    if n == 0:
        return 0
    var bytes = name.as_bytes()
    if n == 1:
        var b = Int(bytes[0])
        if b >= 32 and b <= 126:
            return b
        return 0
    # Uxxxx Unicode keysym syntax
    if bytes[0] == 85 and n >= 5 and n <= 7:  # 'U'
        var cp = _parse_hex_str(String(name[byte=1:]))
        if cp >= 0x20 and cp <= 0x10FFFF and cp != 0x7F and not (cp >= 0xD800 and cp <= 0xDFFF):
            return cp
    # Hex keysym 0x...
    if n > 2 and bytes[0] == 48 and (bytes[1] == 120 or bytes[1] == 88):
        var ks = _parse_hex_str(String(name[byte=2:]))
        if ks > 0:
            return x11_keysym_to_codepoint(ks)
    # Non-printable / dead / control / modifier keysyms
    if (
        name == "NoSymbol"
        or name == "VoidSymbol"
        or name == "Return"
        or name == "KP_Enter"
        or name == "Tab"
        or name == "ISO_Left_Tab"
        or name == "BackSpace"
        or name == "Escape"
        or name == "Delete"
        or name.startswith("dead_")
        or name.startswith("Shift_")
        or name.startswith("Control_")
        or name.startswith("Alt_")
        or name.startswith("Meta_")
        or name.startswith("Super_")
        or name.startswith("Hyper_")
        or name.startswith("ISO_")
        or name.startswith("XF86")
    ):
        return 0

    # ASCII named symbols
    if name == "space":
        return 32
    if name == "exclam":
        return 33
    if name == "quotedbl":
        return 34
    if name == "numbersign":
        return 35
    if name == "dollar":
        return 36
    if name == "percent":
        return 37
    if name == "ampersand":
        return 38
    if name == "apostrophe" or name == "quoteright":
        return 39
    if name == "parenleft":
        return 40
    if name == "parenright":
        return 41
    if name == "asterisk":
        return 42
    if name == "plus":
        return 43
    if name == "comma":
        return 44
    if name == "minus":
        return 45
    if name == "period":
        return 46
    if name == "slash":
        return 47
    if name == "colon":
        return 58
    if name == "semicolon":
        return 59
    if name == "less":
        return 60
    if name == "equal":
        return 61
    if name == "greater":
        return 62
    if name == "question":
        return 63
    if name == "at":
        return 64
    if name == "bracketleft":
        return 91
    if name == "backslash":
        return 92
    if name == "bracketright":
        return 93
    if name == "asciicircum":
        return 94
    if name == "underscore":
        return 95
    if name == "grave" or name == "quoteleft":
        return 96
    if name == "braceleft":
        return 123
    if name == "bar":
        return 124
    if name == "braceright":
        return 125
    if name == "asciitilde":
        return 126

    # Keypad printable keysyms
    if name.startswith("KP_"):
        if n == 4 and bytes[3] >= 48 and bytes[3] <= 57:
            return Int(bytes[3])
        if name == "KP_Decimal":
            return 46
        if name == "KP_Divide":
            return 47
        if name == "KP_Multiply":
            return 42
        if name == "KP_Subtract":
            return 45
        if name == "KP_Add":
            return 43
        if name == "KP_Equal":
            return 61
        if name == "KP_Space":
            return 32
        if name == "KP_Separator":
            return 44
        return 0

    # Common international / Latin-1 / Euro / typography keysyms
    if name == "nobreakspace":
        return 0x00A0
    if name == "exclamdown":
        return 0x00A1
    if name == "cent":
        return 0x00A2
    if name == "sterling":
        return 0x00A3
    if name == "currency":
        return 0x00A4
    if name == "yen":
        return 0x00A5
    if name == "brokenbar":
        return 0x00A6
    if name == "section":
        return 0x00A7
    if name == "diaeresis":
        return 0x00A8
    if name == "copyright":
        return 0x00A9
    if name == "ordfeminine":
        return 0x00AA
    if name == "guillemotleft":
        return 0x00AB
    if name == "notsign":
        return 0x00AC
    if name == "hyphen":
        return 0x00AD
    if name == "registered":
        return 0x00AE
    if name == "macron":
        return 0x00AF
    if name == "degree":
        return 0x00B0
    if name == "plusminus":
        return 0x00B1
    if name == "twosuperior":
        return 0x00B2
    if name == "threesuperior":
        return 0x00B3
    if name == "acute":
        return 0x00B4
    if name == "mu":
        return 0x00B5
    if name == "paragraph":
        return 0x00B6
    if name == "periodcentered":
        return 0x00B7
    if name == "cedilla":
        return 0x00B8
    if name == "onesuperior":
        return 0x00B9
    if name == "masculine":
        return 0x00BA
    if name == "guillemotright":
        return 0x00BB
    if name == "onequarter":
        return 0x00BC
    if name == "onehalf":
        return 0x00BD
    if name == "threequarters":
        return 0x00BE
    if name == "questiondown":
        return 0x00BF
    if name == "Agrave":
        return 0x00C0
    if name == "Aacute":
        return 0x00C1
    if name == "Acircumflex":
        return 0x00C2
    if name == "Atilde":
        return 0x00C3
    if name == "Adiaeresis":
        return 0x00C4
    if name == "Aring":
        return 0x00C5
    if name == "AE":
        return 0x00C6
    if name == "Ccedilla":
        return 0x00C7
    if name == "Egrave":
        return 0x00C8
    if name == "Eacute":
        return 0x00C9
    if name == "Ecircumflex":
        return 0x00CA
    if name == "Ediaeresis":
        return 0x00CB
    if name == "Igrave":
        return 0x00CC
    if name == "Iacute":
        return 0x00CD
    if name == "Icircumflex":
        return 0x00CE
    if name == "Idiaeresis":
        return 0x00CF
    if name == "ETH":
        return 0x00D0
    if name == "Ntilde":
        return 0x00D1
    if name == "Ograve":
        return 0x00D2
    if name == "Oacute":
        return 0x00D3
    if name == "Ocircumflex":
        return 0x00D4
    if name == "Otilde":
        return 0x00D5
    if name == "Odiaeresis":
        return 0x00D6
    if name == "multiply":
        return 0x00D7
    if name == "Oslash" or name == "Ooblique":
        return 0x00D8
    if name == "Ugrave":
        return 0x00D9
    if name == "Uacute":
        return 0x00DA
    if name == "Ucircumflex":
        return 0x00DB
    if name == "Udiaeresis":
        return 0x00DC
    if name == "Yacute":
        return 0x00DD
    if name == "THORN":
        return 0x00DE
    if name == "ssharp":
        return 0x00DF
    if name == "agrave":
        return 0x00E0
    if name == "aacute":
        return 0x00E1
    if name == "acircumflex":
        return 0x00E2
    if name == "atilde":
        return 0x00E3
    if name == "adiaeresis":
        return 0x00E4
    if name == "aring":
        return 0x00E5
    if name == "ae":
        return 0x00E6
    if name == "ccedilla":
        return 0x00E7
    if name == "egrave":
        return 0x00E8
    if name == "eacute":
        return 0x00E9
    if name == "ecircumflex":
        return 0x00EA
    if name == "ediaeresis":
        return 0x00EB
    if name == "igrave":
        return 0x00EC
    if name == "iacute":
        return 0x00ED
    if name == "icircumflex":
        return 0x00EE
    if name == "idiaeresis":
        return 0x00EF
    if name == "eth":
        return 0x00F0
    if name == "ntilde":
        return 0x00F1
    if name == "ograve":
        return 0x00F2
    if name == "oacute":
        return 0x00F3
    if name == "ocircumflex":
        return 0x00F4
    if name == "otilde":
        return 0x00F5
    if name == "odiaeresis":
        return 0x00F6
    if name == "division":
        return 0x00F7
    if name == "oslash" or name == "ooblique":
        return 0x00F8
    if name == "ugrave":
        return 0x00F9
    if name == "uacute":
        return 0x00FA
    if name == "ucircumflex":
        return 0x00FB
    if name == "udiaeresis":
        return 0x00FC
    if name == "yacute":
        return 0x00FD
    if name == "thorn":
        return 0x00FE
    if name == "ydiaeresis":
        return 0x00FF
    if name == "EuroSign":
        return 0x20AC
    if name == "ellipsis":
        return 0x2026
    if name == "endash":
        return 0x2013
    if name == "emdash":
        return 0x2014
    if name == "leftsinglequotemark":
        return 0x2018
    if name == "rightsinglequotemark":
        return 0x2019
    if name == "leftdoublequotemark":
        return 0x201C
    if name == "rightdoublequotemark":
        return 0x201D
    if name == "bullet":
        return 0x2022
    if name == "OE":
        return 0x0152
    if name == "oe":
        return 0x0153
    if name == "Ydiaeresis":
        return 0x0178
    if name == "Scaron":
        return 0x0160
    if name == "scaron":
        return 0x0161
    if name == "Zcaron":
        return 0x017D
    if name == "zcaron":
        return 0x017E
    # Cyrillic keysyms (Russian / Ukrainian / Serbian common letters)
    if name.startswith("Cyrillic_"):
        return _cyrillic_keysym_to_cp(String(name[byte=9:]))
    # Greek keysyms
    if name.startswith("Greek_"):
        return _greek_keysym_to_cp(String(name[byte=6:]))
    return 0


def _cyrillic_keysym_to_cp(sub: String) -> Int:
    if sub == "a": return 0x0430
    if sub == "be": return 0x0431
    if sub == "ve": return 0x0432
    if sub == "ghe": return 0x0433
    if sub == "de": return 0x0434
    if sub == "ie": return 0x0435
    if sub == "io": return 0x0451
    if sub == "zhe": return 0x0436
    if sub == "ze": return 0x0437
    if sub == "i": return 0x0438
    if sub == "shorti": return 0x0439
    if sub == "ka": return 0x043A
    if sub == "el": return 0x043B
    if sub == "em": return 0x043C
    if sub == "en": return 0x043D
    if sub == "o": return 0x043E
    if sub == "pe": return 0x043F
    if sub == "er": return 0x0440
    if sub == "es": return 0x0441
    if sub == "te": return 0x0442
    if sub == "u": return 0x0443
    if sub == "ef": return 0x0444
    if sub == "ha": return 0x0445
    if sub == "tse": return 0x0446
    if sub == "che": return 0x0447
    if sub == "sha": return 0x0448
    if sub == "shcha": return 0x0449
    if sub == "hardsign": return 0x044A
    if sub == "yeru": return 0x044B
    if sub == "softsign": return 0x044C
    if sub == "e": return 0x044D
    if sub == "yu": return 0x044E
    if sub == "ya": return 0x044F
    if sub == "A": return 0x0410
    if sub == "BE": return 0x0411
    if sub == "VE": return 0x0412
    if sub == "GHE": return 0x0413
    if sub == "DE": return 0x0414
    if sub == "IE": return 0x0415
    if sub == "IO": return 0x0401
    if sub == "ZHE": return 0x0416
    if sub == "ZE": return 0x0417
    if sub == "I": return 0x0418
    if sub == "SHORTI": return 0x0419
    if sub == "KA": return 0x041A
    if sub == "EL": return 0x041B
    if sub == "EM": return 0x041C
    if sub == "EN": return 0x041D
    if sub == "O": return 0x041E
    if sub == "PE": return 0x041F
    if sub == "ER": return 0x0420
    if sub == "ES": return 0x0421
    if sub == "TE": return 0x0422
    if sub == "U": return 0x0423
    if sub == "EF": return 0x0424
    if sub == "HA": return 0x0425
    if sub == "TSE": return 0x0426
    if sub == "CHE": return 0x0427
    if sub == "SHA": return 0x0428
    if sub == "SHCHA": return 0x0429
    if sub == "HARDSIGN": return 0x042A
    if sub == "YERU": return 0x042B
    if sub == "SOFTSIGN": return 0x042C
    if sub == "E": return 0x042D
    if sub == "YU": return 0x042E
    if sub == "YA": return 0x042F
    return 0


def _greek_keysym_to_cp(sub: String) -> Int:
    if sub == "alpha": return 0x03B1
    if sub == "beta": return 0x03B2
    if sub == "gamma": return 0x03B3
    if sub == "delta": return 0x03B4
    if sub == "epsilon": return 0x03B5
    if sub == "zeta": return 0x03B6
    if sub == "eta": return 0x03B7
    if sub == "theta": return 0x03B8
    if sub == "iota": return 0x03B9
    if sub == "kappa": return 0x03BA
    if sub == "lambda" or sub == "lamda": return 0x03BB
    if sub == "mu": return 0x03BC
    if sub == "nu": return 0x03BD
    if sub == "xi": return 0x03BE
    if sub == "omicron": return 0x03BF
    if sub == "pi": return 0x03C0
    if sub == "rho": return 0x03C1
    if sub == "sigma": return 0x03C3
    if sub == "finalsmallsigma": return 0x03C2
    if sub == "tau": return 0x03C4
    if sub == "upsilon": return 0x03C5
    if sub == "phi": return 0x03C6
    if sub == "chi": return 0x03C7
    if sub == "psi": return 0x03C8
    if sub == "omega": return 0x03C9
    if sub == "ALPHA": return 0x0391
    if sub == "BETA": return 0x0392
    if sub == "GAMMA": return 0x0393
    if sub == "DELTA": return 0x0394
    if sub == "EPSILON": return 0x0395
    if sub == "ZETA": return 0x0396
    if sub == "ETA": return 0x0397
    if sub == "THETA": return 0x0398
    if sub == "IOTA": return 0x0399
    if sub == "KAPPA": return 0x039A
    if sub == "LAMBDA" or sub == "LAMDA": return 0x039B
    if sub == "MU": return 0x039C
    if sub == "NU": return 0x039D
    if sub == "XI": return 0x039E
    if sub == "OMICRON": return 0x039F
    if sub == "PI": return 0x03A0
    if sub == "RHO": return 0x03A1
    if sub == "SIGMA": return 0x03A3
    if sub == "TAU": return 0x03A4
    if sub == "UPSILON": return 0x03A5
    if sub == "PHI": return 0x03A6
    if sub == "CHI": return 0x03A7
    if sub == "PSI": return 0x03A8
    if sub == "OMEGA": return 0x03A9
    return 0


# Dead-key & Compose (Multi_key) identifiers
comptime XKB_DEAD_NONE: Int = 0
comptime XKB_DEAD_GRAVE: Int = 1
comptime XKB_DEAD_ACUTE: Int = 2
comptime XKB_DEAD_CIRCUMFLEX: Int = 3
comptime XKB_DEAD_TILDE: Int = 4
comptime XKB_DEAD_DIAERESIS: Int = 5
comptime XKB_DEAD_RING: Int = 6
comptime XKB_DEAD_CEDILLA: Int = 7
comptime XKB_DEAD_CARON: Int = 8
comptime XKB_DEAD_MACRON: Int = 9
comptime XKB_DEAD_DOUBLEACUTE: Int = 10
comptime XKB_MULTI_KEY: Int = 11


def xkb_dead_keysym_id(name: String) -> Int:
    """Maps `dead_*` and `Multi_key` XKB keysym names to `XKB_DEAD_*` / `XKB_MULTI_KEY`."""
    if name == "dead_grave": return XKB_DEAD_GRAVE
    if name == "dead_acute": return XKB_DEAD_ACUTE
    if name == "dead_circumflex": return XKB_DEAD_CIRCUMFLEX
    if name == "dead_tilde": return XKB_DEAD_TILDE
    if name == "dead_diaeresis" or name == "dead_umlaut": return XKB_DEAD_DIAERESIS
    if name == "dead_abovering": return XKB_DEAD_RING
    if name == "dead_cedilla": return XKB_DEAD_CEDILLA
    if name == "dead_caron": return XKB_DEAD_CARON
    if name == "dead_macron": return XKB_DEAD_MACRON
    if name == "dead_doubleacute": return XKB_DEAD_DOUBLEACUTE
    if name == "Multi_key": return XKB_MULTI_KEY
    return XKB_DEAD_NONE


def xkb_dead_spacing_char(dead_id: Int) -> Int:
    """Spacing fallback character when a dead key is followed by Space or repeated."""
    if dead_id == XKB_DEAD_GRAVE: return 0x0060       # `
    if dead_id == XKB_DEAD_ACUTE: return 0x00B4       # ´
    if dead_id == XKB_DEAD_CIRCUMFLEX: return 0x005E  # ^
    if dead_id == XKB_DEAD_TILDE: return 0x007E       # ~
    if dead_id == XKB_DEAD_DIAERESIS: return 0x00A8   # ¨
    if dead_id == XKB_DEAD_RING: return 0x00B0        # °
    if dead_id == XKB_DEAD_CEDILLA: return 0x00B8     # ¸
    if dead_id == XKB_DEAD_CARON: return 0x02C7       # ˇ
    if dead_id == XKB_DEAD_MACRON: return 0x00AF      # ¯
    if dead_id == XKB_DEAD_DOUBLEACUTE: return 0x02DD # ˝
    return 0


def xkb_compose_dead(dead_id: Int, cp: Int) -> Int:
    """Composes `(dead_id, base_codepoint)` into a precomposed Unicode codepoint, or 0 if no entry."""
    if cp == 32:
        return xkb_dead_spacing_char(dead_id)
    if dead_id == XKB_DEAD_GRAVE:
        if cp == 97: return 0x00E0   # à
        if cp == 101: return 0x00E8  # è
        if cp == 105: return 0x00EC  # ì
        if cp == 111: return 0x00F2  # ò
        if cp == 117: return 0x00F9  # ù
        if cp == 65: return 0x00C0   # À
        if cp == 69: return 0x00C8   # È
        if cp == 73: return 0x00CC   # Ì
        if cp == 79: return 0x00D2   # Ò
        if cp == 85: return 0x00D9   # Ù
    elif dead_id == XKB_DEAD_ACUTE:
        if cp == 97: return 0x00E1   # á
        if cp == 101: return 0x00E9  # é
        if cp == 105: return 0x00ED  # í
        if cp == 111: return 0x00F3  # ó
        if cp == 117: return 0x00FA  # ú
        if cp == 121: return 0x00FD  # ý
        if cp == 99: return 0x0107   # ć
        if cp == 110: return 0x0144  # ń
        if cp == 115: return 0x015B  # ś
        if cp == 122: return 0x017A  # ź
        if cp == 65: return 0x00C1   # Á
        if cp == 69: return 0x00C9   # É
        if cp == 73: return 0x00CD   # Í
        if cp == 79: return 0x00D3   # Ó
        if cp == 85: return 0x00DA   # Ú
        if cp == 89: return 0x00DD   # Ý
        if cp == 67: return 0x0106   # Ć
    elif dead_id == XKB_DEAD_CIRCUMFLEX:
        if cp == 97: return 0x00E2   # â
        if cp == 101: return 0x00EA  # ê
        if cp == 105: return 0x00EE  # î
        if cp == 111: return 0x00F4  # ô
        if cp == 117: return 0x00FB  # û
        if cp == 65: return 0x00C2   # Â
        if cp == 69: return 0x00CA   # Ê
        if cp == 73: return 0x00CE   # Î
        if cp == 79: return 0x00D4   # Ô
        if cp == 85: return 0x00DB   # Û
    elif dead_id == XKB_DEAD_TILDE:
        if cp == 97: return 0x00E3   # ã
        if cp == 110: return 0x00F1  # ñ
        if cp == 111: return 0x00F5  # õ
        if cp == 65: return 0x00C3   # Ã
        if cp == 78: return 0x00D1   # Ñ
        if cp == 79: return 0x00D5   # Õ
    elif dead_id == XKB_DEAD_DIAERESIS:
        if cp == 97: return 0x00E4   # ä
        if cp == 101: return 0x00EB  # ë
        if cp == 105: return 0x00EF  # ï
        if cp == 111: return 0x00F6  # ö
        if cp == 117: return 0x00FC  # ü
        if cp == 121: return 0x00FF  # ÿ
        if cp == 65: return 0x00C4   # Ä
        if cp == 69: return 0x00CB   # Ë
        if cp == 73: return 0x00CF   # Ï
        if cp == 79: return 0x00D6   # Ö
        if cp == 85: return 0x00DC   # Ü
        if cp == 89: return 0x0178   # Ÿ
    elif dead_id == XKB_DEAD_RING:
        if cp == 97: return 0x00E5   # å
        if cp == 65: return 0x00C5   # Å
    elif dead_id == XKB_DEAD_CEDILLA:
        if cp == 99: return 0x00E7   # ç
        if cp == 67: return 0x00C7   # Ç
    elif dead_id == XKB_DEAD_CARON:
        if cp == 99: return 0x010D   # č
        if cp == 100: return 0x010F  # ď
        if cp == 101: return 0x011B  # ě
        if cp == 110: return 0x0148  # ň
        if cp == 114: return 0x0159  # ř
        if cp == 115: return 0x0161  # š
        if cp == 116: return 0x0165  # ť
        if cp == 122: return 0x017E  # ž
        if cp == 67: return 0x010C   # Č
        if cp == 83: return 0x0160   # Š
        if cp == 90: return 0x017D   # Ž
    elif dead_id == XKB_DEAD_MACRON:
        if cp == 97: return 0x0101   # ā
        if cp == 101: return 0x0113  # ē
        if cp == 105: return 0x012B  # ī
        if cp == 111: return 0x014D  # ō
        if cp == 117: return 0x016B  # ū
    elif dead_id == XKB_DEAD_DOUBLEACUTE:
        if cp == 111: return 0x0151  # ő
        if cp == 117: return 0x0171  # ű
    return 0


def xkb_compose_multi(first_cp: Int, second_cp: Int) -> Int:
    """Two-character `Multi_key` (Compose) sequence lookup."""
    if (first_cp == 97 and second_cp == 101): return 0x00E6   # ae -> æ
    if (first_cp == 65 and second_cp == 69): return 0x00C6    # AE -> Æ
    if (first_cp == 111 and second_cp == 101): return 0x0153  # oe -> œ
    if (first_cp == 79 and second_cp == 69): return 0x0152    # OE -> Œ
    if (first_cp == 115 and second_cp == 115): return 0x00DF  # ss -> ß
    if (first_cp == 111 and second_cp == 47) or (first_cp == 47 and second_cp == 111): return 0x00F8  # o/ -> ø
    if (first_cp == 79 and second_cp == 47) or (first_cp == 47 and second_cp == 79): return 0x00D8    # O/ -> Ø
    if (first_cp == 99 and second_cp == 44) or (first_cp == 44 and second_cp == 99): return 0x00E7    # c, -> ç
    if (first_cp == 67 and second_cp == 44) or (first_cp == 44 and second_cp == 67): return 0x00C7    # C, -> Ç
    if (first_cp == 110 and second_cp == 126) or (first_cp == 126 and second_cp == 110): return 0x00F1 # n~ -> ñ
    if (first_cp == 101 and second_cp == 39) or (first_cp == 39 and second_cp == 101): return 0x00E9  # e' -> é
    if (first_cp == 117 and second_cp == 34) or (first_cp == 34 and second_cp == 117): return 0x00FC  # u" -> ü
    if first_cp == 60 and second_cp == 45: return 0x2190      # <- -> ←
    if first_cp == 45 and second_cp == 62: return 0x2192      # -> -> →
    if first_cp == 45 and second_cp == 45: return 0x2014      # -- -> —
    if first_cp == 111 and second_cp == 111: return 0x00B0    # oo -> °
    if first_cp == 43 and second_cp == 45: return 0x00B1      # +- -> ±
    if first_cp == 120 and second_cp == 120: return 0x00D7    # xx -> ×
    if (first_cp == 67 and second_cp == 61) or (first_cp == 61 and second_cp == 67) or (first_cp == 101 and second_cp == 61): return 0x20AC  # C= / e= -> €
    if first_cp == 76 and second_cp == 45: return 0x00A3      # L- -> £
    if first_cp == 89 and second_cp == 61: return 0x00A5      # Y= -> ¥
    return 0


struct XkbComposeState(Copyable, Movable):
    """Pure-Mojo dead-key and `Multi_key` Compose sequence state machine."""
    var pending_dead: Int
    var multi_active: Bool
    var multi_first_cp: Int

    def __init__(out self):
        self.pending_dead = XKB_DEAD_NONE
        self.multi_active = False
        self.multi_first_cp = 0

    def is_composing(self) -> Bool:
        return self.pending_dead != XKB_DEAD_NONE or self.multi_active

    def reset(mut self):
        self.pending_dead = XKB_DEAD_NONE
        self.multi_active = False
        self.multi_first_cp = 0

    def feed_dead(mut self, dead_id: Int) -> String:
        """Feeds a `XKB_DEAD_*` or `XKB_MULTI_KEY` press. Returns composed UTF-8 if finalized, else `""`."""
        if dead_id == XKB_DEAD_NONE:
            return String()
        if dead_id == XKB_MULTI_KEY:
            self.pending_dead = XKB_DEAD_NONE
            self.multi_active = True
            self.multi_first_cp = 0
            return String()
        if self.pending_dead == dead_id:
            # Pressing the same dead key twice emits its spacing accent.
            var sp = xkb_dead_spacing_char(dead_id)
            self.reset()
            if sp > 0:
                var bytes = List[UInt8](capacity=4)
                encode_codepoint(bytes, sp)
                return String(unsafe_from_utf8=bytes)
            return String()
        self.multi_active = False
        self.multi_first_cp = 0
        self.pending_dead = dead_id
        return String()

    def feed_codepoint(mut self, cp: Int) -> String:
        """Feeds a printable codepoint into the compose state machine, returning UTF-8 output."""
        if cp <= 0:
            return String()
        if self.pending_dead != XKB_DEAD_NONE:
            var dead = self.pending_dead
            self.pending_dead = XKB_DEAD_NONE
            var composed = xkb_compose_dead(dead, cp)
            var bytes = List[UInt8](capacity=8)
            if composed > 0:
                encode_codepoint(bytes, composed)
                return String(unsafe_from_utf8=bytes)
            # Unmatched dead+char: emit spacing accent followed by the typed character.
            var sp = xkb_dead_spacing_char(dead)
            if sp > 0:
                encode_codepoint(bytes, sp)
            encode_codepoint(bytes, cp)
            return String(unsafe_from_utf8=bytes)
        if self.multi_active:
            if self.multi_first_cp == 0:
                self.multi_first_cp = cp
                return String()
            var first = self.multi_first_cp
            self.reset()
            var composed = xkb_compose_multi(first, cp)
            if composed > 0:
                var bytes = List[UInt8](capacity=4)
                encode_codepoint(bytes, composed)
                return String(unsafe_from_utf8=bytes)
            return String()
        var bytes = List[UInt8](capacity=4)
        encode_codepoint(bytes, cp)
        return String(unsafe_from_utf8=bytes)


def _type_name_to_id(type_name: String) -> Int:
    if type_name == "ONE_LEVEL":
        return XKB_TYPE_ONE_LEVEL
    if type_name == "TWO_LEVEL":
        return XKB_TYPE_TWO_LEVEL
    if type_name == "ALPHABETIC":
        return XKB_TYPE_ALPHABETIC
    if type_name == "FOUR_LEVEL":
        return XKB_TYPE_FOUR_LEVEL
    if type_name == "FOUR_LEVEL_ALPHABETIC":
        return XKB_TYPE_FOUR_LEVEL_ALPHABETIC
    if type_name == "FOUR_LEVEL_SEMIALPHABETIC":
        return XKB_TYPE_FOUR_LEVEL_SEMIALPHABETIC
    if type_name == "FOUR_LEVEL_PLUS_LOCK":
        return XKB_TYPE_FOUR_LEVEL_PLUS_LOCK
    if type_name == "KEYPAD" or type_name == "FOUR_LEVEL_MIXED_KEYPAD":
        return XKB_TYPE_KEYPAD
    return 0


def _infer_key_type(levels: List[Int]) -> Int:
    var n = len(levels)
    if n <= 1:
        return XKB_TYPE_ONE_LEVEL
    var is_alpha = _is_alpha_cp(levels[0]) or _is_alpha_cp(levels[1])
    if n == 2:
        return XKB_TYPE_ALPHABETIC if is_alpha else XKB_TYPE_TWO_LEVEL
    return XKB_TYPE_FOUR_LEVEL_ALPHABETIC if is_alpha else XKB_TYPE_FOUR_LEVEL


def _tokenize_xkb(text: String) -> List[String]:
    var tokens = List[String]()
    var bytes = text.as_bytes()
    var n = len(bytes)
    var i = 0
    while i < n:
        var b = bytes[i]
        if b == 32 or b == 9 or b == 10 or b == 13:
            i += 1
            continue
        # // line comment
        if b == 47 and i + 1 < n and bytes[i + 1] == 47:
            i += 2
            while i < n and bytes[i] != 10:
                i += 1
            continue
        # /* block comment */
        if b == 47 and i + 1 < n and bytes[i + 1] == 42:
            i += 2
            while i + 1 < n and not (bytes[i] == 42 and bytes[i + 1] == 47):
                i += 1
            i += 2
            continue
        # String literal "..."
        if b == 34:
            i += 1
            var start = i
            while i < n and bytes[i] != 34:
                if bytes[i] == 92 and i + 1 < n:
                    i += 2
                else:
                    i += 1
            tokens.append('"' + String(text[byte=start:i]) + '"')
            if i < n:
                i += 1
            continue
        # Key name <NAME>
        if b == 60:
            var start = i
            i += 1
            while i < n and bytes[i] != 62:
                i += 1
            if i < n:
                i += 1
            tokens.append(String(text[byte=start:i]))
            continue
        # Single-char punctuation: { } [ ] ( ) = , ; . +
        if (
            b == 123 or b == 125 or b == 91 or b == 93
            or b == 40 or b == 41 or b == 61 or b == 44 or b == 59 or b == 46 or b == 43
        ):
            tokens.append(String(text[byte=i : i + 1]))
            i += 1
            continue
        # Identifier or number
        var start = i
        while i < n:
            var c = bytes[i]
            if (
                c == 32 or c == 9 or c == 10 or c == 13
                or c == 123 or c == 125 or c == 91 or c == 93
                or c == 40 or c == 41 or c == 61 or c == 44 or c == 59 or c == 46 or c == 43
                or c == 60 or c == 34 or c == 47
            ):
                break
            i += 1
        tokens.append(String(text[byte=start:i]))
    return tokens^


struct XkbKeymap(Movable):
    """Pure-Mojo XKB keymap table (`xkb_keymap` text v1) with US QWERTY fallback and dead-key Compose."""
    var syms: List[Int]          # [evdev * 32 + group * 8 + level]
    var dead_syms: List[Int]     # parallel XKB_DEAD_* / XKB_MULTI_KEY ids
    var key_types: List[Int]     # [evdev * 4 + group]
    var level_counts: List[Int]  # [evdev * 4 + group]
    var group_counts: List[Int]  # [evdev]
    var mods_depressed: Int
    var mods_latched: Int
    var mods_locked: Int
    var active_group: Int
    var has_parsed_keymap: Bool
    var compose: XkbComposeState
    var type_defs: List[XkbKeyTypeDef]
    var type_name_to_idx: Dict[String, Int]
    var vmod_masks: Dict[String, Int]
    var numlock_mask: Int
    var level3_mask: Int
    var level5_mask: Int

    def __init__(out self):
        self.syms = List[Int](length=MAX_EVDEV_KEYS * MAX_XKB_GROUPS * MAX_XKB_LEVELS, fill=0)
        self.dead_syms = List[Int](length=MAX_EVDEV_KEYS * MAX_XKB_GROUPS * MAX_XKB_LEVELS, fill=0)
        self.key_types = List[Int](length=MAX_EVDEV_KEYS * MAX_XKB_GROUPS, fill=XKB_TYPE_TWO_LEVEL)
        self.level_counts = List[Int](length=MAX_EVDEV_KEYS * MAX_XKB_GROUPS, fill=0)
        self.group_counts = List[Int](length=MAX_EVDEV_KEYS, fill=0)
        self.mods_depressed = 0
        self.mods_latched = 0
        self.mods_locked = 0
        self.active_group = 0
        self.has_parsed_keymap = False
        self.compose = XkbComposeState()
        self.type_defs = List[XkbKeyTypeDef]()
        self.type_name_to_idx = Dict[String, Int]()
        self.vmod_masks = Dict[String, Int]()
        self.numlock_mask = XKB_MOD_MOD2
        self.level3_mask = XKB_MOD_MOD5
        self.level5_mask = 0
        self.reset_us_fallback()

    def __moveinit__(out self, deinit existing: Self):
        self.syms = existing.syms^
        self.dead_syms = existing.dead_syms^
        self.key_types = existing.key_types^
        self.level_counts = existing.level_counts^
        self.group_counts = existing.group_counts^
        self.mods_depressed = existing.mods_depressed
        self.mods_latched = existing.mods_latched
        self.mods_locked = existing.mods_locked
        self.active_group = existing.active_group
        self.has_parsed_keymap = existing.has_parsed_keymap
        self.compose = existing.compose^
        self.type_defs = existing.type_defs^
        self.type_name_to_idx = existing.type_name_to_idx^
        self.vmod_masks = existing.vmod_masks^
        self.numlock_mask = existing.numlock_mask
        self.level3_mask = existing.level3_mask
        self.level5_mask = existing.level5_mask

    def _clear_tables(mut self):
        for i in range(len(self.syms)):
            self.syms[i] = 0
            self.dead_syms[i] = 0
        for i in range(len(self.key_types)):
            self.key_types[i] = XKB_TYPE_TWO_LEVEL
            self.level_counts[i] = 0
        for i in range(len(self.group_counts)):
            self.group_counts[i] = 0
        self.compose.reset()
        self.type_defs.clear()
        self.type_name_to_idx = Dict[String, Int]()
        self.vmod_masks = Dict[String, Int]()
        self.numlock_mask = XKB_MOD_MOD2
        self.level3_mask = XKB_MOD_MOD5
        self.level5_mask = 0

    def _clear_key(mut self, evdev: Int):
        if evdev < 0 or evdev >= MAX_EVDEV_KEYS:
            return
        self.group_counts[evdev] = 0
        for g in range(MAX_XKB_GROUPS):
            self.key_types[evdev * MAX_XKB_GROUPS + g] = 0
            self.level_counts[evdev * MAX_XKB_GROUPS + g] = 0
            var base = (evdev * MAX_XKB_GROUPS + g) * MAX_XKB_LEVELS
            for l in range(MAX_XKB_LEVELS):
                self.syms[base + l] = 0
                self.dead_syms[base + l] = 0

    def _set_key_pair(mut self, evdev: Int, lower: Int, upper: Int, ktype: Int, group: Int = 0):
        if evdev < 0 or evdev >= MAX_EVDEV_KEYS or group < 0 or group >= MAX_XKB_GROUPS:
            return
        var base = (evdev * MAX_XKB_GROUPS + group) * MAX_XKB_LEVELS
        self.syms[base] = lower
        self.syms[base + 1] = upper
        self.level_counts[evdev * MAX_XKB_GROUPS + group] = 2
        self.key_types[evdev * MAX_XKB_GROUPS + group] = ktype
        if group + 1 > self.group_counts[evdev]:
            self.group_counts[evdev] = group + 1

    def _set_key_single(mut self, evdev: Int, cp: Int, group: Int = 0):
        if evdev < 0 or evdev >= MAX_EVDEV_KEYS or group < 0 or group >= MAX_XKB_GROUPS:
            return
        var base = (evdev * MAX_XKB_GROUPS + group) * MAX_XKB_LEVELS
        self.syms[base] = cp
        self.level_counts[evdev * MAX_XKB_GROUPS + group] = 1
        self.key_types[evdev * MAX_XKB_GROUPS + group] = XKB_TYPE_ONE_LEVEL
        if group + 1 > self.group_counts[evdev]:
            self.group_counts[evdev] = group + 1

    def reset_us_fallback(mut self):
        self._clear_tables()
        self.has_parsed_keymap = False
        # Letters (evdev codes)
        var letter_codes = [30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45, 21, 44]
        for i in range(26):
            self._set_key_pair(letter_codes[i], 97 + i, 65 + i, XKB_TYPE_ALPHABETIC)
        # Number row
        self._set_key_pair(2, 49, 33, XKB_TYPE_TWO_LEVEL)   # 1 !
        self._set_key_pair(3, 50, 64, XKB_TYPE_TWO_LEVEL)   # 2 @
        self._set_key_pair(4, 51, 35, XKB_TYPE_TWO_LEVEL)   # 3 #
        self._set_key_pair(5, 52, 36, XKB_TYPE_TWO_LEVEL)   # 4 $
        self._set_key_pair(6, 53, 37, XKB_TYPE_TWO_LEVEL)   # 5 %
        self._set_key_pair(7, 54, 94, XKB_TYPE_TWO_LEVEL)   # 6 ^
        self._set_key_pair(8, 55, 38, XKB_TYPE_TWO_LEVEL)   # 7 &
        self._set_key_pair(9, 56, 42, XKB_TYPE_TWO_LEVEL)   # 8 *
        self._set_key_pair(10, 57, 40, XKB_TYPE_TWO_LEVEL)  # 9 (
        self._set_key_pair(11, 48, 41, XKB_TYPE_TWO_LEVEL)  # 0 )
        self._set_key_pair(12, 45, 95, XKB_TYPE_TWO_LEVEL)  # - _
        self._set_key_pair(13, 61, 43, XKB_TYPE_TWO_LEVEL)  # = +
        self._set_key_pair(26, 91, 123, XKB_TYPE_TWO_LEVEL) # [ {
        self._set_key_pair(27, 93, 125, XKB_TYPE_TWO_LEVEL) # ] }
        self._set_key_pair(39, 59, 58, XKB_TYPE_TWO_LEVEL)  # ; :
        self._set_key_pair(40, 39, 34, XKB_TYPE_TWO_LEVEL)  # ' "
        self._set_key_pair(41, 96, 126, XKB_TYPE_TWO_LEVEL) # ` ~
        self._set_key_pair(43, 92, 124, XKB_TYPE_TWO_LEVEL) # \ |
        self._set_key_pair(51, 44, 60, XKB_TYPE_TWO_LEVEL)  # , <
        self._set_key_pair(52, 46, 62, XKB_TYPE_TWO_LEVEL)  # . >
        self._set_key_pair(53, 47, 63, XKB_TYPE_TWO_LEVEL)  # / ?
        self._set_key_pair(86, 60, 62, XKB_TYPE_TWO_LEVEL)  # < > (102nd key)
        self._set_key_single(57, 32)                        # Space
        # Keypad
        self._set_key_single(55, 42)                        # KP_*
        self._set_key_single(74, 45)                        # KP_-
        self._set_key_single(78, 43)                        # KP_+
        self._set_key_single(98, 47)                        # KP_/
        self._set_key_pair(71, 0, 55, XKB_TYPE_KEYPAD)      # KP_7
        self._set_key_pair(72, 0, 56, XKB_TYPE_KEYPAD)      # KP_8
        self._set_key_pair(73, 0, 57, XKB_TYPE_KEYPAD)      # KP_9
        self._set_key_pair(75, 0, 52, XKB_TYPE_KEYPAD)      # KP_4
        self._set_key_pair(76, 0, 53, XKB_TYPE_KEYPAD)      # KP_5
        self._set_key_pair(77, 0, 54, XKB_TYPE_KEYPAD)      # KP_6
        self._set_key_pair(79, 0, 49, XKB_TYPE_KEYPAD)      # KP_1
        self._set_key_pair(80, 0, 50, XKB_TYPE_KEYPAD)      # KP_2
        self._set_key_pair(81, 0, 51, XKB_TYPE_KEYPAD)      # KP_3
        self._set_key_pair(82, 0, 48, XKB_TYPE_KEYPAD)      # KP_0
        self._set_key_pair(83, 0, 46, XKB_TYPE_KEYPAD)      # KP_.

    def set_modifiers(mut self, depressed: Int, latched: Int, locked: Int, group: Int):
        self.mods_depressed = depressed
        self.mods_latched = latched
        self.mods_locked = locked
        self.active_group = max(0, group)

    def _type_id_to_name(self, tid: Int) -> String:
        if tid == XKB_TYPE_ONE_LEVEL:
            return "ONE_LEVEL"
        if tid == XKB_TYPE_TWO_LEVEL:
            return "TWO_LEVEL"
        if tid == XKB_TYPE_ALPHABETIC:
            return "ALPHABETIC"
        if tid == XKB_TYPE_FOUR_LEVEL:
            return "FOUR_LEVEL"
        if tid == XKB_TYPE_FOUR_LEVEL_ALPHABETIC:
            return "FOUR_LEVEL_ALPHABETIC"
        if tid == XKB_TYPE_FOUR_LEVEL_SEMIALPHABETIC:
            return "FOUR_LEVEL_SEMIALPHABETIC"
        if tid == XKB_TYPE_KEYPAD:
            return "KEYPAD"
        if tid == XKB_TYPE_FOUR_LEVEL_PLUS_LOCK:
            return "FOUR_LEVEL_PLUS_LOCK"
        return String()

    def _resolve_type_id_for_name(self, type_name: String) -> Int:
        if type_name in self.type_name_to_idx:
            try:
                return XKB_PARSED_TYPE_BASE + self.type_name_to_idx[type_name]
            except:
                pass
        return _type_name_to_id(type_name)

    def vmod_mask(self, name: String) -> Int:
        """Returns the resolved real modifier bitmask for virtual modifier `name`, or 0 if unbound."""
        if name in self.vmod_masks:
            try:
                return self.vmod_masks[name]
            except:
                return 0
        return 0

    def parse(mut self, text: String) -> Bool:
        """Parses an XKB text v1 keymap (`xkb_keycodes`, `xkb_types`, `xkb_compat`, `xkb_symbols`).
        Resolves `virtual_modifiers` + `modifier_map` into real modifier bitmasks and builds per-type
        `map[mods] = LevelN` lookup tables. Returns True if keys were parsed."""
        self.reset_us_fallback()
        var tokens = _tokenize_xkb(text)
        var n = len(tokens)
        if n == 0:
            return False

        var keyname_to_evdev = Dict[String, Int]()
        var alias_src = List[String]()
        var alias_dst = List[String]()
        var alias_resolved = Dict[String, String]()
        var explicit_vmod_masks = Dict[String, Int]()
        var declared_vmods = List[String]()
        var compat_sym_to_vmod = Dict[String, String]()
        compat_sym_to_vmod["Num_Lock"] = "NumLock"
        compat_sym_to_vmod["ISO_Level3_Shift"] = "LevelThree"
        compat_sym_to_vmod["Mode_switch"] = "AltGr"
        compat_sym_to_vmod["ISO_Level5_Shift"] = "LevelFive"
        compat_sym_to_vmod["Alt_L"] = "Alt"
        compat_sym_to_vmod["Alt_R"] = "Alt"
        compat_sym_to_vmod["Meta_L"] = "Meta"
        compat_sym_to_vmod["Meta_R"] = "Meta"
        compat_sym_to_vmod["Super_L"] = "Super"
        compat_sym_to_vmod["Super_R"] = "Super"
        compat_sym_to_vmod["Hyper_L"] = "Hyper"
        compat_sym_to_vmod["Hyper_R"] = "Hyper"
        compat_sym_to_vmod["Scroll_Lock"] = "ScrollLock"
        var key_to_vmod = Dict[String, String]()
        var modmap_bits = List[Int]()
        var modmap_items = List[String]()

        var section = String("")
        var brace_depth = 0
        var parsed_symbols_count = 0

        var i = 0
        while i < n:
            var tok = tokens[i]
            if tok == "xkb_keycodes" or tok == "xkb_types" or tok == "xkb_compat" or tok == "xkb_symbols" or tok == "xkb_geometry":
                section = tok
                i += 1
                continue
            if tok == "{":
                brace_depth += 1
                i += 1
                continue
            if tok == "}":
                if brace_depth > 0:
                    brace_depth -= 1
                i += 1
                continue

            if section == "xkb_keycodes":
                if tok == "alias" and i + 3 < n and tokens[i + 2] == "=":
                    alias_src.append(tokens[i + 1])
                    alias_dst.append(tokens[i + 3])
                    alias_resolved[tokens[i + 1]] = tokens[i + 3]
                    i += 4
                    continue
                if tok.startswith("<") and i + 2 < n and tokens[i + 1] == "=":
                    var code = _parse_dec_or_hex(tokens[i + 2])
                    if code >= 8 and code - 8 < MAX_EVDEV_KEYS:
                        keyname_to_evdev[tok] = code - 8
                    i += 3
                    continue
            elif section == "xkb_types":
                if tok == "virtual_modifiers":
                    var j = i + 1
                    while j < n and tokens[j] != ";" and tokens[j] != "}":
                        var vm = tokens[j]
                        if vm == ",":
                            j += 1
                            continue
                        declared_vmods.append(vm)
                        if j + 2 < n and tokens[j + 1] == "=":
                            var rmask = 0
                            var k = j + 2
                            while k < n and tokens[k] != "," and tokens[k] != ";" and tokens[k] != "}":
                                if tokens[k] != "+":
                                    rmask |= _real_mod_name_to_bit(tokens[k])
                                k += 1
                            if rmask != 0:
                                explicit_vmod_masks[vm] = rmask
                            j = k
                            continue
                        j += 1
                    if j < n and tokens[j] == ";":
                        j += 1
                    i = j
                    continue
                if tok == "type" and i + 2 < n and tokens[i + 2] == "{":
                    var tname = _unquote_xkb_str(tokens[i + 1])
                    var tdef = XkbKeyTypeDef(tname)
                    var j = i + 3
                    while j < n and tokens[j] != "}":
                        var sub = tokens[j]
                        if sub == ";" or sub == ",":
                            j += 1
                            continue
                        if sub == "modifiers" and j + 1 < n and tokens[j + 1] == "=":
                            var k = j + 2
                            while k < n and tokens[k] != ";" and tokens[k] != "}":
                                if tokens[k] != "+" and tokens[k] != "None" and tokens[k] != "none":
                                    tdef.mod_tokens.append(tokens[k])
                                k += 1
                            if k < n and tokens[k] == ";":
                                k += 1
                            j = k
                            continue
                        if sub == "map" and j + 1 < n and tokens[j + 1] == "[":
                            var k = j + 2
                            var mtoks = List[String]()
                            while k < n and tokens[k] != "]" and tokens[k] != "}":
                                if tokens[k] != "+":
                                    mtoks.append(tokens[k])
                                k += 1
                            if k < n and tokens[k] == "]":
                                k += 1
                            if k + 1 < n and tokens[k] == "=":
                                var lvl = _parse_level_token(tokens[k + 1])
                                if lvl >= 0:
                                    tdef.map_token_lists.append(mtoks^)
                                    tdef.map_levels.append(lvl)
                                k += 2
                            while k < n and tokens[k] != ";" and tokens[k] != "}":
                                k += 1
                            if k < n and tokens[k] == ";":
                                k += 1
                            j = k
                            continue
                        # Skip level_name[...] / preserve[...] statements until ';' or '}'
                        while j < n and tokens[j] != ";" and tokens[j] != "}":
                            j += 1
                        if j < n and tokens[j] == ";":
                            j += 1
                    if j < n and tokens[j] == "}":
                        j += 1
                    if tname.byte_length() > 0:
                        if tname in self.type_name_to_idx:
                            try:
                                var existing_idx = self.type_name_to_idx[tname]
                                self.type_defs[existing_idx] = tdef^
                            except:
                                pass
                        else:
                            var new_idx = len(self.type_defs)
                            self.type_defs.append(tdef^)
                            self.type_name_to_idx[tname] = new_idx
                    i = j
                    continue
            elif section == "xkb_compat":
                if tok == "interpret" and i + 1 < n:
                    var sym_name = tokens[i + 1]
                    var j = i + 2
                    while j < n and tokens[j] != "{" and tokens[j] != ";":
                        j += 1
                    if j < n and tokens[j] == "{":
                        j += 1
                        var inner = 1
                        while j < n and inner > 0:
                            if tokens[j] == "{":
                                inner += 1
                            elif tokens[j] == "}":
                                inner -= 1
                            elif (
                                inner == 1
                                and (tokens[j] == "virtualModifier" or tokens[j] == "virtualMod")
                                and j + 2 < n
                                and tokens[j + 1] == "="
                            ):
                                compat_sym_to_vmod[sym_name] = tokens[j + 2]
                                j += 2
                            j += 1
                        i = j
                        continue
            elif section == "xkb_symbols":
                # Resolve aliases (including chained forward aliases) once we enter xkb_symbols
                if len(alias_src) > 0:
                    var max_passes = len(alias_src)
                    for _ in range(max_passes):
                        var changed = False
                        for a_idx in range(len(alias_src)):
                            var src = alias_src[a_idx]
                            var dst = alias_dst[a_idx]
                            if (src not in keyname_to_evdev) and (dst in keyname_to_evdev):
                                try:
                                    keyname_to_evdev[src] = keyname_to_evdev[dst]
                                    changed = True
                                except:
                                    pass
                        if not changed:
                            break
                    alias_src.clear()
                    alias_dst.clear()

                if tok == "modifier_map" and i + 2 < n and tokens[i + 2] == "{":
                    var mbit = _real_mod_name_to_bit(tokens[i + 1])
                    var j = i + 3
                    while j < n and tokens[j] != "}":
                        if tokens[j] != "," and mbit != 0:
                            modmap_bits.append(mbit)
                            modmap_items.append(tokens[j])
                        j += 1
                    if j < n and tokens[j] == "}":
                        j += 1
                    i = j
                    continue

                if tok == "key" and i + 2 < n and tokens[i + 1].startswith("<") and tokens[i + 2] == "{":
                    var kname = tokens[i + 1]
                    var evdev = -1
                    if kname in keyname_to_evdev:
                        try:
                            evdev = keyname_to_evdev[kname]
                        except:
                            evdev = -1
                    var j = i + 3
                    var explicit_types = List[Int](length=MAX_XKB_GROUPS, fill=0)
                    var cleared_key = False
                    var at_stmt_start = True
                    while j < n and tokens[j] != "}":
                        var sub = tokens[j]
                        if sub == "," or sub == ";":
                            at_stmt_start = True
                            j += 1
                            continue
                        if (sub == "vmods" or sub == "virtualMods" or sub == "virtualModifiers") and j + 2 < n and tokens[j + 1] == "=":
                            key_to_vmod[kname] = tokens[j + 2]
                            at_stmt_start = False
                            j += 3
                            continue
                        if sub == "type":
                            var grp = 0
                            var k = j + 1
                            if k + 2 < n and tokens[k] == "[" and tokens[k + 2] == "]":
                                var parsed_grp = _parse_group_index(tokens[k + 1])
                                if parsed_grp >= 0:
                                    grp = parsed_grp
                                k += 3
                            if k + 1 < n and tokens[k] == "=":
                                var t_str = _unquote_xkb_str(tokens[k + 1])
                                var tid = self._resolve_type_id_for_name(t_str)
                                if tid != 0:
                                    explicit_types[grp] = tid
                                at_stmt_start = False
                                j = k + 2
                                continue
                        elif sub == "symbols" or (sub == "[" and at_stmt_start):
                            var grp = 0
                            var k = j
                            var was_bare = (sub == "[")
                            if sub == "symbols":
                                k += 1
                                if k + 2 < n and tokens[k] == "[" and tokens[k + 2] == "]":
                                    var parsed_grp = _parse_group_index(tokens[k + 1])
                                    if parsed_grp >= 0:
                                        grp = parsed_grp
                                    k += 3
                                if k < n and tokens[k] == "=":
                                    k += 1
                            if k < n and tokens[k] == "[":
                                k += 1
                                var lvls = List[Int]()
                                var dead_lvls = List[Int]()
                                var first_sym_name = String()
                                while k < n and tokens[k] != "]" and tokens[k] != "}":
                                    if tokens[k] != ",":
                                        if first_sym_name.byte_length() == 0:
                                            first_sym_name = tokens[k]
                                        lvls.append(xkb_keysym_name_to_codepoint(tokens[k]))
                                        dead_lvls.append(xkb_dead_keysym_id(tokens[k]))
                                    k += 1
                                if k < n and tokens[k] == "]":
                                    k += 1
                                if first_sym_name.byte_length() > 0 and (first_sym_name in compat_sym_to_vmod) and (kname not in key_to_vmod):
                                    try:
                                        key_to_vmod[kname] = compat_sym_to_vmod[first_sym_name]
                                    except:
                                        pass
                                if evdev >= 0 and evdev < MAX_EVDEV_KEYS and len(lvls) > 0:
                                    if not cleared_key:
                                        self._clear_key(evdev)
                                        cleared_key = True
                                    var cnt = min(MAX_XKB_LEVELS, len(lvls))
                                    var base = (evdev * MAX_XKB_GROUPS + grp) * MAX_XKB_LEVELS
                                    for l in range(cnt):
                                        self.syms[base + l] = lvls[l]
                                        self.dead_syms[base + l] = dead_lvls[l]
                                    self.level_counts[evdev * MAX_XKB_GROUPS + grp] = cnt
                                    var tid = explicit_types[grp]
                                    if tid == 0:
                                        var inferred = _infer_key_type(lvls)
                                        var inf_name = self._type_id_to_name(inferred)
                                        var parsed_tid = self._resolve_type_id_for_name(inf_name) if inf_name.byte_length() > 0 else 0
                                        tid = parsed_tid if parsed_tid != 0 else inferred
                                    self.key_types[evdev * MAX_XKB_GROUPS + grp] = tid
                                    if grp + 1 > self.group_counts[evdev]:
                                        self.group_counts[evdev] = grp + 1
                                    parsed_symbols_count += 1
                                at_stmt_start = was_bare
                                j = k
                                continue
                        # Skip unknown attribute statements (e.g. actions[Group1]=[...], overlay...)
                        at_stmt_start = False
                        var bracket_depth = 0
                        var paren_depth = 0
                        var inner_brace_depth = 0
                        while j < n:
                            var t = tokens[j]
                            if bracket_depth == 0 and paren_depth == 0 and inner_brace_depth == 0:
                                if t == "}":
                                    break
                                if t == "," or t == ";":
                                    at_stmt_start = True
                                    j += 1
                                    break
                            if t == "[":
                                bracket_depth += 1
                            elif t == "]":
                                if bracket_depth > 0:
                                    bracket_depth -= 1
                            elif t == "(":
                                paren_depth += 1
                            elif t == ")":
                                if paren_depth > 0:
                                    paren_depth -= 1
                            elif t == "{":
                                inner_brace_depth += 1
                            elif t == "}":
                                if inner_brace_depth > 0:
                                    inner_brace_depth -= 1
                                else:
                                    break
                            j += 1
                    # Apply explicit types even if `type[GroupN]` followed `symbols[GroupN]`
                    if evdev >= 0 and evdev < MAX_EVDEV_KEYS and cleared_key:
                        for g in range(MAX_XKB_GROUPS):
                            if explicit_types[g] != 0 and self.level_counts[evdev * MAX_XKB_GROUPS + g] > 0:
                                self.key_types[evdev * MAX_XKB_GROUPS + g] = explicit_types[g]
                    if j < n and tokens[j] == "}":
                        j += 1
                    i = j
                    continue
            i += 1

        # Resolve virtual modifiers from explicit `virtual_modifiers X = ModY` and `modifier_map`
        self.vmod_masks = Dict[String, Int]()
        for dv_i in range(len(declared_vmods)):
            var vm_name = declared_vmods[dv_i]
            if vm_name in explicit_vmod_masks:
                try:
                    self.vmod_masks[vm_name] = explicit_vmod_masks[vm_name]
                except:
                    pass
        for mm_i in range(len(modmap_items)):
            var mbit = modmap_bits[mm_i]
            var item = modmap_items[mm_i]
            var resolved_vmod = String()
            if item in key_to_vmod:
                try:
                    resolved_vmod = key_to_vmod[item]
                except:
                    pass
            elif item in alias_resolved:
                try:
                    var dst_k = alias_resolved[item]
                    if dst_k in key_to_vmod:
                        resolved_vmod = key_to_vmod[dst_k]
                except:
                    pass
            elif item in compat_sym_to_vmod:
                try:
                    resolved_vmod = compat_sym_to_vmod[item]
                except:
                    pass
            if resolved_vmod.byte_length() == 0:
                if item == "<LVL3>":
                    resolved_vmod = "LevelThree"
                elif item == "<MDSW>":
                    resolved_vmod = "AltGr"
                elif item == "<NMLK>":
                    resolved_vmod = "NumLock"
                elif item == "<LVL5>":
                    resolved_vmod = "LevelFive"
                elif item == "<LALT>" or item == "<RALT>" or item == "<ALT>":
                    resolved_vmod = "Alt"
                elif item == "<LWIN>" or item == "<RWIN>" or item == "<SUPR>":
                    resolved_vmod = "Super"
            if resolved_vmod.byte_length() > 0:
                var prev = 0
                if resolved_vmod in self.vmod_masks:
                    try:
                        prev = self.vmod_masks[resolved_vmod]
                    except:
                        prev = 0
                self.vmod_masks[resolved_vmod] = prev | mbit

        # Standard XKB fallback masks ONLY for virtual modifiers never bound by `modifier_map`
        if "NumLock" not in self.vmod_masks:
            self.vmod_masks["NumLock"] = XKB_MOD_MOD2
        if "LevelThree" not in self.vmod_masks:
            self.vmod_masks["LevelThree"] = XKB_MOD_MOD5
        if "AltGr" not in self.vmod_masks:
            self.vmod_masks["AltGr"] = self.vmod_mask("LevelThree")
        if "Alt" not in self.vmod_masks:
            self.vmod_masks["Alt"] = XKB_MOD_MOD1
        if "Super" not in self.vmod_masks:
            self.vmod_masks["Super"] = XKB_MOD_MOD4

        self.numlock_mask = self.vmod_mask("NumLock")
        self.level3_mask = self.vmod_mask("LevelThree") | self.vmod_mask("AltGr")
        self.level5_mask = self.vmod_mask("LevelFive")

        for ti in range(len(self.type_defs)):
            self.type_defs[ti].resolve_masks(self.vmod_masks)

        if parsed_symbols_count > 0:
            self.has_parsed_keymap = True
        return self.has_parsed_keymap

    def _resolve_level_slot(self, evdev_code: Int) -> Int:
        if evdev_code < 0 or evdev_code >= MAX_EVDEV_KEYS:
            return -1
        var mods_active = self.mods_depressed | self.mods_latched
        var n_groups = self.group_counts[evdev_code]
        if n_groups <= 0:
            return -1
        var grp = self.active_group % n_groups
        var n_levels = self.level_counts[evdev_code * MAX_XKB_GROUPS + grp]
        if n_levels <= 0:
            grp = 0
            n_levels = self.level_counts[evdev_code * MAX_XKB_GROUPS]
            if n_levels <= 0:
                return -1
        var ktype = self.key_types[evdev_code * MAX_XKB_GROUPS + grp]
        if ktype == 0:
            ktype = XKB_TYPE_TWO_LEVEL

        var mods_eff = mods_active | self.mods_locked
        var shift = (mods_eff & XKB_MOD_SHIFT) != 0
        var level = 0

        if ktype >= XKB_PARSED_TYPE_BASE and (ktype - XKB_PARSED_TYPE_BASE) < len(self.type_defs):
            ref td = self.type_defs[ktype - XKB_PARSED_TYPE_BASE]
            # Suppress printable UTF-8 text while Control or Alt (Mod1) is held unless consumed by this key type
            var unconsumed_shortcut_mods = (XKB_MOD_CONTROL | XKB_MOD_MOD1) & (~td.mod_mask)
            if (mods_active & unconsumed_shortcut_mods) != 0:
                return -1
            level = td.lookup_level(mods_eff)
        else:
            # Suppress printable UTF-8 text while Control or Alt (Mod1) is held
            if (mods_active & (XKB_MOD_CONTROL | XKB_MOD_MOD1)) != 0:
                return -1
            var caps = (self.mods_locked & XKB_MOD_LOCK) != 0
            var numlock = (mods_eff & self.numlock_mask) != 0
            var altgr = (mods_eff & self.level3_mask) != 0

            if ktype == XKB_TYPE_ONE_LEVEL:
                level = 0
            elif ktype == XKB_TYPE_TWO_LEVEL:
                level = 1 if shift else 0
            elif ktype == XKB_TYPE_ALPHABETIC:
                level = 1 if (shift != caps) else 0
            elif ktype == XKB_TYPE_KEYPAD:
                level = 1 if (numlock != shift) else 0
            elif ktype == XKB_TYPE_FOUR_LEVEL:
                level = (2 if altgr else 0) + (1 if shift else 0)
            elif ktype == XKB_TYPE_FOUR_LEVEL_ALPHABETIC:
                level = (2 if altgr else 0) + (1 if (shift != caps) else 0)
            elif ktype == XKB_TYPE_FOUR_LEVEL_SEMIALPHABETIC:
                if altgr:
                    level = 2 + (1 if shift else 0)
                else:
                    level = 1 if (shift != caps) else 0
            elif ktype == XKB_TYPE_FOUR_LEVEL_PLUS_LOCK:
                if caps and not altgr and not shift and n_levels > 4:
                    level = 4
                elif altgr:
                    level = 2 + (1 if shift else 0)
                else:
                    level = 1 if shift else 0

        if level >= n_levels:
            level = 1 if (shift and n_levels >= 2) else 0

        return (evdev_code * MAX_XKB_GROUPS + grp) * MAX_XKB_LEVELS + level

    def translate_key_to_codepoint(self, evdev_code: Int) -> Int:
        var slot = self._resolve_level_slot(evdev_code)
        if slot < 0:
            return 0
        return self.syms[slot]

    def translate_key_dead_id(self, evdev_code: Int) -> Int:
        var slot = self._resolve_level_slot(evdev_code)
        if slot < 0:
            return XKB_DEAD_NONE
        return self.dead_syms[slot]

    def reset_compose(mut self):
        self.compose.reset()

    def translate_key_composed(mut self, evdev_code: Int) -> String:
        """Translates `evdev_code` through dead-key and `Multi_key` Compose sequences into UTF-8."""
        var slot = self._resolve_level_slot(evdev_code)
        if slot < 0:
            return String()
        var dead_id = self.dead_syms[slot]
        if dead_id != XKB_DEAD_NONE:
            return self.compose.feed_dead(dead_id)
        var cp = self.syms[slot]
        if cp <= 0:
            return String()
        return self.compose.feed_codepoint(cp)

    def base_codepoint(self, evdev_code: Int) -> Int:
        """The unmodified (level 1) character of `evdev_code` in the active group, ignoring every
        modifier: what the key is labelled on this layout, for shortcut matching. 0 if none."""
        if evdev_code < 0 or evdev_code >= MAX_EVDEV_KEYS:
            return 0
        var n_groups = self.group_counts[evdev_code]
        if n_groups <= 0:
            return 0
        var grp = self.active_group % n_groups
        if self.level_counts[evdev_code * MAX_XKB_GROUPS + grp] <= 0:
            grp = 0
            if self.level_counts[evdev_code * MAX_XKB_GROUPS] <= 0:
                return 0
        return self.syms[(evdev_code * MAX_XKB_GROUPS + grp) * MAX_XKB_LEVELS]

    def translate_key_to_utf8(self, evdev_code: Int) -> String:
        var cp = self.translate_key_to_codepoint(evdev_code)
        if cp <= 0:
            return ""
        var bytes = List[UInt8](capacity=4)
        encode_codepoint(bytes, cp)
        return String(unsafe_from_utf8=bytes)
