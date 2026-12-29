"""Cookable UTF-8 Fluent/ICU Localization & Message Catalog (`flint.text.catalog`).

Supports:
  - Locale fallback chains (`locale` -> base `language` -> `fallback_locale`) from JSON catalogs
    or programmatic overrides.
  - Named `{var}` placeholder interpolation (Fluent / ICU style).
  - Full CLDR cardinal plural categories (`zero`, `one`, `two`, `few`, `many`, `other`) across
    English/Germanic, French, Romance, Slavic (`ru`/`pl`/`uk`), Arabic (`ar`), and CJK (`ja`/`zh`/`ko`).
  - Inline ICU plural blocks (`{count, plural, zero {...} one {# item} other {# items}}`) as well
    as JSON plural maps (`{"one": "{count} item", "other": "{count} items"}`).
  - Locale-aware integer and decimal number formatting (`en-US`, `de-DE`, `fr-FR`, `ja-JP`, etc.).
"""
from std.collections import Dict, List
from std.math import isfinite, max
from flint.core.json import JsonDocument, parse_json


def _base_lang(locale: String) -> String:
    var b = locale.as_bytes()
    var end = len(b)
    for i in range(len(b)):
        if b[i] == 45 or b[i] == 95:  # '-' or '_'
            end = i
            break
    var out = List[UInt8](capacity=end)
    for i in range(end):
        var c = b[i]
        if c >= 65 and c <= 90:
            c += 32
        out.append(c)
    return String(unsafe_from_utf8=out)


def cldr_plural_category(locale: String, count: Int) -> String:
    """Returns the CLDR cardinal plural category (`zero`/`one`/`two`/`few`/`many`/`other`) for `locale` and `count`."""
    var lang = _base_lang(locale)
    var n = -count if count < 0 else count
    var mod10 = n % 10
    var mod100 = n % 100

    # CJK & Southeast Asian: single 'other' category
    if lang == "ja" or lang == "zh" or lang == "ko" or lang == "th" or lang == "km" or lang == "vi" or lang == "id":
        return "other"

    # Arabic: all 6 CLDR plural categories
    if lang == "ar":
        if n == 0:
            return "zero"
        if n == 1:
            return "one"
        if n == 2:
            return "two"
        if mod100 >= 3 and mod100 <= 10:
            return "few"
        if mod100 >= 11 and mod100 <= 99:
            return "many"
        return "other"

    # Polish
    if lang == "pl":
        if n == 1:
            return "one"
        if mod10 >= 2 and mod10 <= 4 and (mod100 < 12 or mod100 > 14):
            return "few"
        return "many"

    # Russian / Ukrainian / Serbian / Croatian
    if lang == "ru" or lang == "uk" or lang == "sr" or lang == "hr":
        if mod10 == 1 and mod100 != 11:
            return "one"
        if mod10 >= 2 and mod10 <= 4 and (mod100 < 12 or mod100 > 14):
            return "few"
        return "many"

    # French / Hindi: 0 and 1 are 'one'
    if lang == "fr" or lang == "hi":
        if n == 0 or n == 1:
            return "one"
        return "other"

    # English, German, Spanish, Italian, Portuguese, Dutch, etc.
    if n == 1:
        return "one"
    return "other"


def _locale_region(locale: String) -> String:
    var b = locale.as_bytes()
    var dash = -1
    for i in range(len(b)):
        if b[i] == 45 or b[i] == 95:  # '-' or '_'
            dash = i
            break
    if dash < 0 or dash + 1 >= len(b):
        return String()
    var end = len(b)
    for i in range(dash + 1, len(b)):
        if b[i] == 45 or b[i] == 95:
            end = i
            break
    var out = List[UInt8](capacity=end - dash - 1)
    for i in range(dash + 1, end):
        var c = b[i]
        if c >= 97 and c <= 122:
            c -= 32
        out.append(c)
    return String(unsafe_from_utf8=out)


def cldr_ordinal_category(locale: String, count: Int) -> String:
    """Returns the CLDR ordinal plural category (`zero`/`one`/`two`/`few`/`many`/`other`) for `locale`."""
    var lang = _base_lang(locale)
    var n = -count if count < 0 else count
    var mod10 = n % 10
    var mod100 = n % 100
    if lang == "en":
        if mod10 == 1 and mod100 != 11:
            return "one"
        if mod10 == 2 and mod100 != 12:
            return "two"
        if mod10 == 3 and mod100 != 13:
            return "few"
        return "other"
    if lang == "fr" or lang == "hi":
        return "one" if n == 1 else "other"
    if lang == "it":
        if n == 11 or n == 8 or n == 80 or n == 800:
            return "many"
        return "other"
    if lang == "cy":
        if n == 0 or n == 7 or n == 8 or n == 9:
            return "zero"
        if n == 1:
            return "one"
        if n == 2:
            return "two"
        if n == 3 or n == 4:
            return "few"
        if n == 5 or n == 6:
            return "many"
        return "other"
    return "other"


def _locale_number_separators(locale: String) -> Tuple[UInt8, UInt8]:
    """Returns `(thousands_sep_ascii, decimal_sep_ascii)` for `locale`."""
    var lang = _base_lang(locale)
    if lang == "de" or lang == "es" or lang == "it" or lang == "pt" or lang == "nl" or lang == "tr":
        return (UInt8(46), UInt8(44))  # '.' thousands, ',' decimal
    if lang == "fr" or lang == "ru" or lang == "pl" or lang == "uk" or lang == "fi" or lang == "sv":
        return (UInt8(32), UInt8(44))  # ' ' thousands, ',' decimal
    return (UInt8(44), UInt8(46))      # ',' thousands, '.' decimal


def format_locale_int(locale: String, val: Int) -> String:
    """Formats an integer with locale-appropriate digit grouping (`1,250`, `1.250`, `1 250`,
    and Indian 2-2-3 grouping `12,34,567` for `en-IN` / `hi-IN`)."""
    var neg = val < 0
    var mag = -val if neg else val
    var raw = String(mag)
    var n = raw.byte_length()
    if n <= 3:
        return ("-" + raw) if neg else raw
    var seps = _locale_number_separators(locale)
    var grp = seps[0]
    var bytes = raw.as_bytes()
    var indian = _locale_region(locale) == "IN" or _base_lang(locale) == "hi"
    var out = List[UInt8](capacity=n + n // 2 + (1 if neg else 0))
    if neg:
        out.append(UInt8(45))  # '-'
    if indian:
        # Indian numbering system: rightmost group of 3, then groups of 2 (e.g. 12,34,567)
        var head_len = n - 3
        for i in range(head_len):
            if i > 0 and ((head_len - i) % 2) == 0:
                out.append(grp)
            out.append(bytes[i])
        out.append(grp)
        for i in range(head_len, n):
            out.append(bytes[i])
    else:
        for i in range(n):
            if i > 0 and ((n - i) % 3) == 0:
                out.append(grp)
            out.append(bytes[i])
    return String(unsafe_from_utf8=out)


def format_locale_float(locale: String, val: Float32, decimals: Int = 1) -> String:
    """Formats a finite float with locale-appropriate grouping and decimal separator."""
    if not isfinite(val):
        return "0"
    var d = max(0, min(6, decimals))
    var neg = val < Float32(0.0)
    var mag = -val if neg else val
    var scale = 1
    for _ in range(d):
        scale *= 10
    var scaled = Int(mag * Float32(scale) + Float32(0.5))
    var int_part = scaled // scale
    var frac_part = scaled % scale
    var int_str = format_locale_int(locale, int_part)
    var prefix = "-" if neg else ""
    if d == 0:
        return prefix + int_str
    var seps = _locale_number_separators(locale)
    var dec_b = List[UInt8](capacity=1)
    dec_b.append(seps[1])
    var dec_s = String(unsafe_from_utf8=dec_b)
    var frac_raw = String(frac_part)
    while frac_raw.byte_length() < d:
        var updated_frac_raw = "0" + frac_raw
        frac_raw = updated_frac_raw^
    return prefix + int_str + dec_s + frac_raw


def _pad2(v: Int) -> String:
    var c = max(0, v)
    return ("0" + String(c)) if c < 10 else String(c)


def _pad4(v: Int) -> String:
    var s = String(max(0, v))
    while s.byte_length() < 4:
        var updated_s = "0" + s
        s = updated_s^
    return s^


def _currency_symbol(code: String) -> String:
    if code == "USD":
        return "$"
    if code == "EUR":
        return "€"
    if code == "GBP":
        return "£"
    if code == "JPY":
        return "¥"
    if code == "INR":
        return "₹"
    if code == "KRW":
        return "₩"
    if code == "CAD":
        return "CA$"
    if code == "AUD":
        return "A$"
    return code


def format_locale_currency(locale: String, amount: Float32, currency_code: String = "USD") -> String:
    """Formats a currency amount using locale grouping, decimals, and symbol placement."""
    var neg = isfinite(amount) and amount < Float32(0.0)
    var mag = -amount if neg else (amount if isfinite(amount) else Float32(0.0))
    var decimals = 0 if (currency_code == "JPY" or currency_code == "KRW") else 2
    var num = format_locale_float(locale, mag, decimals)
    var sym = _currency_symbol(currency_code)
    var lang = _base_lang(locale)
    var suffix_style = (
        lang == "de" or lang == "fr" or lang == "es" or lang == "it" or lang == "pt" or lang == "ru" or lang == "pl" or lang == "fi" or lang == "sv"
    )
    var sign = "-" if neg else ""
    if suffix_style:
        return sign + num + " " + sym
    if sym == currency_code:
        return sign + sym + " " + num
    return sign + sym + num


def format_locale_date(locale: String, year: Int, month: Int, day: Int) -> String:
    """Formats a calendar date according to `locale` conventions (`MM/DD/YYYY`, `DD.MM.YYYY`, `DD/MM/YYYY`, `YYYY-MM-DD`)."""
    var y = _pad4(year)
    var m = _pad2(max(1, min(12, month)))
    var d = _pad2(max(1, min(31, day)))
    var lang = _base_lang(locale)
    var reg = _locale_region(locale)
    if lang == "en" and (reg == "US" or reg.byte_length() == 0):
        return m + "/" + d + "/" + y
    if lang == "de" or lang == "ru" or lang == "pl" or lang == "fi" or lang == "uk":
        return d + "." + m + "." + y
    if lang == "ja" or lang == "zh" or lang == "ko":
        return y + "/" + m + "/" + d
    if lang == "sv":
        return y + "-" + m + "-" + d
    if lang == "fr" or lang == "es" or lang == "it" or lang == "pt" or lang == "nl" or lang == "hi" or reg == "GB" or reg == "IN" or reg == "AU":
        return d + "/" + m + "/" + y
    return y + "-" + m + "-" + d


def format_locale_time(locale: String, hour: Int, minute: Int, second: Int = -1) -> String:
    """Formats wall-clock time using 12-hour AM/PM (`en-US`/`en-IN`/`en-AU`/`en-CA`) or 24-hour notation."""
    var h = max(0, min(23, hour))
    var m = max(0, min(59, minute))
    var lang = _base_lang(locale)
    var reg = _locale_region(locale)
    var use_12h = lang == "en" and (reg == "" or reg == "US" or reg == "IN" or reg == "AU" or reg == "CA")
    var sec_part = (":" + _pad2(max(0, min(59, second)))) if second >= 0 else String("")
    if use_12h:
        var suffix = " AM" if h < 12 else " PM"
        var h12 = h % 12
        if h12 == 0:
            h12 = 12
        return String(h12) + ":" + _pad2(m) + sec_part + suffix
    return _pad2(h) + ":" + _pad2(m) + sec_part


def _parse_int_str(s: String) -> Tuple[Bool, Int]:
    var b = s.as_bytes()
    if len(b) == 0:
        return (False, 0)
    var i = 0
    var neg = False
    if b[0] == 45:
        neg = True
        i = 1
    elif b[0] == 43:
        i = 1
    if i >= len(b):
        return (False, 0)
    var acc = 0
    while i < len(b):
        if b[i] < 48 or b[i] > 57:
            return (False, 0)
        acc = acc * 10 + Int(b[i] - 48)
        i += 1
    return (True, -acc if neg else acc)


def _trim_ascii(s: String) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (b[lo] == 32 or b[lo] == 9 or b[lo] == 10 or b[lo] == 13):
        lo += 1
    while hi > lo and (b[hi - 1] == 32 or b[hi - 1] == 9 or b[hi - 1] == 10 or b[hi - 1] == 13):
        hi -= 1
    return String(s[byte=lo:hi])


def _parse_icu_branches(body: String) -> Dict[String, String]:
    """Parses ICU branch map `key {val} other {val}` supporting nested `{...}`."""
    var branches = Dict[String, String]()
    var b = body.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        while i < n and (b[i] == 32 or b[i] == 9 or b[i] == 10 or b[i] == 13):
            i += 1
        if i >= n:
            break
        var k_start = i
        while i < n and b[i] != 123 and b[i] != 32 and b[i] != 9:  # '{'
            i += 1
        var key = _trim_ascii(String(body[byte=k_start:i]))
        while i < n and b[i] != 123:
            i += 1
        if i >= n or b[i] != 123:
            break
        i += 1
        var v_start = i
        var depth = 1
        while i < n and depth > 0:
            if b[i] == 123:
                depth += 1
            elif b[i] == 125:
                depth -= 1
                if depth == 0:
                    break
            i += 1
        var val = String(body[byte=v_start:i])
        if i < n and b[i] == 125:
            i += 1
        if key.byte_length() > 0:
            branches[key] = val
    return branches^


def _select_icu_select_branch(body: String, value: String) -> String:
    """Evaluates ICU `{var, select, case1 {...} other {...}}` branches."""
    var branches = _parse_icu_branches(body)
    var exact = branches.get(value)
    if exact:
        return exact.value()
    var oth = branches.get("other")
    if oth:
        return oth.value()
    return String("")


def _select_icu_plural_branch(body: String, locale: String, count: Int, ordinal: Bool = False) -> String:
    """Parses ICU plural/selectordinal branches `zero {...} one {...} =0 {...} other {...}` and replaces `#`."""
    var cat = cldr_ordinal_category(locale, count) if ordinal else cldr_plural_category(locale, count)
    var exact_tag = "=" + String(count)
    var branches = _parse_icu_branches(body)

    var chosen = String("")
    var ex = branches.get(exact_tag)
    if ex:
        chosen = ex.value()
    else:
        var ct = branches.get(cat)
        if ct:
            chosen = ct.value()
        else:
            var ot = branches.get("other")
            if ot:
                chosen = ot.value()

    # Replace `#` with locale-formatted count
    var num_str = format_locale_int(locale, count)
    var cb = chosen.as_bytes()
    var out = String("")
    var seg = 0
    for j in range(len(cb)):
        if cb[j] == 35:  # '#'
            if j > seg:
                out += String(chosen[byte=seg:j])
            out += num_str
            seg = j + 1
    if seg < len(cb):
        out += String(chosen[byte=seg : len(cb)])
    return out^


def format_icu_pattern(pattern: String, locale: String, args: Dict[String, String]) -> String:
    """Evaluates named `{var}` placeholders and inline ICU `{var, plural, ...}` expressions."""
    var b = pattern.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    while i < n:
        if b[i] == 123:  # '{'
            if i + 1 < n and b[i + 1] == 123:
                out += "{"
                i += 2
                continue
            var start = i + 1
            var depth = 1
            i += 1
            while i < n and depth > 0:
                if b[i] == 123:
                    depth += 1
                elif b[i] == 125:
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            var expr = String(pattern[byte=start:i])
            if i < n and b[i] == 125:
                i += 1
            var comma1 = expr.find(",").or_else(-1)
            if comma1 < 0:
                var k = _trim_ascii(expr)
                var val_opt = args.get(k)
                out += val_opt.value() if val_opt else ("{" + k + "}")
            else:
                var var_name = _trim_ascii(String(expr[byte=0:comma1]))
                var rest = String(expr[byte=comma1 + 1 : expr.byte_length()])
                var comma2 = rest.find(",").or_else(-1)
                var fmt_kind = _trim_ascii(String(rest[byte=0:comma2])) if comma2 >= 0 else _trim_ascii(rest)
                var raw_val_opt = args.get(var_name)
                var raw_val = raw_val_opt.value() if raw_val_opt else String("0")
                if fmt_kind == "plural" and comma2 >= 0:
                    var body = String(rest[byte=comma2 + 1 : rest.byte_length()])
                    var parsed = _parse_int_str(raw_val)
                    var branch = _select_icu_plural_branch(body, locale, parsed[1] if parsed[0] else 0, ordinal=False)
                    out += format_icu_pattern(branch, locale, args)
                elif fmt_kind == "selectordinal" and comma2 >= 0:
                    var body = String(rest[byte=comma2 + 1 : rest.byte_length()])
                    var parsed = _parse_int_str(raw_val)
                    var branch = _select_icu_plural_branch(body, locale, parsed[1] if parsed[0] else 0, ordinal=True)
                    out += format_icu_pattern(branch, locale, args)
                elif fmt_kind == "select" and comma2 >= 0:
                    var body = String(rest[byte=comma2 + 1 : rest.byte_length()])
                    var branch = _select_icu_select_branch(body, raw_val)
                    out += format_icu_pattern(branch, locale, args)
                elif fmt_kind == "number":
                    var parsed = _parse_int_str(raw_val)
                    out += format_locale_int(locale, parsed[1]) if parsed[0] else raw_val
                else:
                    out += raw_val
        elif b[i] == 125 and i + 1 < n and b[i + 1] == 125:
            out += "}"
            i += 2
        else:
            var seg_start = i
            while i < n and b[i] != 123 and b[i] != 125:
                i += 1
            out += String(pattern[byte=seg_start:i])
    return out^


struct MessageCatalog(Copyable, Movable):
    """Fluent/ICU-style Pure-Mojo localization catalog with named placeholders, CLDR plurals,
    and locale-aware number formatting."""
    var document: JsonDocument
    var locale: String
    var fallback_locale: String
    var selected: Int
    var language: Int
    var fallback: Int
    var overrides: Dict[String, String]
    var plural_overrides: Dict[String, String]

    def __init__(out self, locale: String = "en", fallback_locale: String = "en"):
        self.document = JsonDocument()
        self.locale = locale
        self.fallback_locale = fallback_locale
        self.selected = -1
        self.language = -1
        self.fallback = -1
        self.overrides = Dict[String, String]()
        self.plural_overrides = Dict[String, String]()

    def __init__(out self, bytes: List[UInt8], locale: String, fallback_locale: String = "en") raises:
        self.document = parse_json(bytes)
        if not self.document.valid or self.document.nodes[self.document.root].kind != 5:
            raise Error("Invalid message catalog")
        self.locale = locale
        self.fallback_locale = fallback_locale
        self.fallback = self.document.object_get(self.document.root, fallback_locale)
        if self.fallback < 0 or self.document.nodes[self.fallback].kind != 5:
            raise Error("Missing fallback locale: " + fallback_locale)
        self.selected = self.document.object_get(self.document.root, locale)
        var dash = locale.find("-").or_else(-1)
        self.language = self.document.object_get(self.document.root, String(locale[byte=0:dash])) if dash > 0 else -1
        self.overrides = Dict[String, String]()
        self.plural_overrides = Dict[String, String]()

    def __init__(out self, *, copy: Self):
        self.document = copy.document.copy()
        self.locale = copy.locale
        self.fallback_locale = copy.fallback_locale
        self.selected = copy.selected
        self.language = copy.language
        self.fallback = copy.fallback
        self.overrides = Dict[String, String]()
        for kv in copy.overrides.items():
            self.overrides[kv.key] = kv.value
        self.plural_overrides = Dict[String, String]()
        for kv in copy.plural_overrides.items():
            self.plural_overrides[kv.key] = kv.value

    def set_locale(mut self, locale: String):
        self.locale = locale
        if self.document.valid and self.document.root >= 0:
            self.selected = self.document.object_get(self.document.root, locale)
            var dash = locale.find("-").or_else(-1)
            self.language = self.document.object_get(self.document.root, String(locale[byte=0:dash])) if dash > 0 else -1

    def set_message(mut self, key: String, pattern: String):
        self.overrides[key] = pattern

    def set_plural_messages(
        mut self,
        key: String,
        one: String,
        other: String,
        zero: String = "",
        two: String = "",
        few: String = "",
        many: String = "",
    ):
        self.plural_overrides[key + ".one"] = one
        self.plural_overrides[key + ".other"] = other
        if zero.byte_length() > 0:
            self.plural_overrides[key + ".zero"] = zero
        if two.byte_length() > 0:
            self.plural_overrides[key + ".two"] = two
        if few.byte_length() > 0:
            self.plural_overrides[key + ".few"] = few
        if many.byte_length() > 0:
            self.plural_overrides[key + ".many"] = many

    def message(self, key: String) -> String:
        """Looks up a raw localized string by key with override -> locale -> language -> fallback resolution."""
        var ov = self.overrides.get(key)
        if ov:
            return ov.value()
        if self.document.valid:
            for table in [self.selected, self.language, self.fallback]:
                if table < 0:
                    continue
                var item = self.document.object_get(table, key)
                if item >= 0 and self.document.nodes[item].kind == 3:
                    return self.document.text(item)
        return key

    def message_or(self, key: String, default_text: String) -> String:
        """Returns localized message if present in catalog/overrides, otherwise `default_text`."""
        var ov = self.overrides.get(key)
        if ov:
            return ov.value()
        if self.document.valid:
            for table in [self.selected, self.language, self.fallback]:
                if table < 0:
                    continue
                var item = self.document.object_get(table, key)
                if item >= 0 and self.document.nodes[item].kind == 3:
                    return self.document.text(item)
        return default_text

    def format(self, key: String, args: Dict[String, String]) -> String:
        """Formats localized `key` with named `{var}` placeholders and inline ICU `{var, plural, ...}`."""
        var pat = self.message(key)
        return format_icu_pattern(pat, self.locale, args)

    def format_one(self, key: String, var_name: String, value: String) -> String:
        var args = Dict[String, String]()
        args[var_name] = value
        return self.format(key, args)

    def format_plural(
        self,
        key: String,
        count: Int,
        args: Dict[String, String] = Dict[String, String](),
    ) -> String:
        """Formats a pluralized message using CLDR rules (`zero`/`one`/`two`/`few`/`many`/`other`).

        Checks:
          1. Programmatic `plural_overrides[key + "." + category]` (falling back to `.other`).
          2. JSON object plural map `catalog[locale][key] = {"one": "...", "other": "..."}`.
          3. Raw/inline ICU plural string `catalog[locale][key] = "{count, plural, ...}"`.
        """
        var merged = Dict[String, String]()
        for kv in args.items():
            merged[kv.key] = kv.value
        if "count" not in merged:
            merged["count"] = format_locale_int(self.locale, count)
        merged["count_raw"] = String(count)

        var cat = cldr_plural_category(self.locale, count)
        var exact_ov = self.plural_overrides.get(key + ".=" + String(count))
        if exact_ov:
            return format_icu_pattern(exact_ov.value(), self.locale, merged)
        var cat_ov = self.plural_overrides.get(key + "." + cat)
        if cat_ov:
            return format_icu_pattern(cat_ov.value(), self.locale, merged)
        var oth_ov = self.plural_overrides.get(key + ".other")
        if oth_ov:
            return format_icu_pattern(oth_ov.value(), self.locale, merged)

        # JSON plural object lookup
        if self.document.valid:
            for table in [self.selected, self.language, self.fallback]:
                if table < 0:
                    continue
                var item = self.document.object_get(table, key)
                if item < 0:
                    continue
                if self.document.nodes[item].kind == 5:
                    var exact_n = self.document.object_get(item, "=" + String(count))
                    if exact_n >= 0 and self.document.nodes[exact_n].kind == 3:
                        return format_icu_pattern(self.document.text(exact_n), self.locale, merged)
                    var cat_n = self.document.object_get(item, cat)
                    if cat_n >= 0 and self.document.nodes[cat_n].kind == 3:
                        return format_icu_pattern(self.document.text(cat_n), self.locale, merged)
                    var oth_n = self.document.object_get(item, "other")
                    if oth_n >= 0 and self.document.nodes[oth_n].kind == 3:
                        return format_icu_pattern(self.document.text(oth_n), self.locale, merged)
                elif self.document.nodes[item].kind == 3:
                    var raw_args = Dict[String, String]()
                    for kv in merged.items():
                        raw_args[kv.key] = kv.value
                    raw_args["count"] = String(count)
                    return format_icu_pattern(self.document.text(item), self.locale, raw_args)

        var ov = self.overrides.get(key)
        if ov:
            var raw_args = Dict[String, String]()
            for kv in merged.items():
                raw_args[kv.key] = kv.value
            raw_args["count"] = String(count)
            return format_icu_pattern(ov.value(), self.locale, raw_args)
        return key

    def format_int(self, val: Int) -> String:
        return format_locale_int(self.locale, val)

    def format_float(self, val: Float32, decimals: Int = 1) -> String:
        return format_locale_float(self.locale, val, decimals)

    def format_currency(self, amount: Float32, currency_code: String = "USD") -> String:
        return format_locale_currency(self.locale, amount, currency_code)

    def format_date(self, year: Int, month: Int, day: Int) -> String:
        return format_locale_date(self.locale, year, month, day)

    def format_time(self, hour: Int, minute: Int, second: Int = -1) -> String:
        return format_locale_time(self.locale, hour, minute, second)
