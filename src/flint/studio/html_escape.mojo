"""Shared HTML & Inline-Script JSON Escaping Helpers (`flint.studio.html_escape`, `#105`).

Canonical single-source-of-truth escapers shared across offline HTML5 exporters
(`render_reel.mojo`, `explainer_html.mojo`, etc.) so untrusted titles, media paths,
and embedded JSON payloads can never inject HTML markup or break out of `<script>` tags.
"""
from std.collections import List


def html_escape(s: String) -> String:
    """Escapes HTML special characters (`&`, `<`, `>`, `\"`, `'`) for safe text/attribute interpolation."""
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b) + 16)
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(38):  # '&'
            for ch in String("&amp;").as_bytes():
                out.append(ch)
        elif c == UInt8(60):  # '<'
            for ch in String("&lt;").as_bytes():
                out.append(ch)
        elif c == UInt8(62):  # '>'
            for ch in String("&gt;").as_bytes():
                out.append(ch)
        elif c == UInt8(34):  # '"'
            for ch in String("&quot;").as_bytes():
                out.append(ch)
        elif c == UInt8(39):  # '\''
            for ch in String("&#39;").as_bytes():
                out.append(ch)
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def script_safe_json(s: String) -> String:
    """Makes embedded JSON safe inside an inline `<script>` tag (`</script>`, `<!--`, `&`, U+2028/U+2029)."""
    var b = s.as_bytes()
    var n = len(b)
    var out = List[UInt8](capacity=n + 16)
    var i = 0
    while i < n:
        var c = b[i]
        if c == UInt8(60):  # '<' -> \u003c
            for ch in String("\\u003c").as_bytes():
                out.append(ch)
            i += 1
        elif c == UInt8(62):  # '>' -> \u003e
            for ch in String("\\u003e").as_bytes():
                out.append(ch)
            i += 1
        elif c == UInt8(38):  # '&' -> \u0026
            for ch in String("\\u0026").as_bytes():
                out.append(ch)
            i += 1
        elif (
            c == UInt8(0xE2)
            and i + 2 < n
            and b[i + 1] == UInt8(0x80)
            and (b[i + 2] == UInt8(0xA8) or b[i + 2] == UInt8(0xA9))
        ):
            var rep = String("\\u2028") if b[i + 2] == UInt8(0xA8) else String("\\u2029")
            for ch in rep.as_bytes():
                out.append(ch)
            i += 3
        else:
            out.append(c)
            i += 1
    return String(unsafe_from_utf8=out)
