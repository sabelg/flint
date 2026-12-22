"""Qwen2/Qwen3 byte-level BPE tokenizer and the FLUX.2 klein chat framing.

Reads a Hugging Face `tokenizer.json` (BPE `model.vocab`, `model.merges` as
either "a b" strings or ["a", "b"] pairs, and `added_tokens`). Encoding follows
the Qwen2 tokenizer: added tokens are split out first, the remaining text is cut
with the Qwen pre-tokenizer regex

    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}
    | ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+

then each piece's UTF-8 bytes are mapped through GPT-2's byte-to-unicode table
and merged by BPE rank. The regex alternatives are evaluated by hand with the
same leftmost-first semantics. Unicode letter/number classes are exact for
ASCII and Latin-1 and cover the major scripts (Latin, Greek, Cyrillic,
Armenian, Hebrew, Arabic, Thai, Georgian, Hangul, kana, CJK) by code point
range; rarer scripts fall back to "other". The NFC normalizer is not applied:
prompts are assumed to be NFC already, which holds for ASCII text.
"""
from flint.assets.json import JsonDocument, parse_json
from flint.platform.os import read_bytes

comptime QWEN_IM_START = 151644
comptime QWEN_IM_END = 151645
comptime QWEN_PAD = 151643
comptime QWEN_MAX_TOKENS = 512


def _in(cp: Int, lo: Int, hi: Int) -> Bool:
    return cp >= lo and cp <= hi


def qwen_is_space(cp: Int) -> Bool:
    """Unicode White_Space, the `\\s` class of the Rust/Oniguruma regex."""
    return (
        _in(cp, 9, 13)
        or cp == 32
        or cp == 0x85
        or cp == 0xA0
        or cp == 0x1680
        or _in(cp, 0x2000, 0x200A)
        or cp == 0x2028
        or cp == 0x2029
        or cp == 0x202F
        or cp == 0x205F
        or cp == 0x3000
    )


def qwen_is_number(cp: Int) -> Bool:
    """Approximate `\\p{N}`: exact for ASCII and Latin-1."""
    if cp < 128:
        return _in(cp, 48, 57)
    return (
        cp == 0xB2
        or cp == 0xB3
        or cp == 0xB9
        or _in(cp, 0xBC, 0xBE)
        or _in(cp, 0x660, 0x669)
        or _in(cp, 0x6F0, 0x6F9)
        or _in(cp, 0x966, 0x96F)
        or _in(cp, 0xE50, 0xE59)
        or cp == 0x2070
        or _in(cp, 0x2074, 0x2079)
        or _in(cp, 0x2080, 0x2089)
        or _in(cp, 0x2150, 0x2189)
        or _in(cp, 0x2460, 0x249B)
        or _in(cp, 0x24EA, 0x24FF)
        or _in(cp, 0x2776, 0x2793)
        or cp == 0x3007
        or _in(cp, 0x3021, 0x3029)
        or _in(cp, 0xFF10, 0xFF19)
    )


def qwen_is_letter(cp: Int) -> Bool:
    """Approximate `\\p{L}`: exact for ASCII and Latin-1."""
    if cp < 128:
        return _in(cp, 65, 90) or _in(cp, 97, 122)
    if cp < 256:
        return cp == 0xAA or cp == 0xB5 or cp == 0xBA or (
            cp >= 0xC0 and cp != 0xD7 and cp != 0xF7
        )
    return (
        _in(cp, 0x100, 0x2C1)
        or _in(cp, 0x2C6, 0x2D1)
        or _in(cp, 0x2E0, 0x2E4)
        or cp == 0x2EC
        or cp == 0x2EE
        or _in(cp, 0x370, 0x374)
        or _in(cp, 0x376, 0x377)
        or _in(cp, 0x37A, 0x37D)
        or cp == 0x37F
        or cp == 0x386
        or (_in(cp, 0x388, 0x3FF) and cp != 0x3F6)
        or _in(cp, 0x400, 0x481)
        or _in(cp, 0x48A, 0x52F)
        or _in(cp, 0x531, 0x556)
        or _in(cp, 0x560, 0x588)
        or _in(cp, 0x5D0, 0x5EA)
        or _in(cp, 0x620, 0x64A)
        or _in(cp, 0x671, 0x6D3)
        or _in(cp, 0x904, 0x939)
        or _in(cp, 0xE01, 0xE30)
        or _in(cp, 0x10A0, 0x10FF)
        or _in(cp, 0x1100, 0x11FF)
        or _in(cp, 0x1E00, 0x1FBC)
        or _in(cp, 0x3041, 0x3096)
        or _in(cp, 0x309D, 0x309F)
        or _in(cp, 0x30A1, 0x30FA)
        or _in(cp, 0x30FC, 0x30FF)
        or _in(cp, 0x3105, 0x312F)
        or _in(cp, 0x3131, 0x318E)
        or _in(cp, 0x3400, 0x4DBF)
        or _in(cp, 0x4E00, 0x9FFF)
        or _in(cp, 0xAC00, 0xD7A3)
        or _in(cp, 0xF900, 0xFAFF)
        or _in(cp, 0xFF21, 0xFF3A)
        or _in(cp, 0xFF41, 0xFF5A)
        or _in(cp, 0xFF66, 0xFF9F)
        or _in(cp, 0x20000, 0x2FA1F)
    )


def _utf8(cp: Int) -> String:
    var b = List[UInt8]()
    if cp < 128:
        b.append(UInt8(cp))
    elif cp < 2048:
        b.append(UInt8(192 | (cp >> 6)))
        b.append(UInt8(128 | (cp & 63)))
    elif cp < 0x10000:
        b.append(UInt8(224 | (cp >> 12)))
        b.append(UInt8(128 | ((cp >> 6) & 63)))
        b.append(UInt8(128 | (cp & 63)))
    else:
        b.append(UInt8(240 | (cp >> 18)))
        b.append(UInt8(128 | ((cp >> 12) & 63)))
        b.append(UInt8(128 | ((cp >> 6) & 63)))
        b.append(UInt8(128 | (cp & 63)))
    return String(unsafe_from_utf8=b)


def qwen_byte_chars() -> List[String]:
    """GPT-2 byte-to-unicode table: printable bytes map to themselves, the rest to U+0100+."""
    var table = List[String](length=256, fill=String(""))
    var printable = List[Bool](length=256, fill=False)
    for b in range(256):
        if _in(b, 33, 126) or _in(b, 161, 172) or _in(b, 174, 255):
            printable[b] = True
    var n = 0
    for b in range(256):
        if printable[b]:
            table[b] = _utf8(b)
        else:
            table[b] = _utf8(256 + n)
            n += 1
    return table^


def _decode_utf8(data: Span[UInt8, _]) raises -> Tuple[List[Int], List[Int]]:
    """Code points and their starting byte offsets (with a final end offset)."""
    var cps = List[Int]()
    var starts = List[Int]()
    var i = 0
    var n = len(data)
    while i < n:
        var b = Int(data[i])
        var size = 1
        var cp = b
        if b >= 0xF0:
            size = 4
            cp = b & 7
        elif b >= 0xE0:
            size = 3
            cp = b & 15
        elif b >= 0xC0:
            size = 2
            cp = b & 31
        elif b >= 0x80:
            raise Error("Invalid UTF-8 in tokenizer input")
        if i + size > n:
            raise Error("Truncated UTF-8 in tokenizer input")
        for j in range(1, size):
            var c = Int(data[i + j])
            if c < 0x80 or c >= 0xC0:
                raise Error("Invalid UTF-8 in tokenizer input")
            cp = (cp << 6) | (c & 63)
        cps.append(cp)
        starts.append(i)
        i += size
    starts.append(n)
    return (cps^, starts^)


def qwen_pretokenize(text: String) raises -> List[String]:
    """Split plain text (no added tokens) with the Qwen2 pre-tokenizer regex."""
    var bytes = text.as_bytes()
    var decoded = _decode_utf8(bytes)
    var c = decoded[0].copy()
    var at = decoded[1].copy()
    var n = len(c)
    var out = List[String]()
    var i = 0
    while i < n:
        var end = -1
        var cp = c[i]
        # (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cp == 39 and i + 1 < n:
            var a = c[i + 1] | 32 if c[i + 1] < 128 else c[i + 1]
            var b = (c[i + 2] | 32 if c[i + 2] < 128 else c[i + 2]) if i + 2 < n else -1
            if a == 115 or a == 116 or a == 109 or a == 100:  # s t m d
                end = i + 2
            elif (a == 114 and b == 101) or (a == 118 and b == 101) or (a == 108 and b == 108):
                end = i + 3
        # [^\r\n\p{L}\p{N}]?\p{L}+
        if end < 0:
            var j = i
            if (
                not qwen_is_letter(cp)
                and cp != 13
                and cp != 10
                and not qwen_is_number(cp)
                and i + 1 < n
                and qwen_is_letter(c[i + 1])
            ):
                j = i + 1
            if qwen_is_letter(c[j]):
                while j < n and qwen_is_letter(c[j]):
                    j += 1
                end = j
        # \p{N}
        if end < 0 and qwen_is_number(cp):
            end = i + 1
        #  ?[^\s\p{L}\p{N}]+[\r\n]*
        if end < 0:
            var j = i + 1 if cp == 32 else i
            var k = j
            while k < n and not qwen_is_space(c[k]) and not qwen_is_letter(c[k]) and not qwen_is_number(c[k]):
                k += 1
            if k > j:
                while k < n and (c[k] == 13 or c[k] == 10):
                    k += 1
                end = k
        if end < 0:
            var run = i
            while run < n and qwen_is_space(c[run]):
                run += 1
            # \s*[\r\n]+ ends after the last line break of the whitespace run.
            for k in range(run - 1, i - 1, -1):
                if c[k] == 13 or c[k] == 10:
                    end = k + 1
                    break
            # \s+(?!\S) and then \s+
            if end < 0 and run > i:
                if run == n:
                    end = run
                elif run - 1 > i:
                    end = run - 1
                else:
                    end = run
        if end <= i:
            end = i + 1  # unreachable with the alternatives above; never loop forever
        out.append(String(unsafe_from_utf8=bytes[at[i] : at[end]]))
        i = end
    return out^


def qwen3_chat_text(prompt: String) -> String:
    """FLUX.2 klein's Qwen3 framing: one user turn, generation prompt, thinking disabled.

    Equals `apply_chat_template([{"role": "user", "content": prompt}],
    add_generation_prompt=True, enable_thinking=False)` in diffusers'
    Flux2KleinPipeline.
    """
    return (
        "<|im_start|>user\n"
        + prompt
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


struct QwenTokenizer(Movable):
    var vocab: Dict[String, Int]
    var ranks: Dict[String, Int]
    var added: List[String]
    var added_ids: List[Int]
    var byte_chars: List[String]

    def __init__(out self, path: String) raises:
        var data = read_bytes(path)
        if len(data) == 0:
            raise Error("Cannot read Qwen tokenizer " + path)
        self = Self(parse_json(data))

    def __init__(out self, doc: JsonDocument) raises:
        """Build from a parsed tokenizer.json document."""
        var model = doc.object_get(doc.root, "model")
        var vocab = doc.object_get(model, "vocab")
        var merges = doc.object_get(model, "merges")
        if not doc.valid or vocab < 0 or merges < 0 or doc.nodes[vocab].kind != 5:
            raise Error("Invalid Qwen tokenizer.json (expected a BPE model)")
        self.vocab = Dict[String, Int]()
        self.ranks = Dict[String, Int]()
        self.added = List[String]()
        self.added_ids = List[Int]()
        self.byte_chars = qwen_byte_chars()
        for i in range(len(doc.nodes[vocab].keys)):
            self.vocab[doc.nodes[vocab].keys[i]] = doc.integer(doc.nodes[vocab].children[i])
        for i in range(doc.array_size(merges)):
            var m = doc.at(merges, i)
            if doc.nodes[m].kind == 4:
                self.ranks[doc.text(doc.at(m, 0)) + " " + doc.text(doc.at(m, 1))] = i
            else:
                self.ranks[doc.text(m)] = i
        var added = doc.object_get(doc.root, "added_tokens")
        for i in range(doc.array_size(added)):
            var a = doc.at(added, i)
            var content = doc.text(doc.object_get(a, "content"))
            var id = doc.integer(doc.object_get(a, "id"))
            if content.byte_length() > 0 and id >= 0:
                self.added.append(content)
                self.added_ids.append(id)

    def _bpe(self, piece: String, mut ids: List[Int]) raises:
        var symbols = List[String]()
        for b in piece.as_bytes():
            symbols.append(self.byte_chars[Int(b)])
        while len(symbols) > 1:
            var best = -1
            var rank = Int.MAX
            for j in range(len(symbols) - 1):
                var r = self.ranks.get(symbols[j] + " " + symbols[j + 1]).or_else(Int.MAX)
                if r < rank:
                    rank = r
                    best = j
            if best < 0:
                break
            var merged = symbols[best] + symbols[best + 1]
            symbols[best] = merged^
            _ = symbols.pop(best + 1)
        for s in symbols:
            var id = self.vocab.get(s).or_else(-1)
            if id < 0:
                raise Error("Qwen tokenizer: no vocabulary entry for a BPE symbol")
            ids.append(id)

    def _plain(self, text: String, mut ids: List[Int]) raises:
        if text.byte_length() == 0:
            return
        for piece in qwen_pretokenize(text):
            self._bpe(piece, ids)

    def encode(self, text: String) raises -> List[Int]:
        """Token IDs for raw text. Added tokens such as `<|im_start|>` are matched literally."""
        var ids = List[Int]()
        var bytes = text.as_bytes()
        var n = len(bytes)
        var start = 0
        var i = 0
        while i < n:
            var hit = -1
            var hit_len = 0
            if bytes[i] == 60:  # every Qwen added token starts with '<'
                for t in range(len(self.added)):
                    var tok = self.added[t].as_bytes()
                    var m = len(tok)
                    if m > hit_len and i + m <= n:
                        var same = True
                        for k in range(m):
                            if bytes[i + k] != tok[k]:
                                same = False
                                break
                        if same:
                            hit = t
                            hit_len = m
            if hit >= 0:
                self._plain(String(unsafe_from_utf8=bytes[start:i]), ids)
                ids.append(self.added_ids[hit])
                i += hit_len
                start = i
            else:
                i += 1
        self._plain(String(unsafe_from_utf8=bytes[start:n]), ids)
        return ids^

    def chat_ids(self, prompt: String, max_tokens: Int = QWEN_MAX_TOKENS) raises -> List[Int]:
        """FLUX.2 klein text-encoder IDs, truncated to `max_tokens` like the pipeline."""
        var ids = self.encode(qwen3_chat_text(prompt))
        while len(ids) > max_tokens:
            _ = ids.pop()
        return ids^
