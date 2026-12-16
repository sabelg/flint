"""Pure-Mojo HMAC-SHA256 Signed Local MCP Envelope & Anti-Replay Guard.

Implements FIPS 198-1 HMAC-SHA256 using Flint's existing FIPS 180-4 SHA-256
(`flint.assets.cooker_v2.sha256_bytes`), constant-time tag verification,
per-session ephemeral secret generation (never placed on the wire), and
monotonic sequence-number anti-replay protection for local IPC/MCP frames.
"""
from std.collections import List
from flint.assets.cooker_v2 import sha256_bytes
from flint.assets.json import parse_json
from flint.platform.os import env_value, get_time, read_stream, unix_time_sec


comptime MCP_AUTH_OK: String = ""
comptime MCP_AUTH_ERR_BAD_FORMAT: String = "E_BAD_FORMAT"
comptime MCP_AUTH_ERR_BAD_SIGNATURE: String = "E_BAD_SIGNATURE"
comptime MCP_AUTH_ERR_REPLAY_SEQ: String = "E_REPLAY_SEQ"


def _hex_nibble(v: UInt8) -> UInt8:
    if v < 10:
        return UInt8(48) + v
    return UInt8(87) + v


def _bytes_to_hex(data: List[UInt8]) -> String:
    var out = List[UInt8](capacity=len(data) * 2)
    for i in range(len(data)):
        var b = data[i]
        out.append(_hex_nibble((b >> 4) & 0x0F))
        out.append(_hex_nibble(b & 0x0F))
    return String(unsafe_from_utf8=out)


def _str_to_bytes(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def _digest_words_to_bytes(words: Array[UInt32, 8]) -> List[UInt8]:
    var out = List[UInt8](capacity=32)
    for i in range(8):
        var w = words[i]
        out.append(UInt8((w >> 24) & 0xFF))
        out.append(UInt8((w >> 16) & 0xFF))
        out.append(UInt8((w >> 8) & 0xFF))
        out.append(UInt8(w & 0xFF))
    return out^


def hmac_sha256(key: List[UInt8], message: List[UInt8]) -> List[UInt8]:
    """Computes FIPS 198-1 HMAC-SHA256 returning a 32-byte authentication tag."""
    comptime BLOCK_SIZE: Int = 64
    var key_block = List[UInt8](length=BLOCK_SIZE, fill=0)
    if len(key) > BLOCK_SIZE:
        var kh = _digest_words_to_bytes(sha256_bytes(key))
        for i in range(32):
            key_block[i] = kh[i]
    else:
        for i in range(len(key)):
            key_block[i] = key[i]

    var inner = List[UInt8](capacity=BLOCK_SIZE + len(message))
    for i in range(BLOCK_SIZE):
        inner.append(key_block[i] ^ UInt8(0x36))
    for i in range(len(message)):
        inner.append(message[i])
    var inner_hash = _digest_words_to_bytes(sha256_bytes(inner))

    var outer = List[UInt8](capacity=BLOCK_SIZE + 32)
    for i in range(BLOCK_SIZE):
        outer.append(key_block[i] ^ UInt8(0x5C))
    for i in range(32):
        outer.append(inner_hash[i])
    return _digest_words_to_bytes(sha256_bytes(outer))


def hmac_sha256_hex(key: List[UInt8], message: String) -> String:
    """Computes lowercase 64-character hex HMAC-SHA256 over UTF-8 `message`."""
    var msg_bytes = _str_to_bytes(message)
    var tag = hmac_sha256(key, msg_bytes)
    return _bytes_to_hex(tag)


def ct_equal_hex(a: String, b: String) -> Bool:
    """Constant-time equality check for authentication tags (avoids timing leaks)."""
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    var la = len(ab)
    var lb = len(bb)
    var max_len = la if la >= lb else lb
    var diff: UInt8 = UInt8(0) if la == lb else UInt8(1)
    for i in range(max_len):
        var ca = ab[i] if i < la else UInt8(0)
        var cb = bb[i] if i < lb else UInt8(0)
        diff |= ca ^ cb
    return diff == 0


def generate_session_token(seed_entropy: UInt64, domain: String = "flint-mcp-session-v1") -> List[UInt8]:
    """Derives a 32-byte per-session ephemeral secret key via domain-separated SHA-256."""
    var buf = _str_to_bytes(domain)
    buf.append(UInt8(0x3A))
    for shift in range(8):
        buf.append(UInt8((seed_entropy >> UInt64(shift * 8)) & 0xFF))
    # Two-round domain mixing so low-entropy integer seeds diffuse uniformly.
    var first = _digest_words_to_bytes(sha256_bytes(buf))
    var second_in = List[UInt8](capacity=40)
    for i in range(32):
        second_in.append(first[i])
    for shift in range(8):
        second_in.append(UInt8(((seed_entropy ^ UInt64(0x9E3779B97F4A7C15)) >> UInt64(shift * 8)) & 0xFF))
    return _digest_words_to_bytes(sha256_bytes(second_in))


def _generate_os_session_token(domain: String = "flint-mcp-session-v1") -> List[UInt8]:
    """Reads 32 CSPRNG bytes from `/dev/urandom` via `flint.platform.os` and domain-separates
    via SHA-256; falls back to time-mixed entropy only if `/dev/urandom` is unavailable."""
    var raw = read_stream("/dev/urandom", 32)
    if len(raw) == 32:
        var buf = _str_to_bytes(domain)
        buf.append(UInt8(0x3A))
        for i in range(32):
            buf.append(raw[i])
        return _digest_words_to_bytes(sha256_bytes(buf))
    var mono_ns = UInt64(Int(get_time() * 1_000_000_000.0))
    var wall_s = UInt64(unix_time_sec())
    var mixed = mono_ns ^ (wall_s * UInt64(0x9E3779B97F4A7C15)) ^ UInt64(0xBF58476D1CE4E5B9)
    if mixed == 0:
        mixed = UInt64(0x94D049BB133111EB)
    return generate_session_token(mixed, domain=domain)


struct McpSessionAuth(Copyable, Movable):
    """Per-session HMAC-SHA256 signer and monotonic anti-replay sequence guard."""
    var secret: List[UInt8]
    var next_send_seq: UInt64
    var highest_recv_seq: UInt64
    var reject_replays: Bool

    def __init__(out self, seed_entropy: UInt64 = 0, reject_replays: Bool = True):
        if seed_entropy == 0:
            self.secret = _generate_os_session_token()
        else:
            self.secret = generate_session_token(seed_entropy)
        self.next_send_seq = 0
        self.highest_recv_seq = 0
        self.reject_replays = reject_replays

    def __init__(out self, var secret_bytes: List[UInt8], reject_replays: Bool = True):
        self.secret = secret_bytes^
        self.next_send_seq = 0
        self.highest_recv_seq = 0
        self.reject_replays = reject_replays

    def clone_peer(self) -> Self:
        """Creates a peer verifier sharing the same ephemeral session secret."""
        var s = List[UInt8](capacity=len(self.secret))
        for i in range(len(self.secret)):
            s.append(self.secret[i])
        return McpSessionAuth(s^, self.reject_replays)


@fieldwise_init
struct McpAuthResult(Copyable, Movable):
    var ok: Bool
    var seq: UInt64
    var error_code: String
    var payload: String


def _is_ws(c: UInt8) -> Bool:
    return c == 32 or c == 9 or c == 10 or c == 13


def _is_hex_char(c: UInt8) -> Bool:
    return (c >= 48 and c <= 57) or (c >= 97 and c <= 102) or (c >= 65 and c <= 70)


def _match_literal(bytes: Span[UInt8, _], pos: Int, lit: String) -> Bool:
    var lb = lit.as_bytes()
    if pos + len(lb) > len(bytes):
        return False
    for i in range(len(lb)):
        if bytes[pos + i] != lb[i]:
            return False
    return True


def _slice_str(bytes: Span[UInt8, _], start: Int, end: Int) -> String:
    var buf = List[UInt8](capacity=max(0, end - start))
    for i in range(start, end):
        buf.append(bytes[i])
    return String(unsafe_from_utf8=buf)


def sign_mcp_envelope(mut auth: McpSessionAuth, payload_json: String) -> String:
    """Signs `payload_json` with the next monotonic sequence number and HMAC-SHA256 tag."""
    auth.next_send_seq += 1
    var seq = auth.next_send_seq
    var canonical = String(seq) + ":" + payload_json
    var sig = hmac_sha256_hex(auth.secret, canonical)
    return '{"seq":' + String(seq) + ',"sig":"' + sig + '","payload":' + payload_json + "}"


def _extract_top_level_raw_value(bytes: Span[UInt8, _], key_name: String) -> Tuple[Bool, String]:
    """Extracts the exact raw JSON substring for top-level object member `key_name`
    regardless of JSON key ordering, preserving exact canonical payload bytes for HMAC."""
    var n = len(bytes)
    var i = 0
    while i < n and _is_ws(bytes[i]):
        i += 1
    if i >= n or bytes[i] != 123:  # '{'
        return (False, "")
    i += 1
    var target_lit = '"' + key_name + '"'
    while i < n:
        while i < n and (_is_ws(bytes[i]) or bytes[i] == 44):  # ws or ','
            i += 1
        if i >= n or bytes[i] == 125:  # '}'
            break
        if bytes[i] != 34:  # '"'
            return (False, "")
        var key_start = i
        i += 1
        while i < n:
            if bytes[i] == 92 and i + 1 < n:  # '\\'
                i += 2
                continue
            if bytes[i] == 34:
                i += 1
                break
            i += 1
        var is_match = (i - key_start == target_lit.byte_length()) and _match_literal(bytes, key_start, target_lit)
        while i < n and _is_ws(bytes[i]):
            i += 1
        if i >= n or bytes[i] != 58:  # ':'
            return (False, "")
        i += 1
        while i < n and _is_ws(bytes[i]):
            i += 1
        var val_start = i
        if i >= n:
            return (False, "")
        var c = bytes[i]
        if c == 123 or c == 91:  # '{' or '['
            var depth = 0
            var in_str = False
            while i < n:
                var ch = bytes[i]
                if in_str:
                    if ch == 92 and i + 1 < n:
                        i += 2
                        continue
                    if ch == 34:
                        in_str = False
                else:
                    if ch == 34:
                        in_str = True
                    elif ch == 123 or ch == 91:
                        depth += 1
                    elif ch == 125 or ch == 93:
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                i += 1
        elif c == 34:  # string
            i += 1
            while i < n:
                if bytes[i] == 92 and i + 1 < n:
                    i += 2
                    continue
                if bytes[i] == 34:
                    i += 1
                    break
                i += 1
        else:
            while i < n and not _is_ws(bytes[i]) and bytes[i] != 44 and bytes[i] != 125:
                i += 1
        var val_end = i
        if is_match:
            return (val_end > val_start, _slice_str(bytes, val_start, val_end))
    return (False, "")


def verify_mcp_envelope(mut auth: McpSessionAuth, envelope_json: String) -> McpAuthResult:
    """Verifies envelope structure via `parse_json` (key-order independent), constant-time
    HMAC-SHA256 tag, and strictly monotonic anti-replay sequence."""
    var b_list = _str_to_bytes(envelope_json)
    var doc = parse_json(b_list)
    if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
        return McpAuthResult(False, 0, MCP_AUTH_ERR_BAD_FORMAT, "")
    var seq_idx = doc.object_get(doc.root, "seq")
    var sig_idx = doc.object_get(doc.root, "sig")
    var pay_idx = doc.object_get(doc.root, "payload")
    if seq_idx < 0 or sig_idx < 0 or pay_idx < 0:
        return McpAuthResult(False, 0, MCP_AUTH_ERR_BAD_FORMAT, "")
    if doc.nodes[seq_idx].kind != 2 or doc.nodes[sig_idx].kind != 3:
        return McpAuthResult(False, 0, MCP_AUTH_ERR_BAD_FORMAT, "")
    var seq_i64 = doc.i64(seq_idx, Int64(-1))
    if seq_i64 < 0:
        return McpAuthResult(False, 0, MCP_AUTH_ERR_BAD_FORMAT, "")
    var seq = UInt64(seq_i64)
    var sig_hex = doc.text(sig_idx)
    if sig_hex.byte_length() != 64:
        return McpAuthResult(False, 0, MCP_AUTH_ERR_BAD_FORMAT, "")
    var sig_b = sig_hex.as_bytes()
    for k in range(64):
        if not _is_hex_char(sig_b[k]):
            return McpAuthResult(False, 0, MCP_AUTH_ERR_BAD_FORMAT, "")

    var raw_pay = _extract_top_level_raw_value(envelope_json.as_bytes(), "payload")
    if not raw_pay[0] or raw_pay[1].byte_length() == 0:
        return McpAuthResult(False, 0, MCP_AUTH_ERR_BAD_FORMAT, "")
    var payload = raw_pay[1]

    var expected_sig = hmac_sha256_hex(auth.secret, String(seq) + ":" + payload)
    if not ct_equal_hex(sig_hex, expected_sig):
        return McpAuthResult(False, seq, MCP_AUTH_ERR_BAD_SIGNATURE, "")

    if auth.reject_replays and seq <= auth.highest_recv_seq:
        return McpAuthResult(False, seq, MCP_AUTH_ERR_REPLAY_SEQ, "")

    auth.highest_recv_seq = seq
    return McpAuthResult(True, seq, MCP_AUTH_OK, payload)


def _decode_secret_str(secret_str: String) -> List[UInt8]:
    """Decodes a 64-character ASCII hex secret into 32 raw key bytes (matching `run_mcp_connect_stdio`),
    or returns the raw UTF-8 bytes for non-hex passphrases."""
    var sb = secret_str.as_bytes()
    var all_hex = len(sb) == 64
    if all_hex:
        for i in range(64):
            if not _is_hex_char(sb[i]):
                all_hex = False
                break
    if all_hex:
        var out = List[UInt8](capacity=32)
        for i in range(0, 64, 2):
            var c0 = sb[i]
            var c1 = sb[i + 1]
            var n0 = Int(c0 - 48) if (c0 >= 48 and c0 <= 57) else (Int(c0 - 87) if c0 >= 97 else Int(c0 - 55))
            var n1 = Int(c1 - 48) if (c1 >= 48 and c1 <= 57) else (Int(c1 - 87) if c1 >= 97 else Int(c1 - 55))
            out.append(UInt8((n0 << 4) | n1))
        return out^
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def create_default_mcp_hmac_auth(
    require_hmac_default: Bool = True,
    secret_override: String = "",
) -> Tuple[Bool, McpSessionAuth]:
    """Default HMAC auth opt-in helper for MCP listeners and clients.

    When `secret_override` is non-empty, decodes 64-char hex into 32 key bytes (matching
    `run_mcp_connect_stdio`) or uses raw bytes directly. Otherwise checks `FLINT_MCP_HMAC_SECRET`
    and `FLINT_MCP_REQUIRE_HMAC` (`"0"`/`"false"` disables when `require_hmac_default` is True,
    `"1"`/`"true"` enables when False) and generates a fresh OS CSPRNG session secret via
    `/dev/urandom` when enabled without an explicit key.
    """
    if secret_override.byte_length() > 0:
        var sec = _decode_secret_str(secret_override)
        return (True, McpSessionAuth(sec^, True))

    var env_sec = env_value("FLINT_MCP_HMAC_SECRET")
    if env_sec.byte_length() > 0:
        var sec = _decode_secret_str(env_sec)
        return (True, McpSessionAuth(sec^, True))

    var flag = env_value("FLINT_MCP_REQUIRE_HMAC")
    var enabled = require_hmac_default
    if flag == "0" or flag == "false" or flag == "off":
        enabled = False
    elif flag == "1" or flag == "true" or flag == "on":
        enabled = True
    return (enabled, McpSessionAuth(UInt64(0), True))
