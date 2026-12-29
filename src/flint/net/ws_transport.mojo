"""Pure-Mojo RFC 6455 WebSocket Transport & Browser-to-Native Crossplay Gateway (`flint.net.ws_transport`).

Zero C/C++ wrapper libraries (no OpenSSL, libwebsockets, or libdatachannel):
  - Pure-Mojo SHA-1 (RFC 3174) & RFC 4648 Base64 for RFC 6455 `Sec-WebSocket-Accept`
  - HTTP/1.1 `Upgrade: websocket` handshake parser & response builder (extracting `?room=XXX-XXX`)
  - Streaming RFC 6455 frame encoder/decoder (7/16/64-bit lengths, 32-bit XOR masking,
    `WS_OP_TEXT`, `WS_OP_BINARY`, `WS_OP_CLOSE`, `WS_OP_PING`, `WS_OP_PONG`)
  - `WsTransport`: implements `trait NetTransport` over non-blocking `AF_INET6`/`SOCK_STREAM`
    TCP sockets (plus deterministic virtual-client injection for tests), mapping each browser
    connection onto a synthetic `fc00:464c::/32` IPv6 `NetEndpoint` so `NetHub[WsTransport]`
    and `RollbackSession` work with zero changes.
  - `WebBridgeGateway`: bridges `<flint-stage room="...">` browser WebSocket frames <->
    native `RelayForwardHeader` UDP datagrams and relays lightweight JSON `RTCDataChannel`
    SDP/ICE signaling (`offer` / `answer` / `ice`) between browser peers.
"""
from std.atomic import Atomic
from std.collections import List
from std.ffi import external_call
from std.memory import bitcast
from std.sys.info import CompilationTarget
from flint.net.crypto import (
    AEAD_TAG_BYTES,
    AeadKey,
    aead_open_raw,
    aead_seal_raw,
    constant_time_eq,
    hmac_sha256,
    sha256,
    zeroize_bytes,
    zeroize_key,
)
from flint.net.kex import (
    ED25519_SEED_BYTES,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
    fill_secure_random,
    hkdf_expand,
    hkdf_extract,
    is_all_zero,
    x25519,
    x25519_public_key,
)
from flint.net.p256 import (
    P256_PUBLIC_BYTES,
    P256_SCALAR_BYTES,
    p256_ecdh,
    p256_ecdsa_sign_der,
    p256_ecdsa_verify_der,
    p256_generate_private,
    p256_public_key,
    p256_validate_point,
)
from flint.net.relay import (
    RELAY_FLAG_DATA,
    RELAY_FLAG_REGISTER,
    RELAY_HEADER_BYTES,
    RelayForwardHeader,
    RelayServer,
    STUN_BINDING_REQUEST,
    STUN_HEADER_BYTES,
    STUN_MAGIC_COOKIE,
    StunMessage,
    UDP_DEMUX_DTLS,
    classify_udp_datagram,
)
from flint.net.room import (
    ROOM_CTRL_HEADER_BYTES,
    ROOM_CTRL_MAC_BYTES,
    ROOM_MSG_JOIN,
    ROOM_WIRE_MAGIC,
    RoomCode,
    room_ctrl_envelope_mac,
    room_relay_build_register_packet,
)
from flint.net.socket_udp import (
    CURRENT_SOCK_OS,
    DARWIN_EAGAIN,
    DARWIN_F_GETFL,
    DARWIN_F_SETFD,
    DARWIN_F_SETFL,
    DARWIN_FD_CLOEXEC,
    DARWIN_O_NONBLOCK,
    DARWIN_SO_NOSIGPIPE,
    DatagramView,
    IS_WINDOWS,
    NetEndpoint,
    NetTransport,
    OS_AF_INET6,
    OS_IPV6_V6ONLY,
    OS_SOCK_STREAM,
    WIN32_AF_INET6,
    WIN32_FIONBIO,
    WIN32_IPV6_V6ONLY,
    WIN32_SOL_SOCKET,
    WIN32_SO_REUSEADDR,
    WIN32_WSADATA_BYTES,
    WIN32_WSAEINTR,
    WIN32_WSAEWOULDBLOCK,
    _darwin_arm64_fcntl,
    _darwin_errno,
    _wsa_load_dll_utf16,
    _wsa_proc,
    OS_SOL_SOCKET,
    OS_SO_REUSEADDR,
    SOCK_OS_LINUX,
    SOCK_OS_MACOS,
    SOCK_OS_WINDOWS,
    UDP_MAX_DATAGRAM_BYTES,
    UDP_RING_CAPACITY,
)
from flint.platform.os import close_fd, last_errno

comptime WS_GUID: StaticString = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

comptime WS_OP_CONT: UInt8 = 0x0
comptime WS_OP_TEXT: UInt8 = 0x1
comptime WS_OP_BINARY: UInt8 = 0x2
comptime WS_OP_CLOSE: UInt8 = 0x8
comptime WS_OP_PING: UInt8 = 0x9
comptime WS_OP_PONG: UInt8 = 0xA

comptime WS_DECODE_OK: Int = 0
comptime WS_DECODE_INCOMPLETE: Int = 1
comptime WS_DECODE_ERROR: Int = 2

comptime WS_MAX_CONNS: Int = 64
comptime WS_MAX_FRAME_PAYLOAD: Int = 65536
comptime WS_MAX_CONTROL_PAYLOAD: Int = 125
comptime WS_MAX_HANDSHAKE_BYTES: Int = 16384
comptime WS_MAX_RX_BUF_BYTES: Int = 4 * 1024 * 1024  # 4 MiB per-connection RX cap
comptime WS_MAX_TX_BUF_BYTES: Int = 4 * 1024 * 1024  # 4 MiB per-connection TX cap
comptime WS_MAX_FRAG_BYTES: Int = 1048576            # 1 MiB fragmented message cap
comptime WS_MAX_TEXT_INBOX: Int = 256
comptime WS_SYNTH_ADDR_HI: UInt64 = 0xFC00464C4E540000  # fc00:464c:4e54::/48

comptime _LINUX_AF_INET6: Int32 = 10
comptime _LINUX_SOCK_STREAM_NB: Int32 = 1 | 2048 | 524288  # SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC
comptime _LINUX_SOL_SOCKET: Int32 = 1
comptime _LINUX_SO_REUSEADDR: Int32 = 2
comptime _LINUX_IPPROTO_IPV6: Int32 = 41
comptime _LINUX_IPV6_V6ONLY: Int32 = 26
comptime _LINUX_MSG_DONTWAIT: Int32 = 0x40
comptime _LINUX_MSG_NOSIGNAL: Int32 = 0x4000


# ============================================================================
# 1. Pure-Mojo SHA-1 (RFC 3174) & Base64 (RFC 4648)
# ============================================================================

@always_inline
def _rotl32(v: UInt32, bits: Int) -> UInt32:
    var b = UInt32(bits & 31)
    return (v << b) | (v >> (UInt32(32) - b))


def sha1_bytes(data: List[UInt8]) -> Array[UInt8, 20]:
    """Pure-Mojo RFC 3174 SHA-1 hash for RFC 6455 WebSocket handshake."""
    var msg_len = len(data)
    var bit_len = UInt64(msg_len) * UInt64(8)
    var pad_len = (56 - ((msg_len + 1) % 64) + 64) % 64
    var total_len = msg_len + 1 + pad_len + 8
    var padded = List[UInt8](capacity=total_len)
    for i in range(msg_len):
        padded.append(data[i])
    padded.append(UInt8(0x80))
    for _ in range(pad_len):
        padded.append(UInt8(0))
    for s in range(7, -1, -1):
        padded.append(UInt8((bit_len >> UInt64(s * 8)) & UInt64(0xFF)))

    var h0 = UInt32(0x67452301)
    var h1 = UInt32(0xEFCDAB89)
    var h2 = UInt32(0x98BADCFE)
    var h3 = UInt32(0x10325476)
    var h4 = UInt32(0xC3D2E1F0)

    var w = Array[UInt32, 80](fill=0)
    var blocks = total_len // 64
    for blk in range(blocks):
        var base = blk * 64
        for i in range(16):
            var off = base + i * 4
            w[i] = (
                (UInt32(padded[off]) << 24)
                | (UInt32(padded[off + 1]) << 16)
                | (UInt32(padded[off + 2]) << 8)
                | UInt32(padded[off + 3])
            )
        for i in range(16, 80):
            w[i] = _rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1)

        var a = h0
        var b = h1
        var c = h2
        var d = h3
        var e = h4

        for i in range(80):
            var f: UInt32
            var k: UInt32
            if i < 20:
                f = (b & c) | ((~b) & d)
                k = UInt32(0x5A827999)
            elif i < 40:
                f = b ^ c ^ d
                k = UInt32(0x6ED9EBA1)
            elif i < 60:
                f = (b & c) | (b & d) | (c & d)
                k = UInt32(0x8F1BBCDC)
            else:
                f = b ^ c ^ d
                k = UInt32(0xCA62C1D6)
            var temp = _rotl32(a, 5) + f + e + k + w[i]
            e = d
            d = c
            c = _rotl32(b, 30)
            b = a
            a = temp

        h0 += a
        h1 += b
        h2 += c
        h3 += d
        h4 += e

    var out = Array[UInt8, 20](fill=0)
    var hs = Array[UInt32, 5](fill=0)
    hs[0] = h0; hs[1] = h1; hs[2] = h2; hs[3] = h3; hs[4] = h4
    for i in range(5):
        out[i * 4 + 0] = UInt8((hs[i] >> 24) & 0xFF)
        out[i * 4 + 1] = UInt8((hs[i] >> 16) & 0xFF)
        out[i * 4 + 2] = UInt8((hs[i] >> 8) & 0xFF)
        out[i * 4 + 3] = UInt8(hs[i] & 0xFF)
    return out^


@always_inline
def _b64_char(idx: Int) -> UInt8:
    if idx < 26:
        return UInt8(65 + idx)   # A-Z
    if idx < 52:
        return UInt8(97 + idx - 26)  # a-z
    if idx < 62:
        return UInt8(48 + idx - 52)  # 0-9
    if idx == 62:
        return UInt8(43)  # '+'
    return UInt8(47)      # '/'


def ws_base64_encode(data: List[UInt8]) -> String:
    var n = len(data)
    var out = List[UInt8](capacity=((n + 2) // 3) * 4)
    var i = 0
    while i < n:
        var b0 = Int(data[i])
        var has1 = (i + 1) < n
        var has2 = (i + 2) < n
        var b1 = Int(data[i + 1]) if has1 else 0
        var b2 = Int(data[i + 2]) if has2 else 0
        var triple = (b0 << 16) | (b1 << 8) | b2
        out.append(_b64_char((triple >> 18) & 63))
        out.append(_b64_char((triple >> 12) & 63))
        out.append(_b64_char((triple >> 6) & 63) if has1 else UInt8(61))
        out.append(_b64_char(triple & 63) if has2 else UInt8(61))
        i += 3
    return String(unsafe_from_utf8=out)


# ============================================================================
# 2. RFC 6455 Handshake & Frame Codec
# ============================================================================

def ws_compute_accept_key(sec_websocket_key: String) -> String:
    """Computes RFC 6455 `Sec-WebSocket-Accept = Base64(SHA-1(key || GUID))`."""
    var combined = sec_websocket_key + String(WS_GUID)
    var raw = List[UInt8](capacity=combined.byte_length())
    for b in combined.as_bytes():
        raw.append(b)
    var digest = sha1_bytes(raw)
    var dlist = List[UInt8](capacity=20)
    for i in range(20):
        dlist.append(digest[i])
    return ws_base64_encode(dlist)


@fieldwise_init
struct WsHandshakeRequest(Copyable, Movable):
    var valid: Bool
    var header_bytes: Int
    var path: String
    var room_code: String
    var sec_key: String
    var subprotocol: String

    def __init__(out self):
        self.valid = False
        self.header_bytes = 0
        self.path = String()
        self.room_code = String()
        self.sec_key = String()
        self.subprotocol = String()


def _ascii_lower_str(s: String) -> String:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        if b >= UInt8(65) and b <= UInt8(90):
            out.append(b + UInt8(32))
        else:
            out.append(b)
    return String(unsafe_from_utf8=out)


def _trim_ws_str(s: String) -> String:
    var bs = s.as_bytes()
    var lo = 0
    var hi = len(bs)
    while lo < hi and (bs[lo] == UInt8(32) or bs[lo] == UInt8(9) or bs[lo] == UInt8(13) or bs[lo] == UInt8(10)):
        lo += 1
    while hi > lo and (bs[hi - 1] == UInt8(32) or bs[hi - 1] == UInt8(9) or bs[hi - 1] == UInt8(13) or bs[hi - 1] == UInt8(10)):
        hi -= 1
    var out = List[UInt8](capacity=hi - lo)
    for i in range(lo, hi):
        out.append(bs[i])
    return String(unsafe_from_utf8=out)


def _extract_query_param(path: String, key: String) -> String:
    var qpos = path.find("?").or_else(-1)
    if qpos < 0:
        return String()
    var bs = path.as_bytes()
    var n = len(bs)
    var needle = key + "="
    var i = qpos + 1
    while i < n:
        var amp = i
        while amp < n and bs[amp] != UInt8(38):  # '&'
            amp += 1
        var seg = List[UInt8](capacity=amp - i)
        for k in range(i, amp):
            seg.append(bs[k])
        var seg_s = String(unsafe_from_utf8=seg)
        if seg_s.startswith(needle):
            var val_len = seg_s.byte_length() - needle.byte_length()
            var val = List[UInt8](capacity=val_len)
            var sbs = seg_s.as_bytes()
            for k in range(needle.byte_length(), len(sbs)):
                val.append(sbs[k])
            return String(unsafe_from_utf8=val)
        i = amp + 1
    return String()


def _has_ctl_chars(s: String) -> Bool:
    for b in s.as_bytes():
        if b < UInt8(32) or b == UInt8(127):
            return True
    return False


def ws_parse_handshake_request(raw: List[UInt8]) -> WsHandshakeRequest:
    """Parses an HTTP/1.1 `Upgrade: websocket` request, returning header_bytes=0 if incomplete."""
    var n = len(raw)
    var scan_limit = n if n <= WS_MAX_HANDSHAKE_BYTES else WS_MAX_HANDSHAKE_BYTES
    var end_pos = -1
    for i in range(scan_limit - 3):
        if (
            raw[i] == UInt8(13)
            and raw[i + 1] == UInt8(10)
            and raw[i + 2] == UInt8(13)
            and raw[i + 3] == UInt8(10)
        ):
            end_pos = i + 4
            break
    if end_pos < 0:
        return WsHandshakeRequest()

    var req = WsHandshakeRequest()
    req.header_bytes = end_pos
    var has_upgrade = False
    var line_idx = 0
    var pos = 0
    while pos < end_pos:
        var nl = pos
        while nl < end_pos and raw[nl] != UInt8(10):
            nl += 1
        var line_bytes = List[UInt8](capacity=nl - pos)
        for k in range(pos, nl):
            if raw[k] != UInt8(13):
                line_bytes.append(raw[k])
        var line = String(unsafe_from_utf8=line_bytes)
        pos = nl + 1

        if line_idx == 0:
            # GET /path?room=... HTTP/1.1
            var sp1 = line.find(" ").or_else(-1)
            if sp1 >= 0:
                var rest_bytes = List[UInt8]()
                var lbs = line.as_bytes()
                for k in range(sp1 + 1, len(lbs)):
                    if lbs[k] == UInt8(32):
                        break
                    rest_bytes.append(lbs[k])
                req.path = String(unsafe_from_utf8=rest_bytes)
                req.room_code = _extract_query_param(req.path, "room")
        else:
            var colon = line.find(":").or_else(-1)
            if colon > 0:
                var lbs = line.as_bytes()
                var kb = List[UInt8](capacity=colon)
                for k in range(colon):
                    kb.append(lbs[k])
                var vb = List[UInt8](capacity=len(lbs) - colon - 1)
                for k in range(colon + 1, len(lbs)):
                    vb.append(lbs[k])
                var hname = _ascii_lower_str(_trim_ws_str(String(unsafe_from_utf8=kb)))
                var hval = _trim_ws_str(String(unsafe_from_utf8=vb))
                if hname == "upgrade" and _ascii_lower_str(hval) == "websocket":
                    has_upgrade = True
                elif hname == "sec-websocket-key":
                    req.sec_key = hval
                elif hname == "sec-websocket-protocol":
                    req.subprotocol = hval
        line_idx += 1

    var key_ok = (
        req.sec_key.byte_length() > 0
        and req.sec_key.byte_length() <= 256
        and not _has_ctl_chars(req.sec_key)
    )
    var proto_ok = req.subprotocol.byte_length() <= 128 and not _has_ctl_chars(req.subprotocol)
    var room_ok = req.room_code.byte_length() <= 32
    req.valid = has_upgrade and key_ok and proto_ok and room_ok
    return req^


def ws_build_handshake_response(sec_key: String, subprotocol: String = "") -> List[UInt8]:
    """Builds the HTTP/1.1 `101 Switching Protocols` RFC 6455 upgrade response."""
    var accept = ws_compute_accept_key(sec_key)
    var resp = (
        String("HTTP/1.1 101 Switching Protocols\r\n")
        + "Upgrade: websocket\r\n"
        + "Connection: Upgrade\r\n"
        + "Sec-WebSocket-Accept: "
        + accept
        + "\r\n"
    )
    if (
        subprotocol.byte_length() > 0
        and subprotocol.byte_length() <= 128
        and not _has_ctl_chars(subprotocol)
    ):
        resp += "Sec-WebSocket-Protocol: " + subprotocol + "\r\n"
    resp += "\r\n"
    var out = List[UInt8](capacity=resp.byte_length())
    for b in resp.as_bytes():
        out.append(b)
    return out^


@fieldwise_init
struct WsDecodedFrame(Copyable, Movable):
    var status: Int
    var consumed: Int
    var fin: Bool
    var opcode: UInt8
    var masked: Bool
    var payload: List[UInt8]

    def __init__(out self, status: Int = WS_DECODE_INCOMPLETE):
        self.status = status
        self.consumed = 0
        self.fin = True
        self.opcode = WS_OP_BINARY
        self.masked = False
        self.payload = List[UInt8]()


def ws_encode_frame(
    opcode: UInt8,
    payload: List[UInt8],
    fin: Bool = True,
    masked: Bool = False,
    mask_key: UInt32 = 0,
) -> List[UInt8]:
    """Encodes a single RFC 6455 frame with optional 32-bit client masking."""
    var n = len(payload)
    var out = List[UInt8](capacity=14 + n)
    var b0 = (UInt8(0x80) if fin else UInt8(0)) | (opcode & UInt8(0x0F))
    out.append(b0)
    var mask_bit = UInt8(0x80) if masked else UInt8(0)
    if n < 126:
        out.append(mask_bit | UInt8(n))
    elif n <= 65535:
        out.append(mask_bit | UInt8(126))
        out.append(UInt8((n >> 8) & 0xFF))
        out.append(UInt8(n & 0xFF))
    else:
        out.append(mask_bit | UInt8(127))
        var u64n = UInt64(n)
        for s in range(7, -1, -1):
            out.append(UInt8((u64n >> UInt64(s * 8)) & UInt64(0xFF)))

    if masked:
        var m0 = UInt8((mask_key >> 24) & 0xFF)
        var m1 = UInt8((mask_key >> 16) & 0xFF)
        var m2 = UInt8((mask_key >> 8) & 0xFF)
        var m3 = UInt8(mask_key & 0xFF)
        out.append(m0); out.append(m1); out.append(m2); out.append(m3)
        var mask_arr = Array[UInt8, 4](fill=0)
        mask_arr[0] = m0; mask_arr[1] = m1; mask_arr[2] = m2; mask_arr[3] = m3
        for i in range(n):
            out.append(payload[i] ^ mask_arr[i & 3])
    else:
        for i in range(n):
            out.append(payload[i])
    return out^


def ws_decode_frame(
    buf: List[UInt8],
    offset: Int = 0,
    require_masked: Bool = False,
) -> WsDecodedFrame:
    """Streaming RFC 6455 frame decoder with unmasking, control-frame & length validation."""
    if offset < 0 or offset > len(buf):
        return WsDecodedFrame(WS_DECODE_ERROR)
    var avail = len(buf) - offset
    if avail < 2:
        return WsDecodedFrame(WS_DECODE_INCOMPLETE)
    var b0 = buf[offset]
    var b1 = buf[offset + 1]
    # RFC 6455 §5.2: RSV1..RSV3 must be 0 when no extension is negotiated
    if (b0 & UInt8(0x70)) != 0:
        return WsDecodedFrame(WS_DECODE_ERROR)
    var fin = (b0 & UInt8(0x80)) != 0
    var opcode = b0 & UInt8(0x0F)
    var is_control = (opcode & UInt8(0x08)) != 0
    # Validate known RFC 6455 opcodes (data: 0x0..0x2, control: 0x8..0xA)
    if (
        opcode != WS_OP_CONT
        and opcode != WS_OP_TEXT
        and opcode != WS_OP_BINARY
        and opcode != WS_OP_CLOSE
        and opcode != WS_OP_PING
        and opcode != WS_OP_PONG
    ):
        return WsDecodedFrame(WS_DECODE_ERROR)
    var masked = (b1 & UInt8(0x80)) != 0
    # RFC 6455 §5.1: client-to-server frames MUST be masked
    if require_masked and not masked:
        return WsDecodedFrame(WS_DECODE_ERROR)
    var len7 = Int(b1 & UInt8(0x7F))
    # RFC 6455 §5.5: control frames MUST NOT be fragmented and MUST have payload <= 125 bytes
    if is_control and (not fin or len7 > WS_MAX_CONTROL_PAYLOAD):
        return WsDecodedFrame(WS_DECODE_ERROR)
    var cur = offset + 2
    var payload_len = len7

    if len7 == 126:
        if avail < 4:
            return WsDecodedFrame(WS_DECODE_INCOMPLETE)
        payload_len = (Int(buf[cur]) << 8) | Int(buf[cur + 1])
        cur += 2
    elif len7 == 127:
        if avail < 10:
            return WsDecodedFrame(WS_DECODE_INCOMPLETE)
        var plen64 = UInt64(0)
        for s in range(8):
            plen64 = (plen64 << 8) | UInt64(buf[cur + s])
        if plen64 > UInt64(WS_MAX_FRAME_PAYLOAD):
            return WsDecodedFrame(WS_DECODE_ERROR)
        payload_len = Int(plen64)
        cur += 8

    if payload_len > WS_MAX_FRAME_PAYLOAD:
        return WsDecodedFrame(WS_DECODE_ERROR)
    if is_control and payload_len > WS_MAX_CONTROL_PAYLOAD:
        return WsDecodedFrame(WS_DECODE_ERROR)

    var mask_bytes = Array[UInt8, 4](fill=0)
    if masked:
        if (cur - offset) + 4 > avail:
            return WsDecodedFrame(WS_DECODE_INCOMPLETE)
        for i in range(4):
            mask_bytes[i] = buf[cur + i]
        cur += 4

    if (cur - offset) + payload_len > avail:
        return WsDecodedFrame(WS_DECODE_INCOMPLETE)

    var payload = List[UInt8](capacity=payload_len)
    if masked:
        for i in range(payload_len):
            payload.append(buf[cur + i] ^ mask_bytes[i & 3])
    else:
        for i in range(payload_len):
            payload.append(buf[cur + i])

    var frame = WsDecodedFrame(WS_DECODE_OK)
    frame.consumed = (cur - offset) + payload_len
    frame.fin = fin
    frame.opcode = opcode
    frame.masked = masked
    frame.payload = payload^
    return frame^


# ============================================================================
# 3. `WsTransport` (Implements `trait NetTransport` for `NetHub[WsTransport]`)
# ============================================================================

@always_inline
def ws_endpoint_for_conn(conn_id: Int) -> NetEndpoint:
    """Assigns a synthetic IPv6 `fc00:464c:4e54::/48` `NetEndpoint` to a browser WS peer."""
    return NetEndpoint(
        WS_SYNTH_ADDR_HI,
        UInt64(conn_id + 1),
        UInt16(40000 + (conn_id & 0x3FFF)),
        0,
    )


struct _WsConnSlot(Movable):
    var active: Bool
    var is_virtual: Bool
    var fd: Int
    var conn_id: Int
    var endpoint: NetEndpoint
    var upgraded: Bool
    var room_code: String
    var rx_buf: List[UInt8]
    var tx_buf: List[UInt8]
    var text_inbox: List[String]
    var frag_active: Bool
    var frag_opcode: UInt8
    var frag_buf: List[UInt8]
    var tls_session: Tls13Session
    var tls_handshake_done: Bool
    var tls_raw_rx: List[UInt8]

    def __init__(out self):
        self.active = False
        self.is_virtual = False
        self.fd = -1
        self.conn_id = -1
        self.endpoint = NetEndpoint()
        self.upgraded = False
        self.room_code = String()
        self.rx_buf = List[UInt8]()
        self.tx_buf = List[UInt8]()
        self.text_inbox = List[String]()
        self.frag_active = False
        self.frag_opcode = 0
        self.frag_buf = List[UInt8]()
        self.tls_session = Tls13Session(is_server=True)
        self.tls_handshake_done = False
        self.tls_raw_rx = List[UInt8]()


def _erase_prefix(mut buf: List[UInt8], n: Int):
    if n <= 0:
        return
    var cur = len(buf)
    if n >= cur:
        buf.clear()
        return
    var rem = cur - n
    for i in range(rem):
        buf[i] = buf[i + n]
    buf.resize(unsafe_uninit_length=rem)


def _ws_darwin_fcntl(fd: Int32, cmd: Int32, arg: Int) -> Int32:
    comptime if CompilationTarget.is_macos() and not CompilationTarget.is_x86():
        return _darwin_arm64_fcntl(fd, cmd, arg)
    elif CompilationTarget.is_macos():
        return external_call["fcntl", Int32](fd, cmd, Int32(arg))
    else:
        _ = fd
        _ = cmd
        _ = arg
        return -1


def _ws_close_socket(fd: Int, wsa_lib: Int):
    if fd < 0:
        return
    comptime if IS_WINDOWS:
        if wsa_lib != 0:
            var fn_close = _wsa_proc(wsa_lib, "closesocket")
            if fn_close != 0:
                comptime CloseFn = def(Int) thin abi("C") -> Int32
                _ = Pointer(to=fn_close).unsafe_bitcast[CloseFn]()[unsafe_offset=0](fd)
    else:
        _ = close_fd(fd)


struct WsTransport(NetTransport):
    """Pure-Mojo RFC 6455 WebSocket `NetTransport` for `NetHub[WsTransport]` & `WebBridgeGateway`."""
    var listen_fd: Int
    var wsa_lib: Int
    var wsa_active: Bool
    var bound_endpoint: NetEndpoint
    var conns: List[_WsConnSlot]
    var next_conn_id: Int
    var rx_scratch: List[UInt8]
    var rx_offsets: List[Int]
    var rx_lengths: List[Int]
    var rx_senders: List[NetEndpoint]
    var frames_received: Int
    var frames_sent: Int
    var pongs_sent: Int
    var protocol_errors: Int
    var buffer_overflows: Int
    var tls_enabled: Bool

    def __init__(out self, port: Int = 0):
        self.listen_fd = -1
        self.wsa_lib = 0
        self.wsa_active = False
        self.bound_endpoint = NetEndpoint.any_dual_stack(port)
        self.conns = List[_WsConnSlot](capacity=WS_MAX_CONNS)
        for _ in range(WS_MAX_CONNS):
            self.conns.append(_WsConnSlot())
        self.next_conn_id = 0
        self.rx_scratch = List[UInt8](capacity=UDP_RING_CAPACITY * UDP_MAX_DATAGRAM_BYTES)
        self.rx_offsets = List[Int](capacity=UDP_RING_CAPACITY)
        self.rx_lengths = List[Int](capacity=UDP_RING_CAPACITY)
        self.rx_senders = List[NetEndpoint](capacity=UDP_RING_CAPACITY)
        self.frames_received = 0
        self.frames_sent = 0
        self.pongs_sent = 0
        self.protocol_errors = 0
        self.buffer_overflows = 0
        self.tls_enabled = False

    def enable_tls_wss(mut self):
        """Enables Pure-Mojo TLS 1.3 (`wss://`) record-layer framing for browser HTTPS origins."""
        self.tls_enabled = True

    def __deinit__(deinit self):
        if self.listen_fd >= 0:
            _ws_close_socket(self.listen_fd, self.wsa_lib)
        for i in range(len(self.conns)):
            if self.conns[i].active and not self.conns[i].is_virtual and self.conns[i].fd >= 0:
                _ws_close_socket(self.conns[i].fd, self.wsa_lib)
        comptime if IS_WINDOWS:
            if self.wsa_active and self.wsa_lib != 0:
                var fn_clean = _wsa_proc(self.wsa_lib, "WSACleanup")
                if fn_clean != 0:
                    comptime WsaCleanFn = def() thin abi("C") -> Int32
                    _ = Pointer(to=fn_clean).unsafe_bitcast[WsaCleanFn]()[unsafe_offset=0]()
            if self.wsa_lib != 0:
                _ = external_call["FreeLibrary", Int32](self.wsa_lib)

    @staticmethod
    def bind_tcp(port: Int) -> Self:
        """Binds a non-blocking dual-stack `AF_INET6`/`SOCK_STREAM` RFC 6455 TCP listener (Linux/macOS/Windows)."""
        var ws = Self(port)
        comptime if CompilationTarget.is_linux():
            var fd = Int(external_call["socket", Int32](_LINUX_AF_INET6, _LINUX_SOCK_STREAM_NB, Int32(0)))
            if fd >= 0:
                var one = Int32(1)
                var zero = Int32(0)
                _ = external_call["setsockopt", Int32](Int32(fd), _LINUX_SOL_SOCKET, _LINUX_SO_REUSEADDR, Pointer(to=one), UInt32(4))
                _ = external_call["setsockopt", Int32](Int32(fd), _LINUX_IPPROTO_IPV6, _LINUX_IPV6_V6ONLY, Pointer(to=zero), UInt32(4))
                var addr = List[UInt8](capacity=28)
                for _ in range(28):
                    addr.append(UInt8(0))
                addr[0] = UInt8(_LINUX_AF_INET6 & 0xFF)
                addr[2] = UInt8((port >> 8) & 0xFF)
                addr[3] = UInt8(port & 0xFF)
                var rc = external_call["bind", Int32](Int32(fd), addr.unsafe_ptr(), UInt32(28))
                _ = len(addr)
                if rc == 0 and external_call["listen", Int32](Int32(fd), Int32(32)) == 0:
                    ws.listen_fd = fd
                    # Discover ephemeral bound port via getsockname
                    var bound_addr = List[UInt8](capacity=28)
                    for _ in range(28):
                        bound_addr.append(UInt8(0))
                    var slen = UInt32(28)
                    if external_call["getsockname", Int32](Int32(fd), bound_addr.unsafe_ptr(), Pointer(to=slen)) == 0:
                        var bport = (Int(bound_addr[2]) << 8) | Int(bound_addr[3])
                        ws.bound_endpoint = NetEndpoint.any_dual_stack(bport)
                    _ = len(bound_addr)
                else:
                    _ = close_fd(fd)
        elif CompilationTarget.is_macos():
            var fd = Int(external_call["socket", Int32](OS_AF_INET6, OS_SOCK_STREAM, Int32(0)))
            if fd >= 0:
                var one = Int32(1)
                var zero = Int32(0)
                _ = external_call["setsockopt", Int32](Int32(fd), OS_SOL_SOCKET, OS_SO_REUSEADDR, Pointer(to=one), UInt32(4))
                _ = external_call["setsockopt", Int32](Int32(fd), OS_SOL_SOCKET, DARWIN_SO_NOSIGPIPE, Pointer(to=one), UInt32(4))
                _ = external_call["setsockopt", Int32](Int32(fd), _LINUX_IPPROTO_IPV6, OS_IPV6_V6ONLY, Pointer(to=zero), UInt32(4))
                _ = _ws_darwin_fcntl(Int32(fd), DARWIN_F_SETFD, Int(DARWIN_FD_CLOEXEC))
                var fl = _ws_darwin_fcntl(Int32(fd), DARWIN_F_GETFL, 0)
                if fl >= 0:
                    _ = _ws_darwin_fcntl(Int32(fd), DARWIN_F_SETFL, Int(fl | DARWIN_O_NONBLOCK))
                var addr = List[UInt8](length=28, fill=UInt8(0))
                addr[0] = UInt8(28)
                addr[1] = UInt8(OS_AF_INET6 & 0xFF)
                addr[2] = UInt8((port >> 8) & 0xFF)
                addr[3] = UInt8(port & 0xFF)
                var rc = external_call["bind", Int32](Int32(fd), addr.unsafe_ptr(), UInt32(28))
                _ = len(addr)
                if rc == 0 and external_call["listen", Int32](Int32(fd), Int32(32)) == 0:
                    ws.listen_fd = fd
                    var bound_addr = List[UInt8](length=28, fill=UInt8(0))
                    var slen = UInt32(28)
                    if external_call["getsockname", Int32](Int32(fd), bound_addr.unsafe_ptr(), Pointer(to=slen)) == 0:
                        var bport = (Int(bound_addr[2]) << 8) | Int(bound_addr[3])
                        ws.bound_endpoint = NetEndpoint.any_dual_stack(bport)
                    _ = len(bound_addr)
                else:
                    _ = close_fd(fd)
        elif IS_WINDOWS:
            var lib = _wsa_load_dll_utf16()
            if lib != 0:
                ws.wsa_lib = lib
                var fn_startup = _wsa_proc(lib, "WSAStartup")
                var fn_socket = _wsa_proc(lib, "socket")
                var fn_setsockopt = _wsa_proc(lib, "setsockopt")
                var fn_ioctlsocket = _wsa_proc(lib, "ioctlsocket")
                var fn_bind = _wsa_proc(lib, "bind")
                var fn_listen = _wsa_proc(lib, "listen")
                var fn_getsockname = _wsa_proc(lib, "getsockname")
                if (
                    fn_startup != 0
                    and fn_socket != 0
                    and fn_setsockopt != 0
                    and fn_ioctlsocket != 0
                    and fn_bind != 0
                    and fn_listen != 0
                    and fn_getsockname != 0
                ):
                    comptime WsaStartFn = def(UInt16, Int) thin abi("C") -> Int32
                    comptime SockFn = def(Int32, Int32, Int32) thin abi("C") -> Int
                    comptime SetOptFn = def(Int, Int32, Int32, Int, Int32) thin abi("C") -> Int32
                    comptime IoctlFn = def(Int, UInt32, Int) thin abi("C") -> Int32
                    comptime BindFn = def(Int, Int, Int32) thin abi("C") -> Int32
                    comptime ListenFn = def(Int, Int32) thin abi("C") -> Int32
                    comptime GetSockFn = def(Int, Int, Int) thin abi("C") -> Int32
                    var wsa_buf = List[UInt8](length=WIN32_WSADATA_BYTES, fill=UInt8(0))
                    var src = Pointer(to=fn_startup).unsafe_bitcast[WsaStartFn]()[unsafe_offset=0](
                        UInt16(0x0202), Int(wsa_buf.unsafe_ptr())
                    )
                    _ = len(wsa_buf)
                    if src == 0:
                        ws.wsa_active = True
                        var fd = Pointer(to=fn_socket).unsafe_bitcast[SockFn]()[unsafe_offset=0](
                            WIN32_AF_INET6, Int32(1), Int32(6)
                        )
                        if fd != -1:
                            var one = Int32(1)
                            var zero = Int32(0)
                            var nb = UInt32(1)
                            _ = Pointer(to=fn_setsockopt).unsafe_bitcast[SetOptFn]()[unsafe_offset=0](
                                fd, WIN32_SOL_SOCKET, WIN32_SO_REUSEADDR, Int(Pointer(to=one)), Int32(4)
                            )
                            _ = Pointer(to=fn_setsockopt).unsafe_bitcast[SetOptFn]()[unsafe_offset=0](
                                fd, Int32(41), WIN32_IPV6_V6ONLY, Int(Pointer(to=zero)), Int32(4)
                            )
                            _ = Pointer(to=fn_ioctlsocket).unsafe_bitcast[IoctlFn]()[unsafe_offset=0](
                                fd, WIN32_FIONBIO, Int(Pointer(to=nb))
                            )
                            var addr = List[UInt8](length=28, fill=UInt8(0))
                            addr[0] = UInt8(WIN32_AF_INET6 & 0xFF)
                            addr[2] = UInt8((port >> 8) & 0xFF)
                            addr[3] = UInt8(port & 0xFF)
                            var rc = Pointer(to=fn_bind).unsafe_bitcast[BindFn]()[unsafe_offset=0](
                                fd, Int(addr.unsafe_ptr()), Int32(28)
                            )
                            _ = len(addr)
                            var lrc = (
                                Pointer(to=fn_listen).unsafe_bitcast[ListenFn]()[unsafe_offset=0](fd, Int32(32))
                                if rc == 0
                                else Int32(-1)
                            )
                            if rc == 0 and lrc == 0:
                                ws.listen_fd = fd
                                var bound_addr = List[UInt8](length=28, fill=UInt8(0))
                                var slen = Int32(28)
                                if (
                                    Pointer(to=fn_getsockname).unsafe_bitcast[GetSockFn]()[unsafe_offset=0](
                                        fd, Int(bound_addr.unsafe_ptr()), Int(Pointer(to=slen))
                                    )
                                    == 0
                                ):
                                    var bport = (Int(bound_addr[2]) << 8) | Int(bound_addr[3])
                                    ws.bound_endpoint = NetEndpoint.any_dual_stack(bport)
                                _ = len(bound_addr)
                            else:
                                _ws_close_socket(fd, lib)
        return ws^

    @staticmethod
    def socket_os_kind() -> Int:
        return CURRENT_SOCK_OS

    def local_endpoint(self) -> NetEndpoint:
        return self.bound_endpoint

    def inject_virtual_client(mut self) -> Tuple[Int, NetEndpoint]:
        """Registers an in-memory browser client slot for deterministic crossplay testing."""
        for i in range(len(self.conns)):
            if not self.conns[i].active:
                var cid = self.next_conn_id
                self.next_conn_id += 1
                self.conns[i] = _WsConnSlot()
                self.conns[i].active = True
                self.conns[i].is_virtual = True
                self.conns[i].conn_id = cid
                self.conns[i].endpoint = ws_endpoint_for_conn(cid)
                return (i, self.conns[i].endpoint)
        return (-1, NetEndpoint())

    def _close_conn(mut self, slot: Int):
        if slot < 0 or slot >= len(self.conns):
            return
        if not self.conns[slot].is_virtual and self.conns[slot].fd >= 0:
            _ws_close_socket(self.conns[slot].fd, self.wsa_lib)
        self.conns[slot].active = False
        self.conns[slot].fd = -1
        self.conns[slot].upgraded = False
        self.conns[slot].frag_active = False
        self.conns[slot].rx_buf.clear()
        self.conns[slot].tx_buf.clear()
        self.conns[slot].frag_buf.clear()
        self.conns[slot].text_inbox.clear()

    def _append_tx_raw(mut self, slot: Int, data: List[UInt8]) -> Bool:
        if slot < 0 or slot >= len(self.conns) or not self.conns[slot].active:
            return False
        if len(data) > WS_MAX_TX_BUF_BYTES:
            self.buffer_overflows += 1
            return False
        if len(self.conns[slot].tx_buf) + len(data) > WS_MAX_TX_BUF_BYTES:
            self._flush_conn_tx(slot)
            if not self.conns[slot].active:
                return False
            if len(self.conns[slot].tx_buf) + len(data) > WS_MAX_TX_BUF_BYTES:
                self.buffer_overflows += 1
                return False
        for i in range(len(data)):
            self.conns[slot].tx_buf.append(data[i])
        return True

    def _append_tx(mut self, slot: Int, data: List[UInt8]) -> Bool:
        if slot < 0 or slot >= len(self.conns) or not self.conns[slot].active:
            return False
        if self.tls_enabled and self.conns[slot].tls_handshake_done:
            var wrapped = tls13_wrap_record(
                self.conns[slot].tls_session, TLS_CONTENT_APPLICATION_DATA, data
            )
            return self._append_tx_raw(slot, wrapped)
        return self._append_tx_raw(slot, data)

    def _pump_tls_rx(mut self, slot: Int) -> Bool:
        """Processes TLS 1.3 handshake (`0x16`) and decrypts `0x17` records from `tls_raw_rx` into `rx_buf`."""
        if not self.tls_enabled:
            return True
        # Move any newly arrived wire bytes into tls_raw_rx when TLS mode is enabled
        while len(self.conns[slot].tls_raw_rx) >= 5:
            var rec_type = self.conns[slot].tls_raw_rx[0]
            var rec_len = Int(_tls_get_u16_be(self.conns[slot].tls_raw_rx, 3))
            var total_len = 5 + rec_len
            if total_len > len(self.conns[slot].tls_raw_rx):
                break
            var rec = List[UInt8](capacity=total_len)
            for k in range(total_len):
                rec.append(self.conns[slot].tls_raw_rx[k])
            _erase_prefix(self.conns[slot].tls_raw_rx, total_len)
            if not self.conns[slot].tls_handshake_done:
                if self.conns[slot].tls_session.state == TLS_STATE_INIT:
                    if rec_type != TLS_CONTENT_HANDSHAKE:
                        self.protocol_errors += 1
                        self._close_conn(slot)
                        return False
                    var sh = tls13_build_server_hello(self.conns[slot].tls_session, rec)
                    if not sh[0]:
                        self.protocol_errors += 1
                        self._close_conn(slot)
                        return False
                    if not self._append_tx_raw(slot, sh[1]):
                        self._close_conn(slot)
                        return False
                    self._flush_conn_tx(slot)
                elif rec_type == UInt8(20):  # TLS ChangeCipherSpec compatibility record
                    pass
                elif rec_type == TLS_CONTENT_APPLICATION_DATA:
                    if not tls13_process_client_finished(self.conns[slot].tls_session, rec):
                        self.protocol_errors += 1
                        self._close_conn(slot)
                        return False
                    self.conns[slot].tls_handshake_done = True
                else:
                    self.protocol_errors += 1
                    self._close_conn(slot)
                    return False
            else:
                if rec_type == TLS_CONTENT_APPLICATION_DATA:
                    var unw = tls13_unwrap_record(self.conns[slot].tls_session, rec)
                    if not unw[0]:
                        self.protocol_errors += 1
                        self._close_conn(slot)
                        return False
                    if len(self.conns[slot].rx_buf) + len(unw[2]) > WS_MAX_RX_BUF_BYTES:
                        self.buffer_overflows += 1
                        self._close_conn(slot)
                        return False
                    for k in range(len(unw[2])):
                        self.conns[slot].rx_buf.append(unw[2][k])
                elif rec_type == UInt8(20):  # TLS ChangeCipherSpec compatibility record
                    pass
                else:
                    self.protocol_errors += 1
                    self._close_conn(slot)
                    return False
        return self.conns[slot].active and self.conns[slot].tls_handshake_done

    def feed_virtual_client_bytes(mut self, slot: Int, raw: List[UInt8]) -> Bool:
        if slot < 0 or slot >= len(self.conns) or not self.conns[slot].active:
            return False
        if self.tls_enabled and (not self.conns[slot].upgraded or self.conns[slot].tls_handshake_done):
            if len(raw) > WS_MAX_RX_BUF_BYTES or len(self.conns[slot].tls_raw_rx) + len(raw) > WS_MAX_RX_BUF_BYTES:
                self.buffer_overflows += 1
                self._close_conn(slot)
                return False
            for i in range(len(raw)):
                self.conns[slot].tls_raw_rx.append(raw[i])
            return True
        if len(raw) > WS_MAX_RX_BUF_BYTES or len(self.conns[slot].rx_buf) + len(raw) > WS_MAX_RX_BUF_BYTES:
            self.buffer_overflows += 1
            return False
        for i in range(len(raw)):
            self.conns[slot].rx_buf.append(raw[i])
        return True

    def drain_virtual_server_bytes(mut self, slot: Int) -> List[UInt8]:
        if slot < 0 or slot >= len(self.conns) or not self.conns[slot].active:
            return List[UInt8]()
        var out = List[UInt8]()
        swap(out, self.conns[slot].tx_buf)
        return out^

    def _find_slot_by_endpoint(self, ep: NetEndpoint) -> Int:
        for i in range(len(self.conns)):
            if self.conns[i].active and self.conns[i].endpoint == ep:
                return i
        return -1

    def _accept_and_read_tcp(mut self):
        comptime if CompilationTarget.is_linux():
            if self.listen_fd >= 0:
                for _ in range(16):
                    var cfd = Int(external_call["accept4", Int32](Int32(self.listen_fd), Int(0), Int(0), Int32(2048 | 524288)))
                    if cfd < 0:
                        break
                    var placed = False
                    for i in range(len(self.conns)):
                        if not self.conns[i].active:
                            var cid = self.next_conn_id
                            self.next_conn_id += 1
                            self.conns[i] = _WsConnSlot()
                            self.conns[i].active = True
                            self.conns[i].is_virtual = False
                            self.conns[i].fd = cfd
                            self.conns[i].conn_id = cid
                            self.conns[i].endpoint = ws_endpoint_for_conn(cid)
                            placed = True
                            break
                    if not placed:
                        _ = close_fd(cfd)
            var tmp = List[UInt8](unsafe_uninit_length=4096)
            for i in range(len(self.conns)):
                if not self.conns[i].active or self.conns[i].is_virtual or self.conns[i].fd < 0:
                    continue
                var got = Int(external_call["recv", Int64](
                    Int32(self.conns[i].fd), tmp.unsafe_ptr(), Int64(4096), _LINUX_MSG_DONTWAIT
                ))
                if got > 0:
                    if self.tls_enabled:
                        if len(self.conns[i].tls_raw_rx) + got > WS_MAX_RX_BUF_BYTES:
                            self.buffer_overflows += 1
                            self._close_conn(i)
                            continue
                        for k in range(got):
                            self.conns[i].tls_raw_rx.append(tmp[k])
                    else:
                        if len(self.conns[i].rx_buf) + got > WS_MAX_RX_BUF_BYTES:
                            self.buffer_overflows += 1
                            self._close_conn(i)
                            continue
                        for k in range(got):
                            self.conns[i].rx_buf.append(tmp[k])
                elif got == 0:
                    self._close_conn(i)
                else:
                    var err_no = Int(last_errno())
                    # 11 = EAGAIN/EWOULDBLOCK, 4 = EINTR; any other error indicates a dead/reset socket
                    if err_no != 11 and err_no != 4:
                        self._close_conn(i)
            _ = len(tmp)
        elif CompilationTarget.is_macos():
            if self.listen_fd >= 0:
                for _ in range(16):
                    var cfd = Int(external_call["accept", Int32](Int32(self.listen_fd), Int(0), Int(0)))
                    if cfd < 0:
                        break
                    var one = Int32(1)
                    _ = external_call["setsockopt", Int32](
                        Int32(cfd), OS_SOL_SOCKET, DARWIN_SO_NOSIGPIPE, Pointer(to=one), UInt32(4)
                    )
                    _ = _ws_darwin_fcntl(Int32(cfd), DARWIN_F_SETFD, Int(DARWIN_FD_CLOEXEC))
                    var fl = _ws_darwin_fcntl(Int32(cfd), DARWIN_F_GETFL, 0)
                    if fl >= 0:
                        _ = _ws_darwin_fcntl(Int32(cfd), DARWIN_F_SETFL, Int(fl | DARWIN_O_NONBLOCK))
                    var placed = False
                    for i in range(len(self.conns)):
                        if not self.conns[i].active:
                            var cid = self.next_conn_id
                            self.next_conn_id += 1
                            self.conns[i] = _WsConnSlot()
                            self.conns[i].active = True
                            self.conns[i].is_virtual = False
                            self.conns[i].fd = cfd
                            self.conns[i].conn_id = cid
                            self.conns[i].endpoint = ws_endpoint_for_conn(cid)
                            placed = True
                            break
                    if not placed:
                        _ = close_fd(cfd)
            var tmp = List[UInt8](unsafe_uninit_length=4096)
            for i in range(len(self.conns)):
                if not self.conns[i].active or self.conns[i].is_virtual or self.conns[i].fd < 0:
                    continue
                var got = Int(external_call["recv", Int64](
                    Int32(self.conns[i].fd), tmp.unsafe_ptr(), Int64(4096), Int32(0)
                ))
                if got > 0:
                    if self.tls_enabled:
                        if len(self.conns[i].tls_raw_rx) + got > WS_MAX_RX_BUF_BYTES:
                            self.buffer_overflows += 1
                            self._close_conn(i)
                            continue
                        for k in range(got):
                            self.conns[i].tls_raw_rx.append(tmp[k])
                    else:
                        if len(self.conns[i].rx_buf) + got > WS_MAX_RX_BUF_BYTES:
                            self.buffer_overflows += 1
                            self._close_conn(i)
                            continue
                        for k in range(got):
                            self.conns[i].rx_buf.append(tmp[k])
                elif got == 0:
                    self._close_conn(i)
                else:
                    var err_no = Int(_darwin_errno())
                    if err_no != Int(DARWIN_EAGAIN) and err_no != 4:
                        self._close_conn(i)
            _ = len(tmp)
        elif IS_WINDOWS:
            if self.wsa_lib == 0:
                return
            var fn_accept = _wsa_proc(self.wsa_lib, "WSAAccept")
            var fn_ioctl = _wsa_proc(self.wsa_lib, "ioctlsocket")
            var fn_recv = _wsa_proc(self.wsa_lib, "recv")
            var fn_err = _wsa_proc(self.wsa_lib, "WSAGetLastError")
            comptime WsaAcceptFn = def(Int, Int, Int, Int, Int) thin abi("C") -> Int
            comptime IoctlFn = def(Int, UInt32, Int) thin abi("C") -> Int32
            comptime RecvFn = def(Int, Int, Int32, Int32) thin abi("C") -> Int32
            comptime ErrFn = def() thin abi("C") -> Int32
            if self.listen_fd != -1 and fn_accept != 0:
                for _ in range(16):
                    var cfd = Pointer(to=fn_accept).unsafe_bitcast[WsaAcceptFn]()[unsafe_offset=0](
                        self.listen_fd, 0, 0, 0, 0
                    )
                    if cfd == -1:
                        break
                    if fn_ioctl != 0:
                        var nb = UInt32(1)
                        _ = Pointer(to=fn_ioctl).unsafe_bitcast[IoctlFn]()[unsafe_offset=0](
                            cfd, WIN32_FIONBIO, Int(Pointer(to=nb))
                        )
                    var placed = False
                    for i in range(len(self.conns)):
                        if not self.conns[i].active:
                            var cid = self.next_conn_id
                            self.next_conn_id += 1
                            self.conns[i] = _WsConnSlot()
                            self.conns[i].active = True
                            self.conns[i].is_virtual = False
                            self.conns[i].fd = cfd
                            self.conns[i].conn_id = cid
                            self.conns[i].endpoint = ws_endpoint_for_conn(cid)
                            placed = True
                            break
                    if not placed:
                        _ws_close_socket(cfd, self.wsa_lib)
            if fn_recv != 0:
                var tmp = List[UInt8](unsafe_uninit_length=4096)
                for i in range(len(self.conns)):
                    if not self.conns[i].active or self.conns[i].is_virtual or self.conns[i].fd == -1:
                        continue
                    var got = Int(Pointer(to=fn_recv).unsafe_bitcast[RecvFn]()[unsafe_offset=0](
                        self.conns[i].fd, Int(tmp.unsafe_ptr()), Int32(4096), Int32(0)
                    ))
                    if got > 0:
                        if self.tls_enabled:
                            if len(self.conns[i].tls_raw_rx) + got > WS_MAX_RX_BUF_BYTES:
                                self.buffer_overflows += 1
                                self._close_conn(i)
                                continue
                            for k in range(got):
                                self.conns[i].tls_raw_rx.append(tmp[k])
                        else:
                            if len(self.conns[i].rx_buf) + got > WS_MAX_RX_BUF_BYTES:
                                self.buffer_overflows += 1
                                self._close_conn(i)
                                continue
                            for k in range(got):
                                self.conns[i].rx_buf.append(tmp[k])
                    elif got == 0:
                        self._close_conn(i)
                    else:
                        var err_no = (
                            Int(Pointer(to=fn_err).unsafe_bitcast[ErrFn]()[unsafe_offset=0]())
                            if fn_err != 0
                            else Int(WIN32_WSAEWOULDBLOCK)
                        )
                        if err_no != Int(WIN32_WSAEWOULDBLOCK) and err_no != Int(WIN32_WSAEINTR):
                            self._close_conn(i)
                _ = len(tmp)

    def _flush_conn_tx(mut self, slot: Int):
        if self.conns[slot].is_virtual or self.conns[slot].fd < 0 or len(self.conns[slot].tx_buf) == 0:
            return
        comptime if CompilationTarget.is_linux():
            var sent = Int(external_call["send", Int64](
                Int32(self.conns[slot].fd),
                self.conns[slot].tx_buf.unsafe_ptr(),
                Int64(len(self.conns[slot].tx_buf)),
                _LINUX_MSG_DONTWAIT | _LINUX_MSG_NOSIGNAL,
            ))
            if sent > 0:
                _erase_prefix(self.conns[slot].tx_buf, sent)
            elif sent < 0:
                var err_no = Int(last_errno())
                if err_no != 11 and err_no != 4:
                    self._close_conn(slot)
        elif CompilationTarget.is_macos():
            var sent = Int(external_call["send", Int64](
                Int32(self.conns[slot].fd),
                self.conns[slot].tx_buf.unsafe_ptr(),
                Int64(len(self.conns[slot].tx_buf)),
                Int32(0),
            ))
            if sent > 0:
                _erase_prefix(self.conns[slot].tx_buf, sent)
            elif sent < 0:
                var err_no = Int(_darwin_errno())
                if err_no != Int(DARWIN_EAGAIN) and err_no != 4:
                    self._close_conn(slot)
        elif IS_WINDOWS:
            if self.wsa_lib == 0:
                return
            var fn_send = _wsa_proc(self.wsa_lib, "send")
            var fn_err = _wsa_proc(self.wsa_lib, "WSAGetLastError")
            if fn_send != 0:
                comptime SendFn = def(Int, Int, Int32, Int32) thin abi("C") -> Int32
                comptime ErrFn = def() thin abi("C") -> Int32
                var sent = Int(Pointer(to=fn_send).unsafe_bitcast[SendFn]()[unsafe_offset=0](
                    self.conns[slot].fd,
                    Int(self.conns[slot].tx_buf.unsafe_ptr()),
                    Int32(len(self.conns[slot].tx_buf)),
                    Int32(0),
                ))
                if sent > 0:
                    _erase_prefix(self.conns[slot].tx_buf, sent)
                elif sent < 0:
                    var err_no = (
                        Int(Pointer(to=fn_err).unsafe_bitcast[ErrFn]()[unsafe_offset=0]())
                        if fn_err != 0
                        else Int(WIN32_WSAEWOULDBLOCK)
                    )
                    if err_no != Int(WIN32_WSAEWOULDBLOCK) and err_no != Int(WIN32_WSAEINTR):
                        self._close_conn(slot)

    def send_preencoded_frame(mut self, dst: NetEndpoint, frame_bytes: List[UInt8]) -> Bool:
        """Transmits a pre-encoded RFC 6455 `ws_frame` directly without re-framing (zero O(N) re-encode)."""
        if len(frame_bytes) == 0 or len(frame_bytes) > WS_MAX_TX_BUF_BYTES:
            if len(frame_bytes) > WS_MAX_TX_BUF_BYTES:
                self.buffer_overflows += 1
            return False
        var slot = self._find_slot_by_endpoint(dst)
        if slot < 0 or not self.conns[slot].upgraded:
            return False
        if not self._append_tx(slot, frame_bytes):
            return False
        self._flush_conn_tx(slot)
        self.frames_sent += 1
        return True

    def send_text(mut self, dst: NetEndpoint, text: String) -> Bool:
        var slot = self._find_slot_by_endpoint(dst)
        if slot < 0 or not self.conns[slot].upgraded:
            return False
        if text.byte_length() > WS_MAX_TX_BUF_BYTES:
            self.buffer_overflows += 1
            return False
        var payload = List[UInt8](capacity=text.byte_length())
        for b in text.as_bytes():
            payload.append(b)
        var frame = ws_encode_frame(WS_OP_TEXT, payload, True, False, 0)
        if not self._append_tx(slot, frame):
            return False
        self._flush_conn_tx(slot)
        self.frames_sent += 1
        return True

    def send_raw(mut self, dst: NetEndpoint, data_ptr: Int, length: Int) -> Bool:
        if data_ptr == 0 or length <= 0 or length > WS_MAX_TX_BUF_BYTES:
            if length > WS_MAX_TX_BUF_BYTES:
                self.buffer_overflows += 1
            return False
        var slot = self._find_slot_by_endpoint(dst)
        if slot < 0 or not self.conns[slot].upgraded:
            return False
        var payload = List[UInt8](unsafe_uninit_length=length)
        _ = external_call["memcpy", Int](Int(payload.unsafe_ptr()), data_ptr, Int64(length))
        var frame = ws_encode_frame(WS_OP_BINARY, payload, True, False, 0)
        if not self._append_tx(slot, frame):
            return False
        self._flush_conn_tx(slot)
        self.frames_sent += 1
        return True

    def queue_send_raw(mut self, dst: NetEndpoint, data_ptr: Int, length: Int) -> Bool:
        return self.send_raw(dst, data_ptr, length)

    def flush_sends(mut self) -> Int:
        var flushed = 0
        for i in range(len(self.conns)):
            if self.conns[i].active and len(self.conns[i].tx_buf) > 0:
                self._flush_conn_tx(i)
                flushed += 1
        return flushed

    def recv_batch(mut self, mut out_views: List[DatagramView]) -> Int:
        out_views.clear()
        self._accept_and_read_tcp()
        self.rx_scratch.clear()
        self.rx_offsets.clear()
        self.rx_lengths.clear()
        self.rx_senders.clear()

        for i in range(len(self.conns)):
            if not self.conns[i].active:
                continue
            if self.tls_enabled and (not self.conns[i].upgraded or self.conns[i].tls_handshake_done):
                if not self._pump_tls_rx(i):
                    continue
            if not self.conns[i].upgraded:
                var hs = ws_parse_handshake_request(self.conns[i].rx_buf)
                if hs.header_bytes > 0:
                    _erase_prefix(self.conns[i].rx_buf, hs.header_bytes)
                    if hs.valid:
                        self.conns[i].upgraded = True
                        self.conns[i].room_code = hs.room_code
                        var resp = ws_build_handshake_response(hs.sec_key, hs.subprotocol)
                        if not self._append_tx(i, resp):
                            self._close_conn(i)
                            continue
                        self._flush_conn_tx(i)
                    else:
                        self.protocol_errors += 1
                        self._close_conn(i)
                        continue
                else:
                    if len(self.conns[i].rx_buf) > WS_MAX_HANDSHAKE_BYTES:
                        self.protocol_errors += 1
                        self._close_conn(i)
                    continue

            # Decode all complete RFC 6455 frames queued on this connection (client->server MUST be masked)
            while len(self.conns[i].rx_buf) >= 2:
                var frame = ws_decode_frame(self.conns[i].rx_buf, 0, require_masked=True)
                if frame.status == WS_DECODE_INCOMPLETE:
                    break
                if frame.status == WS_DECODE_ERROR:
                    self.protocol_errors += 1
                    self._close_conn(i)
                    break
                _erase_prefix(self.conns[i].rx_buf, frame.consumed)
                self.frames_received += 1

                if frame.opcode == WS_OP_PING:
                    var pong = ws_encode_frame(WS_OP_PONG, frame.payload, True, False, 0)
                    if not self._append_tx(i, pong):
                        self._close_conn(i)
                        break
                    self._flush_conn_tx(i)
                    self.pongs_sent += 1
                elif frame.opcode == WS_OP_PONG:
                    pass
                elif frame.opcode == WS_OP_CLOSE:
                    var close_f = ws_encode_frame(WS_OP_CLOSE, List[UInt8](), True, False, 0)
                    if self._append_tx(i, close_f):
                        self._flush_conn_tx(i)
                    self._close_conn(i)
                    break
                elif frame.opcode == WS_OP_TEXT or frame.opcode == WS_OP_BINARY:
                    if self.conns[i].frag_active:
                        # RFC 6455 §5.4: cannot start a new data frame before previous fragmented message finishes
                        self.protocol_errors += 1
                        self._close_conn(i)
                        break
                    if not frame.fin:
                        if len(frame.payload) > WS_MAX_FRAG_BYTES:
                            self.buffer_overflows += 1
                            self._close_conn(i)
                            break
                        self.conns[i].frag_active = True
                        self.conns[i].frag_opcode = frame.opcode
                        self.conns[i].frag_buf.clear()
                        for b in range(len(frame.payload)):
                            self.conns[i].frag_buf.append(frame.payload[b])
                    else:
                        self.conns[i].frag_active = False
                        self.conns[i].frag_buf.clear()
                        if frame.opcode == WS_OP_TEXT:
                            if len(self.conns[i].text_inbox) < WS_MAX_TEXT_INBOX:
                                self.conns[i].text_inbox.append(String(unsafe_from_utf8=frame.payload))
                            else:
                                self.buffer_overflows += 1
                        else:
                            var plen = len(frame.payload)
                            if plen > 0:
                                var off = len(self.rx_scratch)
                                self.rx_scratch.resize(unsafe_uninit_length=off + plen)
                                _ = external_call["memcpy", Int](
                                    Int(self.rx_scratch.unsafe_ptr()) + off,
                                    Int(frame.payload.unsafe_ptr()),
                                    Int64(plen),
                                )
                                _ = len(frame.payload)
                                self.rx_offsets.append(off)
                                self.rx_lengths.append(plen)
                                self.rx_senders.append(self.conns[i].endpoint)
                elif frame.opcode == WS_OP_CONT:
                    if not self.conns[i].frag_active:
                        self.protocol_errors += 1
                        self._close_conn(i)
                        break
                    if len(self.conns[i].frag_buf) + len(frame.payload) > WS_MAX_FRAG_BYTES:
                        self.buffer_overflows += 1
                        self._close_conn(i)
                        break
                    for b in range(len(frame.payload)):
                        self.conns[i].frag_buf.append(frame.payload[b])
                    if frame.fin:
                        var fop = self.conns[i].frag_opcode
                        self.conns[i].frag_active = False
                        if fop == WS_OP_TEXT:
                            if len(self.conns[i].text_inbox) < WS_MAX_TEXT_INBOX:
                                var txt_bytes = self.conns[i].frag_buf.copy()
                                self.conns[i].text_inbox.append(String(unsafe_from_utf8=txt_bytes))
                            else:
                                self.buffer_overflows += 1
                        elif fop == WS_OP_BINARY:
                            var plen = len(self.conns[i].frag_buf)
                            if plen > 0:
                                var off = len(self.rx_scratch)
                                self.rx_scratch.resize(unsafe_uninit_length=off + plen)
                                _ = external_call["memcpy", Int](
                                    Int(self.rx_scratch.unsafe_ptr()) + off,
                                    Int(self.conns[i].frag_buf.unsafe_ptr()),
                                    Int64(plen),
                                )
                                self.rx_offsets.append(off)
                                self.rx_lengths.append(plen)
                                self.rx_senders.append(self.conns[i].endpoint)
                        self.conns[i].frag_buf.clear()

        var base_ptr = Int(self.rx_scratch.unsafe_ptr())
        for i in range(len(self.rx_offsets)):
            var dv = DatagramView()
            dv.sender = self.rx_senders[i]
            dv.data_ptr = base_ptr + self.rx_offsets[i]
            dv.length = self.rx_lengths[i]
            out_views.append(dv)
        return len(out_views)

    def drain_text_messages(mut self, slot: Int) -> List[String]:
        if slot < 0 or slot >= len(self.conns):
            return List[String]()
        var out = List[String]()
        swap(out, self.conns[slot].text_inbox)
        return out^


# ============================================================================
# 4. `WebBridgeGateway`: Browser RFC 6455 <-> Native Relay / RTCDataChannel Signaling
# ============================================================================

@fieldwise_init
struct _BridgePeer(Copyable, Movable):
    var active: Bool
    var ws_slot: Int
    var ws_endpoint: NetEndpoint
    var peer_id: Int
    var default_dst_peer: Int
    var session_token: UInt64
    var join_token: UInt32
    var room_code: String

    def __init__(out self):
        self.active = False
        self.ws_slot = -1
        self.ws_endpoint = NetEndpoint()
        self.peer_id = -1
        self.default_dst_peer = 0
        self.session_token = 0
        self.join_token = 0
        self.room_code = String()


comptime WEB_BRIDGE_MAX_RTC_SESSIONS: Int = 256


struct WebBridgeGateway[U: NetTransport & Deinitable](Movable):
    """Bridges `<flint-stage room="...">` browser WebSocket & WebRTC DTLS/SCTP peers into native UDP
    `NetHub` / `RollbackSession` rooms and serves SDP `a=fingerprint`/`a=ice-ufrag` answers."""
    var ws: WsTransport
    var udp: Self.U
    var native_relay_ep: NetEndpoint
    var bridge_peers: List[_BridgePeer]
    var ws_views: List[DatagramView]
    var udp_views: List[DatagramView]
    var rtc_session: WebRtcTransportSession
    var rtc_endpoints: List[NetEndpoint]
    var rtc_sessions: List[WebRtcTransportSession]
    var rtc_session_seqs: List[UInt64]
    var _rtc_seq_counter: UInt64
    var bridged_to_native: Int
    var bridged_to_browser: Int
    var signaling_relayed: Int
    var sdp_answers_sent: Int
    var dtls_handshakes_completed: Int
    var sctp_handshakes_completed: Int
    var dcep_channels_opened: Int
    var rtc_frames_bridged: Int
    var rtc_frames_bridged_to_browser: Int
    var auto_register_relay: Bool
    var seq: UInt16

    def __init__(
        out self,
        var ws: WsTransport,
        var udp: Self.U,
        native_relay_ep: NetEndpoint,
        auto_register_relay: Bool = False,
    ):
        self.ws = ws^
        self.udp = udp^
        self.native_relay_ep = native_relay_ep
        self.bridge_peers = List[_BridgePeer](capacity=WS_MAX_CONNS)
        for _ in range(WS_MAX_CONNS):
            self.bridge_peers.append(_BridgePeer())
        self.ws_views = List[DatagramView](capacity=UDP_RING_CAPACITY)
        self.udp_views = List[DatagramView](capacity=UDP_RING_CAPACITY)
        self.rtc_session = WebRtcTransportSession(is_server=True)
        _ = self.rtc_session.dtls._ensure_server_cert()
        self.rtc_endpoints = List[NetEndpoint]()
        self.rtc_sessions = List[WebRtcTransportSession]()
        self.rtc_session_seqs = List[UInt64]()
        self._rtc_seq_counter = 0
        self.bridged_to_native = 0
        self.bridged_to_browser = 0
        self.signaling_relayed = 0
        self.sdp_answers_sent = 0
        self.dtls_handshakes_completed = 0
        self.sctp_handshakes_completed = 0
        self.dcep_channels_opened = 0
        self.rtc_frames_bridged = 0
        self.rtc_frames_bridged_to_browser = 0
        self.auto_register_relay = auto_register_relay
        self.seq = 0

    def _alloc_room_peer_id(self, tok: UInt64) -> Int:
        """Allocates a collision-free peer_id (1..254) for `tok` across all active bridge slots."""
        for candidate in range(1, 255):
            var used = False
            for i in range(len(self.bridge_peers)):
                if (
                    self.bridge_peers[i].active
                    and self.bridge_peers[i].session_token == tok
                    and self.bridge_peers[i].peer_id == candidate
                ):
                    used = True
                    break
            if not used:
                return candidate
        return 1

    def _send_udp_register(
        mut self,
        tok: UInt64,
        peer_id: Int,
        join_token: UInt32 = 0,
        code_opt: Optional[RoomCode] = None,
    ):
        """Registers the bridged browser peer with the native relay so return UDP traffic routes back.
        When `code_opt` is provided, signs both `RELAY_FLAG_REGISTER` and `ROOM_MSG_JOIN` with HMAC-SHA256 (`#094`)."""
        self.seq += 1
        var reg_nonce = UInt64(self.seq) * UInt64(2) - UInt64(1)
        if code_opt:
            var reg = room_relay_build_register_packet(
                code_opt.value(), peer_id, reg_nonce, seq=self.seq
            )
            _ = self.udp.send_raw(self.native_relay_ep, Int(reg.unsafe_ptr()), len(reg))
            _ = len(reg)
        else:
            var hdr = RelayForwardHeader(
                session_token=tok,
                src_peer=peer_id,
                dst_peer=0,
                flags=RELAY_FLAG_REGISTER,
                seq=self.seq,
                hop_ttl=1,
            )
            var reg = List[UInt8](unsafe_uninit_length=RELAY_HEADER_BYTES)
            hdr.write_into(reg)
            _ = self.udp.send_raw(self.native_relay_ep, Int(reg.unsafe_ptr()), len(reg))
            _ = len(reg)

        # Also send ROOM_MSG_JOIN: zero the `u32_arg`/`epoch` slot (bytes 16..19) when HMAC-signed
        # so `RoomDirectoryRelay.poll` (`epoch == 0`) accepts it and never leaks `join_token` (#094).
        var eff_u32 = UInt32(0) if code_opt else join_token
        var join_pkt = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES + 40)
        join_pkt.append(UInt8(ROOM_WIRE_MAGIC & 0xFF))
        join_pkt.append(UInt8((ROOM_WIRE_MAGIC >> 8) & 0xFF))
        join_pkt.append(UInt8((ROOM_WIRE_MAGIC >> 16) & 0xFF))
        join_pkt.append(UInt8((ROOM_WIRE_MAGIC >> 24) & 0xFF))
        for sh in range(8):
            join_pkt.append(UInt8((tok >> UInt64(sh * 8)) & 0xFF))
        join_pkt.append(ROOM_MSG_JOIN)
        join_pkt.append(UInt8(peer_id & 0xFF))
        join_pkt.append(0)
        join_pkt.append(0)
        join_pkt.append(UInt8(eff_u32 & 0xFF))
        join_pkt.append(UInt8((eff_u32 >> 8) & 0xFF))
        join_pkt.append(UInt8((eff_u32 >> 16) & 0xFF))
        join_pkt.append(UInt8((eff_u32 >> 24) & 0xFF))
        if code_opt:
            var join_nonce = UInt64(self.seq) * UInt64(2)
            var k = code_opt.value().ctrl_auth_key()
            var mac = room_ctrl_envelope_mac(k, join_pkt, join_nonce)
            for sh in range(8):
                join_pkt.append(UInt8((join_nonce >> UInt64(sh * 8)) & 0xFF))
            for mi in range(ROOM_CTRL_MAC_BYTES):
                join_pkt.append(mac[mi])
            zeroize_bytes(k)
            zeroize_bytes(mac)
        _ = self.udp.send_raw(self.native_relay_ep, Int(join_pkt.unsafe_ptr()), len(join_pkt))
        _ = len(join_pkt)

    def _count_room_peers(self, tok: UInt64) -> Int:
        var cnt = 0
        for i in range(len(self.bridge_peers)):
            if self.bridge_peers[i].active and self.bridge_peers[i].session_token == tok:
                cnt += 1
        return cnt

    def _send_roster_json(mut self, slot: Int) -> Bool:
        if slot < 0 or slot >= len(self.bridge_peers) or not self.bridge_peers[slot].active:
            return False
        var tok = self.bridge_peers[slot].session_token
        var peers_cnt = self._count_room_peers(tok)
        var pid = self.bridge_peers[slot].peer_id
        var rc = self.bridge_peers[slot].room_code
        var payload = (
            '{"type":"roster","peerId":'
            + String(pid)
            + ',"peers":'
            + String(peers_cnt)
            + ',"room":"'
            + rc
            + '"}'
        )
        return self.ws.send_text(self.bridge_peers[slot].ws_endpoint, payload)

    @staticmethod
    def _is_join_text(txt: String) -> Bool:
        return txt.find('"type":"join"').or_else(-1) >= 0 or txt.find('"type": "join"').or_else(-1) >= 0

    @staticmethod
    def _extract_room_from_json(txt: String) -> String:
        var pos = txt.find('"room"').or_else(-1)
        if pos < 0:
            return String()
        var b = txt.as_bytes()
        var n = len(b)
        var i = pos + 6
        while i < n and (b[i] == UInt8(ord(":")) or b[i] == UInt8(ord(" ")) or b[i] == UInt8(ord('"'))):
            i += 1
        var start = i
        while (
            i < n
            and b[i] != UInt8(ord('"'))
            and b[i] != UInt8(ord(","))
            and b[i] != UInt8(ord("}"))
            and b[i] != UInt8(ord(" "))
        ):
            i += 1
        if i <= start or (i - start) > 32:
            return String()
        var out = List[UInt8](capacity=i - start)
        for k in range(start, i):
            out.append(b[k])
        return String(unsafe_from_utf8=out)

    def bind_browser_peer(mut self, ws_slot: Int, room_code_str: String, peer_id: Int = -1) -> Bool:
        if ws_slot < 0 or ws_slot >= len(self.ws.conns) or not self.ws.conns[ws_slot].active:
            return False
        var parsed = RoomCode.parse(room_code_str)
        if not parsed[0]:
            return False
        var tok = parsed[1].session_token()
        var jtok = parsed[1].join_token()
        var eff_pid = peer_id if peer_id > 0 else self._alloc_room_peer_id(tok)
        self.bridge_peers[ws_slot] = _BridgePeer(
            True,
            ws_slot,
            self.ws.conns[ws_slot].endpoint,
            eff_pid,
            0,
            tok,
            jtok,
            parsed[1].to_string(),
        )
        if self.auto_register_relay:
            self._send_udp_register(tok, eff_pid, jtok, parsed[1])
        return True

    def set_peer_route(mut self, ws_slot: Int, dst_peer: Int) -> Bool:
        """Sets the default target `dst_peer` (`0..254` or `255` broadcast) for browser slot `ws_slot`."""
        if ws_slot < 0 or ws_slot >= len(self.bridge_peers) or not self.bridge_peers[ws_slot].active:
            return False
        if dst_peer < 0 or dst_peer > 255:
            return False
        self.bridge_peers[ws_slot].default_dst_peer = dst_peer
        return True

    def _find_by_ws_ep(self, ep: NetEndpoint) -> Int:
        for i in range(len(self.bridge_peers)):
            if self.bridge_peers[i].active and self.bridge_peers[i].ws_endpoint == ep:
                return i
        return -1

    @staticmethod
    def _is_sdp_offer_text(txt: String) -> Bool:
        return txt.find('"type":"offer"').or_else(-1) >= 0 or txt.find('"type": "offer"').or_else(-1) >= 0

    def _find_or_create_rtc_session(mut self, sender: NetEndpoint) -> Int:
        """Looks up or creates an isolated per-endpoint DTLS 1.2 + SCTP/DCEP session
        (bounded to `WEB_BRIDGE_MAX_RTC_SESSIONS`, evicting the oldest incomplete session if full)."""
        for i in range(len(self.rtc_endpoints)):
            if self.rtc_endpoints[i] == sender:
                return i
        var evict_idx = -1
        if len(self.rtc_sessions) >= WEB_BRIDGE_MAX_RTC_SESSIONS:
            var oldest_seq = UInt64(0xFFFFFFFFFFFFFFFF)
            for i in range(len(self.rtc_sessions)):
                if not self.rtc_sessions[i].dtls.handshake_complete:
                    var seq_i = self.rtc_session_seqs[i] if i < len(self.rtc_session_seqs) else UInt64(i)
                    if evict_idx < 0 or seq_i < oldest_seq:
                        evict_idx = i
                        oldest_seq = seq_i
            if evict_idx < 0:
                return -1
        var use_p256 = self.rtc_session.dtls_use_p256_cert
        var sess = WebRtcTransportSession(
            is_server=True,
            ice_ufrag=self.rtc_session.ice_ufrag,
            ice_pwd=self.rtc_session.ice_pwd,
            use_p256=use_p256,
        )
        # Share the gateway's advertised SDP certificate fingerprint, P-256/Ed25519 keys, & cookie secret
        if use_p256:
            _ = self.rtc_session._ensure_p256_server_cert()
        else:
            _ = self.rtc_session.dtls._ensure_server_cert()
        sess.dtls_use_p256_cert = use_p256
        sess.dtls_p256_cert_priv = self.rtc_session.dtls_p256_cert_priv.copy()
        sess.dtls_p256_cert_der = self.rtc_session.dtls_p256_cert_der.copy()
        sess.dtls_preferred_cipher = self.rtc_session.dtls_preferred_cipher
        sess.dtls_negotiated_cipher = self.rtc_session.dtls_preferred_cipher
        sess.dtls_preferred_group = self.rtc_session.dtls_preferred_group
        sess.dtls_negotiated_group = self.rtc_session.dtls_preferred_group
        sess.dtls_negotiated_sig_alg = self.rtc_session.dtls_negotiated_sig_alg
        sess.dtls_max_hs_frag_bytes = self.rtc_session.dtls_max_hs_frag_bytes
        sess.dtls.ed25519_seed = self.rtc_session.dtls.ed25519_seed.copy()
        sess.dtls.cert_der = self.rtc_session.dtls.cert_der.copy()
        sess.dtls_cookie_secret = self.rtc_session.dtls_cookie_secret.copy()
        sess.remote_endpoint = sender
        self._rtc_seq_counter += 1
        var new_seq = self._rtc_seq_counter
        if evict_idx >= 0:
            self.rtc_endpoints[evict_idx] = sender
            self.rtc_sessions[evict_idx] = sess^
            self.rtc_session_seqs[evict_idx] = new_seq
            return evict_idx
        var idx = len(self.rtc_sessions)
        self.rtc_endpoints.append(sender)
        self.rtc_sessions.append(sess^)
        self.rtc_session_seqs.append(new_seq)
        return idx

    def rtc_session_count(self) -> Int:
        return len(self.rtc_sessions)

    def rtc_session_complete(self, ep: NetEndpoint) -> Bool:
        for i in range(len(self.rtc_endpoints)):
            if self.rtc_endpoints[i] == ep:
                return self.rtc_sessions[i].dtls.handshake_complete
        return False

    def rtc_session_sctp_ready(self, ep: NetEndpoint) -> Bool:
        for i in range(len(self.rtc_endpoints)):
            if self.rtc_endpoints[i] == ep:
                return self.rtc_sessions[i].sctp_associated
        return False

    def bind_rtc_peer(
        mut self,
        remote_ep: NetEndpoint,
        room_code_str: String,
        peer_id: Int = -1,
        default_dst_peer: Int = 0,
    ) -> Bool:
        """Binds a WebRTC DTLS/SCTP endpoint to `(session_token, peer_id)` for bidirectional
        browser <-> native UDP relay return bridging (`#091`)."""
        var parsed = RoomCode.parse(room_code_str)
        if not parsed[0]:
            return False
        var tok = parsed[1].session_token()
        var slot = self._find_or_create_rtc_session(remote_ep)
        if slot < 0:
            return False
        var pid = peer_id if peer_id >= 0 else self._alloc_room_peer_id(tok)
        self.rtc_sessions[slot].remote_endpoint = remote_ep
        self.rtc_sessions[slot].bridge_bound = True
        self.rtc_sessions[slot].bridge_session_token = tok
        self.rtc_sessions[slot].bridge_peer_id = pid
        self.rtc_sessions[slot].bridge_default_dst_peer = default_dst_peer
        if self.auto_register_relay:
            self._send_udp_register(tok, pid, parsed[1].join_token(), parsed[1])
        return True

    def _handle_dtls_datagram(mut self, sender: NetEndpoint, pkt: List[UInt8]) -> Int:
        """Processes an incoming RFC 7983 DTLS/SCTP/DCEP UDP datagram on the per-endpoint session."""
        if len(pkt) < DTLS_RECORD_HEADER_BYTES:
            return 0
        var moved = 0
        var slot = self._find_or_create_rtc_session(sender)
        if slot < 0:
            return 0
        var was_done = self.rtc_sessions[slot].dtls.handshake_complete
        var rec_type = pkt[0]
        var rec_epoch = _tls_get_u16_be(pkt, 3)
        if (
            rec_type == TLS_CONTENT_HANDSHAKE
            or rec_type == TLS_CONTENT_CHANGE_CIPHER
            or not was_done
            or rec_epoch == UInt16(0)
        ):
            var hvr_before = self.rtc_sessions[slot].dtls_hvr_sent
            var hs_res = self.rtc_sessions[slot].handle_dtls_record(pkt, sender)
            if hs_res[0]:
                if len(hs_res[1]) > 0:
                    _ = self.udp.send_raw(sender, Int(hs_res[1].unsafe_ptr()), len(hs_res[1]))
                    _ = len(hs_res[1])
                if self.rtc_sessions[slot].dtls_hvr_sent > hvr_before:
                    self.rtc_session.dtls_hvr_sent += (
                        self.rtc_sessions[slot].dtls_hvr_sent - hvr_before
                    )
                if self.rtc_sessions[slot].dtls_cookie_verified:
                    self.rtc_session.dtls_cookie_verified = True
                if not was_done and self.rtc_sessions[slot].dtls.handshake_complete:
                    self.dtls_handshakes_completed += 1
                    self.rtc_session.dtls.handshake_complete = True
                moved += 1
            return moved
        # Epoch >= 1 application data: decrypt DTLS + handle SCTP/DCEP handshakes & DataChannelFrame
        var was_sctp = self.rtc_sessions[slot].sctp_associated
        var dcep_before = self.rtc_sessions[slot].dcep_channels_opened
        var app_res = self.rtc_sessions[slot].handle_application_record(pkt)
        if not app_res[0]:
            return 0
        if len(app_res[2]) > 0:
            _ = self.udp.send_raw(sender, Int(app_res[2].unsafe_ptr()), len(app_res[2]))
            _ = len(app_res[2])
        if not was_sctp and self.rtc_sessions[slot].sctp_associated:
            self.sctp_handshakes_completed += 1
        if self.rtc_sessions[slot].dcep_channels_opened > dcep_before:
            self.dcep_channels_opened += (
                self.rtc_sessions[slot].dcep_channels_opened - dcep_before
            )
            self.rtc_session.dcep_channels_opened = self.dcep_channels_opened
        moved += 1
        # Bridge non-DCEP user DataChannel payloads to native relay using per-session `(session_token, peer_id)` (#091)
        if (
            app_res[1].ppid != SCTP_PPID_WEBRTC_DCEP
            and len(app_res[1].payload) > 0
        ):
            self.rtc_frames_bridged += 1
            self.rtc_sessions[slot].bridge_channel_id = app_res[1].channel_id
            if not self.rtc_sessions[slot].bridge_bound:
                for b in range(len(self.bridge_peers)):
                    if self.bridge_peers[b].active:
                        self.rtc_sessions[slot].bridge_bound = True
                        self.rtc_sessions[slot].bridge_session_token = self.bridge_peers[b].session_token
                        self.rtc_sessions[slot].bridge_peer_id = self.bridge_peers[b].peer_id
                        self.rtc_sessions[slot].bridge_default_dst_peer = self.bridge_peers[b].default_dst_peer
                        break
            if self.rtc_sessions[slot].bridge_bound:
                var dst_peer = self.rtc_sessions[slot].bridge_default_dst_peer
                var pay_off = 0
                if (
                    len(app_res[1].payload) >= 4
                    and app_res[1].payload[0] == UInt8(0xFE)
                    and app_res[1].payload[1] == UInt8(0xED)
                ):
                    dst_peer = Int(app_res[1].payload[2])
                    pay_off = 3
                var pay_len = len(app_res[1].payload) - pay_off
                if RELAY_HEADER_BYTES + pay_len <= UDP_MAX_DATAGRAM_BYTES:
                    self.seq += 1
                    var hdr = RelayForwardHeader(
                        session_token=self.rtc_sessions[slot].bridge_session_token,
                        src_peer=self.rtc_sessions[slot].bridge_peer_id,
                        dst_peer=dst_peer,
                        flags=RELAY_FLAG_DATA,
                        seq=self.seq,
                        hop_ttl=1,
                    )
                    var out = List[UInt8](unsafe_uninit_length=RELAY_HEADER_BYTES + pay_len)
                    hdr.write_into(out)
                    _ = external_call["memcpy", Int](
                        Int(out.unsafe_ptr()) + RELAY_HEADER_BYTES,
                        Int(app_res[1].payload.unsafe_ptr()) + pay_off,
                        Int64(pay_len),
                    )
                    if self.udp.send_raw(self.native_relay_ep, Int(out.unsafe_ptr()), len(out)):
                        self.bridged_to_native += 1
                    _ = len(out)
        return moved

    def poll_with_relay(mut self, mut relay: RelayServer) -> Int:
        """Drains RFC 7983 DTLS datagrams demuxed by `relay.pop_dtls_datagram()` into `rtc_session`
        and executes normal `WebBridgeGateway.poll()`."""
        var moved = 0
        while True:
            var dm = relay.pop_dtls_datagram()
            if not dm[0]:
                break
            moved += self._handle_dtls_datagram(dm[1], dm[2])
        moved += self.poll()
        return moved

    def poll(mut self) -> Int:
        var moved = 0
        # 1. Browser WS -> Native UDP (`RelayForwardHeader` encapsulation)
        var n_ws = self.ws.recv_batch(self.ws_views)

        # Reclaim bridge_peers slots for any closed/dropped WebSocket connections
        for slot in range(len(self.bridge_peers)):
            if self.bridge_peers[slot].active and not self.ws.conns[slot].active:
                self.bridge_peers[slot] = _BridgePeer()

        # Auto-bind upgraded clients that supplied `?room=XXX-XXX` with collision-free peer_id
        for slot in range(len(self.ws.conns)):
            if self.ws.conns[slot].active and self.ws.conns[slot].upgraded and not self.bridge_peers[slot].active:
                if self.ws.conns[slot].room_code.byte_length() >= 6:
                    var rc_str = self.ws.conns[slot].room_code.copy()
                    _ = self.bind_browser_peer(slot, rc_str, -1)

        for i in range(n_ws):
            var v = self.ws_views[i]
            if v.length <= 0 or RELAY_HEADER_BYTES + v.length > UDP_MAX_DATAGRAM_BYTES:
                continue
            var bidx = self._find_by_ws_ep(v.sender)
            if bidx < 0:
                continue
            # Multi-peer routing: honor optional 3-byte `[0xFE, 0xED, dst_peer]` route header,
            # otherwise fall back to per-slot `default_dst_peer` (default 0 for host / backwards compat).
            var dst_peer = self.bridge_peers[bidx].default_dst_peer
            var payload_src_ptr = v.data_ptr
            var payload_len = v.length
            if v.length >= 4:
                var bp = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=v.data_ptr)
                if bp[unsafe_offset=0] == UInt8(0xFE) and bp[unsafe_offset=1] == UInt8(0xED):
                    dst_peer = Int(bp[unsafe_offset=2])
                    payload_src_ptr = v.data_ptr + 3
                    payload_len = v.length - 3
            self.seq += 1
            var hdr = RelayForwardHeader(
                session_token=self.bridge_peers[bidx].session_token,
                src_peer=self.bridge_peers[bidx].peer_id,
                dst_peer=dst_peer,
                flags=RELAY_FLAG_DATA,
                seq=self.seq,
                hop_ttl=1,
            )
            var out = List[UInt8](unsafe_uninit_length=RELAY_HEADER_BYTES + payload_len)
            hdr.write_into(out)
            _ = external_call["memcpy", Int](
                Int(out.unsafe_ptr()) + RELAY_HEADER_BYTES,
                payload_src_ptr,
                Int64(payload_len),
            )
            if self.udp.send_raw(self.native_relay_ep, Int(out.unsafe_ptr()), len(out)):
                self.bridged_to_native += 1
                moved += 1
            _ = len(out)

        # 2. Browser WS_OP_TEXT -> handle `{type:'join'}`, SDP `offer` -> gateway `answer`, + peer SDP/ICE fan-out
        for slot in range(len(self.ws.conns)):
            if not self.ws.conns[slot].active or not self.ws.conns[slot].upgraded:
                continue
            var msgs = self.ws.drain_text_messages(slot)
            for m in range(len(msgs)):
                var txt = msgs[m]
                if Self._is_join_text(txt):
                    if not self.bridge_peers[slot].active:
                        var jroom = Self._extract_room_from_json(txt)
                        if jroom.byte_length() >= 6:
                            _ = self.bind_browser_peer(slot, jroom, -1)
                    if self.bridge_peers[slot].active:
                        var tok = self.bridge_peers[slot].session_token
                        var rc_parsed = RoomCode.parse(self.bridge_peers[slot].room_code)
                        var code_opt: Optional[RoomCode] = rc_parsed[1] if rc_parsed[0] else None
                        # Always register joining browser peer with native UDP relay on `{type:'join'}`
                        self._send_udp_register(
                            tok,
                            self.bridge_peers[slot].peer_id,
                            self.bridge_peers[slot].join_token,
                            code_opt,
                        )
                        # Reply `{type:'roster', peerId, peers, room}` to joining peer & update room peers
                        for other in range(len(self.bridge_peers)):
                            if self.bridge_peers[other].active and self.bridge_peers[other].session_token == tok:
                                if self._send_roster_json(other):
                                    moved += 1
                    continue
                if Self._is_sdp_offer_text(txt):
                    var relayed_peer = False
                    if self.bridge_peers[slot].active:
                        var tok = self.bridge_peers[slot].session_token
                        for other in range(len(self.bridge_peers)):
                            if other != slot and self.bridge_peers[other].active and self.bridge_peers[other].session_token == tok:
                                if self.ws.send_text(self.bridge_peers[other].ws_endpoint, txt):
                                    self.signaling_relayed += 1
                                    moved += 1
                                    relayed_peer = True
                    # Direct WebRTC gateway SDP answer with live a=fingerprint / a=ice-ufrag
                    if (not relayed_peer) or txt.find('"target":"gateway"').or_else(-1) >= 0:
                        var udp_port = Int(self.udp.local_endpoint().port)
                        var ans = self.rtc_session.build_sdp_answer_json(
                            txt, "127.0.0.1", udp_port if udp_port > 0 else 7777
                        )
                        var ans_ep = self.ws.conns[slot].endpoint
                        if self.ws.send_text(ans_ep, ans):
                            self.sdp_answers_sent += 1
                            moved += 1
                    continue
                if not self.bridge_peers[slot].active:
                    continue
                var tok = self.bridge_peers[slot].session_token
                # Relay SDP answer / ICE candidate JSON to other browser peers in the same room
                for other in range(len(self.bridge_peers)):
                    if other != slot and self.bridge_peers[other].active and self.bridge_peers[other].session_token == tok:
                        if self.ws.send_text(self.bridge_peers[other].ws_endpoint, txt):
                            self.signaling_relayed += 1
                            moved += 1

        # 3. Native UDP: STUN / DTLS (RFC 7983) / `RelayForwardHeader` -> Browser WS binary frame
        var n_udp = self.udp.recv_batch(self.udp_views)
        for i in range(n_udp):
            var v = self.udp_views[i]
            if v.length <= 0 or v.data_ptr == 0:
                continue
            var p0 = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=v.data_ptr)
            # 3a. RFC 5389 STUN Binding Request
            if v.length >= STUN_HEADER_BYTES and (p0[unsafe_offset=0] & UInt8(0xC0)) == 0:
                var cookie_be = (
                    (UInt32(p0[unsafe_offset=4]) << 24)
                    | (UInt32(p0[unsafe_offset=5]) << 16)
                    | (UInt32(p0[unsafe_offset=6]) << 8)
                    | UInt32(p0[unsafe_offset=7])
                )
                if cookie_be == STUN_MAGIC_COOKIE:
                    var sraw = List[UInt8](capacity=v.length)
                    for b in range(v.length):
                        sraw.append(p0[unsafe_offset=b])
                    var sres = self.rtc_session.handle_stun_binding(sraw, v.sender)
                    if sres[0] and len(sres[1]) > 0:
                        _ = self.udp.send_raw(v.sender, Int(sres[1].unsafe_ptr()), len(sres[1]))
                        _ = len(sres[1])
                        moved += 1
                    continue
            # 3b. RFC 7983 DTLS handshake or SCTP application record
            if v.length >= DTLS_RECORD_HEADER_BYTES and classify_udp_datagram(p0[unsafe_offset=0]) == UDP_DEMUX_DTLS:
                var draw = List[UInt8](capacity=v.length)
                for b in range(v.length):
                    draw.append(p0[unsafe_offset=b])
                moved += self._handle_dtls_datagram(v.sender, draw)
                continue
            # 3c. Native RelayForwardHeader -> Browser WS & bound WebRTC DTLS/SCTP peers (`#091`)
            if v.length <= RELAY_HEADER_BYTES:
                continue
            var parsed = RelayForwardHeader.parse_from_ptr(v.data_ptr, v.length)
            if not parsed[0]:
                continue
            var hdr = parsed[1]
            var payload_ptr = v.data_ptr + RELAY_HEADER_BYTES
            var payload_len = v.length - RELAY_HEADER_BYTES
            for b in range(len(self.bridge_peers)):
                if not self.bridge_peers[b].active or self.bridge_peers[b].session_token != hdr.session_token:
                    continue
                if hdr.dst_peer == 255 or hdr.dst_peer == self.bridge_peers[b].peer_id:
                    if self.ws.send_raw(self.bridge_peers[b].ws_endpoint, payload_ptr, payload_len):
                        self.bridged_to_browser += 1
                        moved += 1
            for r in range(len(self.rtc_sessions)):
                if (
                    not self.rtc_sessions[r].bridge_bound
                    or not self.rtc_sessions[r].dtls.handshake_complete
                    or self.rtc_sessions[r].bridge_session_token != hdr.session_token
                ):
                    continue
                if hdr.dst_peer == 255 or hdr.dst_peer == self.rtc_sessions[r].bridge_peer_id:
                    var rpay = List[UInt8](capacity=payload_len)
                    var rp = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=payload_ptr)
                    for k in range(payload_len):
                        rpay.append(rp[unsafe_offset=k])
                    var ch_id = self.rtc_sessions[r].bridge_channel_id
                    var sealed = self.rtc_sessions[r].seal_data_channel_frame(ch_id, rpay)
                    if sealed[0] and len(sealed[1]) > 0:
                        if self.udp.send_raw(
                            self.rtc_sessions[r].remote_endpoint,
                            Int(sealed[1].unsafe_ptr()),
                            len(sealed[1]),
                        ):
                            self.rtc_frames_bridged_to_browser += 1
                            self.bridged_to_browser += 1
                            moved += 1
                        _ = len(sealed[1])
        return moved


# ==============================================================================
# Pure-Mojo TLS 1.3 Record Layer & Handshake (`wss://`, RFC 8446)
# ==============================================================================

comptime TLS_CONTENT_CHANGE_CIPHER: UInt8 = 20
comptime TLS_CONTENT_ALERT: UInt8 = 21
comptime TLS_CONTENT_HANDSHAKE: UInt8 = 22
comptime TLS_CONTENT_APPLICATION_DATA: UInt8 = 23

comptime TLS_HS_CLIENT_HELLO: UInt8 = 1
comptime TLS_HS_SERVER_HELLO: UInt8 = 2
comptime TLS_HS_ENCRYPTED_EXTENSIONS: UInt8 = 8
comptime TLS_HS_CERTIFICATE: UInt8 = 11
comptime TLS_HS_CERTIFICATE_VERIFY: UInt8 = 15
comptime TLS_HS_FINISHED: UInt8 = 20

comptime TLS_CIPHER_CHACHA20_POLY1305_SHA256: UInt16 = 0x1303
comptime TLS_GROUP_X25519: UInt16 = 0x001D
comptime TLS_SIG_ED25519: UInt16 = 0x0807
comptime TLS_VERSION_1_2: UInt16 = 0x0303
comptime TLS_VERSION_1_3: UInt16 = 0x0304
comptime DTLS_VERSION_1_2: UInt16 = 0xFEFD
comptime DTLS_RECORD_HEADER_BYTES: Int = 13

comptime TLS_STATE_INIT: Int = 0
comptime TLS_STATE_CLIENT_HELLO_SENT: Int = 1
comptime TLS_STATE_ESTABLISHED: Int = 2
comptime TLS_STATE_SERVER_HELLO_SENT: Int = 3


@always_inline
def _tls_put_u16_be(mut out: List[UInt8], v: UInt16):
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


@always_inline
def _tls_put_u24_be(mut out: List[UInt8], v: Int):
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


@always_inline
def _tls_get_u16_be(buf: List[UInt8], off: Int) -> UInt16:
    return (UInt16(buf[off]) << 8) | UInt16(buf[off + 1])


@always_inline
def _tls_get_u24_be(buf: List[UInt8], off: Int) -> Int:
    return (Int(buf[off]) << 16) | (Int(buf[off + 1]) << 8) | Int(buf[off + 2])


def _tls13_hkdf_expand_label(
    secret: List[UInt8], label: String, context: List[UInt8], length: Int
) -> List[UInt8]:
    """RFC 8446 Section 7.1 `HKDF-Expand-Label(Secret, "tls13 " + Label, Context, Length)`."""
    var full_label = String("tls13 ") + label
    var info = List[UInt8](capacity=4 + full_label.byte_length() + len(context))
    _tls_put_u16_be(info, UInt16(length))
    info.append(UInt8(full_label.byte_length()))
    for i in range(full_label.byte_length()):
        info.append(full_label.as_bytes()[i])
    info.append(UInt8(len(context)))
    for i in range(len(context)):
        info.append(context[i])
    return hkdf_expand(secret, info, length)


def _tls13_derive_secret(
    secret: List[UInt8], label: String, transcript: List[UInt8]
) -> List[UInt8]:
    var th = sha256(transcript)
    return _tls13_hkdf_expand_label(secret, label, th, 32)


def _tls13_compute_nonce(
    iv: Array[UInt8, 12], seq: UInt64
) -> Tuple[UInt32, UInt32, UInt32]:
    """RFC 8446 Section 5.3 per-record 96-bit nonce = `iv XOR (0x00000000 || seq_be64)`."""
    var b = Array[UInt8, 12](fill=UInt8(0))
    for i in range(12):
        b[i] = iv[i]
    for i in range(8):
        var sb = UInt8((seq >> UInt64(56 - i * 8)) & UInt64(0xFF))
        b[4 + i] ^= sb
    var n0 = UInt32(b[0]) | (UInt32(b[1]) << 8) | (UInt32(b[2]) << 16) | (UInt32(b[3]) << 24)
    var n1 = UInt32(b[4]) | (UInt32(b[5]) << 8) | (UInt32(b[6]) << 16) | (UInt32(b[7]) << 24)
    var n2 = UInt32(b[8]) | (UInt32(b[9]) << 8) | (UInt32(b[10]) << 16) | (UInt32(b[11]) << 24)
    return (n0, n1, n2)


def _der_wrap_tlv(tag: UInt8, body: List[UInt8]) -> List[UInt8]:
    """Minimal ASN.1 DER TLV wrapper supporting lengths up to 65535."""
    var n = len(body)
    var out = List[UInt8](capacity=4 + n)
    out.append(tag)
    if n < 128:
        out.append(UInt8(n))
    elif n < 256:
        out.append(UInt8(0x81))
        out.append(UInt8(n))
    else:
        out.append(UInt8(0x82))
        out.append(UInt8((n >> 8) & 0xFF))
        out.append(UInt8(n & 0xFF))
    for i in range(n):
        out.append(body[i])
    return out^


def build_x509_ed25519_cert_der(
    ed_seed: List[UInt8], common_name: String = String("flint.local")
) -> List[UInt8]:
    """Builds a self-signed RFC 8410 X.509 v3 DER certificate with Ed25519 SPKI (OID `1.3.101.112`)."""
    var pub = ed25519_public_key(ed_seed)
    # AlgorithmIdentifier for id-Ed25519 (OID 1.3.101.112 = 06 03 2B 65 70)
    var alg_body = List[UInt8]()
    alg_body.append(UInt8(0x06))
    alg_body.append(UInt8(0x03))
    alg_body.append(UInt8(0x2B))
    alg_body.append(UInt8(0x65))
    alg_body.append(UInt8(0x70))
    var alg_id = _der_wrap_tlv(UInt8(0x30), alg_body)

    # SubjectPublicKeyInfo: SEQUENCE { AlgorithmIdentifier, BIT STRING (0 unused bits || pub) }
    var spki_bits_body = List[UInt8](capacity=33)
    spki_bits_body.append(UInt8(0x00))
    for i in range(len(pub)):
        spki_bits_body.append(pub[i])
    var spki_bits = _der_wrap_tlv(UInt8(0x03), spki_bits_body)
    var spki_body = List[UInt8](capacity=len(alg_id) + len(spki_bits))
    for i in range(len(alg_id)):
        spki_body.append(alg_id[i])
    for i in range(len(spki_bits)):
        spki_body.append(spki_bits[i])
    var spki = _der_wrap_tlv(UInt8(0x30), spki_body)

    # Name: SEQUENCE { SET { SEQUENCE { OID 2.5.4.3 (CN), UTF8String cn } } }
    var cn_bytes = List[UInt8](capacity=common_name.byte_length())
    for i in range(common_name.byte_length()):
        cn_bytes.append(common_name.as_bytes()[i])
    var cn_utf8 = _der_wrap_tlv(UInt8(0x0C), cn_bytes)
    var atv_body = List[UInt8]()
    atv_body.append(UInt8(0x06))
    atv_body.append(UInt8(0x03))
    atv_body.append(UInt8(0x55))
    atv_body.append(UInt8(0x04))
    atv_body.append(UInt8(0x03))
    for i in range(len(cn_utf8)):
        atv_body.append(cn_utf8[i])
    var rdn = _der_wrap_tlv(UInt8(0x31), _der_wrap_tlv(UInt8(0x30), atv_body))
    var name_der = _der_wrap_tlv(UInt8(0x30), rdn)

    # Validity: UTCTime 20250101000000Z .. 20350101000000Z
    var t0_s = String("250101000000Z")
    var t1_s = String("350101000000Z")
    var t0_b = List[UInt8]()
    var t1_b = List[UInt8]()
    for i in range(t0_s.byte_length()):
        t0_b.append(t0_s.as_bytes()[i])
    for i in range(t1_s.byte_length()):
        t1_b.append(t1_s.as_bytes()[i])
    var val_body = List[UInt8]()
    var t0_der = _der_wrap_tlv(UInt8(0x17), t0_b)
    var t1_der = _der_wrap_tlv(UInt8(0x17), t1_b)
    for i in range(len(t0_der)):
        val_body.append(t0_der[i])
    for i in range(len(t1_der)):
        val_body.append(t1_der[i])
    var validity = _der_wrap_tlv(UInt8(0x30), val_body)

    # TBSCertificate
    var tbs_body = List[UInt8](capacity=160)
    # [0] EXPLICIT INTEGER v3 (2)
    var v3_int = List[UInt8]()
    v3_int.append(UInt8(0x02))
    v3_int.append(UInt8(0x01))
    v3_int.append(UInt8(0x02))
    var ver_tag = _der_wrap_tlv(UInt8(0xA0), v3_int)
    for i in range(len(ver_tag)):
        tbs_body.append(ver_tag[i])
    # serialNumber INTEGER 1
    tbs_body.append(UInt8(0x02))
    tbs_body.append(UInt8(0x01))
    tbs_body.append(UInt8(0x01))
    # signature AlgorithmIdentifier
    for i in range(len(alg_id)):
        tbs_body.append(alg_id[i])
    # issuer
    for i in range(len(name_der)):
        tbs_body.append(name_der[i])
    # validity
    for i in range(len(validity)):
        tbs_body.append(validity[i])
    # subject
    for i in range(len(name_der)):
        tbs_body.append(name_der[i])
    # subjectPublicKeyInfo
    for i in range(len(spki)):
        tbs_body.append(spki[i])
    var tbs_der = _der_wrap_tlv(UInt8(0x30), tbs_body)

    # Sign TBSCertificate with Ed25519
    var sig = ed25519_sign(ed_seed, tbs_der)
    var sig_bits_body = List[UInt8](capacity=1 + len(sig))
    sig_bits_body.append(UInt8(0x00))
    for i in range(len(sig)):
        sig_bits_body.append(sig[i])
    var sig_bits = _der_wrap_tlv(UInt8(0x03), sig_bits_body)

    var cert_body = List[UInt8](capacity=len(tbs_der) + len(alg_id) + len(sig_bits))
    for i in range(len(tbs_der)):
        cert_body.append(tbs_der[i])
    for i in range(len(alg_id)):
        cert_body.append(alg_id[i])
    for i in range(len(sig_bits)):
        cert_body.append(sig_bits[i])
    return _der_wrap_tlv(UInt8(0x30), cert_body)


def extract_x509_ed25519_pubkey(cert_der: List[UInt8]) -> Tuple[Bool, List[UInt8]]:
    """Extracts the 32-byte Ed25519 public key from an X.509 DER certificate containing SPKI OID `1.3.101.112`."""
    # Exact ASN.1 DER prefix for Ed25519 SubjectPublicKeyInfo:
    # 30 2A 30 05 06 03 2B 65 70 03 21 00 <32B pubkey>
    var n = len(cert_der)
    if n < 44 or cert_der[0] != UInt8(0x30):
        return (False, List[UInt8]())
    for i in range(n - 44 + 1):
        if (
            cert_der[i] == UInt8(0x30)
            and cert_der[i + 1] == UInt8(0x2A)
            and cert_der[i + 2] == UInt8(0x30)
            and cert_der[i + 3] == UInt8(0x05)
            and cert_der[i + 4] == UInt8(0x06)
            and cert_der[i + 5] == UInt8(0x03)
            and cert_der[i + 6] == UInt8(0x2B)
            and cert_der[i + 7] == UInt8(0x65)
            and cert_der[i + 8] == UInt8(0x70)
            and cert_der[i + 9] == UInt8(0x03)
            and cert_der[i + 10] == UInt8(0x21)
            and cert_der[i + 11] == UInt8(0x00)
        ):
            var pub = List[UInt8](capacity=32)
            for b in range(32):
                pub.append(cert_der[i + 12 + b])
            return (True, pub^)
    return (False, List[UInt8]())


def build_x509_p256_cert_der(
    p256_priv: List[UInt8], common_name: String = String("flint.local")
) -> List[UInt8]:
    """Builds a self-signed RFC 5480 / RFC 5758 X.509 v3 DER certificate with NIST P-256
    (`prime256v1`, OID `1.2.840.10045.3.1.7`) SPKI and `ecdsa-with-SHA256` (`1.2.840.10045.4.3.2`) signature."""
    var pub = p256_public_key(p256_priv)
    if len(pub) != P256_PUBLIC_BYTES:
        return List[UInt8]()

    # Signature AlgorithmIdentifier: ecdsa-with-SHA256 (OID 1.2.840.10045.4.3.2 = 06 08 2A 86 48 CE 3D 04 03 02)
    var sig_alg_body = List[UInt8](capacity=10)
    sig_alg_body.append(UInt8(0x06)); sig_alg_body.append(UInt8(0x08))
    sig_alg_body.append(UInt8(0x2A)); sig_alg_body.append(UInt8(0x86))
    sig_alg_body.append(UInt8(0x48)); sig_alg_body.append(UInt8(0xCE))
    sig_alg_body.append(UInt8(0x3D)); sig_alg_body.append(UInt8(0x04))
    sig_alg_body.append(UInt8(0x03)); sig_alg_body.append(UInt8(0x02))
    var sig_alg_id = _der_wrap_tlv(UInt8(0x30), sig_alg_body)

    # SPKI AlgorithmIdentifier: SEQUENCE { OID id-ecPublicKey (1.2.840.10045.2.1), OID prime256v1 (1.2.840.10045.3.1.7) }
    var ec_alg_body = List[UInt8](capacity=19)
    ec_alg_body.append(UInt8(0x06)); ec_alg_body.append(UInt8(0x07))
    ec_alg_body.append(UInt8(0x2A)); ec_alg_body.append(UInt8(0x86))
    ec_alg_body.append(UInt8(0x48)); ec_alg_body.append(UInt8(0xCE))
    ec_alg_body.append(UInt8(0x3D)); ec_alg_body.append(UInt8(0x02))
    ec_alg_body.append(UInt8(0x01))
    ec_alg_body.append(UInt8(0x06)); ec_alg_body.append(UInt8(0x08))
    ec_alg_body.append(UInt8(0x2A)); ec_alg_body.append(UInt8(0x86))
    ec_alg_body.append(UInt8(0x48)); ec_alg_body.append(UInt8(0xCE))
    ec_alg_body.append(UInt8(0x3D)); ec_alg_body.append(UInt8(0x03))
    ec_alg_body.append(UInt8(0x01)); ec_alg_body.append(UInt8(0x07))
    var ec_alg_id = _der_wrap_tlv(UInt8(0x30), ec_alg_body)

    # SubjectPublicKeyInfo: SEQUENCE { ec_alg_id, BIT STRING (0x00 || 65B uncompressed P-256 point) }
    var spki_bits_body = List[UInt8](capacity=1 + P256_PUBLIC_BYTES)
    spki_bits_body.append(UInt8(0x00))
    for i in range(len(pub)):
        spki_bits_body.append(pub[i])
    var spki_bits = _der_wrap_tlv(UInt8(0x03), spki_bits_body)
    var spki_body = List[UInt8](capacity=len(ec_alg_id) + len(spki_bits))
    for i in range(len(ec_alg_id)):
        spki_body.append(ec_alg_id[i])
    for i in range(len(spki_bits)):
        spki_body.append(spki_bits[i])
    var spki = _der_wrap_tlv(UInt8(0x30), spki_body)

    # Name: SEQUENCE { SET { SEQUENCE { OID 2.5.4.3 (CN), UTF8String cn } } }
    var cn_bytes = List[UInt8](capacity=common_name.byte_length())
    for i in range(common_name.byte_length()):
        cn_bytes.append(common_name.as_bytes()[i])
    var cn_utf8 = _der_wrap_tlv(UInt8(0x0C), cn_bytes)
    var atv_body = List[UInt8]()
    atv_body.append(UInt8(0x06)); atv_body.append(UInt8(0x03))
    atv_body.append(UInt8(0x55)); atv_body.append(UInt8(0x04)); atv_body.append(UInt8(0x03))
    for i in range(len(cn_utf8)):
        atv_body.append(cn_utf8[i])
    var rdn = _der_wrap_tlv(UInt8(0x31), _der_wrap_tlv(UInt8(0x30), atv_body))
    var name_der = _der_wrap_tlv(UInt8(0x30), rdn)

    # Validity: UTCTime 20250101000000Z .. 20350101000000Z
    var t0_s = String("250101000000Z")
    var t1_s = String("350101000000Z")
    var t0_b = List[UInt8]()
    var t1_b = List[UInt8]()
    for i in range(t0_s.byte_length()):
        t0_b.append(t0_s.as_bytes()[i])
    for i in range(t1_s.byte_length()):
        t1_b.append(t1_s.as_bytes()[i])
    var val_body = List[UInt8]()
    var t0_der = _der_wrap_tlv(UInt8(0x17), t0_b)
    var t1_der = _der_wrap_tlv(UInt8(0x17), t1_b)
    for i in range(len(t0_der)):
        val_body.append(t0_der[i])
    for i in range(len(t1_der)):
        val_body.append(t1_der[i])
    var validity = _der_wrap_tlv(UInt8(0x30), val_body)

    # TBSCertificate
    var tbs_body = List[UInt8](capacity=220)
    var v3_int = List[UInt8]()
    v3_int.append(UInt8(0x02)); v3_int.append(UInt8(0x01)); v3_int.append(UInt8(0x02))
    var ver_tag = _der_wrap_tlv(UInt8(0xA0), v3_int)
    for i in range(len(ver_tag)):
        tbs_body.append(ver_tag[i])
    tbs_body.append(UInt8(0x02)); tbs_body.append(UInt8(0x01)); tbs_body.append(UInt8(0x02))
    for i in range(len(sig_alg_id)):
        tbs_body.append(sig_alg_id[i])
    for i in range(len(name_der)):
        tbs_body.append(name_der[i])
    for i in range(len(validity)):
        tbs_body.append(validity[i])
    for i in range(len(name_der)):
        tbs_body.append(name_der[i])
    for i in range(len(spki)):
        tbs_body.append(spki[i])
    var tbs_der = _der_wrap_tlv(UInt8(0x30), tbs_body)

    # Sign SHA-256(TBSCertificate) with P-256 ECDSA (RFC 6979 deterministic)
    var sig = p256_ecdsa_sign_der(p256_priv, sha256(tbs_der))
    if len(sig) == 0:
        return List[UInt8]()
    var sig_bits_body = List[UInt8](capacity=1 + len(sig))
    sig_bits_body.append(UInt8(0x00))
    for i in range(len(sig)):
        sig_bits_body.append(sig[i])
    var sig_bits = _der_wrap_tlv(UInt8(0x03), sig_bits_body)

    var cert_body = List[UInt8](capacity=len(tbs_der) + len(sig_alg_id) + len(sig_bits))
    for i in range(len(tbs_der)):
        cert_body.append(tbs_der[i])
    for i in range(len(sig_alg_id)):
        cert_body.append(sig_alg_id[i])
    for i in range(len(sig_bits)):
        cert_body.append(sig_bits[i])
    return _der_wrap_tlv(UInt8(0x30), cert_body)


def extract_x509_p256_pubkey(cert_der: List[UInt8]) -> Tuple[Bool, List[UInt8]]:
    """Extracts and validates the 65-byte uncompressed NIST P-256 (`prime256v1`) public key
    from an X.509 DER certificate's SubjectPublicKeyInfo with strict nested DER bounds."""
    var outer = _der_read_tlv(cert_der, 0)
    if not outer[0] or outer[1] != UInt8(0x30) or outer[4] != len(cert_der):
        return (False, List[UInt8]())
    var tbs = _der_read_tlv(cert_der, outer[2])
    if not tbs[0] or tbs[1] != UInt8(0x30) or tbs[4] > outer[4]:
        return (False, List[UInt8]())
    var cur = tbs[2]
    var tbs_end = tbs[4]
    # Optional [0] EXPLICIT version
    if cur < tbs_end and cert_der[cur] == UInt8(0xA0):
        var ver_tlv = _der_read_tlv(cert_der, cur)
        if not ver_tlv[0] or ver_tlv[4] > tbs_end:
            return (False, List[UInt8]())
        cur = ver_tlv[4]
    # Skip serialNumber, signatureAlg, issuer, validity, subject (5 TLVs)
    for _ in range(5):
        if cur >= tbs_end:
            return (False, List[UInt8]())
        var t = _der_read_tlv(cert_der, cur)
        if not t[0] or t[4] > tbs_end:
            return (False, List[UInt8]())
        cur = t[4]
    if cur >= tbs_end:
        return (False, List[UInt8]())
    # subjectPublicKeyInfo SEQUENCE { AlgorithmIdentifier, BIT STRING }
    var spki = _der_read_tlv(cert_der, cur)
    if not spki[0] or spki[1] != UInt8(0x30) or spki[4] > tbs_end:
        return (False, List[UInt8]())
    var alg = _der_read_tlv(cert_der, spki[2])
    if not alg[0] or alg[1] != UInt8(0x30) or alg[4] > spki[4]:
        return (False, List[UInt8]())
    var oid1 = _der_read_tlv(cert_der, alg[2])
    if (
        not oid1[0]
        or oid1[1] != UInt8(0x06)
        or oid1[3] != 7
        or oid1[4] > alg[4]
    ):
        return (False, List[UInt8]())
    var oid2 = _der_read_tlv(cert_der, oid1[4])
    if (
        not oid2[0]
        or oid2[1] != UInt8(0x06)
        or oid2[3] != 8
        or oid2[4] > alg[4]
    ):
        return (False, List[UInt8]())
    # Verify OID 1.2.840.10045.2.1 (id-ecPublicKey) & OID 1.2.840.10045.3.1.7 (prime256v1)
    if (
        cert_der[oid1[2]] != UInt8(0x2A)
        or cert_der[oid1[2] + 1] != UInt8(0x86)
        or cert_der[oid1[2] + 2] != UInt8(0x48)
        or cert_der[oid1[2] + 3] != UInt8(0xCE)
        or cert_der[oid1[2] + 4] != UInt8(0x3D)
        or cert_der[oid1[2] + 5] != UInt8(0x02)
        or cert_der[oid1[2] + 6] != UInt8(0x01)
        or cert_der[oid2[2]] != UInt8(0x2A)
        or cert_der[oid2[2] + 1] != UInt8(0x86)
        or cert_der[oid2[2] + 2] != UInt8(0x48)
        or cert_der[oid2[2] + 3] != UInt8(0xCE)
        or cert_der[oid2[2] + 4] != UInt8(0x3D)
        or cert_der[oid2[2] + 5] != UInt8(0x03)
        or cert_der[oid2[2] + 6] != UInt8(0x01)
        or cert_der[oid2[2] + 7] != UInt8(0x07)
    ):
        return (False, List[UInt8]())
    if alg[4] >= spki[4]:
        return (False, List[UInt8]())
    var bits = _der_read_tlv(cert_der, alg[4])
    if (
        not bits[0]
        or bits[1] != UInt8(0x03)
        or bits[3] != 1 + P256_PUBLIC_BYTES
        or bits[4] > spki[4]
        or cert_der[bits[2]] != UInt8(0x00)
    ):
        return (False, List[UInt8]())
    var pub = List[UInt8](capacity=P256_PUBLIC_BYTES)
    for i in range(P256_PUBLIC_BYTES):
        pub.append(cert_der[bits[2] + 1 + i])
    if not p256_validate_point(pub):
        return (False, List[UInt8]())
    return (True, pub^)


def _der_read_tlv(data: List[UInt8], off: Int) -> Tuple[Bool, UInt8, Int, Int, Int]:
    """Reads an ASN.1 DER TLV starting at `off`, returning `(ok, tag, val_off, val_len, next_off)`."""
    if off < 0 or off + 2 > len(data):
        return (False, UInt8(0), 0, 0, off)
    var tag = data[off]
    var b1 = Int(data[off + 1])
    var val_off = off + 2
    var val_len = 0
    if (b1 & 0x80) == 0:
        val_len = b1
    else:
        var n_len = b1 & 0x7F
        if n_len <= 0 or n_len > 3 or val_off + n_len > len(data):
            return (False, tag, 0, 0, off)
        for k in range(n_len):
            val_len = (val_len << 8) | Int(data[val_off + k])
        val_off += n_len
    if val_off + val_len > len(data):
        return (False, tag, 0, 0, off)
    return (True, tag, val_off, val_len, val_off + val_len)


def extract_x509_tbs_and_signature(
    cert_der: List[UInt8],
) -> Tuple[Bool, List[UInt8], List[UInt8]]:
    """Parses outer X.509 `SEQUENCE { tbsCertificate, signatureAlgorithm, signatureValue }`."""
    var outer = _der_read_tlv(cert_der, 0)
    if not outer[0] or outer[1] != UInt8(0x30):
        return (False, List[UInt8](), List[UInt8]())
    var tbs = _der_read_tlv(cert_der, outer[2])
    if not tbs[0] or tbs[1] != UInt8(0x30):
        return (False, List[UInt8](), List[UInt8]())
    var alg = _der_read_tlv(cert_der, tbs[4])
    if not alg[0] or alg[1] != UInt8(0x30):
        return (False, List[UInt8](), List[UInt8]())
    var sig = _der_read_tlv(cert_der, alg[4])
    if not sig[0] or sig[1] != UInt8(0x03) or sig[3] < 2:
        return (False, List[UInt8](), List[UInt8]())
    if cert_der[sig[2]] != UInt8(0):
        return (False, List[UInt8](), List[UInt8]())
    var tbs_bytes = List[UInt8](capacity=tbs[4] - outer[2])
    for i in range(outer[2], tbs[4]):
        tbs_bytes.append(cert_der[i])
    var sig_bytes = List[UInt8](capacity=sig[3] - 1)
    for i in range(1, sig[3]):
        sig_bytes.append(cert_der[sig[2] + i])
    return (True, tbs_bytes^, sig_bytes^)


@always_inline
def _ascii_lower_byte(b: UInt8) -> UInt8:
    if b >= UInt8(65) and b <= UInt8(90):
        return b + UInt8(32)
    return b


def _hostname_matches_pattern(pattern: String, host: String) -> Bool:
    """RFC 6125 case-insensitive exact or left-most single-label wildcard (`*.example.com`) hostname check."""
    var pb = pattern.as_bytes()
    var hb = host.as_bytes()
    var pn = len(pb)
    var hn = len(hb)
    if pn == 0 or hn == 0:
        return False
    # Exact match (case-insensitive)
    if pn == hn:
        var eq = True
        for i in range(pn):
            if _ascii_lower_byte(pb[i]) != _ascii_lower_byte(hb[i]):
                eq = False
                break
        if eq:
            return True
    # Single-label wildcard: pattern starts with "*."
    if pn >= 3 and pb[0] == UInt8(ord("*")) and pb[1] == UInt8(ord(".")):
        var suffix_len = pn - 1  # includes leading '.'
        if hn <= suffix_len:
            return False
        var prefix_len = hn - suffix_len
        # Leftmost label cannot contain '.'
        for i in range(prefix_len):
            if hb[i] == UInt8(ord(".")):
                return False
        for i in range(suffix_len):
            if _ascii_lower_byte(pb[1 + i]) != _ascii_lower_byte(hb[prefix_len + i]):
                return False
        return True
    return False


def verify_x509_hostname(cert_der: List[UInt8], expected_host: String) -> Bool:
    """Verifies `expected_host` against X.509 TBSCertificate `[3]` SubjectAltName `dNSName`
    (OID `2.5.29.17`) entries, falling back strictly to the **Subject** RDN CommonName
    (OID `2.5.4.3`) — never matching Issuer RDN — when no SAN DNS entries are present."""
    if expected_host.byte_length() == 0 or len(cert_der) < 16:
        return False
    # Parse outer Certificate SEQUENCE -> TBSCertificate SEQUENCE strictly per RFC 5280
    var outer = _der_read_tlv(cert_der, 0)
    if not outer[0] or outer[1] != UInt8(0x30):
        return False
    var tbs = _der_read_tlv(cert_der, outer[2])
    if not tbs[0] or tbs[1] != UInt8(0x30):
        return False
    var cur = tbs[2]
    var tbs_end = tbs[4]
    # Optional [0] EXPLICIT version
    if cur < tbs_end and cert_der[cur] == UInt8(0xA0):
        var ver_tlv = _der_read_tlv(cert_der, cur)
        if not ver_tlv[0] or ver_tlv[4] > tbs_end:
            return False
        cur = ver_tlv[4]
    # serialNumber (INTEGER)
    var ser_tlv = _der_read_tlv(cert_der, cur)
    if not ser_tlv[0] or ser_tlv[1] != UInt8(0x02) or ser_tlv[4] > tbs_end:
        return False
    cur = ser_tlv[4]
    # signature AlgorithmIdentifier (SEQUENCE)
    var alg_tlv = _der_read_tlv(cert_der, cur)
    if not alg_tlv[0] or alg_tlv[1] != UInt8(0x30) or alg_tlv[4] > tbs_end:
        return False
    cur = alg_tlv[4]
    # issuer (SEQUENCE) — MUST be skipped so Issuer CN never spoofs Subject CN!
    var iss_tlv = _der_read_tlv(cert_der, cur)
    if not iss_tlv[0] or iss_tlv[1] != UInt8(0x30) or iss_tlv[4] > tbs_end:
        return False
    cur = iss_tlv[4]
    # validity (SEQUENCE)
    var val_tlv = _der_read_tlv(cert_der, cur)
    if not val_tlv[0] or val_tlv[1] != UInt8(0x30) or val_tlv[4] > tbs_end:
        return False
    cur = val_tlv[4]
    # subject (SEQUENCE) — scope CN fallback strictly to [subj_start, subj_end)
    var subj_tlv = _der_read_tlv(cert_der, cur)
    if not subj_tlv[0] or subj_tlv[1] != UInt8(0x30) or subj_tlv[4] > tbs_end:
        return False
    var subj_start = subj_tlv[2]
    var subj_end = subj_tlv[4]
    cur = subj_tlv[4]
    # subjectPublicKeyInfo (SEQUENCE)
    var spki_tlv = _der_read_tlv(cert_der, cur)
    if not spki_tlv[0] or spki_tlv[1] != UInt8(0x30) or spki_tlv[4] > tbs_end:
        return False
    cur = spki_tlv[4]

    # 1. Locate optional [3] EXPLICIT extensions (0xA3) and scan SAN OID 2.5.29.17 (`06 03 55 1D 11`)
    var saw_san_dns = False
    while cur < tbs_end:
        var opt_tlv = _der_read_tlv(cert_der, cur)
        if not opt_tlv[0] or opt_tlv[4] > tbs_end:
            break
        if opt_tlv[1] == UInt8(0xA3):
            var ext_seq = _der_read_tlv(cert_der, opt_tlv[2])
            if ext_seq[0] and ext_seq[1] == UInt8(0x30) and ext_seq[4] <= opt_tlv[4]:
                var ecur = ext_seq[2]
                var eend = ext_seq[4]
                while ecur < eend:
                    var ext_item = _der_read_tlv(cert_der, ecur)
                    if not ext_item[0] or ext_item[1] != UInt8(0x30) or ext_item[4] > eend:
                        break
                    var oid_tlv = _der_read_tlv(cert_der, ext_item[2])
                    if (
                        oid_tlv[0]
                        and oid_tlv[1] == UInt8(0x06)
                        and oid_tlv[3] == 3
                        and cert_der[oid_tlv[2]] == UInt8(0x55)
                        and cert_der[oid_tlv[2] + 1] == UInt8(0x1D)
                        and cert_der[oid_tlv[2] + 2] == UInt8(0x11)
                    ):
                        var p = oid_tlv[4]
                        if p < ext_item[4] and cert_der[p] == UInt8(0x01):
                            var btlv = _der_read_tlv(cert_der, p)
                            if btlv[0] and btlv[4] <= ext_item[4]:
                                p = btlv[4]
                        var oct = _der_read_tlv(cert_der, p)
                        if oct[0] and oct[1] == UInt8(0x04) and oct[4] <= ext_item[4]:
                            var seq = _der_read_tlv(cert_der, oct[2])
                            if seq[0] and seq[1] == UInt8(0x30) and seq[4] <= oct[4]:
                                var scur = seq[2]
                                var send = seq[4]
                                while scur < send:
                                    var item = _der_read_tlv(cert_der, scur)
                                    if not item[0] or item[4] > send:
                                        break
                                    if item[1] == UInt8(0x82):  # dNSName
                                        saw_san_dns = True
                                        var db = List[UInt8](capacity=item[3])
                                        for k in range(item[3]):
                                            db.append(cert_der[item[2] + k])
                                        if _hostname_matches_pattern(String(unsafe_from_utf8=db), expected_host):
                                            return True
                                    scur = item[4]
                    ecur = ext_item[4]
        cur = opt_tlv[4]

    if saw_san_dns:
        return False

    # 2. Fallback strictly to Subject RDN CommonName (OID 2.5.4.3 = `06 03 55 04 03`)
    var rcur = subj_start
    while rcur < subj_end:
        var rdn_set = _der_read_tlv(cert_der, rcur)
        if not rdn_set[0] or rdn_set[1] != UInt8(0x31) or rdn_set[4] > subj_end:
            break
        var acur = rdn_set[2]
        var aend = rdn_set[4]
        while acur < aend:
            var atv = _der_read_tlv(cert_der, acur)
            if not atv[0] or atv[1] != UInt8(0x30) or atv[4] > aend:
                break
            var aoid = _der_read_tlv(cert_der, atv[2])
            if (
                aoid[0]
                and aoid[1] == UInt8(0x06)
                and aoid[3] == 3
                and cert_der[aoid[2]] == UInt8(0x55)
                and cert_der[aoid[2] + 1] == UInt8(0x04)
                and cert_der[aoid[2] + 2] == UInt8(0x03)
            ):
                var val = _der_read_tlv(cert_der, aoid[4])
                if (
                    val[0]
                    and val[4] <= atv[4]
                    and (val[1] == UInt8(0x0C) or val[1] == UInt8(0x13) or val[1] == UInt8(0x16))
                ):
                    var cb = List[UInt8](capacity=val[3])
                    for k in range(val[3]):
                        cb.append(cert_der[val[2] + k])
                    if _hostname_matches_pattern(String(unsafe_from_utf8=cb), expected_host):
                        return True
            acur = atv[4]
        rcur = rdn_set[4]
    return False


def _tls_normalize_fp_hex(fp: String) -> String:
    """Normalizes an SDP SHA-256 fingerprint string (`sha-256 AA:BB:...` -> `AA:BB:...` uppercase)."""
    var b = fp.as_bytes()
    var start = 0
    var n = len(b)
    # Strip leading whitespace
    while start < n and (b[start] == UInt8(32) or b[start] == UInt8(9)):
        start += 1
    # Strip optional "sha-256 " prefix (case-insensitive)
    if n - start >= 8:
        var pfx = String("sha-256 ").as_bytes()
        var match_pfx = True
        for k in range(8):
            if _ascii_lower_byte(b[start + k]) != pfx[k]:
                match_pfx = False
                break
        if match_pfx:
            start += 8
    while start < n and (b[start] == UInt8(32) or b[start] == UInt8(9)):
        start += 1
    var end = n
    while end > start and (b[end - 1] == UInt8(32) or b[end - 1] == UInt8(10) or b[end - 1] == UInt8(13)):
        end -= 1
    var out = List[UInt8](capacity=max(0, end - start))
    for i in range(start, end):
        var c = b[i]
        if c >= UInt8(97) and c <= UInt8(122):
            c -= UInt8(32)
        out.append(c)
    return String(unsafe_from_utf8=out)


def sha256_cert_fingerprint_hex(cert_der: List[UInt8]) -> String:
    """Computes RFC 8122 uppercase colon-separated SHA-256 fingerprint (`XX:XX:...`) of `cert_der`."""
    var digest = sha256(cert_der)
    var out = String("")
    for i in range(len(digest)):
        if i > 0:
            out += ":"
        out += _hex_upper_byte(digest[i])
    return out


def _tls13_cert_verify_input(transcript: List[UInt8]) -> List[UInt8]:
    """RFC 8446 Section 4.4.3 server CertificateVerify signed message."""
    var ctx_s = String("TLS 1.3, server CertificateVerify")
    var th = sha256(transcript)
    var out = List[UInt8](capacity=64 + ctx_s.byte_length() + 1 + 32)
    for _ in range(64):
        out.append(UInt8(0x20))
    for i in range(ctx_s.byte_length()):
        out.append(ctx_s.as_bytes()[i])
    out.append(UInt8(0x00))
    for i in range(len(th)):
        out.append(th[i])
    return out^


def _zeroize_array[N: Int](mut arr: Array[UInt8, N]):
    """Overwrites a fixed-size secret byte array in-place using atomic stores immune to DSE."""
    var base = Int(Pointer(to=arr))
    for i in range(N):
        var p = Pointer[Atomic[UInt8], MutAnyOrigin](unsafe_from_address=base + i)
        p[unsafe_offset=0].store(UInt8(0))
    _ = arr[0]


struct Tls13Session(Movable):
    """Pure-Mojo RFC 8446 TLS 1.3 session (`TLS_CHACHA20_POLY1305_SHA256` + X25519 + X.509 Ed25519 + HKDF-SHA256)."""
    var is_server: Bool
    var state: Int
    var handshake_complete: Bool
    var ephemeral_priv: List[UInt8]
    var ephemeral_pub: List[UInt8]
    var peer_pub: List[UInt8]
    var ed25519_seed: List[UInt8]
    var cert_der: List[UInt8]
    var peer_cert_der: List[UInt8]
    var peer_ed25519_pub: List[UInt8]
    var expected_peer_pubkey: List[UInt8]
    var trusted_ca_pubkeys: List[List[UInt8]]
    var expected_hostname: String
    var allow_self_signed: Bool
    var cert_verified: Bool
    var encrypted_extensions_received: Bool
    var dtls_cipher_suite: UInt16
    var aes_tx_key: Array[UInt8, 16]
    var aes_rx_key: Array[UInt8, 16]
    var aes_tx_salt: Array[UInt8, 4]
    var aes_rx_salt: Array[UInt8, 4]
    var transcript: List[UInt8]
    var hs_secret: List[UInt8]
    var c_hs_traffic: List[UInt8]
    var s_hs_traffic: List[UInt8]
    var hs_tx_key: AeadKey
    var hs_rx_key: AeadKey
    var hs_tx_iv: Array[UInt8, 12]
    var hs_rx_iv: Array[UInt8, 12]
    var hs_tx_seq: UInt64
    var hs_rx_seq: UInt64
    var tx_key: AeadKey
    var rx_key: AeadKey
    var tx_iv: Array[UInt8, 12]
    var rx_iv: Array[UInt8, 12]
    var tx_seq: UInt64
    var rx_seq: UInt64
    var server_finished_mac: List[UInt8]
    var client_finished_mac: List[UInt8]
    var client_finished_verified: Bool
    var records_wrapped: Int
    var records_unwrapped: Int

    def __init__(out self, is_server: Bool = False, allow_self_signed: Bool = False):
        self.is_server = is_server
        self.state = TLS_STATE_INIT
        self.handshake_complete = False
        self.ephemeral_priv = List[UInt8]()
        self.ephemeral_pub = List[UInt8]()
        self.peer_pub = List[UInt8]()
        self.ed25519_seed = List[UInt8]()
        self.cert_der = List[UInt8]()
        self.peer_cert_der = List[UInt8]()
        self.peer_ed25519_pub = List[UInt8]()
        self.expected_peer_pubkey = List[UInt8]()
        self.trusted_ca_pubkeys = List[List[UInt8]]()
        self.expected_hostname = String()
        self.allow_self_signed = allow_self_signed
        self.cert_verified = False
        self.encrypted_extensions_received = False
        self.dtls_cipher_suite = DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256
        self.aes_tx_key = Array[UInt8, 16](fill=UInt8(0))
        self.aes_rx_key = Array[UInt8, 16](fill=UInt8(0))
        self.aes_tx_salt = Array[UInt8, 4](fill=UInt8(0))
        self.aes_rx_salt = Array[UInt8, 4](fill=UInt8(0))
        self.transcript = List[UInt8]()
        self.hs_secret = List[UInt8]()
        self.c_hs_traffic = List[UInt8]()
        self.s_hs_traffic = List[UInt8]()
        self.hs_tx_key = AeadKey()
        self.hs_rx_key = AeadKey()
        self.hs_tx_iv = Array[UInt8, 12](fill=UInt8(0))
        self.hs_rx_iv = Array[UInt8, 12](fill=UInt8(0))
        self.hs_tx_seq = 0
        self.hs_rx_seq = 0
        self.tx_key = AeadKey()
        self.rx_key = AeadKey()
        self.tx_iv = Array[UInt8, 12](fill=UInt8(0))
        self.rx_iv = Array[UInt8, 12](fill=UInt8(0))
        self.tx_seq = 0
        self.rx_seq = 0
        self.server_finished_mac = List[UInt8]()
        self.client_finished_mac = List[UInt8]()
        self.client_finished_verified = False
        self.records_wrapped = 0
        self.records_unwrapped = 0

    def zeroize_secrets(mut self):
        """Wipes all TLS 1.3 / DTLS 1.2 private keys, traffic secrets, AEAD keys, IVs, and salts."""
        zeroize_bytes(self.ephemeral_priv)
        zeroize_bytes(self.ed25519_seed)
        zeroize_bytes(self.hs_secret)
        zeroize_bytes(self.c_hs_traffic)
        zeroize_bytes(self.s_hs_traffic)
        zeroize_bytes(self.server_finished_mac)
        zeroize_bytes(self.client_finished_mac)
        zeroize_key(self.hs_tx_key)
        zeroize_key(self.hs_rx_key)
        zeroize_key(self.tx_key)
        zeroize_key(self.rx_key)
        _zeroize_array(self.aes_tx_key)
        _zeroize_array(self.aes_rx_key)
        _zeroize_array(self.aes_tx_salt)
        _zeroize_array(self.aes_rx_salt)
        _zeroize_array(self.hs_tx_iv)
        _zeroize_array(self.hs_rx_iv)
        _zeroize_array(self.tx_iv)
        _zeroize_array(self.rx_iv)

    def __deinit__(deinit self):
        zeroize_bytes(self.ephemeral_priv)
        zeroize_bytes(self.ed25519_seed)
        zeroize_bytes(self.hs_secret)
        zeroize_bytes(self.c_hs_traffic)
        zeroize_bytes(self.s_hs_traffic)
        zeroize_bytes(self.server_finished_mac)
        zeroize_bytes(self.client_finished_mac)
        zeroize_key(self.hs_tx_key)
        zeroize_key(self.hs_rx_key)
        zeroize_key(self.tx_key)
        zeroize_key(self.rx_key)
        _zeroize_array(self.aes_tx_key)
        _zeroize_array(self.aes_rx_key)
        _zeroize_array(self.aes_tx_salt)
        _zeroize_array(self.aes_rx_salt)
        _zeroize_array(self.hs_tx_iv)
        _zeroize_array(self.hs_rx_iv)
        _zeroize_array(self.tx_iv)
        _zeroize_array(self.rx_iv)

    def set_expected_peer_pubkey(mut self, pubkey: List[UInt8]) -> Bool:
        """Pins the expected 32-byte Ed25519 peer public key (prevents MitM on TLS 1.3)."""
        if len(pubkey) != 32:
            return False
        self.expected_peer_pubkey = pubkey.copy()
        return True

    def add_trusted_ca_pubkey(mut self, ca_pubkey: List[UInt8]) -> Bool:
        """Adds a trusted 32-byte Ed25519 CA public key used to verify server certificates."""
        if len(ca_pubkey) != 32:
            return False
        self.trusted_ca_pubkeys.append(ca_pubkey.copy())
        return True

    def set_expected_hostname(mut self, hostname: String):
        """Sets the expected hostname checked against X.509 SAN dNSName / Subject CN."""
        self.expected_hostname = hostname

    def set_server_identity(
        mut self, ed25519_seed: List[UInt8], common_name: String = String("flint.local")
    ) -> Bool:
        """Configures server Ed25519 private seed and generates its X.509 DER certificate."""
        if len(ed25519_seed) != ED25519_SEED_BYTES:
            return False
        self.ed25519_seed = ed25519_seed.copy()
        self.cert_der = build_x509_ed25519_cert_der(self.ed25519_seed, common_name)
        return len(self.cert_der) > 44

    def _ensure_server_cert(mut self) -> Bool:
        if len(self.ed25519_seed) == ED25519_SEED_BYTES and len(self.cert_der) > 44:
            return True
        if len(self.ed25519_seed) != ED25519_SEED_BYTES:
            if not fill_secure_random(self.ed25519_seed, ED25519_SEED_BYTES):
                return False
        self.cert_der = build_x509_ed25519_cert_der(self.ed25519_seed)
        return len(self.cert_der) > 44

    def _ensure_ephemeral(mut self) -> Bool:
        if len(self.ephemeral_priv) == 32:
            return True
        if not fill_secure_random(self.ephemeral_priv, 32):
            return False
        self.ephemeral_pub = x25519_public_key(self.ephemeral_priv)
        return not is_all_zero(self.ephemeral_pub)

    def _derive_handshake_keys(mut self, shared: List[UInt8]):
        var zeros = List[UInt8](length=32, fill=UInt8(0))
        var early = hkdf_extract(zeros, zeros)
        var derived = _tls13_derive_secret(early, String("derived"), List[UInt8]())
        self.hs_secret = hkdf_extract(derived, shared)
        var c_hs = _tls13_derive_secret(self.hs_secret, String("c hs traffic"), self.transcript)
        self.c_hs_traffic = c_hs.copy()
        self.s_hs_traffic = _tls13_derive_secret(self.hs_secret, String("s hs traffic"), self.transcript)

        var c_k = AeadKey.from_bytes(_tls13_hkdf_expand_label(c_hs, String("key"), List[UInt8](), 32))
        var s_k = AeadKey.from_bytes(_tls13_hkdf_expand_label(self.s_hs_traffic, String("key"), List[UInt8](), 32))
        var c_iv_b = _tls13_hkdf_expand_label(c_hs, String("iv"), List[UInt8](), 12)
        var s_iv_b = _tls13_hkdf_expand_label(self.s_hs_traffic, String("iv"), List[UInt8](), 12)
        if self.is_server:
            self.hs_tx_key = s_k
            self.hs_rx_key = c_k
            for i in range(12):
                self.hs_tx_iv[i] = s_iv_b[i]
                self.hs_rx_iv[i] = c_iv_b[i]
        else:
            self.hs_tx_key = c_k
            self.hs_rx_key = s_k
            for i in range(12):
                self.hs_tx_iv[i] = c_iv_b[i]
                self.hs_rx_iv[i] = s_iv_b[i]
        self.hs_tx_seq = 0
        self.hs_rx_seq = 0

    def _compute_server_finished_mac(self) -> List[UInt8]:
        var fin_key = _tls13_hkdf_expand_label(self.s_hs_traffic, String("finished"), List[UInt8](), 32)
        return hmac_sha256(fin_key, sha256(self.transcript))

    def _compute_client_finished_mac(self) -> List[UInt8]:
        var fin_key = _tls13_hkdf_expand_label(self.c_hs_traffic, String("finished"), List[UInt8](), 32)
        return hmac_sha256(fin_key, sha256(self.transcript))

    def _derive_application_keys(mut self):
        var zeros = List[UInt8](length=32, fill=UInt8(0))
        var d2 = _tls13_derive_secret(self.hs_secret, String("derived"), List[UInt8]())
        var master = hkdf_extract(d2, zeros)
        var c_app = _tls13_derive_secret(master, String("c ap traffic"), self.transcript)
        var s_app = _tls13_derive_secret(master, String("s ap traffic"), self.transcript)

        var c_k = AeadKey.from_bytes(_tls13_hkdf_expand_label(c_app, String("key"), List[UInt8](), 32))
        var s_k = AeadKey.from_bytes(_tls13_hkdf_expand_label(s_app, String("key"), List[UInt8](), 32))
        var c_iv_b = _tls13_hkdf_expand_label(c_app, String("iv"), List[UInt8](), 12)
        var s_iv_b = _tls13_hkdf_expand_label(s_app, String("iv"), List[UInt8](), 12)

        if self.is_server:
            self.tx_key = s_k
            self.rx_key = c_k
            for i in range(12):
                self.tx_iv[i] = s_iv_b[i]
                self.rx_iv[i] = c_iv_b[i]
        else:
            self.tx_key = c_k
            self.rx_key = s_k
            for i in range(12):
                self.tx_iv[i] = c_iv_b[i]
                self.rx_iv[i] = s_iv_b[i]
        self.tx_seq = 0
        self.rx_seq = 0


def _tls13_wrap_with_key(
    key: AeadKey,
    iv: Array[UInt8, 12],
    mut seq: UInt64,
    content_type: UInt8,
    plaintext: List[UInt8],
) -> List[UInt8]:
    var inner = List[UInt8](capacity=len(plaintext) + 1)
    for i in range(len(plaintext)):
        inner.append(plaintext[i])
    inner.append(content_type)
    var ct_len = len(inner) + AEAD_TAG_BYTES
    var out = List[UInt8](capacity=5 + ct_len)
    out.append(TLS_CONTENT_APPLICATION_DATA)
    _tls_put_u16_be(out, TLS_VERSION_1_2)
    _tls_put_u16_be(out, UInt16(ct_len))
    var nonce = _tls13_compute_nonce(iv, seq)
    seq += 1
    aead_seal_raw(
        key,
        nonce[0],
        nonce[1],
        nonce[2],
        Int(out.unsafe_ptr()),
        5,
        Int(inner.unsafe_ptr()),
        len(inner),
        out,
    )
    _ = len(inner)
    return out^


def _tls13_unwrap_with_key(
    key: AeadKey,
    iv: Array[UInt8, 12],
    mut seq: UInt64,
    record: List[UInt8],
    offset: Int = 0,
) -> Tuple[Bool, UInt8, List[UInt8], Int]:
    if offset + 5 + 1 + AEAD_TAG_BYTES > len(record) or record[offset] != TLS_CONTENT_APPLICATION_DATA:
        return (False, UInt8(0), List[UInt8](), offset)
    var rec_len = Int(_tls_get_u16_be(record, offset + 3))
    if offset + 5 + rec_len > len(record) or rec_len < 1 + AEAD_TAG_BYTES:
        return (False, UInt8(0), List[UInt8](), offset)
    var ct_len = rec_len - AEAD_TAG_BYTES
    var nonce = _tls13_compute_nonce(iv, seq)
    var base = Int(record.unsafe_ptr()) + offset
    var inner = List[UInt8](capacity=ct_len)
    var ok = aead_open_raw(
        key,
        nonce[0],
        nonce[1],
        nonce[2],
        base,
        5,
        base + 5,
        ct_len,
        base + 5 + ct_len,
        inner,
    )
    _ = len(record)
    if not ok or len(inner) == 0:
        return (False, UInt8(0), List[UInt8](), offset)
    seq += 1
    var last = len(inner) - 1
    while last > 0 and inner[last] == 0:
        last -= 1
    var ctype = inner[last]
    var pt = List[UInt8](capacity=last)
    for i in range(last):
        pt.append(inner[i])
    return (True, ctype, pt^, offset + 5 + rec_len)


def tls13_build_client_hello(
    mut sess: Tls13Session, sni_host: String = String("localhost")
) -> List[UInt8]:
    """Builds an RFC 8446 TLS 1.3 ClientHello record advertising `TLS_CHACHA20_POLY1305_SHA256`, X25519 & Ed25519."""
    _ = sess._ensure_ephemeral()
    if sess.expected_hostname.byte_length() == 0 and sni_host.byte_length() > 0:
        sess.expected_hostname = sni_host
    var rnd = List[UInt8]()
    _ = fill_secure_random(rnd, 32)

    # Extensions: supported_versions(0x002B), signature_algorithms(0x000D), key_share(0x0033), server_name(0x0000)
    var exts = List[UInt8](capacity=144)
    # supported_versions = [0x0304]
    _tls_put_u16_be(exts, UInt16(0x002B))
    _tls_put_u16_be(exts, UInt16(3))
    exts.append(UInt8(2))
    _tls_put_u16_be(exts, TLS_VERSION_1_3)
    # signature_algorithms = [ed25519 (0x0807)]
    _tls_put_u16_be(exts, UInt16(0x000D))
    _tls_put_u16_be(exts, UInt16(4))
    _tls_put_u16_be(exts, UInt16(2))
    _tls_put_u16_be(exts, TLS_SIG_ED25519)
    # key_share: X25519 (0x001D, 32 bytes)
    _tls_put_u16_be(exts, UInt16(0x0033))
    _tls_put_u16_be(exts, UInt16(38))
    _tls_put_u16_be(exts, UInt16(36))
    _tls_put_u16_be(exts, TLS_GROUP_X25519)
    _tls_put_u16_be(exts, UInt16(32))
    for i in range(32):
        exts.append(sess.ephemeral_pub[i])
    # server_name (SNI)
    if sni_host.byte_length() > 0:
        var hlen = sni_host.byte_length()
        _tls_put_u16_be(exts, UInt16(0x0000))
        _tls_put_u16_be(exts, UInt16(hlen + 5))
        _tls_put_u16_be(exts, UInt16(hlen + 3))
        exts.append(UInt8(0))  # host_name
        _tls_put_u16_be(exts, UInt16(hlen))
        for i in range(hlen):
            exts.append(sni_host.as_bytes()[i])

    # Handshake body
    var body = List[UInt8](capacity=64 + len(exts))
    _tls_put_u16_be(body, TLS_VERSION_1_2)  # legacy_version
    for i in range(32):
        body.append(rnd[i] if i < len(rnd) else UInt8(0))
    body.append(UInt8(0))  # legacy_session_id len = 0
    _tls_put_u16_be(body, UInt16(2))  # cipher_suites len
    _tls_put_u16_be(body, TLS_CIPHER_CHACHA20_POLY1305_SHA256)
    body.append(UInt8(1))  # compression_methods len
    body.append(UInt8(0))  # null compression
    _tls_put_u16_be(body, UInt16(len(exts)))
    for i in range(len(exts)):
        body.append(exts[i])

    var hs_msg = List[UInt8](capacity=4 + len(body))
    hs_msg.append(TLS_HS_CLIENT_HELLO)
    _tls_put_u24_be(hs_msg, len(body))
    for i in range(len(body)):
        hs_msg.append(body[i])

    sess.transcript = hs_msg.copy()
    sess.state = TLS_STATE_CLIENT_HELLO_SENT

    var rec = List[UInt8](capacity=5 + len(hs_msg))
    rec.append(TLS_CONTENT_HANDSHAKE)
    _tls_put_u16_be(rec, UInt16(0x0301))
    _tls_put_u16_be(rec, UInt16(len(hs_msg)))
    for i in range(len(hs_msg)):
        rec.append(hs_msg[i])
    return rec^


def _tls13_extract_key_share(hs_body: List[UInt8], ext_off: Int, is_client: Bool) -> Tuple[Bool, List[UInt8]]:
    if ext_off + 2 > len(hs_body):
        return (False, List[UInt8]())
    var ext_len = Int(_tls_get_u16_be(hs_body, ext_off))
    var cur = ext_off + 2
    var end = min(len(hs_body), cur + ext_len)
    while cur + 4 <= end:
        var etype = _tls_get_u16_be(hs_body, cur)
        var elen = Int(_tls_get_u16_be(hs_body, cur + 2))
        var val = cur + 4
        if val + elen > end:
            break
        if etype == UInt16(0x0033):
            var p = val + (2 if is_client else 0)
            if p + 36 <= val + elen:
                var grp = _tls_get_u16_be(hs_body, p)
                var klen = Int(_tls_get_u16_be(hs_body, p + 2))
                if grp == TLS_GROUP_X25519 and klen == 32 and p + 4 + 32 <= val + elen:
                    var pub = List[UInt8](capacity=32)
                    for i in range(32):
                        pub.append(hs_body[p + 4 + i])
                    return (True, pub^)
        cur = val + elen
    return (False, List[UInt8]())


def tls13_build_server_hello(
    mut sess: Tls13Session, client_hello_record: List[UInt8]
) -> Tuple[Bool, List[UInt8]]:
    """Server side: parses ClientHello X25519 key_share, emits ServerHello + AEAD-encrypted
    `EncryptedExtensions` + X.509 `Certificate` + Ed25519 `CertificateVerify` + `Finished`."""
    if len(client_hello_record) < 9 or client_hello_record[0] != TLS_CONTENT_HANDSHAKE:
        return (False, List[UInt8]())
    var rec_len = Int(_tls_get_u16_be(client_hello_record, 3))
    if 5 + rec_len > len(client_hello_record) or rec_len < 42:
        return (False, List[UInt8]())
    if client_hello_record[5] != TLS_HS_CLIENT_HELLO:
        return (False, List[UInt8]())
    var ch_msg = List[UInt8](capacity=rec_len)
    for i in range(rec_len):
        ch_msg.append(client_hello_record[5 + i])

    # Parse ClientHello body starting at ch_msg[4]
    var sid_len = Int(ch_msg[4 + 34])
    var cs_off = 4 + 35 + sid_len
    if cs_off + 2 > len(ch_msg):
        return (False, List[UInt8]())
    var cs_len = Int(_tls_get_u16_be(ch_msg, cs_off))
    var comp_off = cs_off + 2 + cs_len
    if comp_off + 1 > len(ch_msg):
        return (False, List[UInt8]())
    var comp_len = Int(ch_msg[comp_off])
    var ext_off = comp_off + 1 + comp_len
    var ks = _tls13_extract_key_share(ch_msg, ext_off, is_client=True)
    if not ks[0]:
        return (False, List[UInt8]())

    sess.is_server = True
    sess.peer_pub = ks[1].copy()
    if not sess._ensure_ephemeral() or not sess._ensure_server_cert():
        return (False, List[UInt8]())

    var rnd = List[UInt8]()
    _ = fill_secure_random(rnd, 32)
    var exts = List[UInt8](capacity=64)
    _tls_put_u16_be(exts, UInt16(0x002B))
    _tls_put_u16_be(exts, UInt16(2))
    _tls_put_u16_be(exts, TLS_VERSION_1_3)
    _tls_put_u16_be(exts, UInt16(0x0033))
    _tls_put_u16_be(exts, UInt16(36))
    _tls_put_u16_be(exts, TLS_GROUP_X25519)
    _tls_put_u16_be(exts, UInt16(32))
    for i in range(32):
        exts.append(sess.ephemeral_pub[i])

    var body = List[UInt8](capacity=44 + len(exts))
    _tls_put_u16_be(body, TLS_VERSION_1_2)
    for i in range(32):
        body.append(rnd[i] if i < len(rnd) else UInt8(0))
    body.append(UInt8(0))  # legacy_session_id_echo len = 0
    _tls_put_u16_be(body, TLS_CIPHER_CHACHA20_POLY1305_SHA256)
    body.append(UInt8(0))  # legacy_compression_method
    _tls_put_u16_be(body, UInt16(len(exts)))
    for i in range(len(exts)):
        body.append(exts[i])

    var sh_msg = List[UInt8](capacity=4 + len(body))
    sh_msg.append(TLS_HS_SERVER_HELLO)
    _tls_put_u24_be(sh_msg, len(body))
    for i in range(len(body)):
        sh_msg.append(body[i])

    sess.transcript = ch_msg.copy()
    for i in range(len(sh_msg)):
        sess.transcript.append(sh_msg[i])

    var shared = x25519(sess.ephemeral_priv, sess.peer_pub)
    if is_all_zero(shared):
        return (False, List[UInt8]())
    sess._derive_handshake_keys(shared)

    # 1. EncryptedExtensions (type 8, empty extension list 00 00)
    var ee_msg = List[UInt8](capacity=6)
    ee_msg.append(TLS_HS_ENCRYPTED_EXTENSIONS)
    _tls_put_u24_be(ee_msg, 2)
    _tls_put_u16_be(ee_msg, UInt16(0))
    for i in range(len(ee_msg)):
        sess.transcript.append(ee_msg[i])

    # 2. Certificate (type 11): context_len(1)=0, cert_list_len(3), cert_len(3), cert_der, cert_exts_len(2)=0
    var cert_entry_len = 3 + len(sess.cert_der) + 2
    var cert_body_len = 1 + 3 + cert_entry_len
    var cert_msg = List[UInt8](capacity=4 + cert_body_len)
    cert_msg.append(TLS_HS_CERTIFICATE)
    _tls_put_u24_be(cert_msg, cert_body_len)
    cert_msg.append(UInt8(0))  # certificate_request_context len = 0
    _tls_put_u24_be(cert_msg, cert_entry_len)
    _tls_put_u24_be(cert_msg, len(sess.cert_der))
    for i in range(len(sess.cert_der)):
        cert_msg.append(sess.cert_der[i])
    _tls_put_u16_be(cert_msg, UInt16(0))  # entry extensions len = 0
    for i in range(len(cert_msg)):
        sess.transcript.append(cert_msg[i])

    # 3. CertificateVerify (type 15): sig_alg=Ed25519(0x0807), sig_len=64, ed25519_sign(transcript_ctx)
    var cv_input = _tls13_cert_verify_input(sess.transcript)
    var cv_sig = ed25519_sign(sess.ed25519_seed, cv_input)
    var cv_msg = List[UInt8](capacity=4 + 2 + 2 + len(cv_sig))
    cv_msg.append(TLS_HS_CERTIFICATE_VERIFY)
    _tls_put_u24_be(cv_msg, 4 + len(cv_sig))
    _tls_put_u16_be(cv_msg, TLS_SIG_ED25519)
    _tls_put_u16_be(cv_msg, UInt16(len(cv_sig)))
    for i in range(len(cv_sig)):
        cv_msg.append(cv_sig[i])
    for i in range(len(cv_msg)):
        sess.transcript.append(cv_msg[i])

    # 4. Finished (type 20): HMAC-SHA256 over full transcript (CH || SH || EE || Cert || CV)
    sess.server_finished_mac = sess._compute_server_finished_mac()
    var fin_msg = List[UInt8](capacity=36)
    fin_msg.append(TLS_HS_FINISHED)
    _tls_put_u24_be(fin_msg, 32)
    for i in range(32):
        fin_msg.append(sess.server_finished_mac[i])
    for i in range(len(fin_msg)):
        sess.transcript.append(fin_msg[i])

    # Derive application traffic keys from full server flight transcript.
    # RFC 8446 fail-closed: server does NOT mark handshake established until client `Finished` MAC is verified!
    sess._derive_application_keys()
    sess.state = TLS_STATE_SERVER_HELLO_SENT
    sess.handshake_complete = False

    # Coalesce encrypted handshake messages inside one TLSCiphertext record under s_hs_traffic
    var hs_flight = List[UInt8](
        capacity=len(ee_msg) + len(cert_msg) + len(cv_msg) + len(fin_msg)
    )
    for i in range(len(ee_msg)):
        hs_flight.append(ee_msg[i])
    for i in range(len(cert_msg)):
        hs_flight.append(cert_msg[i])
    for i in range(len(cv_msg)):
        hs_flight.append(cv_msg[i])
    for i in range(len(fin_msg)):
        hs_flight.append(fin_msg[i])
    var enc_hs_rec = _tls13_wrap_with_key(
        sess.hs_tx_key,
        sess.hs_tx_iv,
        sess.hs_tx_seq,
        TLS_CONTENT_HANDSHAKE,
        hs_flight,
    )

    var out = List[UInt8](capacity=5 + len(sh_msg) + len(enc_hs_rec))
    out.append(TLS_CONTENT_HANDSHAKE)
    _tls_put_u16_be(out, TLS_VERSION_1_2)
    _tls_put_u16_be(out, UInt16(len(sh_msg)))
    for i in range(len(sh_msg)):
        out.append(sh_msg[i])
    for i in range(len(enc_hs_rec)):
        out.append(enc_hs_rec[i])
    return (True, out^)


def tls13_process_server_hello(
    mut sess: Tls13Session, server_flight: List[UInt8]
) -> Bool:
    """Client side: parses ServerHello, decrypts & verifies EncryptedExtensions, X.509 Ed25519
    Certificate, CertificateVerify signature, and Finished MAC, then derives application traffic keys."""
    if len(server_flight) < 9 or server_flight[0] != TLS_CONTENT_HANDSHAKE:
        return False
    var sh_rec_len = Int(_tls_get_u16_be(server_flight, 3))
    if 5 + sh_rec_len > len(server_flight) or sh_rec_len < 42:
        return False
    if server_flight[5] != TLS_HS_SERVER_HELLO:
        return False
    var sh_msg = List[UInt8](capacity=sh_rec_len)
    for i in range(sh_rec_len):
        sh_msg.append(server_flight[5 + i])

    var sid_len = Int(sh_msg[4 + 34])
    var ext_off = 4 + 35 + sid_len + 3  # cipher(2) + comp(1)
    var ks = _tls13_extract_key_share(sh_msg, ext_off, is_client=False)
    if not ks[0]:
        return False

    sess.peer_pub = ks[1].copy()
    for i in range(len(sh_msg)):
        sess.transcript.append(sh_msg[i])
    var shared = x25519(sess.ephemeral_priv, sess.peer_pub)
    if is_all_zero(shared):
        return False
    sess._derive_handshake_keys(shared)

    var off = 5 + sh_rec_len
    if off >= len(server_flight):
        return False
    var unw = _tls13_unwrap_with_key(
        sess.hs_rx_key, sess.hs_rx_iv, sess.hs_rx_seq, server_flight, off
    )
    if not unw[0] or unw[1] != TLS_CONTENT_HANDSHAKE:
        return False
    ref hs_bytes = unw[2]

    var cur = 0
    var saw_ee = False
    var saw_cert = False
    var saw_cv = False
    var saw_fin = False
    while cur + 4 <= len(hs_bytes):
        var htype = hs_bytes[cur]
        var hlen = _tls_get_u24_be(hs_bytes, cur + 1)
        if cur + 4 + hlen > len(hs_bytes):
            return False
        var msg_end = cur + 4 + hlen

        if htype == TLS_HS_ENCRYPTED_EXTENSIONS:
            saw_ee = True
            sess.encrypted_extensions_received = True
            for i in range(cur, msg_end):
                sess.transcript.append(hs_bytes[i])
        elif htype == TLS_HS_CERTIFICATE:
            # Parse certificate_request_context(1) + cert_list_len(3) + cert_len(3) + cert_der
            var p = cur + 4
            if p + 1 > msg_end:
                return False
            var ctx_len = Int(hs_bytes[p])
            p += 1 + ctx_len
            if p + 6 > msg_end:
                return False
            var list_len = _tls_get_u24_be(hs_bytes, p)
            p += 3
            if p + list_len > msg_end or list_len < 5:
                return False
            var cert_len = _tls_get_u24_be(hs_bytes, p)
            p += 3
            if p + cert_len > msg_end:
                return False
            var cder = List[UInt8](capacity=cert_len)
            for i in range(cert_len):
                cder.append(hs_bytes[p + i])
            var ext_pub = extract_x509_ed25519_pubkey(cder)
            if not ext_pub[0]:
                return False
            sess.peer_cert_der = cder^
            sess.peer_ed25519_pub = ext_pub[1].copy()
            saw_cert = True
            for i in range(cur, msg_end):
                sess.transcript.append(hs_bytes[i])
        elif htype == TLS_HS_CERTIFICATE_VERIFY:
            if not saw_cert or hlen < 4:
                return False
            var p = cur + 4
            var sig_alg = _tls_get_u16_be(hs_bytes, p)
            var sig_len = Int(_tls_get_u16_be(hs_bytes, p + 2))
            if sig_alg != TLS_SIG_ED25519 or sig_len != 64 or p + 4 + sig_len > msg_end:
                return False
            var sig = List[UInt8](capacity=64)
            for i in range(64):
                sig.append(hs_bytes[p + 4 + i])
            var cv_input = _tls13_cert_verify_input(sess.transcript)
            if not ed25519_verify(sess.peer_ed25519_pub, cv_input, sig):
                return False
            # Verify SAN / CN hostname when expected_hostname is configured
            if sess.expected_hostname.byte_length() > 0:
                if not verify_x509_hostname(sess.peer_cert_der, sess.expected_hostname):
                    sess.cert_verified = False
                    return False
            # Fail-closed trust anchor check: require explicit peer pubkey pin, trusted CA, or explicit allow_self_signed opt-in
            var trust_ok = False
            if len(sess.expected_peer_pubkey) == 32:
                trust_ok = constant_time_eq(sess.peer_ed25519_pub, sess.expected_peer_pubkey)
            elif len(sess.trusted_ca_pubkeys) > 0:
                var parsed_x = extract_x509_tbs_and_signature(sess.peer_cert_der)
                for ci in range(len(sess.trusted_ca_pubkeys)):
                    ref ca_pub = sess.trusted_ca_pubkeys[ci]
                    if constant_time_eq(sess.peer_ed25519_pub, ca_pub):
                        trust_ok = True
                        break
                    if parsed_x[0] and len(parsed_x[2]) == 64:
                        if ed25519_verify(ca_pub, parsed_x[1], parsed_x[2]):
                            trust_ok = True
                            break
            elif sess.allow_self_signed:
                trust_ok = True
            if not trust_ok:
                sess.cert_verified = False
                return False
            sess.cert_verified = True
            saw_cv = True
            for i in range(cur, msg_end):
                sess.transcript.append(hs_bytes[i])
        elif htype == TLS_HS_FINISHED:
            if hlen != 32:
                return False
            var expected_mac = sess._compute_server_finished_mac()
            var got_mac = List[UInt8](capacity=32)
            for i in range(32):
                got_mac.append(hs_bytes[cur + 4 + i])
            if not constant_time_eq(got_mac, expected_mac):
                return False
            sess.server_finished_mac = expected_mac^
            saw_fin = True
            for i in range(cur, msg_end):
                sess.transcript.append(hs_bytes[i])
        else:
            for i in range(cur, msg_end):
                sess.transcript.append(hs_bytes[i])
        cur = msg_end

    if not (saw_ee and saw_cert and saw_cv and saw_fin):
        return False
    sess._derive_application_keys()
    sess.state = TLS_STATE_ESTABLISHED
    sess.handshake_complete = True
    return True


def tls13_build_client_finished(mut sess: Tls13Session) -> List[UInt8]:
    """Client side: computes RFC 8446 client `Finished` HMAC-SHA256 over the full handshake transcript
    and wraps it inside a `c_hs_traffic`-encrypted TLSCiphertext record."""
    sess.client_finished_mac = sess._compute_client_finished_mac()
    var fin_msg = List[UInt8](capacity=36)
    fin_msg.append(TLS_HS_FINISHED)
    _tls_put_u24_be(fin_msg, 32)
    for i in range(32):
        fin_msg.append(sess.client_finished_mac[i])
    for i in range(len(fin_msg)):
        sess.transcript.append(fin_msg[i])
    return _tls13_wrap_with_key(
        sess.hs_tx_key,
        sess.hs_tx_iv,
        sess.hs_tx_seq,
        TLS_CONTENT_HANDSHAKE,
        fin_msg,
    )


def tls13_process_client_finished(
    mut sess: Tls13Session, client_finished_record: List[UInt8]
) -> Bool:
    """Server side: decrypts client `Finished` under `c_hs_traffic`, verifies its HMAC-SHA256 MAC in
    constant time, and only then transitions `Tls13Session` to `TLS_STATE_ESTABLISHED`."""
    if not sess.is_server or sess.state != TLS_STATE_SERVER_HELLO_SENT:
        return False
    var unw = _tls13_unwrap_with_key(
        sess.hs_rx_key, sess.hs_rx_iv, sess.hs_rx_seq, client_finished_record, 0
    )
    if not unw[0] or unw[1] != TLS_CONTENT_HANDSHAKE:
        return False
    ref hs_bytes = unw[2]
    if len(hs_bytes) < 36 or hs_bytes[0] != TLS_HS_FINISHED:
        return False
    var hlen = _tls_get_u24_be(hs_bytes, 1)
    if hlen != 32 or len(hs_bytes) < 4 + 32:
        return False
    var got_mac = List[UInt8](capacity=32)
    for i in range(32):
        got_mac.append(hs_bytes[4 + i])
    var expected_mac = sess._compute_client_finished_mac()
    if not constant_time_eq(got_mac, expected_mac):
        return False
    for i in range(36):
        sess.transcript.append(hs_bytes[i])
    sess.client_finished_mac = expected_mac^
    sess.client_finished_verified = True
    sess.state = TLS_STATE_ESTABLISHED
    sess.handshake_complete = True
    return True


def tls13_wrap_record(
    mut sess: Tls13Session, content_type: UInt8, plaintext: List[UInt8]
) -> List[UInt8]:
    """RFC 8446 Section 5.2 TLSCiphertext record encryption (`TLS_CHACHA20_POLY1305_SHA256`)."""
    var inner = List[UInt8](capacity=len(plaintext) + 1)
    for i in range(len(plaintext)):
        inner.append(plaintext[i])
    inner.append(content_type)

    var ct_len = len(inner) + AEAD_TAG_BYTES
    var out = List[UInt8](capacity=5 + ct_len)
    out.append(TLS_CONTENT_APPLICATION_DATA)
    _tls_put_u16_be(out, TLS_VERSION_1_2)
    _tls_put_u16_be(out, UInt16(ct_len))

    var nonce = _tls13_compute_nonce(sess.tx_iv, sess.tx_seq)
    sess.tx_seq += 1
    var aad_ptr = Int(out.unsafe_ptr())
    var pt_ptr = Int(inner.unsafe_ptr())
    aead_seal_raw(
        sess.tx_key,
        nonce[0],
        nonce[1],
        nonce[2],
        aad_ptr,
        5,
        pt_ptr,
        len(inner),
        out,
    )
    _ = len(inner)
    sess.records_wrapped += 1
    return out^


def tls13_unwrap_record(
    mut sess: Tls13Session, record: List[UInt8]
) -> Tuple[Bool, UInt8, List[UInt8]]:
    """RFC 8446 Section 5.2 TLSCiphertext decryption & header AAD authentication."""
    if not sess.handshake_complete:
        return (False, UInt8(0), List[UInt8]())
    if len(record) < 5 + 1 + AEAD_TAG_BYTES or record[0] != TLS_CONTENT_APPLICATION_DATA:
        return (False, UInt8(0), List[UInt8]())
    var rec_len = Int(_tls_get_u16_be(record, 3))
    if 5 + rec_len > len(record) or rec_len < 1 + AEAD_TAG_BYTES:
        return (False, UInt8(0), List[UInt8]())
    var ct_len = rec_len - AEAD_TAG_BYTES
    var nonce = _tls13_compute_nonce(sess.rx_iv, sess.rx_seq)
    var base = Int(record.unsafe_ptr())
    var inner = List[UInt8](capacity=ct_len)
    var ok = aead_open_raw(
        sess.rx_key,
        nonce[0],
        nonce[1],
        nonce[2],
        base,
        5,
        base + 5,
        ct_len,
        base + 5 + ct_len,
        inner,
    )
    _ = len(record)
    if not ok or len(inner) == 0:
        return (False, UInt8(0), List[UInt8]())
    sess.rx_seq += 1
    # Strip optional zero padding and recover inner content type
    var last = len(inner) - 1
    while last > 0 and inner[last] == 0:
        last -= 1
    var ctype = inner[last]
    var pt = List[UInt8](capacity=last)
    for i in range(last):
        pt.append(inner[i])
    sess.records_unwrapped += 1
    return (True, ctype, pt^)


# ==============================================================================
# Pure-Mojo WebRTC ICE-Lite + DTLS 1.2/1.3 + RFC 4960/3758 SCTP (`WebRtcTransportSession`)
# ==============================================================================

comptime SCTP_PPID_WEBRTC_DCEP: UInt32 = 50
comptime SCTP_PPID_WEBRTC_STRING: UInt32 = 51
comptime SCTP_PPID_WEBRTC_BINARY: UInt32 = 53
comptime DCEP_MSG_DATA_CHANNEL_ACK: UInt8 = 0x02
comptime DCEP_MSG_DATA_CHANNEL_OPEN: UInt8 = 0x03
comptime SCTP_CHUNK_DATA: UInt8 = 0x00
comptime SCTP_CHUNK_INIT: UInt8 = 0x01
comptime SCTP_CHUNK_INIT_ACK: UInt8 = 0x02
comptime SCTP_CHUNK_SACK: UInt8 = 0x03
comptime SCTP_CHUNK_COOKIE_ECHO: UInt8 = 0x0A
comptime SCTP_CHUNK_COOKIE_ACK: UInt8 = 0x0B
comptime SCTP_CHUNK_FORWARD_TSN: UInt8 = 0xC0
comptime SCTP_FLAG_UNORDERED: UInt8 = 1 << 2
comptime SCTP_FLAG_BEGIN: UInt8 = 1 << 1
comptime SCTP_FLAG_END: UInt8 = 1 << 0
comptime SCTP_COMMON_HEADER_BYTES: Int = 12


def sctp_crc32c(data: List[UInt8]) -> UInt32:
    """RFC 4960 Appendix B / RFC 3309 Castagnoli CRC32c (reflected polynomial `0x82F63B78`)."""
    var crc = UInt32(0xFFFFFFFF)
    for i in range(len(data)):
        crc ^= UInt32(data[i])
        for _ in range(8):
            var mask = UInt32(0) - (crc & UInt32(1))
            crc = (crc >> 1) ^ (UInt32(0x82F63B78) & mask)
    return crc ^ UInt32(0xFFFFFFFF)


def _sctp_put_u32_be(mut out: List[UInt8], v: UInt32):
    out.append(UInt8((v >> 24) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


def _sctp_get_u32_be(data: List[UInt8], off: Int) -> UInt32:
    return (
        (UInt32(data[off]) << 24)
        | (UInt32(data[off + 1]) << 16)
        | (UInt32(data[off + 2]) << 8)
        | UInt32(data[off + 3])
    )


struct SctpPacket(Copyable, Movable):
    """RFC 4960 / RFC 3758 SCTP packet with 12-byte common header & CRC32c checksum."""
    var src_port: UInt16
    var dst_port: UInt16
    var verification_tag: UInt32
    var chunk_type: UInt8
    var chunk_bytes: List[UInt8]

    def __init__(
        out self,
        src_port: UInt16 = 5000,
        dst_port: UInt16 = 5000,
        verification_tag: UInt32 = 0,
        chunk_type: UInt8 = SCTP_CHUNK_DATA,
        chunk_bytes: List[UInt8] = List[UInt8](),
    ):
        self.src_port = src_port
        self.dst_port = dst_port
        self.verification_tag = verification_tag
        self.chunk_type = chunk_type
        self.chunk_bytes = chunk_bytes.copy()

    def __init__(out self, *, copy: Self):
        self.src_port = copy.src_port
        self.dst_port = copy.dst_port
        self.verification_tag = copy.verification_tag
        self.chunk_type = copy.chunk_type
        self.chunk_bytes = copy.chunk_bytes.copy()

    def encode(self) -> List[UInt8]:
        """Encodes 12-byte RFC 4960 common header + 4-byte padded chunk + Castagnoli CRC32c."""
        var pad = (4 - (len(self.chunk_bytes) & 3)) & 3
        var total = SCTP_COMMON_HEADER_BYTES + len(self.chunk_bytes) + pad
        var out = List[UInt8](capacity=total)
        _tls_put_u16_be(out, self.src_port)
        _tls_put_u16_be(out, self.dst_port)
        _sctp_put_u32_be(out, self.verification_tag)
        # Placeholder 0x00000000 for CRC32c (bytes 8..11, little-endian per RFC 4960/3309)
        out.append(UInt8(0))
        out.append(UInt8(0))
        out.append(UInt8(0))
        out.append(UInt8(0))
        for i in range(len(self.chunk_bytes)):
            out.append(self.chunk_bytes[i])
        for _ in range(pad):
            out.append(UInt8(0))
        var crc = sctp_crc32c(out)
        out[8] = UInt8(crc & 0xFF)
        out[9] = UInt8((crc >> 8) & 0xFF)
        out[10] = UInt8((crc >> 16) & 0xFF)
        out[11] = UInt8((crc >> 24) & 0xFF)
        return out^

    @staticmethod
    def decode(data: List[UInt8]) -> Tuple[Bool, Self]:
        """Verifies RFC 4960 Castagnoli CRC32c checksum and parses common header + chunk bytes."""
        var out = Self()
        if len(data) < SCTP_COMMON_HEADER_BYTES + 4:
            return (False, out^)
        var got_crc = (
            UInt32(data[8])
            | (UInt32(data[9]) << 8)
            | (UInt32(data[10]) << 16)
            | (UInt32(data[11]) << 24)
        )
        var tmp = data.copy()
        tmp[8] = UInt8(0)
        tmp[9] = UInt8(0)
        tmp[10] = UInt8(0)
        tmp[11] = UInt8(0)
        if sctp_crc32c(tmp) != got_crc:
            return (False, out^)
        out.src_port = _tls_get_u16_be(data, 0)
        out.dst_port = _tls_get_u16_be(data, 2)
        out.verification_tag = _sctp_get_u32_be(data, 4)
        out.chunk_type = data[12]
        var clen = Int(_tls_get_u16_be(data, 14))
        if clen < 4 or SCTP_COMMON_HEADER_BYTES + clen > len(data):
            return (False, out^)
        out.chunk_bytes.reserve(clen)
        for i in range(clen):
            out.chunk_bytes.append(data[SCTP_COMMON_HEADER_BYTES + i])
        return (True, out^)

    @staticmethod
    def encode_bundled(
        src_port: UInt16,
        dst_port: UInt16,
        verification_tag: UInt32,
        chunks: List[List[UInt8]],
    ) -> List[UInt8]:
        """Encodes an RFC 4960 multi-chunk bundled SCTP packet (4-byte padded chunks + CRC32c)."""
        var cap = SCTP_COMMON_HEADER_BYTES
        for i in range(len(chunks)):
            cap += (len(chunks[i]) + 3) & ~3
        var out = List[UInt8](capacity=cap)
        _tls_put_u16_be(out, src_port)
        _tls_put_u16_be(out, dst_port)
        _sctp_put_u32_be(out, verification_tag)
        for _ in range(4):
            out.append(UInt8(0))
        for ci in range(len(chunks)):
            ref ch = chunks[ci]
            for b in range(len(ch)):
                out.append(ch[b])
            var pad = (4 - (len(ch) & 3)) & 3
            for _ in range(pad):
                out.append(UInt8(0))
        var crc = sctp_crc32c(out)
        out[8] = UInt8(crc & 0xFF)
        out[9] = UInt8((crc >> 8) & 0xFF)
        out[10] = UInt8((crc >> 16) & 0xFF)
        out[11] = UInt8((crc >> 24) & 0xFF)
        return out^

    @staticmethod
    def decode_all_chunks(
        data: List[UInt8],
    ) -> Tuple[Bool, UInt16, UInt16, UInt32, List[List[UInt8]]]:
        """Verifies RFC 4960 Castagnoli CRC32c once and decodes ALL bundled chunks in a loop."""
        var empty = List[List[UInt8]]()
        if len(data) < SCTP_COMMON_HEADER_BYTES + 4:
            return (False, UInt16(0), UInt16(0), UInt32(0), empty^)
        var got_crc = (
            UInt32(data[8])
            | (UInt32(data[9]) << 8)
            | (UInt32(data[10]) << 16)
            | (UInt32(data[11]) << 24)
        )
        var tmp = data.copy()
        tmp[8] = UInt8(0)
        tmp[9] = UInt8(0)
        tmp[10] = UInt8(0)
        tmp[11] = UInt8(0)
        if sctp_crc32c(tmp) != got_crc:
            return (False, UInt16(0), UInt16(0), UInt32(0), empty^)
        var sp = _tls_get_u16_be(data, 0)
        var dp = _tls_get_u16_be(data, 2)
        var vtag = _sctp_get_u32_be(data, 4)
        var chunks = List[List[UInt8]]()
        var off = SCTP_COMMON_HEADER_BYTES
        while off + 4 <= len(data):
            var clen = Int(_tls_get_u16_be(data, off + 2))
            if clen < 4 or off + clen > len(data):
                return (False, sp, dp, vtag, List[List[UInt8]]())
            var ch = List[UInt8](capacity=clen)
            for i in range(clen):
                ch.append(data[off + i])
            chunks.append(ch^)
            var step = (clen + 3) & ~3
            off += step
        if len(chunks) == 0:
            return (False, sp, dp, vtag, chunks^)
        return (True, sp, dp, vtag, chunks^)

    @staticmethod
    def build_init_chunk(
        initiate_tag: UInt32,
        a_rwnd: UInt32 = 131072,
        out_streams: UInt16 = 16,
        in_streams: UInt16 = 16,
        initial_tsn: UInt32 = 1,
        is_ack: Bool = False,
    ) -> List[UInt8]:
        """Builds an RFC 4960 `INIT` (0x01) or `INIT-ACK` (0x02) chunk."""
        var out = List[UInt8](capacity=20)
        out.append(SCTP_CHUNK_INIT_ACK if is_ack else SCTP_CHUNK_INIT)
        out.append(UInt8(0))
        _tls_put_u16_be(out, UInt16(20))
        _sctp_put_u32_be(out, initiate_tag)
        _sctp_put_u32_be(out, a_rwnd)
        _tls_put_u16_be(out, out_streams)
        _tls_put_u16_be(out, in_streams)
        _sctp_put_u32_be(out, initial_tsn)
        return out^

    @staticmethod
    def build_sack_chunk(
        cumulative_tsn_ack: UInt32, a_rwnd: UInt32 = 131072
    ) -> List[UInt8]:
        """Builds an RFC 4960 `SACK` (0x03) chunk acknowledging `cumulative_tsn_ack`."""
        var out = List[UInt8](capacity=16)
        out.append(SCTP_CHUNK_SACK)
        out.append(UInt8(0))
        _tls_put_u16_be(out, UInt16(16))
        _sctp_put_u32_be(out, cumulative_tsn_ack)
        _sctp_put_u32_be(out, a_rwnd)
        _tls_put_u16_be(out, UInt16(0))  # gap ack blocks
        _tls_put_u16_be(out, UInt16(0))  # dup TSNs
        return out^

    @staticmethod
    def build_forward_tsn_chunk(
        new_cumulative_tsn: UInt32, stream_id: UInt16 = 0, stream_seq: UInt16 = 0
    ) -> List[UInt8]:
        """Builds an RFC 3758 PR-SCTP `FORWARD-TSN` (0xC0) chunk advancing past abandoned unreliable frames."""
        var out = List[UInt8](capacity=12)
        out.append(SCTP_CHUNK_FORWARD_TSN)
        out.append(UInt8(0))
        _tls_put_u16_be(out, UInt16(12))
        _sctp_put_u32_be(out, new_cumulative_tsn)
        _tls_put_u16_be(out, stream_id)
        _tls_put_u16_be(out, stream_seq)
        return out^


comptime DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256: UInt16 = 0xCCA9
comptime DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256: UInt16 = 0xC02B
comptime TLS_GROUP_SECP256R1: UInt16 = 0x0017
comptime TLS_SIG_ECDSA_SECP256R1_SHA256: UInt16 = 0x0403
comptime DTLS_HS_HELLO_VERIFY_REQUEST: UInt8 = 3
comptime DTLS_HS_SERVER_KEY_EXCHANGE: UInt8 = 12
comptime DTLS_HS_SERVER_HELLO_DONE: UInt8 = 14
comptime DTLS_HS_CLIENT_KEY_EXCHANGE: UInt8 = 16
comptime DTLS_HANDSHAKE_HEADER_BYTES: Int = 12

comptime DTLS_STATE_INIT: Int = 0
comptime DTLS_STATE_HELLO_VERIFY_SENT: Int = 1
comptime DTLS_STATE_CLIENT_HELLO_SENT: Int = 2
comptime DTLS_STATE_SERVER_FLIGHT_SENT: Int = 3
comptime DTLS_STATE_CLIENT_FINISHED_SENT: Int = 4
comptime DTLS_STATE_ESTABLISHED: Int = 5


struct DtlsReplayWindow(Copyable, ImplicitlyCopyable, Movable):
    """RFC 6347 §4.1.2.6 64-packet sliding anti-replay window (updated ONLY after AEAD auth)."""
    var initialized: Bool
    var max_seq: UInt64
    var bitmap: UInt64
    var replays_rejected: Int

    def __init__(out self):
        self.initialized = False
        self.max_seq = 0
        self.bitmap = 0
        self.replays_rejected = 0

    def reset(mut self):
        self.initialized = False
        self.max_seq = 0
        self.bitmap = 0

    def check(self, seq: UInt64) -> Bool:
        if not self.initialized:
            return True
        if seq > self.max_seq:
            return True
        var diff = self.max_seq - seq
        if diff >= UInt64(64):
            return False
        return (self.bitmap & (UInt64(1) << diff)) == UInt64(0)

    def accept(mut self, seq: UInt64):
        if not self.initialized:
            self.initialized = True
            self.max_seq = seq
            self.bitmap = UInt64(1)
            return
        if seq > self.max_seq:
            var diff = seq - self.max_seq
            if diff >= UInt64(64):
                self.bitmap = UInt64(1)
            else:
                self.bitmap = (self.bitmap << diff) | UInt64(1)
            self.max_seq = seq
        else:
            var diff = self.max_seq - seq
            if diff < UInt64(64):
                self.bitmap |= UInt64(1) << diff


def _dtls12_p_sha256(secret: List[UInt8], seed: List[UInt8], out_len: Int) -> List[UInt8]:
    """RFC 5246 §5 P_SHA256 expansion function."""
    var out = List[UInt8](capacity=out_len)
    var a = hmac_sha256(secret, seed)
    while len(out) < out_len:
        var inp = List[UInt8](capacity=len(a) + len(seed))
        for i in range(len(a)):
            inp.append(a[i])
        for i in range(len(seed)):
            inp.append(seed[i])
        var blk = hmac_sha256(secret, inp)
        for i in range(len(blk)):
            if len(out) < out_len:
                out.append(blk[i])
        a = hmac_sha256(secret, a)
    return out^


def _dtls12_prf_sha256(
    secret: List[UInt8], label: String, seed: List[UInt8], out_len: Int
) -> List[UInt8]:
    """RFC 5246 §5 TLS 1.2 / DTLS 1.2 PRF-SHA256(`secret`, `label`, `seed`)."""
    var lb = label.as_bytes()
    var combined = List[UInt8](capacity=len(lb) + len(seed))
    for i in range(len(lb)):
        combined.append(lb[i])
    for i in range(len(seed)):
        combined.append(seed[i])
    return _dtls12_p_sha256(secret, combined, out_len)


def _dtls_build_aead_aad(
    epoch: UInt16, seq: UInt64, content_type: UInt8, pt_len: Int
) -> List[UInt8]:
    """RFC 6347 §4.1.2.1 13-byte AEAD additional_data: `epoch(2)|seq48(6)|type(1)|ver(2)|len(2)`."""
    var aad = List[UInt8](capacity=13)
    _tls_put_u16_be(aad, epoch)
    for s in range(6):
        aad.append(UInt8((seq >> UInt64(40 - s * 8)) & UInt64(0xFF)))
    aad.append(content_type)
    _tls_put_u16_be(aad, DTLS_VERSION_1_2)
    _tls_put_u16_be(aad, UInt16(pt_len))
    return aad^


def _dtls_wrap_aead_record(
    key: AeadKey,
    iv: Array[UInt8, 12],
    content_type: UInt8,
    epoch: UInt16,
    seq: UInt64,
    plaintext: List[UInt8],
) -> List[UInt8]:
    """RFC 6347 + RFC 7905 DTLS 1.2 ChaCha20-Poly1305 AEAD record encryption."""
    var pt_len = len(plaintext)
    var ct_len = pt_len + AEAD_TAG_BYTES
    var out = List[UInt8](capacity=DTLS_RECORD_HEADER_BYTES + ct_len)
    out.append(content_type)
    _tls_put_u16_be(out, DTLS_VERSION_1_2)
    _tls_put_u16_be(out, epoch)
    for s in range(6):
        out.append(UInt8((seq >> UInt64(40 - s * 8)) & UInt64(0xFF)))
    _tls_put_u16_be(out, UInt16(ct_len))

    var aad = _dtls_build_aead_aad(epoch, seq, content_type, pt_len)
    var nonce = _tls13_compute_nonce(
        iv, (UInt64(epoch) << UInt64(48)) | (seq & UInt64(0xFFFFFFFFFFFF))
    )
    aead_seal_raw(
        key,
        nonce[0],
        nonce[1],
        nonce[2],
        Int(aad.unsafe_ptr()),
        len(aad),
        Int(plaintext.unsafe_ptr()) if pt_len > 0 else 0,
        pt_len,
        out,
    )
    _ = len(aad)
    _ = len(plaintext)
    return out^


def _dtls_unwrap_aead_record(
    key: AeadKey,
    iv: Array[UInt8, 12],
    expected_epoch: UInt16,
    mut replay: DtlsReplayWindow,
    record: List[UInt8],
    offset: Int = 0,
) -> Tuple[Bool, UInt8, UInt16, UInt64, List[UInt8], Int]:
    """RFC 6347 + RFC 7905 DTLS 1.2 AEAD record decryption with epoch & 64-packet anti-replay check."""
    if offset < 0 or offset + DTLS_RECORD_HEADER_BYTES > len(record):
        return (False, UInt8(0), UInt16(0), UInt64(0), List[UInt8](), offset)
    var ctype = record[offset]
    var ver = _tls_get_u16_be(record, offset + 1)
    if ver != DTLS_VERSION_1_2:
        return (False, ctype, UInt16(0), UInt64(0), List[UInt8](), offset)
    var epoch = _tls_get_u16_be(record, offset + 3)
    var seq = UInt64(0)
    for s in range(6):
        seq = (seq << UInt64(8)) | UInt64(record[offset + 5 + s])
    var rec_len = Int(_tls_get_u16_be(record, offset + 11))
    var next_off = offset + DTLS_RECORD_HEADER_BYTES + rec_len
    if rec_len < AEAD_TAG_BYTES or next_off > len(record):
        return (False, ctype, epoch, seq, List[UInt8](), offset)
    if epoch != expected_epoch:
        return (False, ctype, epoch, seq, List[UInt8](), next_off)
    if not replay.check(seq):
        replay.replays_rejected += 1
        return (False, ctype, epoch, seq, List[UInt8](), next_off)
    var ct_len = rec_len - AEAD_TAG_BYTES
    var aad = _dtls_build_aead_aad(epoch, seq, ctype, ct_len)
    var nonce = _tls13_compute_nonce(
        iv, (UInt64(epoch) << UInt64(48)) | (seq & UInt64(0xFFFFFFFFFFFF))
    )
    var base = Int(record.unsafe_ptr()) + offset
    var pt = List[UInt8](capacity=ct_len)
    var ok = aead_open_raw(
        key,
        nonce[0],
        nonce[1],
        nonce[2],
        Int(aad.unsafe_ptr()),
        len(aad),
        base + DTLS_RECORD_HEADER_BYTES,
        ct_len,
        base + DTLS_RECORD_HEADER_BYTES + ct_len,
        pt,
    )
    _ = len(aad)
    _ = len(record)
    if not ok:
        return (False, ctype, epoch, seq, List[UInt8](), next_off)
    # RFC 6347 §4.1.2.6: advance anti-replay window ONLY after AEAD authentication succeeds!
    replay.accept(seq)
    return (True, ctype, epoch, seq, pt^, next_off)


# ==============================================================================
# Pure-Mojo FIPS 197 AES-128 + NIST SP 800-38D GHASH / AES-128-GCM (RFC 5288 0xC02B)
# ==============================================================================


@always_inline
def _aes_gf_mul(a_in: UInt8, b_in: UInt8) -> UInt8:
    var p = UInt8(0)
    var a = a_in
    var b = b_in
    for _ in range(8):
        if (b & UInt8(1)) != 0:
            p ^= a
        var hi = (a & UInt8(0x80)) != 0
        a = a << UInt8(1)
        if hi:
            a ^= UInt8(0x1B)
        b = b >> UInt8(1)
    return p


@always_inline
def _aes_sbox(x: UInt8) -> UInt8:
    # GF(2^8) multiplicative inverse via x^254 + FIPS 197 affine transform
    var inv = UInt8(0)
    if x != UInt8(0):
        var p = UInt8(1)
        var base = x
        var exp = 254
        while exp > 0:
            if (exp & 1) != 0:
                p = _aes_gf_mul(p, base)
            base = _aes_gf_mul(base, base)
            exp >>= 1
        inv = p
    var s = inv
    var r1 = (inv << UInt8(1)) | (inv >> UInt8(7))
    var r2 = (inv << UInt8(2)) | (inv >> UInt8(6))
    var r3 = (inv << UInt8(3)) | (inv >> UInt8(5))
    var r4 = (inv << UInt8(4)) | (inv >> UInt8(4))
    return s ^ r1 ^ r2 ^ r3 ^ r4 ^ UInt8(0x63)


def _aes128_expand_key(key: Array[UInt8, 16]) -> Array[UInt8, 176]:
    var rk = Array[UInt8, 176](fill=UInt8(0))
    for i in range(16):
        rk[i] = key[i]
    var rcon = UInt8(1)
    var i = 16
    while i < 176:
        var t0 = rk[i - 4]
        var t1 = rk[i - 3]
        var t2 = rk[i - 2]
        var t3 = rk[i - 1]
        if (i & 15) == 0:
            var rot = t0
            t0 = _aes_sbox(t1) ^ rcon
            t1 = _aes_sbox(t2)
            t2 = _aes_sbox(t3)
            t3 = _aes_sbox(rot)
            var hi = (rcon & UInt8(0x80)) != 0
            rcon = rcon << UInt8(1)
            if hi:
                rcon ^= UInt8(0x1B)
        rk[i] = rk[i - 16] ^ t0
        rk[i + 1] = rk[i - 15] ^ t1
        rk[i + 2] = rk[i - 14] ^ t2
        rk[i + 3] = rk[i - 13] ^ t3
        i += 4
    return rk^


def _aes128_encrypt_block(rk: Array[UInt8, 176], inp: Array[UInt8, 16]) -> Array[UInt8, 16]:
    var s = Array[UInt8, 16](fill=UInt8(0))
    for i in range(16):
        s[i] = inp[i] ^ rk[i]
    for r in range(1, 11):
        # SubBytes
        for i in range(16):
            s[i] = _aes_sbox(s[i])
        # ShiftRows (column-major layout: col*4 + row)
        var t = s[1]
        s[1] = s[5]; s[5] = s[9]; s[9] = s[13]; s[13] = t
        var t2a = s[2]; var t2b = s[6]
        s[2] = s[10]; s[6] = s[14]; s[10] = t2a; s[14] = t2b
        var t3 = s[15]
        s[15] = s[11]; s[11] = s[7]; s[7] = s[3]; s[3] = t3
        # MixColumns (rounds 1..9)
        if r < 10:
            for c in range(4):
                var b0 = s[c * 4]
                var b1 = s[c * 4 + 1]
                var b2 = s[c * 4 + 2]
                var b3 = s[c * 4 + 3]
                s[c * 4] = _aes_gf_mul(UInt8(2), b0) ^ _aes_gf_mul(UInt8(3), b1) ^ b2 ^ b3
                s[c * 4 + 1] = b0 ^ _aes_gf_mul(UInt8(2), b1) ^ _aes_gf_mul(UInt8(3), b2) ^ b3
                s[c * 4 + 2] = b0 ^ b1 ^ _aes_gf_mul(UInt8(2), b2) ^ _aes_gf_mul(UInt8(3), b3)
                s[c * 4 + 3] = _aes_gf_mul(UInt8(3), b0) ^ b1 ^ b2 ^ _aes_gf_mul(UInt8(2), b3)
        # AddRoundKey
        var off = r * 16
        for i in range(16):
            s[i] ^= rk[off + i]
    return s^


def _gcm_gf128_mul(x: Array[UInt8, 16], y: Array[UInt8, 16]) -> Array[UInt8, 16]:
    var z = Array[UInt8, 16](fill=UInt8(0))
    var v = y.copy()
    for i in range(16):
        var xb = x[i]
        for bit in range(7, -1, -1):
            if ((xb >> UInt8(bit)) & UInt8(1)) != 0:
                for k in range(16):
                    z[k] ^= v[k]
            var lsb = (v[15] & UInt8(1)) != 0
            for k in range(15, 0, -1):
                v[k] = (v[k] >> UInt8(1)) | ((v[k - 1] & UInt8(1)) << UInt8(7))
            v[0] = v[0] >> UInt8(1)
            if lsb:
                v[0] ^= UInt8(0xE1)
    return z^


def _gcm_ghash(h: Array[UInt8, 16], aad: List[UInt8], ct: List[UInt8], ct_off: Int, ct_len: Int) -> Array[UInt8, 16]:
    var y = Array[UInt8, 16](fill=UInt8(0))
    var off = 0
    while off < len(aad):
        var blk = Array[UInt8, 16](fill=UInt8(0))
        var take = min(16, len(aad) - off)
        for k in range(take):
            blk[k] = aad[off + k]
        for k in range(16):
            y[k] ^= blk[k]
        y = _gcm_gf128_mul(y, h)
        off += 16
    off = 0
    while off < ct_len:
        var blk = Array[UInt8, 16](fill=UInt8(0))
        var take = min(16, ct_len - off)
        for k in range(take):
            blk[k] = ct[ct_off + off + k]
        for k in range(16):
            y[k] ^= blk[k]
        y = _gcm_gf128_mul(y, h)
        off += 16
    var len_blk = Array[UInt8, 16](fill=UInt8(0))
    var aad_bits = UInt64(len(aad)) * UInt64(8)
    var ct_bits = UInt64(ct_len) * UInt64(8)
    for k in range(8):
        len_blk[k] = UInt8((aad_bits >> UInt64(56 - k * 8)) & UInt64(0xFF))
        len_blk[8 + k] = UInt8((ct_bits >> UInt64(56 - k * 8)) & UInt64(0xFF))
    for k in range(16):
        y[k] ^= len_blk[k]
    return _gcm_gf128_mul(y, h)


def _gcm_inc32(mut ctr: Array[UInt8, 16]):
    var v = (
        (UInt32(ctr[12]) << 24)
        | (UInt32(ctr[13]) << 16)
        | (UInt32(ctr[14]) << 8)
        | UInt32(ctr[15])
    )
    v += 1
    ctr[12] = UInt8((v >> 24) & 0xFF)
    ctr[13] = UInt8((v >> 16) & 0xFF)
    ctr[14] = UInt8((v >> 8) & 0xFF)
    ctr[15] = UInt8(v & 0xFF)


def _dtls_wrap_aes128_gcm_record(
    key: Array[UInt8, 16],
    salt: Array[UInt8, 4],
    content_type: UInt8,
    epoch: UInt16,
    seq: UInt64,
    plaintext: List[UInt8],
) -> List[UInt8]:
    """RFC 5288 DTLS 1.2 `TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256` (0xC02B) record encryption."""
    var pt_len = len(plaintext)
    var rec_len = 8 + pt_len + 16
    var out = List[UInt8](capacity=DTLS_RECORD_HEADER_BYTES + rec_len)
    out.append(content_type)
    _tls_put_u16_be(out, DTLS_VERSION_1_2)
    _tls_put_u16_be(out, epoch)
    for s in range(6):
        out.append(UInt8((seq >> UInt64(40 - s * 8)) & UInt64(0xFF)))
    _tls_put_u16_be(out, UInt16(rec_len))
    # Explicit 8-byte nonce = epoch(2) || seq(6)
    _tls_put_u16_be(out, epoch)
    for s in range(6):
        out.append(UInt8((seq >> UInt64(40 - s * 8)) & UInt64(0xFF)))

    var rk = _aes128_expand_key(key)
    var h = _aes128_encrypt_block(rk, Array[UInt8, 16](fill=UInt8(0)))
    var j0 = Array[UInt8, 16](fill=UInt8(0))
    for k in range(4):
        j0[k] = salt[k]
    j0[4] = UInt8((epoch >> 8) & 0xFF)
    j0[5] = UInt8(epoch & 0xFF)
    for s in range(6):
        j0[6 + s] = UInt8((seq >> UInt64(40 - s * 8)) & UInt64(0xFF))
    j0[15] = UInt8(1)

    var ctr = j0.copy()
    var ct_start = len(out)
    var off = 0
    while off < pt_len:
        _gcm_inc32(ctr)
        var ks = _aes128_encrypt_block(rk, ctr)
        var take = min(16, pt_len - off)
        for k in range(take):
            out.append(plaintext[off + k] ^ ks[k])
        off += 16

    var aad = _dtls_build_aead_aad(epoch, seq, content_type, pt_len)
    var gh = _gcm_ghash(h, aad, out, ct_start, pt_len)
    var s0 = _aes128_encrypt_block(rk, j0)
    for k in range(16):
        out.append(gh[k] ^ s0[k])
    return out^


def _dtls_unwrap_aes128_gcm_record(
    key: Array[UInt8, 16],
    salt: Array[UInt8, 4],
    expected_epoch: UInt16,
    mut replay: DtlsReplayWindow,
    record: List[UInt8],
    offset: Int = 0,
) -> Tuple[Bool, UInt8, UInt16, UInt64, List[UInt8], Int]:
    """RFC 5288 DTLS 1.2 AES-128-GCM record decryption with epoch & 64-packet anti-replay check."""
    if offset < 0 or offset + DTLS_RECORD_HEADER_BYTES > len(record):
        return (False, UInt8(0), UInt16(0), UInt64(0), List[UInt8](), offset)
    var ctype = record[offset]
    var ver = _tls_get_u16_be(record, offset + 1)
    if ver != DTLS_VERSION_1_2:
        return (False, ctype, UInt16(0), UInt64(0), List[UInt8](), offset)
    var epoch = _tls_get_u16_be(record, offset + 3)
    var seq = UInt64(0)
    for s in range(6):
        seq = (seq << UInt64(8)) | UInt64(record[offset + 5 + s])
    var rec_len = Int(_tls_get_u16_be(record, offset + 11))
    var next_off = offset + DTLS_RECORD_HEADER_BYTES + rec_len
    if rec_len < 24 or next_off > len(record):
        return (False, ctype, epoch, seq, List[UInt8](), offset)
    if epoch != expected_epoch:
        return (False, ctype, epoch, seq, List[UInt8](), next_off)
    if not replay.check(seq):
        replay.replays_rejected += 1
        return (False, ctype, epoch, seq, List[UInt8](), next_off)

    var exp_off = offset + DTLS_RECORD_HEADER_BYTES
    var ct_off = exp_off + 8
    var ct_len = rec_len - 24
    var tag_off = ct_off + ct_len

    var rk = _aes128_expand_key(key)
    var h = _aes128_encrypt_block(rk, Array[UInt8, 16](fill=UInt8(0)))
    var j0 = Array[UInt8, 16](fill=UInt8(0))
    for k in range(4):
        j0[k] = salt[k]
    for k in range(8):
        j0[4 + k] = record[exp_off + k]
    j0[15] = UInt8(1)

    var aad = _dtls_build_aead_aad(epoch, seq, ctype, ct_len)
    var gh = _gcm_ghash(h, aad, record, ct_off, ct_len)
    var s0 = _aes128_encrypt_block(rk, j0)
    var exp_tag = List[UInt8](capacity=16)
    var got_tag = List[UInt8](capacity=16)
    for k in range(16):
        exp_tag.append(gh[k] ^ s0[k])
        got_tag.append(record[tag_off + k])
    if not constant_time_eq(got_tag, exp_tag):
        return (False, ctype, epoch, seq, List[UInt8](), next_off)

    var pt = List[UInt8](capacity=ct_len)
    var ctr = j0.copy()
    var off = 0
    while off < ct_len:
        _gcm_inc32(ctr)
        var ks = _aes128_encrypt_block(rk, ctr)
        var take = min(16, ct_len - off)
        for k in range(take):
            pt.append(record[ct_off + off + k] ^ ks[k])
        off += 16

    replay.accept(seq)
    return (True, ctype, epoch, seq, pt^, next_off)


def dtls_wrap_record(
    mut sess: Tls13Session,
    content_type: UInt8,
    plaintext: List[UInt8],
    epoch: UInt16 = 1,
) -> List[UInt8]:
    """RFC 6347 DTLS 1.2 record encryption supporting both ChaCha20-Poly1305 (0xCCA9) and AES-128-GCM (0xC02B)."""
    var seq = sess.tx_seq
    sess.tx_seq += 1
    var out: List[UInt8]
    if sess.dtls_cipher_suite == DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256:
        out = _dtls_wrap_aes128_gcm_record(sess.aes_tx_key, sess.aes_tx_salt, content_type, epoch, seq, plaintext)
    else:
        out = _dtls_wrap_aead_record(sess.tx_key, sess.tx_iv, content_type, epoch, seq, plaintext)
    sess.records_wrapped += 1
    return out^


def dtls_unwrap_record(
    mut sess: Tls13Session,
    mut replay_win: DtlsReplayWindow,
    record: List[UInt8],
    expected_epoch: UInt16 = 1,
) -> Tuple[Bool, UInt8, UInt16, UInt64, List[UInt8]]:
    """Decrypts a 13-byte RFC 6347 DTLS 1.2 AEAD record enforcing `expected_epoch` and persistent `replay_win`."""
    if not sess.handshake_complete or len(record) < DTLS_RECORD_HEADER_BYTES + AEAD_TAG_BYTES:
        return (False, UInt8(0), UInt16(0), UInt64(0), List[UInt8]())
    var res: Tuple[Bool, UInt8, UInt16, UInt64, List[UInt8], Int]
    if sess.dtls_cipher_suite == DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256:
        res = _dtls_unwrap_aes128_gcm_record(sess.aes_rx_key, sess.aes_rx_salt, expected_epoch, replay_win, record, 0)
    else:
        res = _dtls_unwrap_aead_record(sess.rx_key, sess.rx_iv, expected_epoch, replay_win, record, 0)
    if not res[0]:
        return (False, UInt8(0), res[2], res[3], List[UInt8]())
    sess.rx_seq = max(sess.rx_seq, res[3] + 1)
    sess.records_unwrapped += 1
    return (True, res[1], res[2], res[3], res[4].copy())


@fieldwise_init
struct DataChannelFrame(Copyable, Movable):
    """RFC 8831 / RFC 4960 SCTP `DATA` chunk framing for WebRTC `RTCDataChannel` messages."""
    var channel_id: UInt16
    var ppid: UInt32
    var ordered: Bool
    var reliable: Bool
    var tsn: UInt32
    var ssn: UInt16
    var payload: List[UInt8]

    def __init__(out self):
        self.channel_id = 0
        self.ppid = SCTP_PPID_WEBRTC_BINARY
        self.ordered = False
        self.reliable = False
        self.tsn = 0
        self.ssn = 0
        self.payload = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.channel_id = copy.channel_id
        self.ppid = copy.ppid
        self.ordered = copy.ordered
        self.reliable = copy.reliable
        self.tsn = copy.tsn
        self.ssn = copy.ssn
        self.payload = copy.payload.copy()

    def encode_sctp_chunk(self) -> List[UInt8]:
        """Encodes into an RFC 4960 SCTP `DATA` chunk (16-byte header + payload)."""
        var flags: UInt8 = SCTP_FLAG_BEGIN | SCTP_FLAG_END
        if not self.ordered:
            flags |= SCTP_FLAG_UNORDERED
        if self.reliable:
            flags |= UInt8(1 << 3)
        var chunk_len = 16 + len(self.payload)
        var out = List[UInt8](capacity=chunk_len)
        out.append(SCTP_CHUNK_DATA)
        out.append(flags)
        _tls_put_u16_be(out, UInt16(chunk_len))
        out.append(UInt8((self.tsn >> 24) & 0xFF))
        out.append(UInt8((self.tsn >> 16) & 0xFF))
        out.append(UInt8((self.tsn >> 8) & 0xFF))
        out.append(UInt8(self.tsn & 0xFF))
        _tls_put_u16_be(out, self.channel_id)
        _tls_put_u16_be(out, self.ssn)
        out.append(UInt8((self.ppid >> 24) & 0xFF))
        out.append(UInt8((self.ppid >> 16) & 0xFF))
        out.append(UInt8((self.ppid >> 8) & 0xFF))
        out.append(UInt8(self.ppid & 0xFF))
        for i in range(len(self.payload)):
            out.append(self.payload[i])
        return out^

    @staticmethod
    def decode_sctp_chunk(data: List[UInt8]) -> Tuple[Bool, Self]:
        var out = Self()
        if len(data) < 16 or data[0] != SCTP_CHUNK_DATA:
            return (False, out^)
        var flags = data[1]
        var clen = Int(_tls_get_u16_be(data, 2))
        if clen < 16 or clen > len(data):
            return (False, out^)
        out.ordered = (flags & SCTP_FLAG_UNORDERED) == 0
        out.reliable = (flags & UInt8(1 << 3)) != 0
        out.tsn = (
            (UInt32(data[4]) << 24)
            | (UInt32(data[5]) << 16)
            | (UInt32(data[6]) << 8)
            | UInt32(data[7])
        )
        out.channel_id = _tls_get_u16_be(data, 8)
        out.ssn = _tls_get_u16_be(data, 10)
        out.ppid = (
            (UInt32(data[12]) << 24)
            | (UInt32(data[13]) << 16)
            | (UInt32(data[14]) << 8)
            | UInt32(data[15])
        )
        var plen = clen - 16
        out.payload.reserve(plen)
        for i in range(plen):
            out.payload.append(data[16 + i])
        return (True, out^)


def _dtls_build_handshake_msg(
    msg_type: UInt8, msg_seq: UInt16, body: List[UInt8]
) -> List[UInt8]:
    """Builds an RFC 6347 §4.2.2 12-byte DTLS handshake message header + body."""
    var blen = len(body)
    var out = List[UInt8](capacity=DTLS_HANDSHAKE_HEADER_BYTES + blen)
    out.append(msg_type)
    _tls_put_u24_be(out, blen)
    _tls_put_u16_be(out, msg_seq)
    _tls_put_u24_be(out, 0)  # fragment_offset = 0
    _tls_put_u24_be(out, blen)  # fragment_length = blen
    for i in range(blen):
        out.append(body[i])
    return out^


def _dtls_wrap_plain_record(
    content_type: UInt8, epoch: UInt16, record_seq: UInt64, payload: List[UInt8]
) -> List[UInt8]:
    """Wraps `payload` in an unencrypted 13-byte RFC 6347 DTLS 1.2 record header."""
    var plen = len(payload)
    var out = List[UInt8](capacity=DTLS_RECORD_HEADER_BYTES + plen)
    out.append(content_type)
    _tls_put_u16_be(out, DTLS_VERSION_1_2)
    _tls_put_u16_be(out, epoch)
    for s in range(6):
        out.append(UInt8((record_seq >> UInt64(40 - s * 8)) & UInt64(0xFF)))
    _tls_put_u16_be(out, UInt16(plen))
    for i in range(plen):
        out.append(payload[i])
    return out^


def _dtls_wrap_handshake_epoch0(
    msg_type: UInt8,
    msg_seq: UInt16,
    record_seq: UInt64,
    body: List[UInt8],
) -> List[UInt8]:
    """Wraps a DTLS 1.2 epoch-0 handshake payload in a 13-byte DTLS record + 12-byte DTLS handshake header."""
    var hs = _dtls_build_handshake_msg(msg_type, msg_seq, body)
    return _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), record_seq, hs)


def _dtls_parse_handshake_msg(
    payload: List[UInt8],
) -> Tuple[Bool, UInt8, UInt16, List[UInt8]]:
    """Parses a 12-byte RFC 6347 §4.2.2 unfragmented DTLS handshake header + body."""
    if len(payload) < DTLS_HANDSHAKE_HEADER_BYTES:
        return (False, UInt8(0), UInt16(0), List[UInt8]())
    var msg_type = payload[0]
    var total_len = _tls_get_u24_be(payload, 1)
    var msg_seq = _tls_get_u16_be(payload, 4)
    var frag_off = _tls_get_u24_be(payload, 6)
    var frag_len = _tls_get_u24_be(payload, 9)
    if (
        frag_off != 0
        or frag_len != total_len
        or DTLS_HANDSHAKE_HEADER_BYTES + frag_len != len(payload)
    ):
        return (False, UInt8(0), UInt16(0), List[UInt8]())
    var body = List[UInt8](capacity=frag_len)
    for i in range(frag_len):
        body.append(payload[DTLS_HANDSHAKE_HEADER_BYTES + i])
    return (True, msg_type, msg_seq, body^)


comptime DTLS_FRAG_ERROR: Int = 0
comptime DTLS_FRAG_INCOMPLETE: Int = 1
comptime DTLS_FRAG_COMPLETE: Int = 2
comptime DTLS_MAX_FRAG_SLOTS: Int = 8
comptime DTLS_MAX_FRAG_MSG_BYTES: Int = 16384
comptime DTLS_MAX_MSG_SEQ: UInt16 = 32
comptime DTLS_MAX_COALESCED_HS_PER_RECORD: Int = 16


def _dtls_fragment_handshake_msg(
    msg_type: UInt8,
    msg_seq: UInt16,
    body: List[UInt8],
    max_frag_len: Int = 1152,
) -> List[List[UInt8]]:
    """Splits a DTLS 1.2 handshake message body into RFC 6347 §4.2.3 fragments `<= max_frag_len`."""
    var frags = List[List[UInt8]]()
    var total_len = len(body)
    var chunk_cap = max(16, max_frag_len)
    if total_len == 0 or total_len <= chunk_cap:
        frags.append(_dtls_build_handshake_msg(msg_type, msg_seq, body))
        return frags^
    var off = 0
    while off < total_len:
        var flen = min(chunk_cap, total_len - off)
        var out = List[UInt8](capacity=DTLS_HANDSHAKE_HEADER_BYTES + flen)
        out.append(msg_type)
        _tls_put_u24_be(out, total_len)
        _tls_put_u16_be(out, msg_seq)
        _tls_put_u24_be(out, off)
        _tls_put_u24_be(out, flen)
        for i in range(flen):
            out.append(body[off + i])
        frags.append(out^)
        off += flen
    return frags^


struct _DtlsFragSlot(Copyable, Movable):
    var active: Bool
    var msg_type: UInt8
    var msg_seq: UInt16
    var total_len: Int
    var buf: List[UInt8]
    var received: List[Bool]
    var received_count: Int
    var alloc_order: UInt64

    def __init__(out self):
        self.active = False
        self.msg_type = 0
        self.msg_seq = 0
        self.total_len = 0
        self.buf = List[UInt8]()
        self.received = List[Bool]()
        self.received_count = 0
        self.alloc_order = 0

    def __init__(out self, *, copy: Self):
        self.active = copy.active
        self.msg_type = copy.msg_type
        self.msg_seq = copy.msg_seq
        self.total_len = copy.total_len
        self.buf = copy.buf.copy()
        self.received = copy.received.copy()
        self.received_count = copy.received_count
        self.alloc_order = copy.alloc_order

    def reset(mut self):
        self.active = False
        self.msg_type = 0
        self.msg_seq = 0
        self.total_len = 0
        self.buf.clear()
        self.received.clear()
        self.received_count = 0
        self.alloc_order = 0


struct _DtlsFragReassembler(Copyable, Movable):
    """RFC 6347 §4.2.3/4.2.6 DTLS handshake fragment reassembly buffer supporting out-of-order,
    duplicate, and overlapping fragments for real browser certificates > MTU (bounded to 16 KiB)."""
    var slots: List[_DtlsFragSlot]
    var fragments_reassembled: Int
    var _alloc_counter: UInt64

    def __init__(out self):
        self.slots = List[_DtlsFragSlot](capacity=DTLS_MAX_FRAG_SLOTS)
        for _ in range(DTLS_MAX_FRAG_SLOTS):
            self.slots.append(_DtlsFragSlot())
        self.fragments_reassembled = 0
        self._alloc_counter = 0

    def __init__(out self, *, copy: Self):
        self.slots = copy.slots.copy()
        self.fragments_reassembled = copy.fragments_reassembled
        self._alloc_counter = copy._alloc_counter

    def reset(mut self):
        for i in range(len(self.slots)):
            self.slots[i].reset()

    def feed(
        mut self, payload: List[UInt8]
    ) -> Tuple[Int, UInt8, UInt16, List[UInt8], List[UInt8]]:
        """Ingests a DTLS handshake payload (fragmented or complete).
        Returns `(status, msg_type, msg_seq, body, canonical_unfragmented_hs_bytes)`."""
        if len(payload) < DTLS_HANDSHAKE_HEADER_BYTES:
            return (DTLS_FRAG_ERROR, UInt8(0), UInt16(0), List[UInt8](), List[UInt8]())
        var msg_type = payload[0]
        var total_len = _tls_get_u24_be(payload, 1)
        var msg_seq = _tls_get_u16_be(payload, 4)
        var frag_off = _tls_get_u24_be(payload, 6)
        var frag_len = _tls_get_u24_be(payload, 9)
        if (
            msg_seq > DTLS_MAX_MSG_SEQ
            or total_len > DTLS_MAX_FRAG_MSG_BYTES
            or frag_off < 0
            or frag_len < 0
            or frag_off + frag_len > total_len
            or DTLS_HANDSHAKE_HEADER_BYTES + frag_len != len(payload)
        ):
            return (DTLS_FRAG_ERROR, UInt8(0), UInt16(0), List[UInt8](), List[UInt8]())

        # Fast path: single unfragmented handshake message — clear any stale/poisoned slot for this msg_seq
        if frag_off == 0 and frag_len == total_len:
            for i in range(len(self.slots)):
                if self.slots[i].active and self.slots[i].msg_seq == msg_seq:
                    self.slots[i].reset()
            var body = List[UInt8](capacity=frag_len)
            for i in range(frag_len):
                body.append(payload[DTLS_HANDSHAKE_HEADER_BYTES + i])
            var canonical = _dtls_build_handshake_msg(msg_type, msg_seq, body)
            return (DTLS_FRAG_COMPLETE, msg_type, msg_seq, body^, canonical^)

        # Reject zero-length fragment when total_len > 0 (prevents infinite stall)
        if frag_len == 0:
            return (DTLS_FRAG_ERROR, UInt8(0), UInt16(0), List[UInt8](), List[UInt8]())

        var slot_idx = -1
        var free_idx = -1
        var oldest_idx = 0
        var oldest_order = UInt64(0xFFFFFFFFFFFFFFFF)
        for i in range(len(self.slots)):
            if self.slots[i].active:
                if self.slots[i].msg_seq == msg_seq:
                    slot_idx = i
                    break
                if self.slots[i].alloc_order < oldest_order:
                    oldest_order = self.slots[i].alloc_order
                    oldest_idx = i
            elif free_idx < 0:
                free_idx = i

        if slot_idx >= 0:
            if (
                self.slots[slot_idx].msg_type != msg_type
                or self.slots[slot_idx].total_len != total_len
            ):
                return (DTLS_FRAG_ERROR, UInt8(0), UInt16(0), List[UInt8](), List[UInt8]())
        else:
            if free_idx >= 0:
                slot_idx = free_idx
            else:
                # Evict oldest stale slot so unauthenticated/abandoned fragments cannot exhaust the reassembler
                slot_idx = oldest_idx
                self.slots[slot_idx].reset()
            self._alloc_counter += 1
            self.slots[slot_idx].active = True
            self.slots[slot_idx].msg_type = msg_type
            self.slots[slot_idx].msg_seq = msg_seq
            self.slots[slot_idx].total_len = total_len
            self.slots[slot_idx].buf = List[UInt8](length=total_len, fill=UInt8(0))
            self.slots[slot_idx].received = List[Bool](length=total_len, fill=False)
            self.slots[slot_idx].received_count = 0
            self.slots[slot_idx].alloc_order = self._alloc_counter

        for i in range(frag_len):
            var dst_i = frag_off + i
            var b = payload[DTLS_HANDSHAKE_HEADER_BYTES + i]
            if not self.slots[slot_idx].received[dst_i]:
                self.slots[slot_idx].buf[dst_i] = b
                self.slots[slot_idx].received[dst_i] = True
                self.slots[slot_idx].received_count += 1
            elif self.slots[slot_idx].buf[dst_i] != b:
                # Conflicting overlapping fragment byte: fail closed!
                self.slots[slot_idx].reset()
                return (DTLS_FRAG_ERROR, UInt8(0), UInt16(0), List[UInt8](), List[UInt8]())

        if self.slots[slot_idx].received_count == total_len:
            var body = self.slots[slot_idx].buf.copy()
            var canonical = _dtls_build_handshake_msg(msg_type, msg_seq, body)
            self.slots[slot_idx].reset()
            self.fragments_reassembled += 1
            return (DTLS_FRAG_COMPLETE, msg_type, msg_seq, body^, canonical^)

        return (DTLS_FRAG_INCOMPLETE, msg_type, msg_seq, List[UInt8](), List[UInt8]())


def _dtls_append_bytes(mut dst: List[UInt8], src: List[UInt8]):
    for i in range(len(src)):
        dst.append(src[i])


def _dtls_ske_sig_input(
    cli_rand: List[UInt8], srv_rand: List[UInt8], ec_params: List[UInt8]
) -> List[UInt8]:
    """RFC 5246 / RFC 8422 signed data for `ServerKeyExchange`: `client_random || server_random || params`."""
    var msg = List[UInt8](capacity=len(cli_rand) + len(srv_rand) + len(ec_params))
    _dtls_append_bytes(msg, cli_rand)
    _dtls_append_bytes(msg, srv_rand)
    _dtls_append_bytes(msg, ec_params)
    return msg^


def _hex_upper_byte(b: UInt8) -> String:
    comptime HEX = "0123456789ABCDEF"
    var hb = HEX.as_bytes()
    var out = List[UInt8](capacity=2)
    out.append(hb[Int((b >> 4) & 0x0F)])
    out.append(hb[Int(b & 0x0F)])
    return String(unsafe_from_utf8=out)


struct _SctpUnackedEntry(Copyable, Movable):
    """Unacked reliable SCTP DATA frame awaiting peer SACK cumulative-TSN acknowledgment."""
    var tsn: UInt32
    var channel_id: UInt16
    var ssn: UInt16
    var ordered: Bool
    var ppid: UInt32
    var payload: List[UInt8]
    var sent_ms: Float64
    var rtx_count: Int

    def __init__(
        out self,
        tsn: UInt32,
        channel_id: UInt16,
        ssn: UInt16,
        ordered: Bool,
        ppid: UInt32,
        payload: List[UInt8],
        sent_ms: Float64 = 0.0,
    ):
        self.tsn = tsn
        self.channel_id = channel_id
        self.ssn = ssn
        self.ordered = ordered
        self.ppid = ppid
        self.payload = payload.copy()
        self.sent_ms = sent_ms
        self.rtx_count = 0

    def __init__(out self, *, copy: Self):
        self.tsn = copy.tsn
        self.channel_id = copy.channel_id
        self.ssn = copy.ssn
        self.ordered = copy.ordered
        self.ppid = copy.ppid
        self.payload = copy.payload.copy()
        self.sent_ms = copy.sent_ms
        self.rtx_count = copy.rtx_count


comptime SCTP_MAX_ORDERED_RX_BUF: Int = 256
comptime SCTP_MAX_RX_TSN_WINDOW: Int = 512
comptime SCTP_MAX_RTX_COUNT: Int = 10
comptime SCTP_MAX_RTO_MS: Float64 = 60000.0


@always_inline
def _sctp_tsn_lt(a: UInt32, b: UInt32) -> Bool:
    """RFC 1982 serial-number comparison `a < b` (mod 2^32)."""
    return bitcast[DType.int32](a - b) < Int32(0)


@always_inline
def _sctp_tsn_le(a: UInt32, b: UInt32) -> Bool:
    """RFC 1982 serial-number comparison `a <= b` (mod 2^32)."""
    return a == b or bitcast[DType.int32](a - b) < Int32(0)


@always_inline
def _sctp_tsn_gt(a: UInt32, b: UInt32) -> Bool:
    """RFC 1982 serial-number comparison `a > b` (mod 2^32)."""
    return bitcast[DType.int32](a - b) > Int32(0)


@always_inline
def _sctp_ssn_lt(a: UInt16, b: UInt16) -> Bool:
    """RFC 1982 serial-number comparison `a < b` (mod 2^16)."""
    return bitcast[DType.int16](a - b) < Int16(0)


@always_inline
def _sctp_ssn_gt(a: UInt16, b: UInt16) -> Bool:
    """RFC 1982 serial-number comparison `a > b` (mod 2^16)."""
    return bitcast[DType.int16](a - b) > Int16(0)


struct WebRtcTransportSession(Movable):
    """Pure-Mojo WebRTC ICE-Lite + RFC 6347 DTLS 1.2 (HVR + ECDHE P-256/X25519 + ECDSA-SHA256/Ed25519 +
    0xC02B/0xCCA9 + RFC 6347 handshake fragment reassembly + mandatory SDP SHA-256 fingerprint pin +
    multi-packet flights + flight retransmission timer + 64-pkt anti-replay)
    + RFC 4960/3758 multi-chunk bundled SCTP/DCEP with SACK retransmit queue, RFC 1982 serial arithmetic, & bounded ordered RX buffer."""
    var ice_ufrag: String
    var ice_pwd: List[UInt8]
    var ice_nominated: Bool
    var remote_endpoint: NetEndpoint
    var dtls: Tls13Session
    var dtls_cookie_secret: List[UInt8]
    var dtls_state: Int
    var dtls_tx_epoch: UInt16
    var dtls_rx_epoch: UInt16
    var dtls_hs_tx_seq: UInt64
    var dtls_hs_msg_seq: UInt16
    var dtls_hvr_sent: Int
    var dtls_cookie_verified: Bool
    var dtls_server_finished_verified: Bool
    var dtls_rx_replay: DtlsReplayWindow
    var dtls_client_random: List[UInt8]
    var dtls_server_random: List[UInt8]
    var dtls_x25519_priv: List[UInt8]
    var dtls_x25519_pub: List[UInt8]
    var dtls_p256_cert_priv: List[UInt8]
    var dtls_p256_cert_der: List[UInt8]
    var dtls_p256_eph_priv: List[UInt8]
    var dtls_p256_eph_pub: List[UInt8]
    var dtls_master_secret: List[UInt8]
    var dtls_transcript: List[UInt8]
    # SDP SHA-256 certificate fingerprint pin & cipher/group/signature negotiation
    var expected_sdp_fingerprint_hex: String
    var allow_unpinned_dtls: Bool
    var dtls_peer_cert_fingerprint_hex: String
    var dtls_use_p256_cert: Bool
    var dtls_preferred_cipher: UInt16
    var dtls_negotiated_cipher: UInt16
    var dtls_preferred_group: UInt16
    var dtls_negotiated_group: UInt16
    var dtls_negotiated_sig_alg: UInt16
    var dtls_max_hs_frag_bytes: Int
    var dtls_frag_reassembler: _DtlsFragReassembler
    # Persistent multi-packet DTLS flight assembly state (survives across multiple UDP datagrams)
    var dtls_saw_cke: Bool
    var dtls_saw_ccs: Bool
    var dtls_saw_fin: Bool
    var dtls_saw_sh: Bool
    var dtls_saw_cert: Bool
    var dtls_saw_ske: Bool
    var dtls_saw_shd: Bool
    var dtls_saw_srv_ccs: Bool
    var dtls_saw_srv_fin: Bool
    var dtls_flight5_sent: Bool
    var dtls_srv_ed_pub: List[UInt8]
    var dtls_srv_x_pub: List[UInt8]
    var dtls_srv_p256_cert_pub: List[UInt8]
    var dtls_srv_p256_eph_pub: List[UInt8]
    # Canonical Flight 4 buffers for out-of-order UDP delivery (SH, Cert, SKE, SHD)
    var dtls_sh_canon: List[UInt8]
    var dtls_cert_canon: List[UInt8]
    var dtls_ske_canon: List[UInt8]
    var dtls_shd_canon: List[UInt8]
    var dtls_ske_raw_body: List[UInt8]
    var dtls_ske_verified: Bool
    # RFC 6347 §4.2.4.1 DTLS flight retransmission timer state
    var dtls_last_flight: List[UInt8]
    var dtls_rtx_active: Bool
    var dtls_rtx_elapsed_ms: Float64
    var dtls_rtx_timeout_ms: Float64
    var dtls_rtx_count: Int
    var dtls_max_rtx: Int
    # WebBridgeGateway `(session_token, peer_id)` return-bridging state (`#091`)
    var bridge_bound: Bool
    var bridge_session_token: UInt64
    var bridge_peer_id: Int
    var bridge_default_dst_peer: Int
    var bridge_channel_id: UInt16
    var sctp_local_port: UInt16
    var sctp_remote_port: UInt16
    var sctp_local_vtag: UInt32
    var sctp_peer_vtag: UInt32
    var sctp_associated: Bool
    var cumulative_tsn_ack: UInt32
    var sctp_peer_cum_tsn_ack: UInt32
    var next_tsn: UInt32
    var next_ssn: UInt16
    var sctp_next_ssn_by_channel: Dict[UInt16, UInt16]
    var sctp_rx_tsn_ooo: List[UInt32]
    var sctp_sack_pending: Bool
    var sctp_rtx_drops: Int
    var sctp_unacked_queue: List[_SctpUnackedEntry]
    var sctp_rtx_timeout_ms: Float64
    var sctp_retransmissions: Int
    var sctp_sacks_received: Int
    var sctp_expected_ordered_ssn: Dict[Int, UInt16]
    var sctp_ordered_rx_buf: List[DataChannelFrame]
    var sctp_ready_rx_frames: List[DataChannelFrame]
    var stun_bindings_served: Int
    var frames_sent: Int
    var frames_received: Int
    var sacks_sent: Int
    var forward_tsns_sent: Int
    var sctp_init_acks_sent: Int
    var dcep_channels_opened: Int
    var dcep_acks_sent: Int
    var dcep_acks_received: Int
    var last_dcep_label: String

    def __init__(
        out self,
        is_server: Bool = True,
        ice_ufrag: String = String("flint-ice"),
        ice_pwd: List[UInt8] = List[UInt8](),
        allow_unpinned_dtls: Bool = False,
        use_p256: Bool = False,
    ):
        self.ice_ufrag = ice_ufrag
        if len(ice_pwd) > 0:
            self.ice_pwd = ice_pwd.copy()
        else:
            var def_pwd = String("flint-webrtc-ice-pwd-v10")
            self.ice_pwd = List[UInt8](capacity=def_pwd.byte_length())
            for i in range(def_pwd.byte_length()):
                self.ice_pwd.append(def_pwd.as_bytes()[i])
        self.ice_nominated = False
        self.remote_endpoint = NetEndpoint()
        self.dtls = Tls13Session(is_server=is_server)
        self.dtls_cookie_secret = List[UInt8]()
        _ = fill_secure_random(self.dtls_cookie_secret, 32)
        self.dtls_state = DTLS_STATE_INIT
        self.dtls_tx_epoch = UInt16(0)
        self.dtls_rx_epoch = UInt16(0)
        self.dtls_hs_tx_seq = 0
        self.dtls_hs_msg_seq = 0
        self.dtls_hvr_sent = 0
        self.dtls_cookie_verified = False
        self.dtls_server_finished_verified = False
        self.dtls_rx_replay = DtlsReplayWindow()
        self.dtls_client_random = List[UInt8]()
        self.dtls_server_random = List[UInt8]()
        self.dtls_x25519_priv = List[UInt8]()
        self.dtls_x25519_pub = List[UInt8]()
        self.dtls_p256_cert_priv = List[UInt8]()
        self.dtls_p256_cert_der = List[UInt8]()
        self.dtls_p256_eph_priv = List[UInt8]()
        self.dtls_p256_eph_pub = List[UInt8]()
        self.dtls_master_secret = List[UInt8]()
        self.dtls_transcript = List[UInt8]()
        self.expected_sdp_fingerprint_hex = String()
        self.allow_unpinned_dtls = allow_unpinned_dtls
        self.dtls_peer_cert_fingerprint_hex = String()
        self.dtls_use_p256_cert = use_p256
        self.dtls_preferred_cipher = (
            DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256
            if use_p256
            else DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256
        )
        self.dtls_negotiated_cipher = self.dtls_preferred_cipher
        self.dtls_preferred_group = TLS_GROUP_SECP256R1 if use_p256 else TLS_GROUP_X25519
        self.dtls_negotiated_group = self.dtls_preferred_group
        self.dtls_negotiated_sig_alg = (
            TLS_SIG_ECDSA_SECP256R1_SHA256 if use_p256 else TLS_SIG_ED25519
        )
        self.dtls_max_hs_frag_bytes = 1152
        self.dtls_frag_reassembler = _DtlsFragReassembler()
        self.dtls_saw_cke = False
        self.dtls_saw_ccs = False
        self.dtls_saw_fin = False
        self.dtls_saw_sh = False
        self.dtls_saw_cert = False
        self.dtls_saw_ske = False
        self.dtls_saw_shd = False
        self.dtls_saw_srv_ccs = False
        self.dtls_saw_srv_fin = False
        self.dtls_flight5_sent = False
        self.dtls_srv_ed_pub = List[UInt8]()
        self.dtls_srv_x_pub = List[UInt8]()
        self.dtls_srv_p256_cert_pub = List[UInt8]()
        self.dtls_srv_p256_eph_pub = List[UInt8]()
        self.dtls_sh_canon = List[UInt8]()
        self.dtls_cert_canon = List[UInt8]()
        self.dtls_ske_canon = List[UInt8]()
        self.dtls_shd_canon = List[UInt8]()
        self.dtls_ske_raw_body = List[UInt8]()
        self.dtls_ske_verified = False
        self.dtls_last_flight = List[UInt8]()
        self.dtls_rtx_active = False
        self.dtls_rtx_elapsed_ms = 0.0
        self.dtls_rtx_timeout_ms = 1000.0
        self.dtls_rtx_count = 0
        self.dtls_max_rtx = 5
        self.bridge_bound = False
        self.bridge_session_token = 0
        self.bridge_peer_id = 0
        self.bridge_default_dst_peer = 0
        self.bridge_channel_id = 0
        self.sctp_local_port = 5000
        self.sctp_remote_port = 5000
        self.sctp_local_vtag = UInt32(0x464C4E54) if is_server else UInt32(0x57525443)
        self.sctp_peer_vtag = UInt32(0x57525443) if is_server else UInt32(0x464C4E54)
        self.sctp_associated = False
        self.cumulative_tsn_ack = 0
        self.sctp_peer_cum_tsn_ack = 0
        self.next_tsn = 1
        self.next_ssn = 0
        self.sctp_next_ssn_by_channel = Dict[UInt16, UInt16]()
        self.sctp_rx_tsn_ooo = List[UInt32]()
        self.sctp_sack_pending = False
        self.sctp_rtx_drops = 0
        self.sctp_unacked_queue = List[_SctpUnackedEntry]()
        self.sctp_rtx_timeout_ms = 250.0
        self.sctp_retransmissions = 0
        self.sctp_sacks_received = 0
        self.sctp_expected_ordered_ssn = Dict[Int, UInt16]()
        self.sctp_ordered_rx_buf = List[DataChannelFrame]()
        self.sctp_ready_rx_frames = List[DataChannelFrame]()
        self.stun_bindings_served = 0
        self.frames_sent = 0
        self.frames_received = 0
        self.sacks_sent = 0
        self.forward_tsns_sent = 0
        self.sctp_init_acks_sent = 0
        self.dcep_channels_opened = 0
        self.dcep_acks_sent = 0
        self.dcep_acks_received = 0
        self.last_dcep_label = String()

    def zeroize_secrets(mut self):
        """Wipes all ICE/DTLS private keys, master secret, cookie secret, and nested TLS/AEAD key material."""
        zeroize_bytes(self.ice_pwd)
        zeroize_bytes(self.dtls_cookie_secret)
        zeroize_bytes(self.dtls_x25519_priv)
        zeroize_bytes(self.dtls_p256_cert_priv)
        zeroize_bytes(self.dtls_p256_eph_priv)
        zeroize_bytes(self.dtls_master_secret)
        self.dtls.zeroize_secrets()

    def __deinit__(deinit self):
        zeroize_bytes(self.ice_pwd)
        zeroize_bytes(self.dtls_cookie_secret)
        zeroize_bytes(self.dtls_x25519_priv)
        zeroize_bytes(self.dtls_p256_cert_priv)
        zeroize_bytes(self.dtls_p256_eph_priv)
        zeroize_bytes(self.dtls_master_secret)
        self.dtls.zeroize_secrets()

    def set_expected_sdp_fingerprint(mut self, sdp_fingerprint_hex: String):
        """Pins the peer's RFC 8122 `a=fingerprint:sha-256 ...` value; mismatches fail the DTLS 1.2 handshake."""
        self.expected_sdp_fingerprint_hex = _tls_normalize_fp_hex(sdp_fingerprint_hex)

    def _arm_dtls_flight_timer(mut self, flight: List[UInt8]):
        self.dtls_last_flight = flight.copy()
        self.dtls_rtx_active = True
        self.dtls_rtx_elapsed_ms = 0.0
        self.dtls_rtx_timeout_ms = 1000.0
        self.dtls_rtx_count = 0

    def _disarm_dtls_flight_timer(mut self):
        self.dtls_rtx_active = False
        self.dtls_rtx_elapsed_ms = 0.0

    def poll_dtls_retransmit(mut self, dt_ms: Float64) -> Tuple[Bool, List[UInt8]]:
        """Advances RFC 6347 §4.2.4.1 DTLS flight retransmission timer with exponential backoff (1s..60s)."""
        if (
            not self.dtls_rtx_active
            or self.dtls.handshake_complete
            or len(self.dtls_last_flight) == 0
            or self.dtls_rtx_count >= self.dtls_max_rtx
        ):
            return (False, List[UInt8]())
        if dt_ms > 0.0:
            self.dtls_rtx_elapsed_ms += dt_ms
        if self.dtls_rtx_elapsed_ms >= self.dtls_rtx_timeout_ms:
            self.dtls_rtx_elapsed_ms = 0.0
            self.dtls_rtx_count += 1
            self.dtls_rtx_timeout_ms = min(60000.0, self.dtls_rtx_timeout_ms * 2.0)
            return (True, self.dtls_last_flight.copy())
        return (False, List[UInt8]())

    def _reset_dtls_flight_flags(mut self):
        self.dtls_saw_cke = False
        self.dtls_saw_ccs = False
        self.dtls_saw_fin = False
        self.dtls_saw_sh = False
        self.dtls_saw_cert = False
        self.dtls_saw_ske = False
        self.dtls_saw_shd = False
        self.dtls_saw_srv_ccs = False
        self.dtls_saw_srv_fin = False
        self.dtls_flight5_sent = False
        self.dtls_srv_ed_pub.clear()
        self.dtls_srv_x_pub.clear()
        self.dtls_srv_p256_cert_pub.clear()
        self.dtls_srv_p256_eph_pub.clear()
        self.dtls_sh_canon.clear()
        self.dtls_cert_canon.clear()
        self.dtls_ske_canon.clear()
        self.dtls_shd_canon.clear()
        self.dtls_ske_raw_body.clear()
        self.dtls_ske_verified = False
        self.dtls_frag_reassembler.reset()

    def _try_verify_buffered_ske(mut self) -> Bool:
        """Verifies buffered `ServerKeyExchange` once `ServerHello`, `Certificate`, and `SKE` are all present."""
        if self.dtls_ske_verified:
            return True
        if not (self.dtls_saw_sh and self.dtls_saw_cert and self.dtls_saw_ske):
            return True
        var body = self.dtls_ske_raw_body.copy()
        if len(body) < 40 or body[0] != UInt8(3):
            self.dtls_saw_ske = False
            self.dtls_ske_raw_body.clear()
            self.dtls_ske_canon.clear()
            return False
        var grp = _tls_get_u16_be(body, 1)
        var plen = Int(body[3])
        if 4 + plen + 4 > len(body):
            self.dtls_saw_ske = False
            self.dtls_ske_raw_body.clear()
            self.dtls_ske_canon.clear()
            return False
        var ec_params = List[UInt8](capacity=4 + plen)
        for i in range(4 + plen):
            ec_params.append(body[i])
        var srv_eph_pub = List[UInt8](capacity=plen)
        for i in range(plen):
            srv_eph_pub.append(body[4 + i])
        if grp == TLS_GROUP_X25519:
            if plen != 32:
                self.dtls_saw_ske = False
                self.dtls_ske_raw_body.clear()
                self.dtls_ske_canon.clear()
                return False
        elif grp == TLS_GROUP_SECP256R1:
            if plen != P256_PUBLIC_BYTES or not p256_validate_point(srv_eph_pub):
                self.dtls_saw_ske = False
                self.dtls_ske_raw_body.clear()
                self.dtls_ske_canon.clear()
                return False
        else:
            self.dtls_saw_ske = False
            self.dtls_ske_raw_body.clear()
            self.dtls_ske_canon.clear()
            return False

        var sig_alg = _tls_get_u16_be(body, 4 + plen)
        var sig_len = Int(_tls_get_u16_be(body, 6 + plen))
        if 8 + plen + sig_len > len(body):
            self.dtls_saw_ske = False
            self.dtls_ske_raw_body.clear()
            self.dtls_ske_canon.clear()
            return False
        var sig = List[UInt8](capacity=sig_len)
        for i in range(sig_len):
            sig.append(body[8 + plen + i])
        var sig_msg = _dtls_ske_sig_input(
            self.dtls_client_random, self.dtls_server_random, ec_params
        )
        if sig_alg == TLS_SIG_ED25519:
            if sig_len != 64 or len(self.dtls_srv_ed_pub) != 32:
                self.dtls_saw_ske = False
                self.dtls_ske_raw_body.clear()
                self.dtls_ske_canon.clear()
                return False
            if not ed25519_verify(self.dtls_srv_ed_pub, sig_msg, sig):
                self.dtls_saw_ske = False
                self.dtls_ske_raw_body.clear()
                self.dtls_ske_canon.clear()
                return False
        elif sig_alg == TLS_SIG_ECDSA_SECP256R1_SHA256:
            if len(self.dtls_srv_p256_cert_pub) != P256_PUBLIC_BYTES:
                self.dtls_saw_ske = False
                self.dtls_ske_raw_body.clear()
                self.dtls_ske_canon.clear()
                return False
            if not p256_ecdsa_verify_der(self.dtls_srv_p256_cert_pub, sha256(sig_msg), sig):
                self.dtls_saw_ske = False
                self.dtls_ske_raw_body.clear()
                self.dtls_ske_canon.clear()
                return False
        else:
            self.dtls_saw_ske = False
            self.dtls_ske_raw_body.clear()
            self.dtls_ske_canon.clear()
            return False
        self.dtls_negotiated_group = grp
        self.dtls_negotiated_sig_alg = sig_alg
        if grp == TLS_GROUP_SECP256R1:
            self.dtls_srv_p256_eph_pub = srv_eph_pub^
            self.dtls_srv_x_pub.clear()
        else:
            self.dtls_srv_x_pub = srv_eph_pub^
            self.dtls_srv_p256_eph_pub.clear()
        self.dtls_ske_verified = True
        return True

    def _ensure_p256_server_cert(mut self, common_name: String = String("flint.local")) -> Bool:
        if len(self.dtls_p256_cert_priv) == P256_SCALAR_BYTES and len(self.dtls_p256_cert_der) > 80:
            return True
        if len(self.dtls_p256_cert_priv) != P256_SCALAR_BYTES:
            self.dtls_p256_cert_priv = p256_generate_private()
            if len(self.dtls_p256_cert_priv) != P256_SCALAR_BYTES:
                return False
        self.dtls_p256_cert_der = build_x509_p256_cert_der(self.dtls_p256_cert_priv, common_name)
        return len(self.dtls_p256_cert_der) > 80

    def enable_p256_ecdsa(mut self, common_name: String = String("flint.local")) -> Bool:
        """Enables browser-interop NIST P-256 (`secp256r1` 0x0017) ECDHE + ECDSA-SHA256 (`0x0403`)
        + `TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256` (`0xC02B`) on this WebRTC DTLS 1.2 session."""
        self.dtls_use_p256_cert = True
        self.dtls_preferred_cipher = DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256
        self.dtls_negotiated_cipher = DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256
        self.dtls_preferred_group = TLS_GROUP_SECP256R1
        self.dtls_negotiated_group = TLS_GROUP_SECP256R1
        self.dtls_negotiated_sig_alg = TLS_SIG_ECDSA_SECP256R1_SHA256
        if self.dtls.is_server:
            return self._ensure_p256_server_cert(common_name)
        return True

    def _compute_dtls_cookie(self, sender: NetEndpoint) -> List[UInt8]:
        var msg = List[UInt8](capacity=18)
        for s in range(8):
            msg.append(UInt8((sender.addr_hi >> UInt64(s * 8)) & 0xFF))
        for s in range(8):
            msg.append(UInt8((sender.addr_lo >> UInt64(s * 8)) & 0xFF))
        _tls_put_u16_be(msg, sender.port)
        var mac = hmac_sha256(self.dtls_cookie_secret, msg)
        var out = List[UInt8](capacity=16)
        for i in range(16):
            out.append(mac[i])
        return out^

    def _derive_dtls12_keys(mut self, pms: List[UInt8]) -> Bool:
        """RFC 5246 §6.3 + RFC 7905 / RFC 5288 key schedule: derives 48B `master_secret` &
        either 88B ChaCha20-Poly1305 (0xCCA9) or 40B AES-128-GCM (0xC02B) key block."""
        if len(pms) != 32 or is_all_zero(pms) or len(self.dtls_client_random) != 32 or len(self.dtls_server_random) != 32:
            return False
        var ms_seed = List[UInt8](capacity=64)
        _dtls_append_bytes(ms_seed, self.dtls_client_random)
        _dtls_append_bytes(ms_seed, self.dtls_server_random)
        self.dtls_master_secret = _dtls12_prf_sha256(pms, "master secret", ms_seed, 48)
        self.dtls.dtls_cipher_suite = self.dtls_negotiated_cipher

        var kb_seed = List[UInt8](capacity=64)
        _dtls_append_bytes(kb_seed, self.dtls_server_random)
        _dtls_append_bytes(kb_seed, self.dtls_client_random)

        if self.dtls_negotiated_cipher == DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256:
            var kb = _dtls12_prf_sha256(self.dtls_master_secret, "key expansion", kb_seed, 40)
            var cli_k = Array[UInt8, 16](fill=UInt8(0))
            var srv_k = Array[UInt8, 16](fill=UInt8(0))
            var cli_s = Array[UInt8, 4](fill=UInt8(0))
            var srv_s = Array[UInt8, 4](fill=UInt8(0))
            for i in range(16):
                cli_k[i] = kb[i]
                srv_k[i] = kb[16 + i]
            for i in range(4):
                cli_s[i] = kb[32 + i]
                srv_s[i] = kb[36 + i]
            if self.dtls.is_server:
                self.dtls.aes_tx_key = srv_k^
                self.dtls.aes_tx_salt = srv_s^
                self.dtls.aes_rx_key = cli_k^
                self.dtls.aes_rx_salt = cli_s^
            else:
                self.dtls.aes_tx_key = cli_k^
                self.dtls.aes_tx_salt = cli_s^
                self.dtls.aes_rx_key = srv_k^
                self.dtls.aes_rx_salt = srv_s^
            zeroize_bytes(kb)
        else:
            var kb = _dtls12_prf_sha256(self.dtls_master_secret, "key expansion", kb_seed, 88)
            var cli_key = List[UInt8](capacity=32)
            var srv_key = List[UInt8](capacity=32)
            var cli_iv = Array[UInt8, 12](fill=UInt8(0))
            var srv_iv = Array[UInt8, 12](fill=UInt8(0))
            for i in range(32):
                cli_key.append(kb[i])
                srv_key.append(kb[32 + i])
            for i in range(12):
                cli_iv[i] = kb[64 + i]
                srv_iv[i] = kb[76 + i]
            if self.dtls.is_server:
                self.dtls.tx_key = AeadKey.from_bytes(srv_key)
                self.dtls.tx_iv = srv_iv^
                self.dtls.rx_key = AeadKey.from_bytes(cli_key)
                self.dtls.rx_iv = cli_iv^
            else:
                self.dtls.tx_key = AeadKey.from_bytes(cli_key)
                self.dtls.tx_iv = cli_iv^
                self.dtls.rx_key = AeadKey.from_bytes(srv_key)
                self.dtls.rx_iv = srv_iv^
            zeroize_bytes(kb)
            zeroize_bytes(cli_key)
            zeroize_bytes(srv_key)
        self.dtls.tx_seq = 0
        self.dtls.rx_seq = 0
        return True

    def _wrap_dtls_epoch1(mut self, ctype: UInt8, seq: UInt64, pt: List[UInt8]) -> List[UInt8]:
        if self.dtls_negotiated_cipher == DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256:
            return _dtls_wrap_aes128_gcm_record(self.dtls.aes_tx_key, self.dtls.aes_tx_salt, ctype, UInt16(1), seq, pt)
        return _dtls_wrap_aead_record(self.dtls.tx_key, self.dtls.tx_iv, ctype, UInt16(1), seq, pt)

    def _unwrap_dtls_epoch(
        mut self, expected_epoch: UInt16, record: List[UInt8], offset: Int
    ) -> Tuple[Bool, UInt8, UInt16, UInt64, List[UInt8], Int]:
        if self.dtls_negotiated_cipher == DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256:
            return _dtls_unwrap_aes128_gcm_record(
                self.dtls.aes_rx_key, self.dtls.aes_rx_salt, expected_epoch, self.dtls_rx_replay, record, offset
            )
        return _dtls_unwrap_aead_record(
            self.dtls.rx_key, self.dtls.rx_iv, expected_epoch, self.dtls_rx_replay, record, offset
        )

    def _compute_finished_verify_data(self, label: String) -> List[UInt8]:
        var h = sha256(self.dtls_transcript)
        return _dtls12_prf_sha256(self.dtls_master_secret, label, h, 12)

    def cert_fingerprint_sha256(mut self) -> String:
        """Returns the RFC 8122 SHA-256 certificate fingerprint (`XX:XX:...`) for SDP `a=fingerprint`."""
        var cert_bytes: List[UInt8]
        if self.dtls_use_p256_cert:
            _ = self._ensure_p256_server_cert()
            cert_bytes = self.dtls_p256_cert_der.copy()
        else:
            _ = self.dtls._ensure_server_cert()
            cert_bytes = self.dtls.cert_der.copy()
        var digest = sha256(cert_bytes)
        var out = String("")
        for i in range(len(digest)):
            if i > 0:
                out += ":"
            out += _hex_upper_byte(digest[i])
        return out

    def build_sdp_answer(
        mut self,
        offer_sdp: String,
        host_ip: String = String("127.0.0.1"),
        udp_port: Int = 7777,
    ) -> String:
        """Generates a WebRTC SDP answer containing `a=fingerprint:sha-256`, `a=ice-ufrag`, `a=ice-pwd`,
        `a=ice-lite`, and `m=application ... UDP/DTLS/SCTP webrtc-datachannel`."""
        _ = offer_sdp
        var fp = self.cert_fingerprint_sha256()
        var pwd_str = String(unsafe_from_utf8=self.ice_pwd)
        return (
            "v=0\r\n"
            + "o=- 4611731400430051336 2 IN IP4 " + host_ip + "\r\n"
            + "s=flint-webrtc\r\n"
            + "t=0 0\r\n"
            + "a=ice-lite\r\n"
            + "a=group:BUNDLE 0\r\n"
            + "m=application " + String(udp_port) + " UDP/DTLS/SCTP webrtc-datachannel\r\n"
            + "c=IN IP4 " + host_ip + "\r\n"
            + "a=mid:0\r\n"
            + "a=ice-ufrag:" + self.ice_ufrag + "\r\n"
            + "a=ice-pwd:" + pwd_str + "\r\n"
            + "a=fingerprint:sha-256 " + fp + "\r\n"
            + "a=setup:passive\r\n"
            + "a=sctp-port:" + String(Int(self.sctp_local_port)) + "\r\n"
            + "a=candidate:1 1 UDP 2130706431 " + host_ip + " " + String(udp_port) + " typ host\r\n"
        )

    def build_sdp_answer_json(
        mut self,
        offer_json: String,
        host_ip: String = String("127.0.0.1"),
        udp_port: Int = 7777,
    ) -> String:
        """Wraps `build_sdp_answer` in signaling JSON with `a=fingerprint` & `a=ice-ufrag` escaped cleanly."""
        var sdp = self.build_sdp_answer(offer_json, host_ip, udp_port)
        var fp = self.cert_fingerprint_sha256()
        var esc = String("")
        var sb = sdp.as_bytes()
        for i in range(len(sb)):
            var c = sb[i]
            if c == UInt8(13):
                esc += "\\r"
            elif c == UInt8(10):
                esc += "\\n"
            elif c == UInt8(ord('"')):
                esc += '\\"'
            else:
                var tmp = List[UInt8](capacity=1)
                tmp.append(c)
                esc += String(unsafe_from_utf8=tmp)
        return (
            '{"type":"answer","sdp":"'
            + esc
            + '","fingerprint":"sha-256 '
            + fp
            + '","iceUfrag":"'
            + self.ice_ufrag
            + '"}'
        )

    def build_dtls_client_hello(
        mut self,
        cookie: List[UInt8] = List[UInt8](),
        sni_host: String = String("rtc.flint.dev"),
    ) -> List[UInt8]:
        """Builds an RFC 6347 §4.2.1 DTLS 1.2 `ClientHello` record (`0xFEFD`, 32B random, cookie,
        `TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256`, X25519 + Ed25519 extensions)."""
        _ = sni_host
        if len(self.dtls_client_random) != 32:
            self.dtls_client_random = List[UInt8]()
            _ = fill_secure_random(self.dtls_client_random, 32)
        var c_len = min(255, len(cookie))
        var body = List[UInt8](capacity=64 + c_len)
        _tls_put_u16_be(body, DTLS_VERSION_1_2)
        _dtls_append_bytes(body, self.dtls_client_random)
        body.append(UInt8(0))  # session_id length = 0
        body.append(UInt8(c_len))
        for i in range(c_len):
            body.append(cookie[i])
        # Cipher suites: advertise preferred suite first (0xCCA9 ChaCha20-Poly1305 & 0xC02B AES-128-GCM)
        if self.dtls_preferred_cipher == DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256:
            _tls_put_u16_be(body, UInt16(4))
            _tls_put_u16_be(body, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)
            _tls_put_u16_be(body, DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256)
        else:
            _tls_put_u16_be(body, UInt16(4))
            _tls_put_u16_be(body, DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256)
            _tls_put_u16_be(body, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)
        # Compression methods: null (0x00)
        body.append(UInt8(1))
        body.append(UInt8(0))
        # Extensions: supported_groups (0x000A: P-256 + X25519), ec_point_formats (0x000B: uncompressed),
        # and signature_algorithms (0x000D: ecdsa_secp256r1_sha256 + ed25519)
        var prefer_p256 = (
            self.dtls_use_p256_cert or self.dtls_preferred_group == TLS_GROUP_SECP256R1
        )
        # Total ext bytes: 10 (supported_groups) + 6 (ec_point_formats) + 10 (signature_algorithms) = 26
        _tls_put_u16_be(body, UInt16(26))
        _tls_put_u16_be(body, UInt16(0x000A))
        _tls_put_u16_be(body, UInt16(6))
        _tls_put_u16_be(body, UInt16(4))
        if prefer_p256:
            _tls_put_u16_be(body, TLS_GROUP_SECP256R1)
            _tls_put_u16_be(body, TLS_GROUP_X25519)
        else:
            _tls_put_u16_be(body, TLS_GROUP_X25519)
            _tls_put_u16_be(body, TLS_GROUP_SECP256R1)
        _tls_put_u16_be(body, UInt16(0x000B))
        _tls_put_u16_be(body, UInt16(2))
        body.append(UInt8(1))
        body.append(UInt8(0))  # uncompressed point format
        _tls_put_u16_be(body, UInt16(0x000D))
        _tls_put_u16_be(body, UInt16(6))
        _tls_put_u16_be(body, UInt16(4))
        if prefer_p256:
            _tls_put_u16_be(body, TLS_SIG_ECDSA_SECP256R1_SHA256)
            _tls_put_u16_be(body, TLS_SIG_ED25519)
        else:
            _tls_put_u16_be(body, TLS_SIG_ED25519)
            _tls_put_u16_be(body, TLS_SIG_ECDSA_SECP256R1_SHA256)

        var seq = self.dtls_hs_tx_seq
        var mseq = self.dtls_hs_msg_seq
        self.dtls_hs_tx_seq += 1
        self.dtls_hs_msg_seq += 1
        var hs_msg = _dtls_build_handshake_msg(TLS_HS_CLIENT_HELLO, mseq, body)
        self.dtls_transcript.clear()
        _dtls_append_bytes(self.dtls_transcript, hs_msg)
        self._reset_dtls_flight_flags()
        self.dtls_state = DTLS_STATE_CLIENT_HELLO_SENT
        var rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), seq, hs_msg)
        self._arm_dtls_flight_timer(rec)
        return rec^

    def handle_dtls_record(
        mut self, record: List[UInt8], sender: NetEndpoint
    ) -> Tuple[Bool, List[UInt8]]:
        """Advances the full RFC 6347 DTLS 1.2 handshake state machine across single or multi-packet UDP flights:
          Flight 1: ClientHello -> Flight 2: HelloVerifyRequest (stateless HMAC cookie)
          Flight 3: ClientHello(cookie) -> Flight 4: ServerHello + Certificate + ServerKeyExchange + ServerHelloDone
          Flight 5: ClientKeyExchange + ChangeCipherSpec + epoch-1 AEAD Finished
          Flight 6: ChangeCipherSpec + epoch-1 AEAD Server Finished."""
        if len(record) < DTLS_RECORD_HEADER_BYTES:
            return (False, List[UInt8]())

        if self.dtls.is_server:
            # Parse one or more DTLS records in this datagram (multi-packet flight state persists on self)
            var off = 0
            var progressed = False
            var responses = List[UInt8]()
            var sent_ch_reply = False
            while off + DTLS_RECORD_HEADER_BYTES <= len(record):
                var ctype = record[off]
                var ver = _tls_get_u16_be(record, off + 1)
                var epoch = _tls_get_u16_be(record, off + 3)
                var rec_len = Int(_tls_get_u16_be(record, off + 11))
                var next_off = off + DTLS_RECORD_HEADER_BYTES + rec_len
                if ver != DTLS_VERSION_1_2 or next_off > len(record):
                    return (False, List[UInt8]())

                if ctype == TLS_CONTENT_CHANGE_CIPHER and epoch == UInt16(0):
                    if rec_len != 1 or record[off + DTLS_RECORD_HEADER_BYTES] != UInt8(1):
                        return (False, List[UInt8]())
                    # Reject unauthenticated epoch-0 CCS before ClientKeyExchange or post-handshake!
                    if not self.dtls_saw_cke or self.dtls.handshake_complete:
                        return (False, List[UInt8]())
                    if not self.dtls_saw_ccs:
                        self.dtls_saw_ccs = True
                        self.dtls_rx_epoch = UInt16(1)
                        self.dtls_rx_replay.reset()
                    progressed = True
                    off = next_off
                    continue

                if ctype == TLS_CONTENT_HANDSHAKE and epoch == UInt16(0):
                    if rec_len < DTLS_HANDSHAKE_HEADER_BYTES:
                        return (False, List[UInt8]())
                    var raw_hs = List[UInt8](capacity=rec_len)
                    for i in range(rec_len):
                        raw_hs.append(record[off + DTLS_RECORD_HEADER_BYTES + i])
                    # RFC 6347 §4.1.1: Pre-validate framing of all coalesced handshake messages in this record
                    # (rejects truncated headers/fragments, trailing garbage bytes, and >16-message amplification DoS).
                    var scan_off = 0
                    var scan_count = 0
                    while scan_off < rec_len:
                        if scan_count >= DTLS_MAX_COALESCED_HS_PER_RECORD:
                            return (False, List[UInt8]())
                        if scan_off + DTLS_HANDSHAKE_HEADER_BYTES > rec_len:
                            return (False, List[UInt8]())
                        var s_flen = _tls_get_u24_be(raw_hs, scan_off + 9)
                        if scan_off + DTLS_HANDSHAKE_HEADER_BYTES + s_flen > rec_len:
                            return (False, List[UInt8]())
                        scan_off += DTLS_HANDSHAKE_HEADER_BYTES + s_flen
                        scan_count += 1

                    var hs_off = 0
                    while hs_off < rec_len:
                        var h_flen = _tls_get_u24_be(raw_hs, hs_off + 9)
                        var sub_len = DTLS_HANDSHAKE_HEADER_BYTES + h_flen
                        var sub_hs = List[UInt8](capacity=sub_len)
                        for si in range(sub_len):
                            sub_hs.append(raw_hs[hs_off + si])
                        hs_off += sub_len
                        # Pre-cookie hardening: reject fragmented epoch-0 handshake messages BEFORE touching reassembler!
                        if not self.dtls_cookie_verified:
                            var pre_total = _tls_get_u24_be(sub_hs, 1)
                            var pre_foff = _tls_get_u24_be(sub_hs, 6)
                            var pre_flen = _tls_get_u24_be(sub_hs, 9)
                            if pre_foff != 0 or pre_flen != pre_total:
                                return (False, List[UInt8]())
                        var parsed = self.dtls_frag_reassembler.feed(sub_hs)
                        if parsed[0] == DTLS_FRAG_ERROR:
                            return (False, List[UInt8]())
                        if parsed[0] == DTLS_FRAG_INCOMPLETE:
                            progressed = True
                            continue
                        var mtype = parsed[1]
                        ref body = parsed[3]
                        ref canon_hs = parsed[4]
                        if mtype == TLS_HS_CLIENT_HELLO:
                            # Reject duplicate/spoofed/late ClientHello once CKE has been processed or handshake is established
                            if sent_ch_reply or self.dtls.handshake_complete or self.dtls_saw_cke:
                                return (False, List[UInt8]())
                            # RFC 6347 §4.2.1: ver(2) | random(32) | sid_len(1)+sid | cookie_len(1)+cookie | suites | comp | exts
                            if len(body) < 36 or _tls_get_u16_be(body, 0) != DTLS_VERSION_1_2:
                                return (False, List[UInt8]())
                            var sid_len = Int(body[34])
                            var c_off = 35 + sid_len
                            if c_off + 1 > len(body):
                                return (False, List[UInt8]())
                            var c_len = Int(body[c_off])
                            if c_off + 1 + c_len > len(body):
                                return (False, List[UInt8]())
                            # Parse offered cipher suites (negotiate 0xCCA9 or 0xC02B)
                            var cs_off = c_off + 1 + c_len
                            var offers_chacha = False
                            var offers_aesgcm = False
                            var first_supported = UInt16(0)
                            var after_cs = cs_off
                            if cs_off + 2 <= len(body):
                                var cs_len = Int(_tls_get_u16_be(body, cs_off))
                                var p_cs = cs_off + 2
                                var cs_end = min(len(body), p_cs + cs_len)
                                after_cs = cs_end
                                while p_cs + 2 <= cs_end:
                                    var suite = _tls_get_u16_be(body, p_cs)
                                    if suite == DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256:
                                        offers_chacha = True
                                        if first_supported == UInt16(0):
                                            first_supported = suite
                                    elif suite == DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256:
                                        offers_aesgcm = True
                                        if first_supported == UInt16(0):
                                            first_supported = suite
                                    p_cs += 2
                            if not offers_chacha and not offers_aesgcm:
                                return (False, List[UInt8]())
                            var neg_cipher: UInt16
                            if (
                                self.dtls_preferred_cipher == DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256
                                and offers_aesgcm
                            ):
                                neg_cipher = DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256
                            elif first_supported != UInt16(0):
                                neg_cipher = first_supported
                            elif offers_chacha:
                                neg_cipher = DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256
                            else:
                                neg_cipher = DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256

                            # Parse compression methods & extensions (supported_groups 0x000A & signature_algorithms 0x000D)
                            var has_grp_ext = False
                            var offers_x25519 = False
                            var offers_p256 = False
                            var first_grp = UInt16(0)
                            var has_sig_ext = False
                            var offers_ed25519 = False
                            var offers_ecdsa_p256 = False
                            if after_cs + 1 <= len(body):
                                var comp_len = Int(body[after_cs])
                                var ext_off = after_cs + 1 + comp_len
                                if ext_off + 2 <= len(body):
                                    var exts_len = Int(_tls_get_u16_be(body, ext_off))
                                    var pe = ext_off + 2
                                    var ext_end = min(len(body), pe + exts_len)
                                    while pe + 4 <= ext_end:
                                        var etype = _tls_get_u16_be(body, pe)
                                        var elen = Int(_tls_get_u16_be(body, pe + 2))
                                        var edata = pe + 4
                                        if edata + elen > ext_end:
                                            break
                                        if etype == UInt16(0x000A) and elen >= 2:
                                            has_grp_ext = True
                                            var glist_len = Int(_tls_get_u16_be(body, edata))
                                            var pg = edata + 2
                                            var gend = min(edata + elen, pg + glist_len)
                                            while pg + 2 <= gend:
                                                var g = _tls_get_u16_be(body, pg)
                                                if g == TLS_GROUP_X25519:
                                                    offers_x25519 = True
                                                    if first_grp == UInt16(0):
                                                        first_grp = g
                                                elif g == TLS_GROUP_SECP256R1:
                                                    offers_p256 = True
                                                    if first_grp == UInt16(0):
                                                        first_grp = g
                                                pg += 2
                                        elif etype == UInt16(0x000D) and elen >= 2:
                                            has_sig_ext = True
                                            var slist_len = Int(_tls_get_u16_be(body, edata))
                                            var ps = edata + 2
                                            var send = min(edata + elen, ps + slist_len)
                                            while ps + 2 <= send:
                                                var s = _tls_get_u16_be(body, ps)
                                                if s == TLS_SIG_ED25519:
                                                    offers_ed25519 = True
                                                elif s == TLS_SIG_ECDSA_SECP256R1_SHA256:
                                                    offers_ecdsa_p256 = True
                                                ps += 2
                                        pe = edata + elen

                            # Negotiate ECDHE group (P-256 or X25519)
                            var neg_group = self.dtls_preferred_group
                            if has_grp_ext:
                                if not offers_x25519 and not offers_p256:
                                    return (False, List[UInt8]())
                                if self.dtls_preferred_group == TLS_GROUP_SECP256R1 and offers_p256:
                                    neg_group = TLS_GROUP_SECP256R1
                                elif self.dtls_preferred_group == TLS_GROUP_X25519 and offers_x25519:
                                    neg_group = TLS_GROUP_X25519
                                elif first_grp != UInt16(0):
                                    neg_group = first_grp
                                elif offers_p256:
                                    neg_group = TLS_GROUP_SECP256R1
                                else:
                                    neg_group = TLS_GROUP_X25519

                            # Negotiate ServerKeyExchange signature scheme matching server's pinned certificate
                            var neg_sig = TLS_SIG_ECDSA_SECP256R1_SHA256 if self.dtls_use_p256_cert else TLS_SIG_ED25519
                            if has_sig_ext:
                                if self.dtls_use_p256_cert and not offers_ecdsa_p256:
                                    return (False, List[UInt8]())
                                if not self.dtls_use_p256_cert and not offers_ed25519:
                                    return (False, List[UInt8]())

                            var expected_cookie = self._compute_dtls_cookie(sender)
                            var cookie_ok = False
                            if c_len == len(expected_cookie):
                                var got_cookie = List[UInt8](capacity=c_len)
                                for i in range(c_len):
                                    got_cookie.append(body[c_off + 1 + i])
                                cookie_ok = constant_time_eq(got_cookie, expected_cookie)
                            if not cookie_ok:
                                # Reject trailing coalesced messages after an unverified ClientHello (anti-amplification)
                                if hs_off < rec_len:
                                    return (False, List[UInt8]())
                                var hvr_body = List[UInt8](capacity=3 + len(expected_cookie))
                                _tls_put_u16_be(hvr_body, DTLS_VERSION_1_2)
                                hvr_body.append(UInt8(len(expected_cookie)))
                                _dtls_append_bytes(hvr_body, expected_cookie)
                                var rseq = self.dtls_hs_tx_seq
                                var mseq = self.dtls_hs_msg_seq
                                self.dtls_hs_tx_seq += 1
                                self.dtls_hs_msg_seq += 1
                                self.dtls_hvr_sent += 1
                                if self.dtls_state < DTLS_STATE_SERVER_FLIGHT_SENT:
                                    self.dtls_state = DTLS_STATE_HELLO_VERIFY_SENT
                                var hvr_rec = _dtls_wrap_handshake_epoch0(
                                    DTLS_HS_HELLO_VERIFY_REQUEST, mseq, rseq, hvr_body
                                )
                                _dtls_append_bytes(responses, hvr_rec)
                                sent_ch_reply = True
                                progressed = True
                                continue
                            # Valid cookie -> if this is a retransmitted ClientHello for an already-sent Flight 4,
                            # keep server_random, ephemeral key, negotiated cipher, transcript, and msg_seq stable by re-emitting Flight 4!
                            var incoming_cli_rnd = List[UInt8](capacity=32)
                            for i in range(32):
                                incoming_cli_rnd.append(body[2 + i])
                            if (
                                self.dtls_state == DTLS_STATE_SERVER_FLIGHT_SENT
                                and not self.dtls_saw_cke
                                and len(self.dtls_last_flight) > 0
                                and len(self.dtls_client_random) == 32
                                and constant_time_eq(incoming_cli_rnd, self.dtls_client_random)
                            ):
                                _dtls_append_bytes(responses, self.dtls_last_flight)
                                sent_ch_reply = True
                                progressed = True
                                continue

                            # Fresh Flight 3 -> emit RFC 6347 Flight 4: ServerHello + Certificate + ServerKeyExchange + ServerHelloDone
                            self._reset_dtls_flight_flags()
                            self.dtls_cookie_verified = True
                            self.remote_endpoint = sender
                            self.dtls_client_random = incoming_cli_rnd^
                            self.dtls_server_random = List[UInt8]()
                            _ = fill_secure_random(self.dtls_server_random, 32)
                            self.dtls_negotiated_cipher = neg_cipher
                            self.dtls_negotiated_group = neg_group
                            self.dtls_negotiated_sig_alg = neg_sig
                            if self.dtls_negotiated_group == TLS_GROUP_SECP256R1:
                                self.dtls_p256_eph_priv = p256_generate_private()
                                self.dtls_p256_eph_pub = p256_public_key(self.dtls_p256_eph_priv)
                                if len(self.dtls_p256_eph_pub) != P256_PUBLIC_BYTES:
                                    return (False, List[UInt8]())
                            else:
                                self.dtls_x25519_priv = List[UInt8]()
                                _ = fill_secure_random(self.dtls_x25519_priv, 32)
                                self.dtls_x25519_pub = x25519_public_key(self.dtls_x25519_priv)
                            if self.dtls_use_p256_cert:
                                if not self._ensure_p256_server_cert():
                                    return (False, List[UInt8]())
                            else:
                                if not self.dtls._ensure_server_cert():
                                    return (False, List[UInt8]())

                            self.dtls_transcript.clear()
                            _dtls_append_bytes(self.dtls_transcript, canon_hs)

                            var flight4 = List[UInt8](capacity=800)
                            # 1. ServerHello
                            var sh_body = List[UInt8](capacity=40)
                            _tls_put_u16_be(sh_body, DTLS_VERSION_1_2)
                            _dtls_append_bytes(sh_body, self.dtls_server_random)
                            sh_body.append(UInt8(0))  # session_id_len = 0
                            _tls_put_u16_be(sh_body, self.dtls_negotiated_cipher)
                            sh_body.append(UInt8(0))  # compression = null
                            _tls_put_u16_be(sh_body, UInt16(0))  # extensions_len = 0
                            var sh_hs = _dtls_build_handshake_msg(TLS_HS_SERVER_HELLO, self.dtls_hs_msg_seq, sh_body)
                            self.dtls_hs_msg_seq += 1
                            _dtls_append_bytes(self.dtls_transcript, sh_hs)
                            var sh_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), self.dtls_hs_tx_seq, sh_hs)
                            self.dtls_hs_tx_seq += 1
                            _dtls_append_bytes(flight4, sh_rec)

                            # 2. Certificate (X.509 P-256 or Ed25519 DER, auto-fragmented if > dtls_max_hs_frag_bytes)
                            var active_cert = (
                                self.dtls_p256_cert_der.copy()
                                if self.dtls_use_p256_cert
                                else self.dtls.cert_der.copy()
                            )
                            var cert_len = len(active_cert)
                            var cert_body = List[UInt8](capacity=6 + cert_len)
                            _tls_put_u24_be(cert_body, 3 + cert_len)
                            _tls_put_u24_be(cert_body, cert_len)
                            _dtls_append_bytes(cert_body, active_cert)
                            var cert_mseq = self.dtls_hs_msg_seq
                            self.dtls_hs_msg_seq += 1
                            # RFC 6347 §4.2.6: transcript hashes the canonical unfragmented message
                            var cert_canon_hs = _dtls_build_handshake_msg(TLS_HS_CERTIFICATE, cert_mseq, cert_body)
                            _dtls_append_bytes(self.dtls_transcript, cert_canon_hs)
                            var cert_frags = _dtls_fragment_handshake_msg(
                                TLS_HS_CERTIFICATE, cert_mseq, cert_body, self.dtls_max_hs_frag_bytes
                            )
                            for fi in range(len(cert_frags)):
                                var cert_rec = _dtls_wrap_plain_record(
                                    TLS_CONTENT_HANDSHAKE, UInt16(0), self.dtls_hs_tx_seq, cert_frags[fi]
                                )
                                self.dtls_hs_tx_seq += 1
                                _dtls_append_bytes(flight4, cert_rec)

                            # 3. ServerKeyExchange (ECDHE P-256 or X25519 + ECDSA-SHA256 or Ed25519 signature)
                            var ec_params = List[UInt8](capacity=70)
                            ec_params.append(UInt8(3))  # named_curve
                            _tls_put_u16_be(ec_params, self.dtls_negotiated_group)
                            if self.dtls_negotiated_group == TLS_GROUP_SECP256R1:
                                ec_params.append(UInt8(len(self.dtls_p256_eph_pub)))
                                _dtls_append_bytes(ec_params, self.dtls_p256_eph_pub)
                            else:
                                ec_params.append(UInt8(len(self.dtls_x25519_pub)))
                                _dtls_append_bytes(ec_params, self.dtls_x25519_pub)
                            var sig_msg = _dtls_ske_sig_input(
                                self.dtls_client_random, self.dtls_server_random, ec_params
                            )
                            var sig: List[UInt8]
                            if self.dtls_negotiated_sig_alg == TLS_SIG_ECDSA_SECP256R1_SHA256:
                                sig = p256_ecdsa_sign_der(self.dtls_p256_cert_priv, sha256(sig_msg))
                                if len(sig) == 0:
                                    return (False, List[UInt8]())
                            else:
                                sig = ed25519_sign(self.dtls.ed25519_seed, sig_msg)
                            var ske_body = List[UInt8](capacity=len(ec_params) + 4 + len(sig))
                            _dtls_append_bytes(ske_body, ec_params)
                            _tls_put_u16_be(ske_body, self.dtls_negotiated_sig_alg)
                            _tls_put_u16_be(ske_body, UInt16(len(sig)))
                            _dtls_append_bytes(ske_body, sig)
                            var ske_hs = _dtls_build_handshake_msg(DTLS_HS_SERVER_KEY_EXCHANGE, self.dtls_hs_msg_seq, ske_body)
                            self.dtls_hs_msg_seq += 1
                            _dtls_append_bytes(self.dtls_transcript, ske_hs)
                            var ske_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), self.dtls_hs_tx_seq, ske_hs)
                            self.dtls_hs_tx_seq += 1
                            _dtls_append_bytes(flight4, ske_rec)

                            # 4. ServerHelloDone
                            var shd_hs = _dtls_build_handshake_msg(DTLS_HS_SERVER_HELLO_DONE, self.dtls_hs_msg_seq, List[UInt8]())
                            self.dtls_hs_msg_seq += 1
                            _dtls_append_bytes(self.dtls_transcript, shd_hs)
                            var shd_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), self.dtls_hs_tx_seq, shd_hs)
                            self.dtls_hs_tx_seq += 1
                            _dtls_append_bytes(flight4, shd_rec)

                            self.dtls_state = DTLS_STATE_SERVER_FLIGHT_SENT
                            self._arm_dtls_flight_timer(flight4)
                            _dtls_append_bytes(responses, flight4)
                            sent_ch_reply = True
                            progressed = True
                            continue
                        elif mtype == DTLS_HS_CLIENT_KEY_EXCHANGE:
                            if not self.dtls_cookie_verified or self.dtls_state != DTLS_STATE_SERVER_FLIGHT_SENT:
                                return (False, List[UInt8]())
                            # Deduplicate retransmitted CKE so transcript and derived keys stay intact
                            if self.dtls_saw_cke:
                                progressed = True
                                continue
                            if len(body) < 33:
                                return (False, List[UInt8]())
                            var klen = Int(body[0])
                            var pms: List[UInt8]
                            if self.dtls_negotiated_group == TLS_GROUP_SECP256R1:
                                if klen != P256_PUBLIC_BYTES or len(body) != 1 + P256_PUBLIC_BYTES:
                                    return (False, List[UInt8]())
                                var cli_pub65 = List[UInt8](capacity=P256_PUBLIC_BYTES)
                                for i in range(P256_PUBLIC_BYTES):
                                    cli_pub65.append(body[1 + i])
                                var ecdh_res = p256_ecdh(self.dtls_p256_eph_priv, cli_pub65)
                                if not ecdh_res[0]:
                                    return (False, List[UInt8]())
                                pms = ecdh_res[1].copy()
                                zeroize_bytes(ecdh_res[1])
                            else:
                                if klen != 32 or len(body) != 33:
                                    return (False, List[UInt8]())
                                var cli_pub = List[UInt8](capacity=32)
                                for i in range(32):
                                    cli_pub.append(body[1 + i])
                                pms = x25519(self.dtls_x25519_priv, cli_pub)
                            _dtls_append_bytes(self.dtls_transcript, canon_hs)
                            var derived = self._derive_dtls12_keys(pms)
                            zeroize_bytes(pms)
                            if not derived:
                                return (False, List[UInt8]())
                            zeroize_bytes(self.dtls_p256_eph_priv)
                            self.dtls_p256_eph_priv.clear()
                            zeroize_bytes(self.dtls_x25519_priv)
                            self.dtls_x25519_priv.clear()
                            self.dtls_saw_cke = True
                            progressed = True
                            continue
                        return (False, List[UInt8]())
                    off = next_off
                    continue

                if ctype == TLS_CONTENT_HANDSHAKE and epoch == UInt16(1) and self.dtls_saw_ccs:
                    var dec = self._unwrap_dtls_epoch(UInt16(1), record, off)
                    if not dec[0] or dec[1] != TLS_CONTENT_HANDSHAKE:
                        return (False, List[UInt8]())
                    var f_hs = _dtls_parse_handshake_msg(dec[4])
                    if not f_hs[0] or f_hs[1] != TLS_HS_FINISHED or len(f_hs[3]) != 12:
                        return (False, List[UInt8]())
                    var expected_cfin = self._compute_finished_verify_data("client finished")
                    if not constant_time_eq(f_hs[3], expected_cfin):
                        return (False, List[UInt8]())
                    _dtls_append_bytes(self.dtls_transcript, dec[4])
                    self.dtls_saw_fin = True
                    progressed = True
                    off = dec[5]
                    continue

                return (False, List[UInt8]())

            if off != len(record):
                return (False, List[UInt8]())

            if self.dtls_saw_cke and self.dtls_saw_ccs and self.dtls_saw_fin and not self.dtls.handshake_complete:
                # Emit RFC 6347 Flight 6: ChangeCipherSpec (epoch 0) + AEAD-encrypted Server Finished (epoch 1)
                var flight6 = List[UInt8](capacity=96)
                var ccs_body = List[UInt8](capacity=1)
                ccs_body.append(UInt8(1))
                var ccs_rec = _dtls_wrap_plain_record(
                    TLS_CONTENT_CHANGE_CIPHER, UInt16(0), self.dtls_hs_tx_seq, ccs_body
                )
                self.dtls_hs_tx_seq += 1
                _dtls_append_bytes(flight6, ccs_rec)

                var sfin_vd = self._compute_finished_verify_data("server finished")
                var sfin_hs = _dtls_build_handshake_msg(TLS_HS_FINISHED, self.dtls_hs_msg_seq, sfin_vd)
                self.dtls_hs_msg_seq += 1
                self.dtls_tx_epoch = UInt16(1)
                var sfin_seq = self.dtls.tx_seq
                self.dtls.tx_seq += 1
                var sfin_rec = self._wrap_dtls_epoch1(TLS_CONTENT_HANDSHAKE, sfin_seq, sfin_hs)
                _dtls_append_bytes(flight6, sfin_rec)
                self.dtls_state = DTLS_STATE_ESTABLISHED
                self.dtls.handshake_complete = True
                self._disarm_dtls_flight_timer()
                _dtls_append_bytes(responses, flight6)
                return (True, responses^)
            if len(responses) > 0:
                return (True, responses^)
            return (progressed, List[UInt8]())
        else:
            # Client: handle HVR (Flight 2), ServerHello..ServerHelloDone (Flight 4 across 1..N datagrams,
            # including RFC 6347 §4.1.1 coalesced multi-message handshake records),
            # or Server CCS+Finished (Flight 6 across 1..2 datagrams)
            var off = 0
            var progressed = False
            var responses = List[UInt8]()
            var sent_hvr_reply = False

            while off + DTLS_RECORD_HEADER_BYTES <= len(record):
                var ctype = record[off]
                var ver = _tls_get_u16_be(record, off + 1)
                var epoch = _tls_get_u16_be(record, off + 3)
                var rec_len = Int(_tls_get_u16_be(record, off + 11))
                var next_off = off + DTLS_RECORD_HEADER_BYTES + rec_len
                if ver != DTLS_VERSION_1_2 or next_off > len(record):
                    return (False, List[UInt8]())

                if ctype == TLS_CONTENT_CHANGE_CIPHER and epoch == UInt16(0):
                    if rec_len != 1 or record[off + DTLS_RECORD_HEADER_BYTES] != UInt8(1):
                        return (False, List[UInt8]())
                    if not self.dtls_flight5_sent or self.dtls.handshake_complete:
                        return (False, List[UInt8]())
                    if not self.dtls_saw_srv_ccs:
                        self.dtls_saw_srv_ccs = True
                        self.dtls_rx_epoch = UInt16(1)
                    progressed = True
                    off = next_off
                    continue

                if ctype == TLS_CONTENT_HANDSHAKE and epoch == UInt16(0):
                    if rec_len < DTLS_HANDSHAKE_HEADER_BYTES:
                        return (False, List[UInt8]())
                    var raw_hs = List[UInt8](capacity=rec_len)
                    for i in range(rec_len):
                        raw_hs.append(record[off + DTLS_RECORD_HEADER_BYTES + i])
                    # RFC 6347 §4.1.1: Pre-validate framing of all coalesced handshake messages in this record
                    var scan_off = 0
                    var scan_count = 0
                    while scan_off < rec_len:
                        if scan_count >= DTLS_MAX_COALESCED_HS_PER_RECORD:
                            return (False, List[UInt8]())
                        if scan_off + DTLS_HANDSHAKE_HEADER_BYTES > rec_len:
                            return (False, List[UInt8]())
                        var s_flen = _tls_get_u24_be(raw_hs, scan_off + 9)
                        if scan_off + DTLS_HANDSHAKE_HEADER_BYTES + s_flen > rec_len:
                            return (False, List[UInt8]())
                        scan_off += DTLS_HANDSHAKE_HEADER_BYTES + s_flen
                        scan_count += 1

                    var hs_off = 0
                    while hs_off < rec_len:
                        var h_flen = _tls_get_u24_be(raw_hs, hs_off + 9)
                        var sub_len = DTLS_HANDSHAKE_HEADER_BYTES + h_flen
                        var sub_hs = List[UInt8](capacity=sub_len)
                        for si in range(sub_len):
                            sub_hs.append(raw_hs[hs_off + si])
                        hs_off += sub_len
                        var parsed = self.dtls_frag_reassembler.feed(sub_hs)
                        if parsed[0] == DTLS_FRAG_ERROR:
                            return (False, List[UInt8]())
                        if parsed[0] == DTLS_FRAG_INCOMPLETE:
                            progressed = True
                            continue
                        var mtype = parsed[1]
                        ref body = parsed[3]
                        ref canon_hs = parsed[4]
                        if mtype == DTLS_HS_HELLO_VERIFY_REQUEST:
                            if (
                                sent_hvr_reply
                                or self.dtls_state != DTLS_STATE_CLIENT_HELLO_SENT
                                or self.dtls_saw_sh
                                or self.dtls_saw_cert
                                or self.dtls_saw_ske
                                or self.dtls_saw_shd
                                or self.dtls.handshake_complete
                            ):
                                return (False, List[UInt8]())
                            if len(body) < 3 or _tls_get_u16_be(body, 0) != DTLS_VERSION_1_2:
                                return (False, List[UInt8]())
                            var c_len = Int(body[2])
                            if 3 + c_len > len(body):
                                return (False, List[UInt8]())
                            var cookie = List[UInt8](capacity=c_len)
                            for i in range(c_len):
                                cookie.append(body[3 + i])
                            var retry_ch = self.build_dtls_client_hello(cookie)
                            _dtls_append_bytes(responses, retry_ch)
                            sent_hvr_reply = True
                            progressed = True
                        elif mtype == TLS_HS_SERVER_HELLO:
                            if self.dtls_saw_sh:
                                # Deduplicate retransmitted Flight 4 ServerHello (never corrupt transcript!)
                                progressed = True
                                continue
                            if len(body) < 38 or _tls_get_u16_be(body, 0) != DTLS_VERSION_1_2:
                                return (False, List[UInt8]())
                            self.dtls_server_random = List[UInt8](capacity=32)
                            for i in range(32):
                                self.dtls_server_random.append(body[2 + i])
                            var sid_len = Int(body[34])
                            if 35 + sid_len + 3 > len(body):
                                return (False, List[UInt8]())
                            var cipher = _tls_get_u16_be(body, 35 + sid_len)
                            if (
                                cipher != DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256
                                and cipher != DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256
                            ):
                                return (False, List[UInt8]())
                            self.dtls_negotiated_cipher = cipher
                            self.dtls.dtls_cipher_suite = cipher
                            self.dtls_sh_canon = canon_hs.copy()
                            self.dtls_saw_sh = True
                            if not self._try_verify_buffered_ske():
                                return (False, List[UInt8]())
                            progressed = True
                        elif mtype == TLS_HS_CERTIFICATE:
                            if self.dtls_saw_cert:
                                # Deduplicate retransmitted Flight 4 Certificate
                                progressed = True
                                continue
                            if len(body) < 6:
                                return (False, List[UInt8]())
                            var clen = _tls_get_u24_be(body, 3)
                            if 6 + clen > len(body):
                                return (False, List[UInt8]())
                            var cert_der = List[UInt8](capacity=clen)
                            for i in range(clen):
                                cert_der.append(body[6 + i])
                            # Mandatory SDP SHA-256 fingerprint pin (RFC 8122): fail closed unless explicitly pinned or allow_unpinned_dtls=True!
                            var peer_fp = sha256_cert_fingerprint_hex(cert_der)
                            self.dtls_peer_cert_fingerprint_hex = peer_fp
                            if self.expected_sdp_fingerprint_hex.byte_length() == 0:
                                if not self.allow_unpinned_dtls:
                                    return (False, List[UInt8]())
                            else:
                                var got_b = List[UInt8](capacity=peer_fp.byte_length())
                                for bi in range(peer_fp.byte_length()):
                                    got_b.append(peer_fp.as_bytes()[bi])
                                var exp_b = List[UInt8](capacity=self.expected_sdp_fingerprint_hex.byte_length())
                                for bi in range(self.expected_sdp_fingerprint_hex.byte_length()):
                                    exp_b.append(self.expected_sdp_fingerprint_hex.as_bytes()[bi])
                                if not constant_time_eq(got_b, exp_b):
                                    return (False, List[UInt8]())
                            var pk_ed = extract_x509_ed25519_pubkey(cert_der)
                            if pk_ed[0]:
                                self.dtls.peer_cert_der = cert_der^
                                self.dtls_srv_ed_pub = pk_ed[1].copy()
                                self.dtls_srv_p256_cert_pub.clear()
                            else:
                                var pk_p256 = extract_x509_p256_pubkey(cert_der)
                                if not pk_p256[0]:
                                    return (False, List[UInt8]())
                                self.dtls.peer_cert_der = cert_der^
                                self.dtls_srv_p256_cert_pub = pk_p256[1].copy()
                                self.dtls_srv_ed_pub.clear()
                            self.dtls_cert_canon = canon_hs.copy()
                            self.dtls_saw_cert = True
                            if not self._try_verify_buffered_ske():
                                return (False, List[UInt8]())
                            progressed = True
                        elif mtype == DTLS_HS_SERVER_KEY_EXCHANGE:
                            if self.dtls_saw_ske:
                                # Deduplicate retransmitted Flight 4 ServerKeyExchange
                                progressed = True
                                continue
                            if len(body) < 40 or body[0] != UInt8(3):
                                return (False, List[UInt8]())
                            self.dtls_ske_raw_body = body.copy()
                            self.dtls_ske_canon = canon_hs.copy()
                            self.dtls_saw_ske = True
                            if not self._try_verify_buffered_ske():
                                return (False, List[UInt8]())
                            progressed = True
                        elif mtype == DTLS_HS_SERVER_HELLO_DONE:
                            if self.dtls_saw_shd:
                                # Deduplicate retransmitted Flight 4 ServerHelloDone
                                progressed = True
                                continue
                            self.dtls_shd_canon = canon_hs.copy()
                            self.dtls_saw_shd = True
                            progressed = True
                        else:
                            return (False, List[UInt8]())
                    off = next_off
                    continue

                if ctype == TLS_CONTENT_HANDSHAKE and epoch == UInt16(1) and self.dtls_saw_srv_ccs:
                    var dec = self._unwrap_dtls_epoch(UInt16(1), record, off)
                    if not dec[0] or dec[1] != TLS_CONTENT_HANDSHAKE:
                        return (False, List[UInt8]())
                    var f_hs = _dtls_parse_handshake_msg(dec[4])
                    if not f_hs[0] or f_hs[1] != TLS_HS_FINISHED or len(f_hs[3]) != 12:
                        return (False, List[UInt8]())
                    var expected_sfin = self._compute_finished_verify_data("server finished")
                    if not constant_time_eq(f_hs[3], expected_sfin):
                        return (False, List[UInt8]())
                    self.dtls_server_finished_verified = True
                    self.dtls_state = DTLS_STATE_ESTABLISHED
                    self.dtls.handshake_complete = True
                    self._disarm_dtls_flight_timer()
                    self.dtls_saw_srv_fin = True
                    progressed = True
                    off = dec[5]
                    continue

                return (False, List[UInt8]())

            if off != len(record):
                return (False, List[UInt8]())

            if (
                self.dtls_saw_sh
                and self.dtls_saw_cert
                and self.dtls_saw_ske
                and self.dtls_ske_verified
                and self.dtls_saw_shd
                and not self.dtls_flight5_sent
            ):
                # Append Flight 4 canonical messages in strict RFC 6347 order: [SH, Cert, SKE, SHD]
                _dtls_append_bytes(self.dtls_transcript, self.dtls_sh_canon)
                _dtls_append_bytes(self.dtls_transcript, self.dtls_cert_canon)
                _dtls_append_bytes(self.dtls_transcript, self.dtls_ske_canon)
                _dtls_append_bytes(self.dtls_transcript, self.dtls_shd_canon)

                # Build RFC 6347 Flight 5: ClientKeyExchange + ChangeCipherSpec + epoch-1 AEAD Client Finished
                # NOTE: Do NOT mark `handshake_complete = True` here; wait until Flight 6 ServerFinished is verified!
                var cke_body: List[UInt8]
                var pms: List[UInt8]
                if self.dtls_negotiated_group == TLS_GROUP_SECP256R1:
                    self.dtls_p256_eph_priv = p256_generate_private()
                    self.dtls_p256_eph_pub = p256_public_key(self.dtls_p256_eph_priv)
                    if len(self.dtls_p256_eph_pub) != P256_PUBLIC_BYTES:
                        zeroize_bytes(self.dtls_p256_eph_priv)
                        self.dtls_p256_eph_priv.clear()
                        return (False, List[UInt8]())
                    cke_body = List[UInt8](capacity=1 + P256_PUBLIC_BYTES)
                    cke_body.append(UInt8(P256_PUBLIC_BYTES))
                    _dtls_append_bytes(cke_body, self.dtls_p256_eph_pub)
                    var ecdh_res = p256_ecdh(self.dtls_p256_eph_priv, self.dtls_srv_p256_eph_pub)
                    if not ecdh_res[0]:
                        zeroize_bytes(self.dtls_p256_eph_priv)
                        self.dtls_p256_eph_priv.clear()
                        return (False, List[UInt8]())
                    pms = ecdh_res[1].copy()
                    zeroize_bytes(ecdh_res[1])
                else:
                    self.dtls_x25519_priv = List[UInt8]()
                    _ = fill_secure_random(self.dtls_x25519_priv, 32)
                    self.dtls_x25519_pub = x25519_public_key(self.dtls_x25519_priv)
                    cke_body = List[UInt8](capacity=33)
                    cke_body.append(UInt8(32))
                    _dtls_append_bytes(cke_body, self.dtls_x25519_pub)
                    pms = x25519(self.dtls_x25519_priv, self.dtls_srv_x_pub)
                var cke_hs = _dtls_build_handshake_msg(DTLS_HS_CLIENT_KEY_EXCHANGE, self.dtls_hs_msg_seq, cke_body)
                self.dtls_hs_msg_seq += 1
                _dtls_append_bytes(self.dtls_transcript, cke_hs)

                var derived = self._derive_dtls12_keys(pms)
                zeroize_bytes(pms)
                zeroize_bytes(self.dtls_p256_eph_priv)
                self.dtls_p256_eph_priv.clear()
                zeroize_bytes(self.dtls_x25519_priv)
                self.dtls_x25519_priv.clear()
                if not derived:
                    return (False, List[UInt8]())

                var flight5 = List[UInt8](capacity=180)
                var cke_rec = _dtls_wrap_plain_record(
                    TLS_CONTENT_HANDSHAKE, UInt16(0), self.dtls_hs_tx_seq, cke_hs
                )
                self.dtls_hs_tx_seq += 1
                _dtls_append_bytes(flight5, cke_rec)

                var ccs_body = List[UInt8](capacity=1)
                ccs_body.append(UInt8(1))
                var ccs_rec = _dtls_wrap_plain_record(
                    TLS_CONTENT_CHANGE_CIPHER, UInt16(0), self.dtls_hs_tx_seq, ccs_body
                )
                self.dtls_hs_tx_seq += 1
                _dtls_append_bytes(flight5, ccs_rec)

                var cfin_vd = self._compute_finished_verify_data("client finished")
                var cfin_hs = _dtls_build_handshake_msg(TLS_HS_FINISHED, self.dtls_hs_msg_seq, cfin_vd)
                self.dtls_hs_msg_seq += 1
                _dtls_append_bytes(self.dtls_transcript, cfin_hs)
                self.dtls_tx_epoch = UInt16(1)
                self.dtls_rx_epoch = UInt16(1)
                self.dtls_rx_replay.reset()
                var cfin_seq = self.dtls.tx_seq
                self.dtls.tx_seq += 1
                var cfin_rec = self._wrap_dtls_epoch1(TLS_CONTENT_HANDSHAKE, cfin_seq, cfin_hs)
                _dtls_append_bytes(flight5, cfin_rec)

                self.dtls_flight5_sent = True
                self.dtls_state = DTLS_STATE_CLIENT_FINISHED_SENT
                self._arm_dtls_flight_timer(flight5)
                _dtls_append_bytes(responses, flight5)
                return (True, responses^)

            if len(responses) > 0:
                return (True, responses^)
            if self.dtls_saw_srv_ccs and self.dtls_saw_srv_fin:
                return (True, List[UInt8]())
            return (progressed, List[UInt8]())

    def _unwrap_app_dtls_record(
        mut self, record: List[UInt8]
    ) -> Tuple[Bool, UInt8, UInt16, UInt64, List[UInt8]]:
        """Decrypts an application-data DTLS 1.2 record enforcing active epoch & 64-packet anti-replay."""
        if not self.dtls.handshake_complete:
            return (False, UInt8(0), UInt16(0), UInt64(0), List[UInt8]())
        var expected_ep = self.dtls_rx_epoch if self.dtls_rx_epoch > UInt16(0) else UInt16(1)
        var res = self._unwrap_dtls_epoch(expected_ep, record, 0)
        if not res[0]:
            return (False, res[1], res[2], res[3], List[UInt8]())
        self.dtls.rx_seq = max(self.dtls.rx_seq, res[3] + 1)
        self.dtls.records_unwrapped += 1
        return (True, res[1], res[2], res[3], res[4].copy())

    def handle_stun_binding(
        mut self, req_bytes: List[UInt8], sender: NetEndpoint
    ) -> Tuple[Bool, List[UInt8]]:
        """ICE-lite server: verifies incoming RFC 5389 STUN Binding Request and emits XOR-MAPPED-ADDRESS response."""
        var dec = StunMessage.decode(req_bytes, self.ice_pwd)
        if not dec[0] or dec[1].msg_type != STUN_BINDING_REQUEST:
            return (False, List[UInt8]())
        if dec[1].use_candidate or not self.ice_nominated:
            self.ice_nominated = True
            self.remote_endpoint = sender
        self.stun_bindings_served += 1
        var resp = StunMessage.encode_binding_response(
            dec[1].transaction_id, sender, self.ice_pwd
        )
        return (True, resp^)

    def seal_sctp_init(mut self, is_ack: Bool = False) -> Tuple[Bool, List[UInt8]]:
        """Seals an RFC 4960 `INIT` or `INIT-ACK` SCTP packet inside a 13-byte DTLS record."""
        if not self.dtls.handshake_complete:
            return (False, List[UInt8]())
        var chunk = SctpPacket.build_init_chunk(
            self.sctp_local_vtag, initial_tsn=self.next_tsn, is_ack=is_ack
        )
        var pkt = SctpPacket(
            self.sctp_local_port,
            self.sctp_remote_port,
            self.sctp_peer_vtag if is_ack else UInt32(0),
            SCTP_CHUNK_INIT_ACK if is_ack else SCTP_CHUNK_INIT,
            chunk,
        )
        return (True, dtls_wrap_record(self.dtls, TLS_CONTENT_APPLICATION_DATA, pkt.encode()))

    def seal_sctp_sack(mut self) -> Tuple[Bool, List[UInt8]]:
        """Seals an RFC 4960 `SACK` packet acknowledging `self.cumulative_tsn_ack` inside DTLS."""
        if not self.dtls.handshake_complete:
            return (False, List[UInt8]())
        var chunk = SctpPacket.build_sack_chunk(self.cumulative_tsn_ack)
        var pkt = SctpPacket(
            self.sctp_local_port,
            self.sctp_remote_port,
            self.sctp_peer_vtag,
            SCTP_CHUNK_SACK,
            chunk,
        )
        self.sacks_sent += 1
        self.sctp_sack_pending = False
        return (True, dtls_wrap_record(self.dtls, TLS_CONTENT_APPLICATION_DATA, pkt.encode()))

    def seal_sctp_forward_tsn(
        mut self, new_cumulative_tsn: UInt32, channel_id: UInt16 = 0
    ) -> Tuple[Bool, List[UInt8]]:
        """Seals an RFC 3758 PR-SCTP `FORWARD-TSN` packet skipping abandoned unreliable frames."""
        if not self.dtls.handshake_complete:
            return (False, List[UInt8]())
        var ch_ssn_opt = self.sctp_next_ssn_by_channel.get(channel_id)
        var ch_ssn = ch_ssn_opt.value() if ch_ssn_opt else UInt16(0)
        var chunk = SctpPacket.build_forward_tsn_chunk(new_cumulative_tsn, channel_id, ch_ssn)
        var pkt = SctpPacket(
            self.sctp_local_port,
            self.sctp_remote_port,
            self.sctp_peer_vtag,
            SCTP_CHUNK_FORWARD_TSN,
            chunk,
        )
        self.forward_tsns_sent += 1
        return (True, dtls_wrap_record(self.dtls, TLS_CONTENT_APPLICATION_DATA, pkt.encode()))

    def _record_rx_tsn(mut self, tsn: UInt32):
        """Tracks received TSNs and advances `cumulative_tsn_ack` strictly contiguously (RFC 1982 wrap-safe)
        without ever skipping over lost gap TSNs."""
        if _sctp_tsn_le(tsn, self.cumulative_tsn_ack):
            return
        var next_needed = self.cumulative_tsn_ack + UInt32(1)
        if tsn == next_needed:
            self.cumulative_tsn_ack = tsn
            while True:
                var target = self.cumulative_tsn_ack + UInt32(1)
                var found = -1
                for i in range(len(self.sctp_rx_tsn_ooo)):
                    if self.sctp_rx_tsn_ooo[i] == target:
                        found = i
                        break
                if found < 0:
                    break
                _ = self.sctp_rx_tsn_ooo.pop(found)
                self.cumulative_tsn_ack = target
            return
        # Out-of-order TSN beyond a gap: record in bounded OOO set without advancing cumulative_tsn_ack!
        for i in range(len(self.sctp_rx_tsn_ooo)):
            if self.sctp_rx_tsn_ooo[i] == tsn:
                return
        if len(self.sctp_rx_tsn_ooo) < SCTP_MAX_RX_TSN_WINDOW:
            self.sctp_rx_tsn_ooo.append(tsn)

    def _advance_cum_tsn_forward(mut self, new_cum: UInt32):
        """Handles RFC 3758 `FORWARD-TSN` by advancing `cumulative_tsn_ack` (RFC 1982) and draining contiguous OOO TSNs."""
        if not _sctp_tsn_gt(new_cum, self.cumulative_tsn_ack):
            return
        self.cumulative_tsn_ack = new_cum
        var kept = List[UInt32](capacity=len(self.sctp_rx_tsn_ooo))
        for i in range(len(self.sctp_rx_tsn_ooo)):
            if _sctp_tsn_gt(self.sctp_rx_tsn_ooo[i], self.cumulative_tsn_ack):
                kept.append(self.sctp_rx_tsn_ooo[i])
        self.sctp_rx_tsn_ooo = kept^
        while True:
            var target = self.cumulative_tsn_ack + UInt32(1)
            var found = -1
            for i in range(len(self.sctp_rx_tsn_ooo)):
                if self.sctp_rx_tsn_ooo[i] == target:
                    found = i
                    break
            if found < 0:
                break
            _ = self.sctp_rx_tsn_ooo.pop(found)
            self.cumulative_tsn_ack = target

    def _sctp_vtag_valid(self, vtag: UInt32, chunks: List[List[UInt8]]) -> Bool:
        """RFC 4960 §8.5.1 verification tag validation (`0` for `INIT`, else `self.sctp_local_vtag`)."""
        if len(chunks) == 0 or len(chunks[0]) < 4:
            return False
        if chunks[0][0] == SCTP_CHUNK_INIT:
            return vtag == UInt32(0)
        return vtag == self.sctp_local_vtag

    def seal_data_channel_frame(
        mut self,
        channel_id: UInt16,
        payload: List[UInt8],
        ordered: Bool = False,
        reliable: Bool = False,
        ppid: UInt32 = SCTP_PPID_WEBRTC_BINARY,
        now_ms: Float64 = 0.0,
    ) -> Tuple[Bool, List[UInt8]]:
        """Frames `payload` as an RFC 4960 SCTP `DATA` packet (with 12-byte common header & CRC32c)
        sealed inside a 13-byte DTLS AEAD record. Reliable frames are queued until peer SACK.
        Maintains per-channel `sctp_next_ssn_by_channel` incremented ONLY on ordered frames."""
        if not self.dtls.handshake_complete:
            return (False, List[UInt8]())
        var tsn = self.next_tsn
        var ssn = UInt16(0)
        if ordered:
            var ssn_opt = self.sctp_next_ssn_by_channel.get(channel_id)
            ssn = ssn_opt.value() if ssn_opt else UInt16(0)
            self.sctp_next_ssn_by_channel[channel_id] = ssn + UInt16(1)
            self.next_ssn = ssn + UInt16(1)
        var frame = DataChannelFrame(
            channel_id=channel_id,
            ppid=ppid,
            ordered=ordered,
            reliable=reliable,
            tsn=tsn,
            ssn=ssn,
            payload=payload.copy(),
        )
        self.next_tsn += UInt32(1)
        if reliable:
            self.sctp_unacked_queue.append(
                _SctpUnackedEntry(tsn, channel_id, ssn, ordered, ppid, payload, now_ms)
            )
        var sctp_pkt = SctpPacket(
            self.sctp_local_port,
            self.sctp_remote_port,
            self.sctp_peer_vtag,
            SCTP_CHUNK_DATA,
            frame.encode_sctp_chunk(),
        )
        var wrapped = dtls_wrap_record(
            self.dtls, TLS_CONTENT_APPLICATION_DATA, sctp_pkt.encode()
        )
        self.frames_sent += 1
        return (True, wrapped^)

    def _process_sctp_sack(mut self, chunk: List[UInt8]):
        """Processes an RFC 4960 `SACK` chunk: advances `sctp_peer_cum_tsn_ack` (RFC 1982) and prunes acknowledged reliable packets."""
        if len(chunk) < 8:
            return
        var cum_ack = _sctp_get_u32_be(chunk, 4)
        self.sctp_sacks_received += 1
        if _sctp_tsn_gt(cum_ack, self.sctp_peer_cum_tsn_ack):
            self.sctp_peer_cum_tsn_ack = cum_ack
        var kept = List[_SctpUnackedEntry](capacity=len(self.sctp_unacked_queue))
        for i in range(len(self.sctp_unacked_queue)):
            if _sctp_tsn_gt(self.sctp_unacked_queue[i].tsn, self.sctp_peer_cum_tsn_ack):
                kept.append(self.sctp_unacked_queue[i].copy())
        self.sctp_unacked_queue = kept^

    def poll_sctp_retransmit(mut self, now_ms: Float64) -> List[List[UInt8]]:
        """Retransmits unacked reliable SCTP DATA frames with exponential RTO backoff and `SCTP_MAX_RTX_COUNT` cap."""
        var out = List[List[UInt8]]()
        if not self.dtls.handshake_complete or len(self.sctp_unacked_queue) == 0:
            return out^
        var kept = List[_SctpUnackedEntry](capacity=len(self.sctp_unacked_queue))
        for i in range(len(self.sctp_unacked_queue)):
            var e = self.sctp_unacked_queue[i].copy()
            var shift = min(8, max(0, e.rtx_count))
            var eff_rto = min(SCTP_MAX_RTO_MS, self.sctp_rtx_timeout_ms * Float64(1 << shift))
            if now_ms - e.sent_ms >= eff_rto:
                if e.rtx_count >= SCTP_MAX_RTX_COUNT:
                    self.sctp_rtx_drops += 1
                    continue
                var frame = DataChannelFrame(
                    channel_id=e.channel_id,
                    ppid=e.ppid,
                    ordered=e.ordered,
                    reliable=True,
                    tsn=e.tsn,
                    ssn=e.ssn,
                    payload=e.payload.copy(),
                )
                var pkt = SctpPacket(
                    self.sctp_local_port,
                    self.sctp_remote_port,
                    self.sctp_peer_vtag,
                    SCTP_CHUNK_DATA,
                    frame.encode_sctp_chunk(),
                )
                out.append(dtls_wrap_record(self.dtls, TLS_CONTENT_APPLICATION_DATA, pkt.encode()))
                e.sent_ms = now_ms
                e.rtx_count += 1
                self.sctp_retransmissions += 1
            kept.append(e^)
        self.sctp_unacked_queue = kept^
        return out^

    def _enqueue_ordered_frame(mut self, var frame: DataChannelFrame) -> List[DataChannelFrame]:
        """Buffers out-of-order `ordered=True` SCTP frames per channel with RFC 1982 wraparound comparisons
        and a strict `SCTP_MAX_ORDERED_RX_BUF` (256) memory cap, releasing contiguous in-order runs."""
        var delivered = List[DataChannelFrame]()
        var ch_key = Int(frame.channel_id)
        var exp_opt = self.sctp_expected_ordered_ssn.get(ch_key)
        var expected = exp_opt.value() if exp_opt else UInt16(0)
        if _sctp_ssn_lt(frame.ssn, expected):
            return delivered^  # duplicate already delivered (RFC 1982 wrap-safe)
        if _sctp_ssn_gt(frame.ssn, expected):
            # Buffer out-of-order frame (deduplicated by channel_id + ssn, bounded to prevent OOM DoS)
            for i in range(len(self.sctp_ordered_rx_buf)):
                if (
                    self.sctp_ordered_rx_buf[i].channel_id == frame.channel_id
                    and self.sctp_ordered_rx_buf[i].ssn == frame.ssn
                ):
                    return delivered^
            if len(self.sctp_ordered_rx_buf) >= SCTP_MAX_ORDERED_RX_BUF:
                return delivered^
            self.sctp_ordered_rx_buf.append(frame^)
            return delivered^
        # Exact match: deliver and drain any contiguous buffered successors (wrapping 65535 -> 0 cleanly)
        delivered.append(frame^)
        expected += UInt16(1)
        while True:
            var found_idx = -1
            for i in range(len(self.sctp_ordered_rx_buf)):
                if (
                    self.sctp_ordered_rx_buf[i].channel_id == UInt16(ch_key)
                    and self.sctp_ordered_rx_buf[i].ssn == expected
                ):
                    found_idx = i
                    break
            if found_idx < 0:
                break
            delivered.append(self.sctp_ordered_rx_buf.pop(found_idx))
            expected += UInt16(1)
        self.sctp_expected_ordered_ssn[ch_key] = expected
        return delivered^

    def pop_ready_frames(mut self) -> List[DataChannelFrame]:
        """Drains all ready frames delivered by multi-chunk SCTP bundles or ordered-buffer gap fills."""
        var out = self.sctp_ready_rx_frames^
        self.sctp_ready_rx_frames = List[DataChannelFrame]()
        return out^

    def seal_dcep_open(
        mut self,
        channel_id: UInt16,
        label: String,
        ordered: Bool = True,
        reliable: Bool = True,
    ) -> Tuple[Bool, List[UInt8]]:
        """Seals an RFC 8832 DCEP `DATA_CHANNEL_OPEN` (`PPID=50`, `msg_type=0x03`) inside DTLS+SCTP."""
        var lb = label.as_bytes()
        var n_lbl = min(65535, len(lb))
        var msg = List[UInt8](capacity=12 + n_lbl)
        msg.append(DCEP_MSG_DATA_CHANNEL_OPEN)
        var ch_type: UInt8 = 0x00
        if reliable and not ordered:
            ch_type = 0x80
        elif not reliable and ordered:
            ch_type = 0x01
        elif not reliable and not ordered:
            ch_type = 0x81
        msg.append(ch_type)
        _tls_put_u16_be(msg, UInt16(0))  # priority
        _sctp_put_u32_be(msg, UInt32(0))  # reliability parameter
        _tls_put_u16_be(msg, UInt16(n_lbl))
        _tls_put_u16_be(msg, UInt16(0))  # protocol length
        for i in range(n_lbl):
            msg.append(lb[i])
        return self.seal_data_channel_frame(
            channel_id,
            msg,
            ordered=True,
            reliable=True,
            ppid=SCTP_PPID_WEBRTC_DCEP,
        )

    def seal_dcep_ack(mut self, channel_id: UInt16) -> Tuple[Bool, List[UInt8]]:
        """Seals an RFC 8832 DCEP `DATA_CHANNEL_ACK` (`PPID=50`, `msg_type=0x02`) inside DTLS+SCTP."""
        var msg = List[UInt8](capacity=1)
        msg.append(DCEP_MSG_DATA_CHANNEL_ACK)
        return self.seal_data_channel_frame(
            channel_id,
            msg,
            ordered=True,
            reliable=True,
            ppid=SCTP_PPID_WEBRTC_DCEP,
        )

    def handle_application_record(
        mut self, record: List[UInt8]
    ) -> Tuple[Bool, DataChannelFrame, List[UInt8]]:
        """Decrypts an epoch >= 1 DTLS record (with anti-replay enforcement), decodes ALL bundled SCTP chunks
        in a loop (handling `INIT`/`INIT-ACK`/`COOKIE-ECHO`/`SACK`/`FORWARD-TSN`/DCEP/`DATA` with ordered RX buffering),
        and returns `(ok, first_frame, reply_dtls_record)`. Additional delivered frames are queued in `pop_ready_frames()`."""
        if not self.dtls.handshake_complete:
            return (False, DataChannelFrame(), List[UInt8]())
        var unwrapped = self._unwrap_app_dtls_record(record)
        if not unwrapped[0] or unwrapped[1] != TLS_CONTENT_APPLICATION_DATA:
            return (False, DataChannelFrame(), List[UInt8]())
        var sctp_all = SctpPacket.decode_all_chunks(unwrapped[4])
        if not sctp_all[0]:
            return (False, DataChannelFrame(), List[UInt8]())
        var src_port = sctp_all[1]
        var pkt_vtag = sctp_all[3]
        ref chunks = sctp_all[4]
        if not self._sctp_vtag_valid(pkt_vtag, chunks):
            return (False, DataChannelFrame(), List[UInt8]())
        var has_first = False
        var first_frame = DataChannelFrame()
        var reply_rec = List[UInt8]()

        for ci in range(len(chunks)):
            ref chunk = chunks[ci]
            if len(chunk) < 4:
                continue
            var ctype = chunk[0]
            if ctype == SCTP_CHUNK_INIT:
                if len(chunk) >= 8:
                    self.sctp_peer_vtag = _sctp_get_u32_be(chunk, 4)
                if len(chunk) >= 20:
                    self.cumulative_tsn_ack = _sctp_get_u32_be(chunk, 16) - UInt32(1)
                    self.sctp_rx_tsn_ooo.clear()
                self.sctp_remote_port = src_port
                self.sctp_associated = True
                self.sctp_init_acks_sent += 1
                var ack = self.seal_sctp_init(is_ack=True)
                if ack[0] and len(reply_rec) == 0:
                    reply_rec = ack[1].copy()
            elif ctype == SCTP_CHUNK_INIT_ACK:
                if len(chunk) >= 8:
                    self.sctp_peer_vtag = _sctp_get_u32_be(chunk, 4)
                if len(chunk) >= 20:
                    self.cumulative_tsn_ack = _sctp_get_u32_be(chunk, 16) - UInt32(1)
                    self.sctp_rx_tsn_ooo.clear()
                self.sctp_remote_port = src_port
                self.sctp_associated = True
            elif ctype == SCTP_CHUNK_COOKIE_ECHO:
                self.sctp_associated = True
                var cack = List[UInt8](capacity=4)
                cack.append(SCTP_CHUNK_COOKIE_ACK)
                cack.append(UInt8(0))
                _tls_put_u16_be(cack, UInt16(4))
                var pkt = SctpPacket(
                    self.sctp_local_port,
                    self.sctp_remote_port,
                    self.sctp_peer_vtag,
                    SCTP_CHUNK_COOKIE_ACK,
                    cack,
                )
                if len(reply_rec) == 0:
                    reply_rec = dtls_wrap_record(
                        self.dtls, TLS_CONTENT_APPLICATION_DATA, pkt.encode()
                    )
            elif ctype == SCTP_CHUNK_COOKIE_ACK:
                self.sctp_associated = True
            elif ctype == SCTP_CHUNK_FORWARD_TSN:
                if len(chunk) >= 8:
                    var ftsn = _sctp_get_u32_be(chunk, 4)
                    self._advance_cum_tsn_forward(ftsn)
            elif ctype == SCTP_CHUNK_SACK:
                self._process_sctp_sack(chunk)
            elif ctype == SCTP_CHUNK_DATA:
                var dec = DataChannelFrame.decode_sctp_chunk(chunk)
                if not dec[0]:
                    return (False, DataChannelFrame(), List[UInt8]())
                self._record_rx_tsn(dec[1].tsn)
                self.sctp_sack_pending = True
                if dec[1].ppid == SCTP_PPID_WEBRTC_DCEP and len(dec[1].payload) >= 1:
                    var dcep_type = dec[1].payload[0]
                    if dec[1].ordered:
                        var dch_k = Int(dec[1].channel_id)
                        var dexp_opt = self.sctp_expected_ordered_ssn.get(dch_k)
                        var dexp = dexp_opt.value() if dexp_opt else UInt16(0)
                        var next_ssn_after = dec[1].ssn + UInt16(1)
                        if _sctp_ssn_gt(next_ssn_after, dexp):
                            self.sctp_expected_ordered_ssn[dch_k] = next_ssn_after
                    if dcep_type == DCEP_MSG_DATA_CHANNEL_OPEN:
                        self.dcep_channels_opened += 1
                        self.dcep_acks_sent += 1
                        if len(dec[1].payload) >= 12:
                            var lbl_len = Int(_tls_get_u16_be(dec[1].payload, 8))
                            if 12 + lbl_len <= len(dec[1].payload) and lbl_len > 0:
                                var lbytes = List[UInt8](capacity=lbl_len)
                                for k in range(lbl_len):
                                    lbytes.append(dec[1].payload[12 + k])
                                self.last_dcep_label = String(unsafe_from_utf8=lbytes)
                        var dack = self.seal_dcep_ack(dec[1].channel_id)
                        if dack[0] and len(reply_rec) == 0:
                            reply_rec = dack[1].copy()
                        if not has_first:
                            first_frame = dec[1].copy()
                            has_first = True
                        else:
                            self.sctp_ready_rx_frames.append(dec[1].copy())
                    elif dcep_type == DCEP_MSG_DATA_CHANNEL_ACK:
                        self.dcep_acks_received += 1
                        if not has_first:
                            first_frame = dec[1].copy()
                            has_first = True
                        else:
                            self.sctp_ready_rx_frames.append(dec[1].copy())
                elif dec[1].ordered:
                    var rel = self._enqueue_ordered_frame(dec[1].copy())
                    for ri in range(len(rel)):
                        self.frames_received += 1
                        if not has_first:
                            first_frame = rel[ri].copy()
                            has_first = True
                        else:
                            self.sctp_ready_rx_frames.append(rel[ri].copy())
                else:
                    self.frames_received += 1
                    if not has_first:
                        first_frame = dec[1].copy()
                        has_first = True
                    else:
                        self.sctp_ready_rx_frames.append(dec[1].copy())

        return (True, first_frame^, reply_rec^)

    def open_data_channel_frame(
        mut self, record: List[UInt8]
    ) -> Tuple[Bool, DataChannelFrame]:
        """Decrypts a 13-byte DTLS record (with anti-replay enforcement), verifies SCTP common header,
        verification_tag & CRC32c, processes all bundled chunks, and returns the first delivered `DataChannelFrame`."""
        if not self.dtls.handshake_complete:
            return (False, DataChannelFrame())
        var unwrapped = self._unwrap_app_dtls_record(record)
        if not unwrapped[0] or unwrapped[1] != TLS_CONTENT_APPLICATION_DATA:
            return (False, DataChannelFrame())
        var sctp_all = SctpPacket.decode_all_chunks(unwrapped[4])
        if not sctp_all[0]:
            return (False, DataChannelFrame())
        var pkt_vtag = sctp_all[3]
        ref chunks = sctp_all[4]
        if not self._sctp_vtag_valid(pkt_vtag, chunks):
            return (False, DataChannelFrame())
        var has_first = False
        var first_frame = DataChannelFrame()
        for ci in range(len(chunks)):
            ref chunk = chunks[ci]
            if len(chunk) < 4:
                continue
            var ctype = chunk[0]
            if ctype == SCTP_CHUNK_INIT or ctype == SCTP_CHUNK_INIT_ACK:
                if len(chunk) >= 8:
                    self.sctp_peer_vtag = _sctp_get_u32_be(chunk, 4)
                    self.sctp_associated = True
                if len(chunk) >= 20:
                    self.cumulative_tsn_ack = _sctp_get_u32_be(chunk, 16) - UInt32(1)
                    self.sctp_rx_tsn_ooo.clear()
            elif ctype == SCTP_CHUNK_FORWARD_TSN:
                if len(chunk) >= 8:
                    self._advance_cum_tsn_forward(_sctp_get_u32_be(chunk, 4))
            elif ctype == SCTP_CHUNK_SACK:
                self._process_sctp_sack(chunk)
            elif ctype == SCTP_CHUNK_DATA:
                var dec = DataChannelFrame.decode_sctp_chunk(chunk)
                if dec[0]:
                    self._record_rx_tsn(dec[1].tsn)
                    self.sctp_sack_pending = True
                    if dec[1].ordered:
                        var rel = self._enqueue_ordered_frame(dec[1].copy())
                        for ri in range(len(rel)):
                            self.frames_received += 1
                            if not has_first:
                                first_frame = rel[ri].copy()
                                has_first = True
                            else:
                                self.sctp_ready_rx_frames.append(rel[ri].copy())
                    else:
                        self.frames_received += 1
                        if not has_first:
                            first_frame = dec[1].copy()
                            has_first = True
                        else:
                            self.sctp_ready_rx_frames.append(dec[1].copy())
        return (has_first, first_frame^)
