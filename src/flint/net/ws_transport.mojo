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
from std.collections import List
from std.ffi import external_call
from std.sys.info import CompilationTarget
from flint.net.relay import (
    RELAY_FLAG_DATA,
    RELAY_FLAG_REGISTER,
    RELAY_HEADER_BYTES,
    RelayForwardHeader,
)
from flint.net.room import (
    ROOM_CTRL_HEADER_BYTES,
    ROOM_MSG_JOIN,
    ROOM_WIRE_MAGIC,
    RoomCode,
)
from flint.net.socket_udp import (
    DatagramView,
    NetEndpoint,
    NetTransport,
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
    var qpos = path.find("?")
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
            var sp1 = line.find(" ")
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
            var colon = line.find(":")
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


struct _WsConnSlot(Copyable, Movable):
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


struct WsTransport(NetTransport):
    """Pure-Mojo RFC 6455 WebSocket `NetTransport` for `NetHub[WsTransport]` & `WebBridgeGateway`."""
    var listen_fd: Int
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

    def __init__(out self, port: Int = 0):
        self.listen_fd = -1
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

    def __deinit__(deinit self):
        if self.listen_fd >= 0:
            _ = close_fd(self.listen_fd)
        for i in range(len(self.conns)):
            if self.conns[i].active and not self.conns[i].is_virtual and self.conns[i].fd >= 0:
                _ = close_fd(self.conns[i].fd)

    @staticmethod
    def bind_tcp(port: Int) -> Self:
        """Binds a non-blocking dual-stack `AF_INET6`/`SOCK_STREAM` RFC 6455 TCP listener on Linux."""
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
        return ws^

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
            _ = close_fd(self.conns[slot].fd)
        self.conns[slot].active = False
        self.conns[slot].fd = -1
        self.conns[slot].upgraded = False
        self.conns[slot].frag_active = False
        self.conns[slot].rx_buf.clear()
        self.conns[slot].tx_buf.clear()
        self.conns[slot].frag_buf.clear()
        self.conns[slot].text_inbox.clear()

    def _append_tx(mut self, slot: Int, data: List[UInt8]) -> Bool:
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

    def feed_virtual_client_bytes(mut self, slot: Int, raw: List[UInt8]) -> Bool:
        if slot < 0 or slot >= len(self.conns) or not self.conns[slot].active:
            return False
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
    var session_token: UInt64
    var join_token: UInt32
    var room_code: String

    def __init__(out self):
        self.active = False
        self.ws_slot = -1
        self.ws_endpoint = NetEndpoint()
        self.peer_id = -1
        self.session_token = 0
        self.join_token = 0
        self.room_code = String()


struct WebBridgeGateway[U: NetTransport & Deinitable](Movable):
    """Bridges `<flint-stage room="...">` browser WebSocket peers into native UDP `NetHub` / `RollbackSession` rooms
    and relays lightweight JSON `RTCDataChannel` SDP/ICE signaling between browser peers."""
    var ws: WsTransport
    var udp: Self.U
    var native_relay_ep: NetEndpoint
    var bridge_peers: List[_BridgePeer]
    var ws_views: List[DatagramView]
    var udp_views: List[DatagramView]
    var bridged_to_native: Int
    var bridged_to_browser: Int
    var signaling_relayed: Int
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
        self.bridged_to_native = 0
        self.bridged_to_browser = 0
        self.signaling_relayed = 0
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

    def _send_udp_register(mut self, tok: UInt64, peer_id: Int, join_token: UInt32 = 0):
        """Registers the bridged browser peer with the native relay so return UDP traffic routes back."""
        self.seq += 1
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

        # Also send ROOM_MSG_JOIN with authenticated join_token for RoomDirectoryRelay compatibility
        var join_pkt = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES)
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
        join_pkt.append(UInt8(join_token & 0xFF))
        join_pkt.append(UInt8((join_token >> 8) & 0xFF))
        join_pkt.append(UInt8((join_token >> 16) & 0xFF))
        join_pkt.append(UInt8((join_token >> 24) & 0xFF))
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
        return txt.find('"type":"join"') >= 0 or txt.find('"type": "join"') >= 0

    @staticmethod
    def _extract_room_from_json(txt: String) -> String:
        var pos = txt.find('"room"')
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
            tok,
            jtok,
            parsed[1].to_string(),
        )
        if self.auto_register_relay:
            self._send_udp_register(tok, eff_pid, jtok)
        return True

    def _find_by_ws_ep(self, ep: NetEndpoint) -> Int:
        for i in range(len(self.bridge_peers)):
            if self.bridge_peers[i].active and self.bridge_peers[i].ws_endpoint == ep:
                return i
        return -1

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
            # Wrap browser binary frame in RelayForwardHeader for native NetHub / RelayServer
            self.seq += 1
            var hdr = RelayForwardHeader(
                session_token=self.bridge_peers[bidx].session_token,
                src_peer=self.bridge_peers[bidx].peer_id,
                dst_peer=0,  # host / native hub
                flags=RELAY_FLAG_DATA,
                seq=self.seq,
                hop_ttl=1,
            )
            var out = List[UInt8](unsafe_uninit_length=RELAY_HEADER_BYTES + v.length)
            hdr.write_into(out)
            _ = external_call["memcpy", Int](
                Int(out.unsafe_ptr()) + RELAY_HEADER_BYTES,
                v.data_ptr,
                Int64(v.length),
            )
            if self.udp.send_raw(self.native_relay_ep, Int(out.unsafe_ptr()), len(out)):
                self.bridged_to_native += 1
                moved += 1
            _ = len(out)

        # 2. Browser WS_OP_TEXT -> handle `{type:'join'}` -> `{type:'roster'}` + RTCDataChannel SDP/ICE fan-out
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
                        # Always register joining browser peer with native UDP relay on `{type:'join'}`
                        self._send_udp_register(
                            tok,
                            self.bridge_peers[slot].peer_id,
                            self.bridge_peers[slot].join_token,
                        )
                        # Reply `{type:'roster', peerId, peers, room}` to joining peer & update room peers
                        for other in range(len(self.bridge_peers)):
                            if self.bridge_peers[other].active and self.bridge_peers[other].session_token == tok:
                                if self._send_roster_json(other):
                                    moved += 1
                    continue
                if not self.bridge_peers[slot].active:
                    continue
                var tok = self.bridge_peers[slot].session_token
                # Relay SDP offer / answer / ICE candidate JSON to other browser peers in the same room
                for other in range(len(self.bridge_peers)):
                    if other != slot and self.bridge_peers[other].active and self.bridge_peers[other].session_token == tok:
                        if self.ws.send_text(self.bridge_peers[other].ws_endpoint, txt):
                            self.signaling_relayed += 1
                            moved += 1

        # 3. Native UDP (`RelayForwardHeader`) -> Browser WS binary frame
        var n_udp = self.udp.recv_batch(self.udp_views)
        for i in range(n_udp):
            var v = self.udp_views[i]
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
        return moved
