"""Zero-Boilerplate Multiplayer Room Kit (`flint.net.room`).

Provides:
- `RoomCode`: 6-character deterministic Crockford Base32 room code (`"K7M-4QP"`,
  5 data characters + 1 Mod-32 check character), HKDF-SHA256-derived `session_token`
  and 256-bit ChaCha20-Poly1305 `room_aead_key`.
- `RelayedTransport[T]`: implements `trait NetTransport`, combining direct UDP NAT
  hole-punching (`NATPunchProbe`) with zero-drop `RelayForwardHeader` relay fallback.
- `RoomDirectoryRelay[T]`: lightweight pure-Mojo room directory & relay server handling
  `ROOM_MSG_CREATE`, `ROOM_MSG_JOIN`, `ROOM_MSG_ROSTER`, `ROOM_MSG_HOST_ELECT`, and
  TTL-bounded `RelayForwardHeader` datagram forwarding.
- `RoomSession[T]`: 10-line zero-boilerplate `host` / `join` / `poll` API wrapping
  `NetHub` + relay rendezvous + roster discovery + deterministic Host Migration
  (`host_epoch`, lowest-RTT/lowest-`peer_id` election, confirmed snapshot re-anchoring).
- `VirtualNetPieHarness`: 4-peer deterministic `VirtualNetSim` PIE harness with
  `NET_PROFILE_LAN`, `NET_PROFILE_4G_JITTER`, and `NET_PROFILE_WIFI_LOSS` presets.
"""
from std.collections import List
from std.ffi import external_call
from std.math import max, min
from flint.core.detsort import mix64
from flint.net.crypto import (
    AEAD_TAG_BYTES,
    AeadKey,
    ReplayWindow64,
    aead_open,
    aead_seal,
    constant_time_eq,
    hmac_sha256,
    zeroize_bytes,
    zeroize_key,
)
from flint.net.kex import (
    NOISE_PATTERN_XX,
    NoiseHandshakeState,
    X25519_KEY_BYTES,
    fill_secure_random,
    hkdf_sha256,
    is_all_zero,
    sha256,
)
from flint.net.relay import (
    NATPunchProbe,
    PUNCH_STATE_DIRECT,
    PUNCH_STATE_RELAY_FALLBACK,
    RELAY_FLAG_DATA,
    RELAY_FLAG_KEEPALIVE,
    RELAY_FLAG_REGISTER,
    RELAY_HEADER_BYTES,
    RELAY_WIRE_MAGIC,
    RelayForwardHeader,
)
from flint.net.socket_udp import (
    DatagramView,
    NetEndpoint,
    NetTransport,
    UDP_MAX_DATAGRAM_BYTES,
    UDP_RING_CAPACITY,
)
from flint.net.virtual_sim import (
    JITTER_TRIANGULAR,
    JITTER_UNIFORM,
    VirtualEndpoint,
    VirtualNetSim,
)

comptime ROOM_WIRE_MAGIC: UInt32 = 0x47354D52  # LE "RM5G"
comptime ROOM_CTRL_HEADER_BYTES: Int = 20
comptime ROOM_CTRL_NONCE_BYTES: Int = 8
comptime ROOM_CTRL_MAC_BYTES: Int = 32
comptime ROOM_CTRL_AUTH_TRAILER_BYTES: Int = ROOM_CTRL_NONCE_BYTES + ROOM_CTRL_MAC_BYTES
comptime ROOM_MAX_PEERS: Int = 8
comptime ROOM_MAX_DYNAMIC_PEERS: Int = 128
comptime ROOM_MAX_ROOMS: Int = 64
comptime ROOM_CODE_MAX_TEXT_BYTES: Int = 16
comptime ROOM_MAX_PAYLOAD_BYTES: Int = UDP_MAX_DATAGRAM_BYTES - ROOM_CTRL_HEADER_BYTES - 8 - AEAD_TAG_BYTES
comptime ROOM_MAX_INBOX_MESSAGES: Int = 256
comptime ROOM_RATE_BUCKET_COUNT: Int = 64
comptime ROOM_DEFAULT_MAX_CTRL_PER_SEC: Int = 64
comptime ROOM_DEFAULT_MAX_DATA_PER_SEC: Int = 512
comptime ROOM_DEFAULT_MAX_ROOMS_PER_ENDPOINT: Int = 8
comptime ROOM_MAX_EPOCH_JUMP: UInt32 = 4

comptime ROOM_MSG_CREATE: UInt8 = 1
comptime ROOM_MSG_JOIN: UInt8 = 2
comptime ROOM_MSG_ROSTER: UInt8 = 3
comptime ROOM_MSG_HEARTBEAT: UInt8 = 4
comptime ROOM_MSG_HOST_ELECT: UInt8 = 5
comptime ROOM_MSG_DATA: UInt8 = 6
comptime ROOM_MSG_SNAPSHOT_ANCHOR: UInt8 = 7
comptime ROOM_MSG_NOISE_PFS: UInt8 = 8

comptime ROOM_PFS_MSG1: Int = 1
comptime ROOM_PFS_MSG2: Int = 2
comptime ROOM_PFS_MSG3: Int = 3
comptime ROOM_PFS_COOKIE_BYTES: Int = 16

comptime ROOM_DEFAULT_HOST_TIMEOUT_MS: Float64 = 2500.0
comptime ROOM_DEFAULT_HEARTBEAT_INTERVAL_MS: Float64 = 120.0

comptime NET_PROFILE_LAN: Int = 0
comptime NET_PROFILE_4G_JITTER: Int = 1
comptime NET_PROFILE_WIFI_LOSS: Int = 2


@always_inline
def _rm_u16_le(ptr: Int, off: Int) -> UInt16:
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=ptr + off)
    return UInt16(p[unsafe_offset=0]) | (UInt16(p[unsafe_offset=1]) << 8)


@always_inline
def _rm_u32_le(ptr: Int, off: Int) -> UInt32:
    return Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=ptr + off).unsafe_load[alignment=1]()


@always_inline
def _rm_u64_le(ptr: Int, off: Int) -> UInt64:
    return Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=ptr + off).unsafe_load[alignment=1]()


@always_inline
def _rm_put_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


@always_inline
def _rm_put_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _rm_put_u64_le(mut out: List[UInt8], v: UInt64):
    for s in range(8):
        out.append(UInt8((v >> UInt64(s * 8)) & UInt64(0xFF)))


@always_inline
def _rm_put_ep(mut out: List[UInt8], ep: NetEndpoint):
    _rm_put_u64_le(out, ep.addr_hi)
    _rm_put_u64_le(out, ep.addr_lo)
    _rm_put_u16_le(out, ep.port)
    _rm_put_u32_le(out, ep.scope_id)


@always_inline
def _rm_get_ep(ptr: Int, off: Int) -> NetEndpoint:
    return NetEndpoint(
        _rm_u64_le(ptr, off),
        _rm_u64_le(ptr, off + 8),
        _rm_u16_le(ptr, off + 16),
        _rm_u32_le(ptr, off + 18),
    )


@always_inline
def _crockford_encode_char(val: Int) -> UInt8:
    # "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    var v = val & 31
    if v < 10:
        return UInt8(48 + v)
    if v < 18:
        return UInt8(65 + (v - 10))  # A..H
    if v < 20:
        return UInt8(74 + (v - 18))  # J, K
    if v < 22:
        return UInt8(77 + (v - 20))  # M, N
    if v < 27:
        return UInt8(80 + (v - 22))  # P, Q, R, S, T
    return UInt8(86 + (v - 27))      # V, W, X, Y, Z


@always_inline
def _crockford_decode_char(b: UInt8) -> Int:
    var c = Int(b)
    if c >= 97 and c <= 122:
        c -= 32  # uppercase
    if c == 79:  # 'O' -> '0'
        return 0
    if c == 73 or c == 76:  # 'I'/'L' -> '1'
        return 1
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 65 and c <= 72:  # A..H
        return 10 + (c - 65)
    if c == 74 or c == 75:   # J, K
        return 18 + (c - 74)
    if c == 77 or c == 78:   # M, N
        return 20 + (c - 77)
    if c >= 80 and c <= 84:  # P..T
        return 22 + (c - 80)
    if c >= 86 and c <= 90:  # V..Z
        return 27 + (c - 86)
    return -1


@always_inline
def _room_check_symbol(d0: Int, d1: Int, d2: Int, d3: Int, d4: Int) -> Int:
    return (d0 * 7 + d1 * 11 + d2 * 13 + d3 * 17 + d4 * 19 + 5) & 31


struct RoomCode(Copyable, ImplicitlyCopyable, Movable, Equatable):
    """6-character Crockford Base32 room code (`XXX-XXX`, 5 data symbols + 1 check symbol)."""
    var raw_value: UInt32  # lower 25 bits = 5 base32 symbols, bits 25..29 = check symbol

    def __init__(out self, raw_value: UInt32 = 0):
        self.raw_value = raw_value

    def __eq__(self, other: Self) -> Bool:
        return self.raw_value == other.raw_value

    def __ne__(self, other: Self) -> Bool:
        return self.raw_value != other.raw_value

    @staticmethod
    def from_seed(seed: UInt64) -> Self:
        """Deterministically generates a valid 6-char Crockford Base32 room code."""
        var mixed = mix64(seed ^ UInt64(0x464C4E54524F4F4D))
        var d0 = Int(mixed & 31)
        var d1 = Int((mixed >> 5) & 31)
        var d2 = Int((mixed >> 10) & 31)
        var d3 = Int((mixed >> 15) & 31)
        var d4 = Int((mixed >> 20) & 31)
        var chk = _room_check_symbol(d0, d1, d2, d3, d4)
        var packed = (
            UInt32(d0)
            | (UInt32(d1) << 5)
            | (UInt32(d2) << 10)
            | (UInt32(d3) << 15)
            | (UInt32(d4) << 20)
            | (UInt32(chk) << 25)
        )
        return Self(packed)

    @staticmethod
    def parse(text: String) -> Tuple[Bool, Self]:
        """Parses a 6-character Crockford Base32 room code (`K7M-4QP` or `K7M4QP`)."""
        var span = text.as_bytes()
        if len(span) == 0 or len(span) > ROOM_CODE_MAX_TEXT_BYTES:
            return (False, Self())
        var syms = Array[Int, 6](fill=0)
        var count = 0
        for i in range(len(span)):
            var b = span[i]
            if b == UInt8(45) or b == UInt8(32):  # '-' or ' '
                continue
            if count >= 6:
                return (False, Self())
            var v = _crockford_decode_char(b)
            if v < 0:
                return (False, Self())
            syms[count] = v
            count += 1
        if count != 6:
            return (False, Self())
        var expected = _room_check_symbol(syms[0], syms[1], syms[2], syms[3], syms[4])
        if syms[5] != expected:
            return (False, Self())
        var packed = (
            UInt32(syms[0])
            | (UInt32(syms[1]) << 5)
            | (UInt32(syms[2]) << 10)
            | (UInt32(syms[3]) << 15)
            | (UInt32(syms[4]) << 20)
            | (UInt32(syms[5]) << 25)
        )
        return (True, Self(packed))

    def to_compact(self) -> String:
        var out = List[UInt8](capacity=6)
        for i in range(6):
            var sym = Int((self.raw_value >> UInt32(i * 5)) & UInt32(31))
            out.append(_crockford_encode_char(sym))
        return String(unsafe_from_utf8=out)

    def to_string(self) -> String:
        var out = List[UInt8](capacity=7)
        for i in range(3):
            out.append(_crockford_encode_char(Int((self.raw_value >> UInt32(i * 5)) & UInt32(31))))
        out.append(UInt8(45))  # '-'
        for i in range(3, 6):
            out.append(_crockford_encode_char(Int((self.raw_value >> UInt32(i * 5)) & UInt32(31))))
        return String(unsafe_from_utf8=out)

    def is_valid(self) -> Bool:
        """Verifies the upper reserved bits are zero and the Mod-32 check symbol matches."""
        if (self.raw_value >> UInt32(30)) != 0:
            return False
        var d0 = Int(self.raw_value & UInt32(31))
        var d1 = Int((self.raw_value >> UInt32(5)) & UInt32(31))
        var d2 = Int((self.raw_value >> UInt32(10)) & UInt32(31))
        var d3 = Int((self.raw_value >> UInt32(15)) & UInt32(31))
        var d4 = Int((self.raw_value >> UInt32(20)) & UInt32(31))
        var chk = Int((self.raw_value >> UInt32(25)) & UInt32(31))
        return chk == _room_check_symbol(d0, d1, d2, d3, d4)

    def session_token(self) -> UInt64:
        """Derives a deterministic 64-bit relay `session_token` from the room code via SHA-256."""
        var ikm = List[UInt8](capacity=12)
        ikm.append(UInt8(70)); ikm.append(UInt8(76)); ikm.append(UInt8(82)); ikm.append(UInt8(77))  # FLRM
        _rm_put_u32_le(ikm, self.raw_value)
        var digest = sha256(ikm)
        var tok = _rm_u64_le(Int(digest.unsafe_ptr()), 0)
        _ = len(digest)
        return tok if tok != 0 else UInt64(1)

    def join_token(self) -> UInt32:
        """Derives a domain-separated 32-bit cryptographic join proof bound to the room code."""
        var ikm = List[UInt8](capacity=16)
        ikm.append(UInt8(70)); ikm.append(UInt8(76)); ikm.append(UInt8(74)); ikm.append(UInt8(78))  # FLJN
        _rm_put_u32_le(ikm, self.raw_value)
        _rm_put_u64_le(ikm, self.session_token())
        var digest = sha256(ikm)
        var jtok = _rm_u32_le(Int(digest.unsafe_ptr()), 0)
        _ = len(digest)
        return jtok if jtok != 0 else UInt32(1)

    def room_aead_key(self) -> AeadKey:
        """Derives a deterministic 256-bit ChaCha20-Poly1305 room key via HKDF-SHA256."""
        var salt = List[UInt8](capacity=8)
        for b in String("FLINT-RM").as_bytes():
            salt.append(b)
        var ikm = List[UInt8](capacity=8)
        _rm_put_u32_le(ikm, self.raw_value)
        _rm_put_u32_le(ikm, self.raw_value ^ UInt32(0xA5A55A5A))
        var info = List[UInt8](capacity=10)
        for b in String("room-aead5").as_bytes():
            info.append(b)
        var derived = hkdf_sha256(salt, ikm, info, 32)
        var base = Int(derived.unsafe_ptr())
        var key = AeadKey(
            _rm_u32_le(base, 0),
            _rm_u32_le(base, 4),
            _rm_u32_le(base, 8),
            _rm_u32_le(base, 12),
            _rm_u32_le(base, 16),
            _rm_u32_le(base, 20),
            _rm_u32_le(base, 24),
            _rm_u32_le(base, 28),
        )
        _ = len(derived)
        return key

    def ctrl_auth_key(self) -> List[UInt8]:
        """Derives a domain-separated 256-bit HMAC-SHA256 control-plane key via HKDF-SHA256
        so `ROOM_MSG_CREATE` / `ROOM_MSG_JOIN` never leak the raw 25-bit `RoomCode` on the wire (`#094`)."""
        var salt = List[UInt8](capacity=8)
        for b in String("FLINT-RC").as_bytes():
            salt.append(b)
        var ikm = List[UInt8](capacity=16)
        _rm_put_u32_le(ikm, self.raw_value)
        _rm_put_u64_le(ikm, self.session_token())
        _rm_put_u32_le(ikm, self.join_token())
        var info = List[UInt8](capacity=18)
        for b in String("room-ctrl-hmac-v1").as_bytes():
            info.append(b)
        var derived = hkdf_sha256(salt, ikm, info, 32)
        zeroize_bytes(ikm)
        return derived^

    def ctrl_envelope_mac(self, header_and_body: List[UInt8], nonce: UInt64) -> List[UInt8]:
        """Computes `HMAC-SHA256(ctrl_auth_key(), envelope_domain || header_and_body || le64(nonce))`."""
        var k = self.ctrl_auth_key()
        var mac = room_ctrl_envelope_mac(k, header_and_body, nonce)
        zeroize_bytes(k)
        return mac^


def room_ctrl_envelope_mac(
    auth_key: List[UInt8], header_and_body: List[UInt8], nonce: UInt64
) -> List[UInt8]:
    """Computes a 32-byte HMAC-SHA256 authentication tag over a room control-plane envelope and nonce (`#094`)."""
    var msg = List[UInt8](capacity=22 + len(header_and_body) + 8)
    for b in String("flint-room-ctrl-env-v1").as_bytes():
        msg.append(b)
    for i in range(len(header_and_body)):
        msg.append(header_and_body[i])
    _rm_put_u64_le(msg, nonce)
    return hmac_sha256(auth_key, msg)


def room_ctrl_envelope_mac_ptr(
    auth_key: List[UInt8], data_ptr: Int, body_len: Int, nonce: UInt64
) -> List[UInt8]:
    """Computes a 32-byte HMAC-SHA256 tag directly over `(data_ptr, body_len)` and `nonce` (`#094`)."""
    var msg = List[UInt8](capacity=22 + max(0, body_len) + 8)
    for b in String("flint-room-ctrl-env-v1").as_bytes():
        msg.append(b)
    if data_ptr != 0 and body_len > 0:
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_ptr)
        for i in range(body_len):
            msg.append(p[unsafe_offset=i])
    _rm_put_u64_le(msg, nonce)
    return hmac_sha256(auth_key, msg)


def room_ctrl_verify_envelope(
    auth_key: List[UInt8],
    data_ptr: Int,
    length: Int,
    mut replay_win: ReplayWindow64,
) -> Tuple[Bool, Bool, UInt64]:
    """Verifies a room control-plane HMAC-SHA256 trailer `[nonce(8) | mac(32)]` and replay window (`#094`).
    Returns `(ok, was_replay, nonce)`."""
    if (
        len(auth_key) != ROOM_CTRL_MAC_BYTES
        or data_ptr == 0
        or length < ROOM_CTRL_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES
    ):
        return (False, False, UInt64(0))
    var body_len = length - ROOM_CTRL_AUTH_TRAILER_BYTES
    var nonce = _rm_u64_le(data_ptr, body_len)
    if nonce == UInt64(0):
        return (False, False, UInt64(0))
    if not replay_win.would_accept(nonce):
        return (False, True, nonce)
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_ptr)
    var recv_tag = List[UInt8](capacity=ROOM_CTRL_MAC_BYTES)
    for i in range(ROOM_CTRL_MAC_BYTES):
        recv_tag.append(p[unsafe_offset=body_len + ROOM_CTRL_NONCE_BYTES + i])
    var expected = room_ctrl_envelope_mac_ptr(auth_key, data_ptr, body_len, nonce)
    var eq = constant_time_eq(expected, recv_tag)
    zeroize_bytes(expected)
    zeroize_bytes(recv_tag)
    if not eq:
        return (False, False, nonce)
    replay_win.record(nonce)
    return (True, False, nonce)


def room_relay_build_register_packet(
    code: RoomCode,
    src_peer: Int,
    nonce: UInt64,
    seq: UInt16 = 0,
) -> List[UInt8]:
    """Builds an HMAC-SHA256-authenticated `RELAY_FLAG_REGISTER` packet (`18 B header + 40 B [nonce|mac]`, `#094`)."""
    var hdr = RelayForwardHeader(
        session_token=code.session_token(),
        src_peer=src_peer,
        dst_peer=0,
        flags=RELAY_FLAG_REGISTER,
        seq=seq,
        hop_ttl=1,
    )
    var pkt = List[UInt8](unsafe_uninit_length=RELAY_HEADER_BYTES)
    hdr.write_into(pkt)
    var eff_nonce = nonce if nonce != UInt64(0) else UInt64(1)
    var k = code.ctrl_auth_key()
    var mac = room_ctrl_envelope_mac(k, pkt, eff_nonce)
    zeroize_bytes(k)
    _rm_put_u64_le(pkt, eff_nonce)
    for mi in range(ROOM_CTRL_MAC_BYTES):
        pkt.append(mac[mi])
    zeroize_bytes(mac)
    return pkt^


def room_relay_verify_register(
    auth_key: List[UInt8],
    data_ptr: Int,
    length: Int,
    mut replay_win: ReplayWindow64,
) -> Tuple[Bool, Bool, UInt64]:
    """Verifies an HMAC-SHA256-authenticated `RELAY_FLAG_REGISTER` envelope (`18 B header + 40 B [nonce|mac]`, `#094`).
    Returns `(ok, was_replay, nonce)`."""
    if (
        len(auth_key) != ROOM_CTRL_MAC_BYTES
        or data_ptr == 0
        or length != RELAY_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES
    ):
        return (False, False, UInt64(0))
    var nonce = _rm_u64_le(data_ptr, RELAY_HEADER_BYTES)
    if nonce == UInt64(0):
        return (False, False, UInt64(0))
    if not replay_win.would_accept(nonce):
        return (False, True, nonce)
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_ptr)
    var recv_tag = List[UInt8](capacity=ROOM_CTRL_MAC_BYTES)
    for i in range(ROOM_CTRL_MAC_BYTES):
        recv_tag.append(p[unsafe_offset=RELAY_HEADER_BYTES + ROOM_CTRL_NONCE_BYTES + i])
    var expected = room_ctrl_envelope_mac_ptr(auth_key, data_ptr, RELAY_HEADER_BYTES, nonce)
    var eq = constant_time_eq(expected, recv_tag)
    zeroize_bytes(expected)
    zeroize_bytes(recv_tag)
    if not eq:
        return (False, False, nonce)
    replay_win.record(nonce)
    return (True, False, nonce)


def _room_ctrl_mac_fingerprint(data_ptr: Int, mac_offset: Int) -> UInt64:
    var h = _rm_u64_le(data_ptr, mac_offset) ^ mix64(_rm_u64_le(data_ptr, mac_offset + 8))
    h ^= mix64(_rm_u64_le(data_ptr, mac_offset + 16) ^ _rm_u64_le(data_ptr, mac_offset + 24))
    return h if h != UInt64(0) else UInt64(1)


def _room_ctrl_mac_nonzero(data_ptr: Int, mac_offset: Int) -> Bool:
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_ptr)
    var acc: UInt8 = 0
    for i in range(ROOM_CTRL_MAC_BYTES):
        acc |= p[unsafe_offset=mac_offset + i]
    return acc != UInt8(0)


@fieldwise_init
struct RoomPeerEntry(Copyable, ImplicitlyCopyable, Movable):
    var active: Bool
    var peer_id: Int
    var endpoint: NetEndpoint
    var last_seen_ms: Float64
    var rtt_ms: Float64
    var is_host: Bool

    def __init__(out self):
        self.active = False
        self.peer_id = -1
        self.endpoint = NetEndpoint()
        self.last_seen_ms = 0.0
        self.rtt_ms = 20.0
        self.is_host = False


struct RelayedTransport[T: NetTransport & Deinitable](NetTransport):
    """Polymorphic `NetTransport` combining `NATPunchProbe` direct UDP with automatic `RelayForwardHeader` fallback."""
    var inner: Self.T
    var relay_endpoint: NetEndpoint
    var session_token: UInt64
    var local_peer_id: Int
    var peer_endpoints: Array[NetEndpoint, ROOM_MAX_PEERS]
    var peer_active: Array[UInt8, ROOM_MAX_PEERS]
    var peer_direct: Array[UInt8, ROOM_MAX_PEERS]
    var punch_probes: List[NATPunchProbe]
    var seq: UInt16
    var rx_scratch: List[UInt8]
    var rx_offsets: List[Int]
    var rx_lengths: List[Int]
    var rx_senders: List[NetEndpoint]
    var tx_buf: List[UInt8]
    var relayed_packets_sent: Int
    var direct_packets_sent: Int

    def __init__(
        out self,
        var inner: Self.T,
        relay_endpoint: NetEndpoint,
        session_token: UInt64,
        local_peer_id: Int,
    ):
        self.inner = inner^
        self.relay_endpoint = relay_endpoint
        self.session_token = session_token
        self.local_peer_id = local_peer_id
        self.peer_endpoints = Array[NetEndpoint, ROOM_MAX_PEERS](fill=NetEndpoint())
        self.peer_active = Array[UInt8, ROOM_MAX_PEERS](fill=0)
        self.peer_direct = Array[UInt8, ROOM_MAX_PEERS](fill=0)
        self.punch_probes = List[NATPunchProbe](capacity=ROOM_MAX_PEERS)
        for _ in range(ROOM_MAX_PEERS):
            self.punch_probes.append(NATPunchProbe())
        self.seq = 0
        self.rx_scratch = List[UInt8](capacity=UDP_RING_CAPACITY * UDP_MAX_DATAGRAM_BYTES)
        self.rx_offsets = List[Int](capacity=UDP_RING_CAPACITY)
        self.rx_lengths = List[Int](capacity=UDP_RING_CAPACITY)
        self.rx_senders = List[NetEndpoint](capacity=UDP_RING_CAPACITY)
        self.tx_buf = List[UInt8](capacity=UDP_MAX_DATAGRAM_BYTES)
        self.relayed_packets_sent = 0
        self.direct_packets_sent = 0

    def local_endpoint(self) -> NetEndpoint:
        return self.inner.local_endpoint()

    def register_peer(mut self, peer_id: Int, ep: NetEndpoint, direct_ready: Bool = False):
        if peer_id < 0 or peer_id >= ROOM_MAX_PEERS:
            return
        self.peer_endpoints[peer_id] = ep
        self.peer_active[peer_id] = UInt8(1)
        self.peer_direct[peer_id] = UInt8(1) if direct_ready else UInt8(0)

    def _find_peer_by_ep(self, ep: NetEndpoint) -> Int:
        for i in range(ROOM_MAX_PEERS):
            if self.peer_active[i] != 0 and self.peer_endpoints[i] == ep:
                return i
        return -1

    def begin_nat_punch(mut self, peer_id: Int, now_ms: Float64):
        if peer_id < 0 or peer_id >= ROOM_MAX_PEERS or self.peer_active[peer_id] == 0:
            return
        self.punch_probes[peer_id].session_token = self.session_token
        self.punch_probes[peer_id].local_peer = self.local_peer_id
        self.punch_probes[peer_id].relay_endpoint = self.relay_endpoint
        self.punch_probes[peer_id].set_target(peer_id, self.peer_endpoints[peer_id])
        self.punch_probes[peer_id].restart_probe(now_ms)
        _ = self.punch_probes[peer_id].send_probe(self.inner, now_ms)

    def poll_nat_probes(mut self, now_ms: Float64):
        for i in range(ROOM_MAX_PEERS):
            if self.peer_active[i] == 0:
                continue
            self.punch_probes[i].poll(self.inner, now_ms)
            if self.punch_probes[i].state == PUNCH_STATE_DIRECT:
                self.peer_direct[i] = UInt8(1)
            elif self.punch_probes[i].state == PUNCH_STATE_RELAY_FALLBACK:
                self.peer_direct[i] = UInt8(0)

    def send_raw(mut self, dst: NetEndpoint, data_ptr: Int, length: Int) -> Bool:
        if data_ptr == 0 or length <= 0 or length > UDP_MAX_DATAGRAM_BYTES:
            return False
        var pid = self._find_peer_by_ep(dst)
        if pid >= 0 and self.peer_direct[pid] != 0:
            self.direct_packets_sent += 1
            return self.inner.send_raw(dst, data_ptr, length)
        if pid >= 0 and self.relay_endpoint.port != 0:
            if RELAY_HEADER_BYTES + length > UDP_MAX_DATAGRAM_BYTES:
                return False
            self.seq += 1
            var hdr = RelayForwardHeader(
                session_token=self.session_token,
                src_peer=self.local_peer_id,
                dst_peer=pid,
                flags=RELAY_FLAG_DATA,
                seq=self.seq,
                hop_ttl=1,
            )
            self.tx_buf.clear()
            self.tx_buf.resize(unsafe_uninit_length=RELAY_HEADER_BYTES + length)
            hdr.write_into(self.tx_buf)
            _ = external_call["memcpy", Int](
                Int(self.tx_buf.unsafe_ptr()) + RELAY_HEADER_BYTES,
                data_ptr,
                Int64(length),
            )
            var ok = self.inner.send_raw(
                self.relay_endpoint, Int(self.tx_buf.unsafe_ptr()), len(self.tx_buf)
            )
            _ = len(self.tx_buf)
            if ok:
                self.relayed_packets_sent += 1
            return ok
        self.direct_packets_sent += 1
        return self.inner.send_raw(dst, data_ptr, length)

    def queue_send_raw(mut self, dst: NetEndpoint, data_ptr: Int, length: Int) -> Bool:
        return self.send_raw(dst, data_ptr, length)

    def flush_sends(mut self) -> Int:
        return self.inner.flush_sends()

    def recv_batch(mut self, mut out_views: List[DatagramView]) -> Int:
        out_views.clear()
        var raw_views = List[DatagramView](capacity=UDP_RING_CAPACITY)
        var n = self.inner.recv_batch(raw_views)
        if n <= 0:
            return 0
        self.rx_scratch.clear()
        self.rx_offsets.clear()
        self.rx_lengths.clear()
        self.rx_senders.clear()
        for i in range(n):
            var v = raw_views[i]
            if v.data_ptr == 0 or v.length <= 0 or v.length > UDP_MAX_DATAGRAM_BYTES:
                continue
            # Dispatch incoming NAT punch control datagrams to matching peer probes
            if v.length >= 24:
                var handled_punch = False
                for pid in range(ROOM_MAX_PEERS):
                    if self.peer_active[pid] != 0:
                        if self.punch_probes[pid].ingest_datagram(v, self.inner, 0.0):
                            if self.punch_probes[pid].is_direct():
                                self.peer_direct[pid] = UInt8(1)
                            handled_punch = True
                            break
                if handled_punch:
                    continue
            if v.length >= RELAY_HEADER_BYTES:
                var parsed = RelayForwardHeader.parse_from_ptr(v.data_ptr, v.length)
                if parsed[0] and parsed[1].session_token == self.session_token and parsed[1].flags == RELAY_FLAG_DATA:
                    var src_pid = parsed[1].src_peer
                    var payload_len = v.length - RELAY_HEADER_BYTES
                    if payload_len > 0:
                        var off = len(self.rx_scratch)
                        self.rx_scratch.resize(unsafe_uninit_length=off + payload_len)
                        _ = external_call["memcpy", Int](
                            Int(self.rx_scratch.unsafe_ptr()) + off,
                            v.data_ptr + RELAY_HEADER_BYTES,
                            Int64(payload_len),
                        )
                        var ep = self.peer_endpoints[src_pid] if (src_pid >= 0 and src_pid < ROOM_MAX_PEERS and self.peer_active[src_pid] != 0) else v.sender
                        self.rx_offsets.append(off)
                        self.rx_lengths.append(payload_len)
                        self.rx_senders.append(ep)
                    continue
            var off = len(self.rx_scratch)
            self.rx_scratch.resize(unsafe_uninit_length=off + v.length)
            if v.length > 0:
                _ = external_call["memcpy", Int](
                    Int(self.rx_scratch.unsafe_ptr()) + off,
                    v.data_ptr,
                    Int64(v.length),
                )
            self.rx_offsets.append(off)
            self.rx_lengths.append(v.length)
            self.rx_senders.append(v.sender)
        var base_ptr = Int(self.rx_scratch.unsafe_ptr())
        for i in range(len(self.rx_offsets)):
            var dv = DatagramView()
            dv.sender = self.rx_senders[i]
            dv.data_ptr = base_ptr + self.rx_offsets[i]
            dv.length = self.rx_lengths[i]
            out_views.append(dv)
        return len(out_views)


struct _DirectoryRoom(Copyable, Movable):
    var active: Bool
    var session_token: UInt64
    var room_code_raw: UInt32
    var join_token: UInt32
    var ctrl_auth_key: List[UInt8]
    var has_ctrl_auth_key: Bool
    var ctrl_ep_keys: List[NetEndpoint]
    var ctrl_ep_replays: List[ReplayWindow64]
    var seen_ctrl_macs: Array[UInt64, 64]
    var seen_ctrl_mac_cursor: Int
    var relay_ctrl_nonce_seq: UInt64
    var creator_endpoint: NetEndpoint
    var host_peer_id: Int
    var host_epoch: UInt32
    var roster_seq: UInt32
    var max_peers: Int
    var last_activity_ms: Float64
    var peers: List[RoomPeerEntry]

    def __init__(out self, max_peers: Int = ROOM_MAX_PEERS):
        self.active = False
        self.session_token = 0
        self.room_code_raw = 0
        self.join_token = 0
        self.ctrl_auth_key = List[UInt8]()
        self.has_ctrl_auth_key = False
        self.ctrl_ep_keys = List[NetEndpoint]()
        self.ctrl_ep_replays = List[ReplayWindow64]()
        self.seen_ctrl_macs = Array[UInt64, 64](fill=UInt64(0))
        self.seen_ctrl_mac_cursor = 0
        self.relay_ctrl_nonce_seq = UInt64(1)
        self.creator_endpoint = NetEndpoint()
        self.host_peer_id = 0
        self.host_epoch = 1
        self.roster_seq = 0
        self.max_peers = max(1, min(ROOM_MAX_DYNAMIC_PEERS, max_peers))
        self.last_activity_ms = 0.0
        self.peers = List[RoomPeerEntry](length=self.max_peers, fill=RoomPeerEntry())

    def __init__(out self, *, copy: Self):
        self.active = copy.active
        self.session_token = copy.session_token
        self.room_code_raw = copy.room_code_raw
        self.join_token = copy.join_token
        self.ctrl_auth_key = copy.ctrl_auth_key.copy()
        self.has_ctrl_auth_key = copy.has_ctrl_auth_key
        self.ctrl_ep_keys = copy.ctrl_ep_keys.copy()
        self.ctrl_ep_replays = copy.ctrl_ep_replays.copy()
        self.seen_ctrl_macs = copy.seen_ctrl_macs.copy()
        self.seen_ctrl_mac_cursor = copy.seen_ctrl_mac_cursor
        self.relay_ctrl_nonce_seq = copy.relay_ctrl_nonce_seq
        self.creator_endpoint = copy.creator_endpoint
        self.host_peer_id = copy.host_peer_id
        self.host_epoch = copy.host_epoch
        self.roster_seq = copy.roster_seq
        self.max_peers = copy.max_peers
        self.last_activity_ms = copy.last_activity_ms
        self.peers = copy.peers.copy()

    def _replay_slot_for_ep(mut self, ep: NetEndpoint) -> Int:
        for i in range(len(self.ctrl_ep_keys)):
            if self.ctrl_ep_keys[i] == ep:
                return i
        var cap = max(16, self.max_peers * 2)
        if len(self.ctrl_ep_keys) >= cap:
            _ = self.ctrl_ep_keys.pop(0)
            _ = self.ctrl_ep_replays.pop(0)
        var idx = len(self.ctrl_ep_keys)
        self.ctrl_ep_keys.append(ep)
        self.ctrl_ep_replays.append(ReplayWindow64())
        return idx

    def has_seen_ctrl_mac(self, fp: UInt64) -> Bool:
        if fp == UInt64(0):
            return False
        for i in range(64):
            if self.seen_ctrl_macs[i] == fp:
                return True
        return False

    def record_ctrl_mac(mut self, fp: UInt64):
        if fp == UInt64(0):
            return
        self.seen_ctrl_macs[self.seen_ctrl_mac_cursor & 63] = fp
        self.seen_ctrl_mac_cursor = (self.seen_ctrl_mac_cursor + 1) & 63


struct _EndpointRateBucket(Copyable, ImplicitlyCopyable, Movable):
    var active: Bool
    var endpoint: NetEndpoint
    var window_start_ms: Float64
    var last_seen_ms: Float64
    var ctrl_count: Int
    var data_count: Int

    def __init__(out self):
        self.active = False
        self.endpoint = NetEndpoint()
        self.window_start_ms = 0.0
        self.last_seen_ms = 0.0
        self.ctrl_count = 0
        self.data_count = 0


struct RoomDirectoryRelay[T: NetTransport & Deinitable](Movable):
    """Self-hostable pure-Mojo room directory & zero-drop datagram relay with idle-room TTL eviction,
    join-token validation, endpoint authentication, and per-endpoint rate bounds."""
    var transport: Self.T
    var rooms: List[_DirectoryRoom]
    var rx_views: List[DatagramView]
    var rate_buckets: Array[_EndpointRateBucket, ROOM_RATE_BUCKET_COUNT]
    var max_ctrl_per_sec: Int
    var max_data_per_sec: Int
    var max_rooms_per_endpoint: Int
    var default_max_peers: Int
    var packets_forwarded: Int
    var rooms_created: Int
    var rooms_evicted: Int
    var rate_limited_packets: Int
    var auth_rejected_packets: Int
    var require_ctrl_hmac: Bool
    var ctrl_hmac_verified: Int
    var ctrl_replay_drops: Int
    var idle_timeout_ms: Float64
    var host_elect_timeout_ms: Float64

    def __init__(
        out self,
        var transport: Self.T,
        idle_timeout_ms: Float64 = 30000.0,
        max_ctrl_per_sec: Int = ROOM_DEFAULT_MAX_CTRL_PER_SEC,
        max_data_per_sec: Int = ROOM_DEFAULT_MAX_DATA_PER_SEC,
        max_rooms_per_endpoint: Int = ROOM_DEFAULT_MAX_ROOMS_PER_ENDPOINT,
        default_max_peers: Int = ROOM_MAX_PEERS,
        require_ctrl_hmac: Bool = True,
        host_elect_timeout_ms: Float64 = 300.0,
    ):
        self.transport = transport^
        self.default_max_peers = max(1, min(ROOM_MAX_DYNAMIC_PEERS, default_max_peers))
        self.rooms = List[_DirectoryRoom](capacity=ROOM_MAX_ROOMS)
        for _ in range(ROOM_MAX_ROOMS):
            self.rooms.append(_DirectoryRoom(self.default_max_peers))
        self.rx_views = List[DatagramView](capacity=UDP_RING_CAPACITY)
        self.rate_buckets = Array[_EndpointRateBucket, ROOM_RATE_BUCKET_COUNT](fill=_EndpointRateBucket())
        self.max_ctrl_per_sec = max(1, max_ctrl_per_sec)
        self.max_data_per_sec = max(1, max_data_per_sec)
        self.max_rooms_per_endpoint = max(1, min(ROOM_MAX_ROOMS, max_rooms_per_endpoint))
        self.packets_forwarded = 0
        self.rooms_created = 0
        self.rooms_evicted = 0
        self.rate_limited_packets = 0
        self.auth_rejected_packets = 0
        self.require_ctrl_hmac = require_ctrl_hmac
        self.ctrl_hmac_verified = 0
        self.ctrl_replay_drops = 0
        self.idle_timeout_ms = max(0.0, idle_timeout_ms)
        self.host_elect_timeout_ms = max(0.0, host_elect_timeout_ms)

    def _check_rate_limit(mut self, ep: NetEndpoint, now_ms: Float64, is_ctrl: Bool) -> Bool:
        var slot = -1
        var oldest_slot = 0
        var oldest_ms = 1.0e30
        for i in range(ROOM_RATE_BUCKET_COUNT):
            if self.rate_buckets[i].active:
                if self.rate_buckets[i].endpoint == ep:
                    slot = i
                    break
                if self.rate_buckets[i].last_seen_ms < oldest_ms:
                    oldest_ms = self.rate_buckets[i].last_seen_ms
                    oldest_slot = i
            elif slot < 0:
                slot = i
        if slot < 0:
            slot = oldest_slot
            self.rate_buckets[slot] = _EndpointRateBucket()
        if not self.rate_buckets[slot].active or self.rate_buckets[slot].endpoint != ep:
            self.rate_buckets[slot] = _EndpointRateBucket()
            self.rate_buckets[slot].active = True
            self.rate_buckets[slot].endpoint = ep
            self.rate_buckets[slot].window_start_ms = now_ms
        elif (now_ms - self.rate_buckets[slot].window_start_ms) >= 1000.0 or now_ms < self.rate_buckets[slot].window_start_ms:
            self.rate_buckets[slot].window_start_ms = now_ms
            self.rate_buckets[slot].ctrl_count = 0
            self.rate_buckets[slot].data_count = 0
        self.rate_buckets[slot].last_seen_ms = now_ms
        if is_ctrl:
            if self.rate_buckets[slot].ctrl_count >= self.max_ctrl_per_sec:
                self.rate_limited_packets += 1
                return False
            self.rate_buckets[slot].ctrl_count += 1
        else:
            if self.rate_buckets[slot].data_count >= self.max_data_per_sec:
                self.rate_limited_packets += 1
                return False
            self.rate_buckets[slot].data_count += 1
        return True

    def _count_rooms_for_endpoint(self, ep: NetEndpoint) -> Int:
        var cnt = 0
        for i in range(len(self.rooms)):
            if self.rooms[i].active and self.rooms[i].creator_endpoint == ep:
                cnt += 1
        return cnt

    def evict_idle_rooms(mut self, now_ms: Float64, timeout_ms: Float64 = -1.0) -> Int:
        """Reclaims active rooms with no traffic for `timeout_ms` so room slots never leak."""
        var limit = timeout_ms if timeout_ms >= 0.0 else self.idle_timeout_ms
        if limit <= 0.0:
            return 0
        var evicted = 0
        for i in range(len(self.rooms)):
            if self.rooms[i].active and (now_ms - self.rooms[i].last_activity_ms) >= limit:
                self.rooms[i] = _DirectoryRoom()
                self.rooms_evicted += 1
                evicted += 1
        return evicted

    def active_room_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.rooms)):
            if self.rooms[i].active:
                cnt += 1
        return cnt

    def local_endpoint(self) -> NetEndpoint:
        return self.transport.local_endpoint()

    def _find_room(self, session_token: UInt64) -> Int:
        for i in range(len(self.rooms)):
            if self.rooms[i].active and self.rooms[i].session_token == session_token:
                return i
        return -1

    def _alloc_room(
        mut self,
        session_token: UInt64,
        room_raw: UInt32,
        max_peers: Int = -1,
    ) -> Int:
        var cap = self.default_max_peers if max_peers <= 0 else max(1, min(ROOM_MAX_DYNAMIC_PEERS, max_peers))
        for i in range(len(self.rooms)):
            if not self.rooms[i].active:
                self.rooms[i] = _DirectoryRoom(cap)
                self.rooms[i].active = True
                self.rooms[i].session_token = session_token
                self.rooms[i].room_code_raw = room_raw
                self.rooms_created += 1
                return i
        return -1

    def provision_room(
        mut self,
        code: RoomCode,
        max_peers: Int = ROOM_MAX_PEERS,
        now_ms: Float64 = 0.0,
    ) -> Int:
        """Pre-provisions a room slot on this relay with HMAC-SHA256 control-plane key derivation
        and configurable capacity up to `ROOM_MAX_DYNAMIC_PEERS` (128)."""
        var tok = code.session_token()
        var existing = self._find_room(tok)
        if existing >= 0:
            if not self.rooms[existing].has_ctrl_auth_key:
                self.rooms[existing].ctrl_auth_key = code.ctrl_auth_key()
                self.rooms[existing].has_ctrl_auth_key = True
            return existing
        var ridx = self._alloc_room(tok, code.raw_value, max_peers)
        if ridx >= 0:
            self.rooms[ridx].join_token = code.join_token()
            self.rooms[ridx].ctrl_auth_key = code.ctrl_auth_key()
            self.rooms[ridx].has_ctrl_auth_key = True
            self.rooms[ridx].last_activity_ms = now_ms
            self.rooms[ridx].host_peer_id = 0
            self.rooms[ridx].host_epoch = 1
        return ridx

    def authorize_room_code(
        mut self,
        code: RoomCode,
        max_peers: Int = ROOM_MAX_PEERS,
        now_ms: Float64 = 0.0,
    ) -> Int:
        """Registers `code`'s derived HMAC-SHA256 control-plane auth key on this relay (`#094`)."""
        return self.provision_room(code, max_peers, now_ms)

    def _verify_room_ctrl_envelope(
        mut self,
        ridx: Int,
        sender: NetEndpoint,
        data_ptr: Int,
        length: Int,
    ) -> Bool:
        if length < ROOM_CTRL_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES:
            self.auth_rejected_packets += 1
            return False
        var mac_off = length - ROOM_CTRL_MAC_BYTES
        var fp = _room_ctrl_mac_fingerprint(data_ptr, mac_off)
        if self.rooms[ridx].has_seen_ctrl_mac(fp):
            self.ctrl_replay_drops += 1
            self.auth_rejected_packets += 1
            return False
        var ep_slot = self.rooms[ridx]._replay_slot_for_ep(sender)
        if self.rooms[ridx].has_ctrl_auth_key:
            var ver = room_ctrl_verify_envelope(
                self.rooms[ridx].ctrl_auth_key,
                data_ptr,
                length,
                self.rooms[ridx].ctrl_ep_replays[ep_slot],
            )
            if not ver[0]:
                if ver[1]:
                    self.ctrl_replay_drops += 1
                self.auth_rejected_packets += 1
                return False
            self.rooms[ridx].record_ctrl_mac(fp)
            self.ctrl_hmac_verified += 1
            return True
        if self.require_ctrl_hmac:
            # Fail closed: never accept unverified control envelopes when require_ctrl_hmac=True (#094)
            self.auth_rejected_packets += 1
            return False
        var nonce = _rm_u64_le(data_ptr, length - ROOM_CTRL_AUTH_TRAILER_BYTES)
        if nonce == UInt64(0) or not _room_ctrl_mac_nonzero(data_ptr, mac_off):
            self.auth_rejected_packets += 1
            return False
        if not self.rooms[ridx].ctrl_ep_replays[ep_slot].would_accept(nonce):
            self.ctrl_replay_drops += 1
            self.auth_rejected_packets += 1
            return False
        self.rooms[ridx].ctrl_ep_replays[ep_slot].record(nonce)
        self.rooms[ridx].record_ctrl_mac(fp)
        return True

    def _broadcast_roster(mut self, ridx: Int):
        self.rooms[ridx].roster_seq += 1
        var cap = self.rooms[ridx].max_peers
        var active_ids = List[Int]()
        for p in range(cap):
            if self.rooms[ridx].peers[p].active:
                active_ids.append(p)
        var total_active = len(active_ids)
        comptime PAGE_SIZE: Int = 42  # 24 + 42 * 24 + 40 HMAC = 1072 B <= 1180 B MTU
        var num_pages = max(1, (total_active + PAGE_SIZE - 1) // PAGE_SIZE)
        for page in range(num_pages):
            var start = page * PAGE_SIZE
            var end = min(total_active, start + PAGE_SIZE)
            var count = end - start
            var extra_auth = ROOM_CTRL_AUTH_TRAILER_BYTES if self.rooms[ridx].has_ctrl_auth_key else 0
            var pkt = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES + 4 + count * 24 + extra_auth)
            _rm_put_u32_le(pkt, ROOM_WIRE_MAGIC)
            _rm_put_u64_le(pkt, self.rooms[ridx].session_token)
            pkt.append(ROOM_MSG_ROSTER)
            pkt.append(UInt8(self.rooms[ridx].host_peer_id & 0xFF))
            _rm_put_u16_le(pkt, UInt16(count))
            _rm_put_u32_le(pkt, self.rooms[ridx].host_epoch)
            _rm_put_u32_le(pkt, self.rooms[ridx].roster_seq)
            for idx in range(start, end):
                var p = active_ids[idx]
                pkt.append(UInt8(p & 0xFF))
                pkt.append(UInt8(1 if p == self.rooms[ridx].host_peer_id else 0))
                _rm_put_ep(pkt, self.rooms[ridx].peers[p].endpoint)
            if self.rooms[ridx].has_ctrl_auth_key:
                var nonce = self.rooms[ridx].relay_ctrl_nonce_seq
                self.rooms[ridx].relay_ctrl_nonce_seq += UInt64(1)
                var mac = room_ctrl_envelope_mac(self.rooms[ridx].ctrl_auth_key, pkt, nonce)
                _rm_put_u64_le(pkt, nonce)
                for mi in range(ROOM_CTRL_MAC_BYTES):
                    pkt.append(mac[mi])
                zeroize_bytes(mac)
            for idx in range(total_active):
                var dst = active_ids[idx]
                _ = self.transport.send_raw(
                    self.rooms[ridx].peers[dst].endpoint,
                    Int(pkt.unsafe_ptr()),
                    len(pkt),
                )
            _ = len(pkt)

    def poll(mut self, now_ms: Float64) -> Int:
        _ = self.evict_idle_rooms(now_ms)
        var n = self.transport.recv_batch(self.rx_views)
        var handled = 0
        for i in range(n):
            var v = self.rx_views[i]
            if v.data_ptr == 0 or v.length <= 0 or v.length > UDP_MAX_DATAGRAM_BYTES:
                continue
            if v.length >= RELAY_HEADER_BYTES:
                var parsed = RelayForwardHeader.parse_from_ptr(v.data_ptr, v.length)
                if parsed[0]:
                    var hdr = parsed[1]
                    if hdr.session_token == 0:
                        self.auth_rejected_packets += 1
                        continue
                    var ridx = self._find_room(hdr.session_token)
                    if hdr.flags == RELAY_FLAG_REGISTER:
                        if not self._check_rate_limit(v.sender, now_ms, True):
                            continue
                        var cap_lim = self.rooms[ridx].max_peers if ridx >= 0 else self.default_max_peers
                        if hdr.src_peer < 0 or hdr.src_peer >= cap_lim:
                            self.auth_rejected_packets += 1
                            continue
                        # `#094`: Fail-closed HMAC-SHA256 authentication on RELAY_FLAG_REGISTER
                        # preventing unauthenticated room creation or peer slot hijacking/claiming!
                        if self.require_ctrl_hmac or (ridx >= 0 and self.rooms[ridx].has_ctrl_auth_key):
                            if ridx < 0 or not self.rooms[ridx].has_ctrl_auth_key:
                                self.auth_rejected_packets += 1
                                continue
                            if v.length != RELAY_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES:
                                self.auth_rejected_packets += 1
                                continue
                            var rmac_off = v.length - ROOM_CTRL_MAC_BYTES
                            var rfp = _room_ctrl_mac_fingerprint(v.data_ptr, rmac_off)
                            if self.rooms[ridx].has_seen_ctrl_mac(rfp):
                                self.ctrl_replay_drops += 1
                                self.auth_rejected_packets += 1
                                continue
                            var rep_slot = self.rooms[ridx]._replay_slot_for_ep(v.sender)
                            var rver = room_relay_verify_register(
                                self.rooms[ridx].ctrl_auth_key,
                                v.data_ptr,
                                v.length,
                                self.rooms[ridx].ctrl_ep_replays[rep_slot],
                            )
                            if not rver[0]:
                                if rver[1]:
                                    self.ctrl_replay_drops += 1
                                self.auth_rejected_packets += 1
                                continue
                            self.rooms[ridx].record_ctrl_mac(rfp)
                            self.ctrl_hmac_verified += 1
                        elif ridx < 0:
                            if self._count_rooms_for_endpoint(v.sender) >= self.max_rooms_per_endpoint:
                                self.rate_limited_packets += 1
                                continue
                            ridx = self._alloc_room(hdr.session_token, 0)
                            if ridx >= 0:
                                self.rooms[ridx].creator_endpoint = v.sender
                                self.rooms[ridx].last_activity_ms = now_ms
                        if ridx >= 0:
                            # Prevent hijacking a peer slot already bound to another endpoint
                            if (
                                self.rooms[ridx].peers[hdr.src_peer].active
                                and self.rooms[ridx].peers[hdr.src_peer].endpoint != v.sender
                            ):
                                self.auth_rejected_packets += 1
                                continue
                            self.rooms[ridx].last_activity_ms = now_ms
                            self.rooms[ridx].peers[hdr.src_peer] = RoomPeerEntry(
                                True,
                                hdr.src_peer,
                                v.sender,
                                now_ms,
                                0.0,
                                hdr.src_peer == self.rooms[ridx].host_peer_id,
                            )
                            handled += 1
                    elif ridx >= 0 and hdr.flags == RELAY_FLAG_DATA and hdr.hop_ttl > 0:
                        if not self._check_rate_limit(v.sender, now_ms, False):
                            continue
                        var r_cap = self.rooms[ridx].max_peers
                        # Verify sender is the authenticated registered owner of src_peer
                        if (
                            hdr.src_peer < 0
                            or hdr.src_peer >= r_cap
                            or not self.rooms[ridx].peers[hdr.src_peer].active
                            or self.rooms[ridx].peers[hdr.src_peer].endpoint != v.sender
                        ):
                            self.auth_rejected_packets += 1
                            continue
                        self.rooms[ridx].last_activity_ms = now_ms
                        if hdr.dst_peer == 255:
                            # Broadcast to all other peers in the room
                            for p in range(r_cap):
                                if p != hdr.src_peer and self.rooms[ridx].peers[p].active:
                                    _ = self.transport.send_raw(
                                        self.rooms[ridx].peers[p].endpoint,
                                        v.data_ptr,
                                        v.length,
                                    )
                                    self.packets_forwarded += 1
                        elif hdr.dst_peer >= 0 and hdr.dst_peer < r_cap and self.rooms[ridx].peers[hdr.dst_peer].active:
                            _ = self.transport.send_raw(
                                self.rooms[ridx].peers[hdr.dst_peer].endpoint,
                                v.data_ptr,
                                v.length,
                            )
                            self.packets_forwarded += 1
                        handled += 1
                    continue

            if v.length < ROOM_CTRL_HEADER_BYTES:
                continue
            if _rm_u32_le(v.data_ptr, 0) != ROOM_WIRE_MAGIC:
                continue
            var tok = _rm_u64_le(v.data_ptr, 4)
            if tok == 0:
                self.auth_rejected_packets += 1
                continue
            var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=v.data_ptr)
            var msg_kind = p[unsafe_offset=12]
            var sender_pid = Int(p[unsafe_offset=13])
            var epoch = _rm_u32_le(v.data_ptr, 16)

            if msg_kind == ROOM_MSG_CREATE:
                if not self._check_rate_limit(v.sender, now_ms, True):
                    continue
                # `#094`: ROOM_MSG_CREATE MUST carry HMAC-SHA256 + nonce trailer (60 B) and NEVER leak raw RoomCode in `epoch`!
                if v.length != ROOM_CTRL_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES or epoch != UInt32(0):
                    self.auth_rejected_packets += 1
                    continue
                var req_cap = Int(_rm_u16_le(v.data_ptr, 14))
                var ridx = self._find_room(tok)
                if ridx >= 0:
                    if not self._verify_room_ctrl_envelope(ridx, v.sender, v.data_ptr, v.length):
                        continue
                    # Only allow idempotent create retry from the existing host endpoint; never hijack!
                    var cur_host = self.rooms[ridx].host_peer_id
                    if (
                        cur_host >= 0
                        and cur_host < self.rooms[ridx].max_peers
                        and self.rooms[ridx].peers[cur_host].active
                        and self.rooms[ridx].peers[cur_host].endpoint == v.sender
                    ):
                        self.rooms[ridx].last_activity_ms = now_ms
                        self.rooms[ridx].peers[cur_host].last_seen_ms = now_ms
                        self._broadcast_roster(ridx)
                        handled += 1
                    elif not self.rooms[ridx].peers[0].active:
                        # Room was pre-provisioned by matchmaking / authorize_room_code; bind first host cleanly
                        self.rooms[ridx].creator_endpoint = v.sender
                        self.rooms[ridx].last_activity_ms = now_ms
                        self.rooms[ridx].host_peer_id = 0
                        self.rooms[ridx].host_epoch = 1
                        self.rooms[ridx].peers[0] = RoomPeerEntry(True, 0, v.sender, now_ms, 0.0, True)
                        self._broadcast_roster(ridx)
                        handled += 1
                    else:
                        self.auth_rejected_packets += 1
                else:
                    if self.require_ctrl_hmac:
                        # `#094`: Fail closed when require_ctrl_hmac=True: reject unprovisioned dynamic
                        # ROOM_MSG_CREATE that lacks a pre-provisioned verified ctrl_auth_key!
                        self.auth_rejected_packets += 1
                        continue
                    var nonce = _rm_u64_le(v.data_ptr, ROOM_CTRL_HEADER_BYTES)
                    var mac_off = v.length - ROOM_CTRL_MAC_BYTES
                    if nonce == UInt64(0) or not _room_ctrl_mac_nonzero(v.data_ptr, mac_off):
                        self.auth_rejected_packets += 1
                        continue
                    if self._count_rooms_for_endpoint(v.sender) >= self.max_rooms_per_endpoint:
                        self.rate_limited_packets += 1
                        continue
                    ridx = self._alloc_room(tok, UInt32(0), req_cap if req_cap > 0 else self.default_max_peers)
                    if ridx >= 0:
                        var ep_slot = self.rooms[ridx]._replay_slot_for_ep(v.sender)
                        self.rooms[ridx].ctrl_ep_replays[ep_slot].record(nonce)
                        self.rooms[ridx].record_ctrl_mac(_room_ctrl_mac_fingerprint(v.data_ptr, mac_off))
                        self.rooms[ridx].creator_endpoint = v.sender
                        self.rooms[ridx].last_activity_ms = now_ms
                        self.rooms[ridx].host_peer_id = 0
                        self.rooms[ridx].host_epoch = 1
                        self.rooms[ridx].peers[0] = RoomPeerEntry(True, 0, v.sender, now_ms, 0.0, True)
                        self._broadcast_roster(ridx)
                        handled += 1
            elif msg_kind == ROOM_MSG_JOIN:
                if not self._check_rate_limit(v.sender, now_ms, True):
                    continue
                var ridx = self._find_room(tok)
                if ridx < 0:
                    self.auth_rejected_packets += 1
                    continue
                if self.require_ctrl_hmac or self.rooms[ridx].has_ctrl_auth_key:
                    if v.length != ROOM_CTRL_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES or epoch != UInt32(0):
                        self.auth_rejected_packets += 1
                        continue
                    if not self._verify_room_ctrl_envelope(ridx, v.sender, v.data_ptr, v.length):
                        continue
                else:
                    if v.length != ROOM_CTRL_HEADER_BYTES:
                        self.auth_rejected_packets += 1
                        continue
                    if self.rooms[ridx].join_token != 0:
                        if epoch != self.rooms[ridx].join_token:
                            self.auth_rejected_packets += 1
                            continue
                    elif epoch != 0:
                        self.rooms[ridx].join_token = epoch
                var r_cap = self.rooms[ridx].max_peers
                var assigned = -1
                # Check if endpoint already registered
                for slot in range(r_cap):
                    if self.rooms[ridx].peers[slot].active and self.rooms[ridx].peers[slot].endpoint == v.sender:
                        assigned = slot
                        break
                if assigned < 0:
                    if sender_pid >= 0 and sender_pid < r_cap and not self.rooms[ridx].peers[sender_pid].active:
                        assigned = sender_pid
                    else:
                        for slot in range(r_cap):
                            if not self.rooms[ridx].peers[slot].active:
                                assigned = slot
                                break
                if assigned >= 0:
                    self.rooms[ridx].last_activity_ms = now_ms
                    self.rooms[ridx].peers[assigned] = RoomPeerEntry(
                        True, assigned, v.sender, now_ms, 0.0, assigned == self.rooms[ridx].host_peer_id
                    )
                    self._broadcast_roster(ridx)
                    handled += 1
            elif msg_kind == ROOM_MSG_HOST_ELECT:
                if not self._check_rate_limit(v.sender, now_ms, True):
                    continue
                if v.length > ROOM_CTRL_HEADER_BYTES + 8 + 12 + AEAD_TAG_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES:
                    self.auth_rejected_packets += 1
                    continue
                var ridx = self._find_room(tok)
                if ridx >= 0:
                    var r_cap = self.rooms[ridx].max_peers
                    if (
                        sender_pid < 0
                        or sender_pid >= r_cap
                        or not self.rooms[ridx].peers[sender_pid].active
                        or self.rooms[ridx].peers[sender_pid].endpoint != v.sender
                    ):
                        self.auth_rejected_packets += 1
                        continue
                    if self.require_ctrl_hmac or self.rooms[ridx].has_ctrl_auth_key:
                        if not self._verify_room_ctrl_envelope(ridx, v.sender, v.data_ptr, v.length):
                            continue
                    # `#094`: Host-timeout gate — reject premature host-stealing elections while current host is alive!
                    var cur_host = self.rooms[ridx].host_peer_id
                    if (
                        cur_host >= 0
                        and cur_host < r_cap
                        and cur_host != sender_pid
                        and self.rooms[ridx].peers[cur_host].active
                        and (now_ms - self.rooms[ridx].peers[cur_host].last_seen_ms) < self.host_elect_timeout_ms
                    ):
                        self.auth_rejected_packets += 1
                        continue
                    if epoch > self.rooms[ridx].host_epoch and epoch <= self.rooms[ridx].host_epoch + ROOM_MAX_EPOCH_JUMP:
                        self.rooms[ridx].last_activity_ms = now_ms
                        self.rooms[ridx].host_epoch = epoch
                        self.rooms[ridx].host_peer_id = sender_pid
                        for slot in range(r_cap):
                            if self.rooms[ridx].peers[slot].active:
                                self.rooms[ridx].peers[slot].is_host = (slot == sender_pid)
                        # Relay host-elect announcement to all peers in room
                        for slot in range(r_cap):
                            if self.rooms[ridx].peers[slot].active and slot != sender_pid:
                                _ = self.transport.send_raw(
                                    self.rooms[ridx].peers[slot].endpoint,
                                    v.data_ptr,
                                    v.length,
                                )
                        self._broadcast_roster(ridx)
                        handled += 1
                    else:
                        self.auth_rejected_packets += 1
            elif msg_kind == ROOM_MSG_NOISE_PFS:
                if not self._check_rate_limit(v.sender, now_ms, True):
                    continue
                var ridx = self._find_room(tok)
                if ridx >= 0:
                    var r_cap = self.rooms[ridx].max_peers
                    if (
                        sender_pid < 0
                        or sender_pid >= r_cap
                        or not self.rooms[ridx].peers[sender_pid].active
                        or self.rooms[ridx].peers[sender_pid].endpoint != v.sender
                    ):
                        self.auth_rejected_packets += 1
                        continue
                    self.rooms[ridx].last_activity_ms = now_ms
                    self.rooms[ridx].peers[sender_pid].last_seen_ms = now_ms
                    var target_pid = Int(_rm_u16_le(v.data_ptr, 14)) & 0xFF
                    if (
                        target_pid >= 0
                        and target_pid < r_cap
                        and target_pid != sender_pid
                        and self.rooms[ridx].peers[target_pid].active
                    ):
                        _ = self.transport.send_raw(
                            self.rooms[ridx].peers[target_pid].endpoint,
                            v.data_ptr,
                            v.length,
                        )
                        self.packets_forwarded += 1
                    else:
                        for slot in range(r_cap):
                            if self.rooms[ridx].peers[slot].active and slot != sender_pid:
                                _ = self.transport.send_raw(
                                    self.rooms[ridx].peers[slot].endpoint,
                                    v.data_ptr,
                                    v.length,
                                )
                                self.packets_forwarded += 1
                    handled += 1
            elif msg_kind == ROOM_MSG_HEARTBEAT or msg_kind == ROOM_MSG_DATA or msg_kind == ROOM_MSG_SNAPSHOT_ANCHOR:
                var is_hb = msg_kind == ROOM_MSG_HEARTBEAT
                if not self._check_rate_limit(v.sender, now_ms, is_hb):
                    continue
                var ridx = self._find_room(tok)
                if ridx >= 0:
                    var r_cap = self.rooms[ridx].max_peers
                    if (
                        sender_pid < 0
                        or sender_pid >= r_cap
                        or not self.rooms[ridx].peers[sender_pid].active
                        or self.rooms[ridx].peers[sender_pid].endpoint != v.sender
                    ):
                        self.auth_rejected_packets += 1
                        continue
                    if is_hb and (self.require_ctrl_hmac or self.rooms[ridx].has_ctrl_auth_key):
                        if v.length != ROOM_CTRL_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES:
                            self.auth_rejected_packets += 1
                            continue
                        if not self._verify_room_ctrl_envelope(ridx, v.sender, v.data_ptr, v.length):
                            continue
                    self.rooms[ridx].last_activity_ms = now_ms
                    self.rooms[ridx].peers[sender_pid].last_seen_ms = now_ms
                    for slot in range(r_cap):
                        if self.rooms[ridx].peers[slot].active and slot != sender_pid:
                            _ = self.transport.send_raw(
                                self.rooms[ridx].peers[slot].endpoint,
                                v.data_ptr,
                                v.length,
                            )
                            self.packets_forwarded += 1
                    handled += 1
        return handled


def _aead_key_to_bytes(key: AeadKey) -> List[UInt8]:
    var out = List[UInt8](capacity=32)
    _rm_put_u32_le(out, key.w0)
    _rm_put_u32_le(out, key.w1)
    _rm_put_u32_le(out, key.w2)
    _rm_put_u32_le(out, key.w3)
    _rm_put_u32_le(out, key.w4)
    _rm_put_u32_le(out, key.w5)
    _rm_put_u32_le(out, key.w6)
    _rm_put_u32_le(out, key.w7)
    return out^


def _aead_key_equals(a: AeadKey, b: AeadKey) -> Bool:
    var ab = _aead_key_to_bytes(a)
    var bb = _aead_key_to_bytes(b)
    var eq = constant_time_eq(ab, bb)
    zeroize_bytes(ab)
    zeroize_bytes(bb)
    return eq


def _derive_room_pfs_key(
    group_secret: List[UInt8],
    psk_bytes: List[UInt8],
    session_token: UInt64,
) -> AeadKey:
    """Derives the 256-bit room AEAD key by HKDF-SHA256 mixing the 256-bit CSPRNG ephemeral
    `group_secret` (exchanged inside `Noise_XX`) with `room_code.room_aead_key()` PSK entropy (`#094`)."""
    var info = List[UInt8](capacity=36)
    for b in String("flint-room-noise-xx-pfs-v1").as_bytes():
        info.append(b)
    _rm_put_u64_le(info, session_token)
    var okm = hkdf_sha256(psk_bytes, group_secret, info, 32)
    var key = AeadKey.from_bytes(okm)
    zeroize_bytes(okm)
    return key


def _room_pfs_psk_mac(
    psk_bytes: List[UInt8],
    label: String,
    session_token: UInt64,
    peer_id: Int,
    join_token: UInt32,
) -> List[UInt8]:
    """HMAC-SHA256 proof binding the room code PSK and join/connect token into the `Noise_XX` handshake."""
    var msg = List[UInt8](capacity=label.byte_length() + 16)
    for b in label.as_bytes():
        msg.append(b)
    _rm_put_u64_le(msg, session_token)
    _rm_put_u32_le(msg, UInt32(peer_id & 0xFFFF))
    _rm_put_u32_le(msg, join_token)
    return hmac_sha256(psk_bytes, msg)


def _room_pfs_cookie(
    cookie_key: AeadKey,
    session_token: UInt64,
    peer_id: Int,
    host_epoch: UInt32,
) -> List[UInt8]:
    """16-byte stateless HMAC-SHA256 anti-spoof cookie echoed across `Noise_XX` Msg2 -> Msg3."""
    var ck = _aead_key_to_bytes(cookie_key)
    var msg = List[UInt8](capacity=24)
    for b in String("flint-room-cookie").as_bytes():
        msg.append(b)
    _rm_put_u64_le(msg, session_token)
    _rm_put_u32_le(msg, UInt32(peer_id & 0xFFFF))
    _rm_put_u32_le(msg, host_epoch)
    var mac = hmac_sha256(ck, msg)
    zeroize_bytes(ck)
    var out = List[UInt8](capacity=ROOM_PFS_COOKIE_BYTES)
    for i in range(ROOM_PFS_COOKIE_BYTES):
        out.append(mac[i])
    zeroize_bytes(mac)
    return out^


@fieldwise_init
struct RoomMessage(Copyable, Movable):
    var sender_peer_id: Int
    var payload: List[UInt8]


struct RoomSession[T: NetTransport & Deinitable](Movable):
    """Zero-boilerplate multiplayer Room session with 6-char codes, ephemeral X25519 `Noise_XX` PFS
    key exchange (keyed with `room_code.room_aead_key()` as PSK mixing entropy), relay rendezvous,
    and deterministic Host Migration (`#094`)."""
    var transport: Self.T
    var relay_endpoint: NetEndpoint
    var room_code: RoomCode
    var session_token: UInt64
    var join_token: UInt32
    var ctrl_auth_key: List[UInt8]
    var require_ctrl_hmac: Bool
    var ctrl_nonce_seq: UInt64
    var roster_replay_win: ReplayWindow64
    var peer_ctrl_replay_windows: List[ReplayWindow64]
    var ctrl_hmac_verified: Int
    var ctrl_hmac_failures: Int
    var ctrl_replay_drops: Int
    var room_psk_bytes: List[UInt8]
    var room_key: AeadKey
    var noise_static_priv: List[UInt8]
    var host_group_secret: List[UInt8]
    var pfs_cookie_secret: AeadKey
    var require_noise_pfs: Bool
    var require_cookie_and_token: Bool
    var pfs_established: Bool
    var pfs_handshakes_completed: Int
    var pfs_handshakes_failed: Int
    var joiner_hs: List[NoiseHandshakeState]
    var joiner_hs_last_sent_ms: Float64
    var host_hs_peers: List[Int]
    var host_hs_states: List[NoiseHandshakeState]
    var host_hs_cookies: List[List[UInt8]]
    var local_peer_id: Int
    var host_peer_id: Int
    var host_epoch: UInt32
    var roster_seq: UInt32
    var is_host: Bool
    var connected: Bool
    var muted: Bool
    var max_peers: Int
    var peers: List[RoomPeerEntry]
    var peer_replay_windows: List[ReplayWindow64]
    var host_timeout_ms: Float64
    var heartbeat_interval_ms: Float64
    var last_heartbeat_sent_ms: Float64
    var last_host_heard_ms: Float64
    var last_confirmed_tick: UInt32
    var last_state_hash: UInt64
    var last_snapshot_blob: List[UInt8]
    var migrations_completed: Int
    var tx_nonce_seq: UInt64
    var aead_packets_sent: Int
    var aead_packets_received: Int
    var aead_auth_failures: Int
    var aead_replay_drops: Int
    var snapshot_anchors_sent: Int
    var snapshot_anchors_received: Int
    var inbox: List[RoomMessage]
    var rx_views: List[DatagramView]

    def __init__(
        out self,
        var transport: Self.T,
        relay_endpoint: NetEndpoint,
        room_code: RoomCode,
        is_host: Bool,
        desired_peer_id: Int = -1,
        host_timeout_ms: Float64 = ROOM_DEFAULT_HOST_TIMEOUT_MS,
        max_peers: Int = ROOM_MAX_PEERS,
        require_noise_pfs: Bool = True,
        require_cookie_and_token: Bool = True,
        require_ctrl_hmac: Bool = True,
    ):
        self.transport = transport^
        self.relay_endpoint = relay_endpoint
        self.room_code = room_code
        self.session_token = room_code.session_token()
        self.join_token = room_code.join_token()
        self.ctrl_auth_key = room_code.ctrl_auth_key()
        self.require_ctrl_hmac = require_ctrl_hmac
        self.ctrl_nonce_seq = UInt64(1)
        self.roster_replay_win = ReplayWindow64()
        self.ctrl_hmac_verified = 0
        self.ctrl_hmac_failures = 0
        self.ctrl_replay_drops = 0
        var psk_key = room_code.room_aead_key()
        self.room_psk_bytes = _aead_key_to_bytes(psk_key)
        self.require_noise_pfs = require_noise_pfs
        self.require_cookie_and_token = require_cookie_and_token
        self.noise_static_priv = List[UInt8]()
        var priv_ok = fill_secure_random(self.noise_static_priv, X25519_KEY_BYTES)
        if not priv_ok or len(self.noise_static_priv) != X25519_KEY_BYTES or is_all_zero(self.noise_static_priv):
            self.noise_static_priv = List[UInt8]()
        var ck_raw = List[UInt8]()
        if fill_secure_random(ck_raw, 32) and len(ck_raw) == 32:
            self.pfs_cookie_secret = AeadKey.from_bytes(ck_raw)
        else:
            self.pfs_cookie_secret = AeadKey()
        zeroize_bytes(ck_raw)
        self.host_group_secret = List[UInt8]()
        if not require_noise_pfs:
            # Explicit legacy opt-out for raw framing tests only
            self.room_key = psk_key
            self.pfs_established = True
        elif is_host:
            # Host mints a fresh 256-bit CSPRNG group secret; room_key is NEVER derived solely from 25-bit RoomCode!
            var gs_ok = fill_secure_random(self.host_group_secret, 32)
            if gs_ok and len(self.host_group_secret) == 32 and not is_all_zero(self.host_group_secret):
                self.room_key = _derive_room_pfs_key(
                    self.host_group_secret, self.room_psk_bytes, self.session_token
                )
                self.pfs_established = True
            else:
                self.room_key = AeadKey()
                self.pfs_established = False
        else:
            # Joiner fails closed until ephemeral X25519 Noise_XX PFS completes with host
            self.room_key = AeadKey()
            self.pfs_established = False
        self.pfs_handshakes_completed = 0
        self.pfs_handshakes_failed = 0
        self.joiner_hs = List[NoiseHandshakeState]()
        self.joiner_hs_last_sent_ms = -10000.0
        self.host_hs_peers = List[Int]()
        self.host_hs_states = List[NoiseHandshakeState]()
        self.host_hs_cookies = List[List[UInt8]]()
        self.local_peer_id = 0 if is_host else desired_peer_id
        self.host_peer_id = 0
        self.host_epoch = 1
        self.roster_seq = 0
        self.is_host = is_host
        self.connected = False
        self.muted = False
        self.max_peers = max(1, min(ROOM_MAX_DYNAMIC_PEERS, max_peers))
        self.peers = List[RoomPeerEntry](length=self.max_peers, fill=RoomPeerEntry())
        self.peer_replay_windows = List[ReplayWindow64](length=self.max_peers, fill=ReplayWindow64())
        self.peer_ctrl_replay_windows = List[ReplayWindow64](length=self.max_peers, fill=ReplayWindow64())
        self.host_timeout_ms = host_timeout_ms
        self.heartbeat_interval_ms = ROOM_DEFAULT_HEARTBEAT_INTERVAL_MS
        self.last_heartbeat_sent_ms = -10000.0
        self.last_host_heard_ms = 0.0
        self.last_confirmed_tick = 0
        self.last_state_hash = 0
        self.last_snapshot_blob = List[UInt8]()
        self.migrations_completed = 0
        self.tx_nonce_seq = 1
        self.aead_packets_sent = 0
        self.aead_packets_received = 0
        self.aead_auth_failures = 0
        self.aead_replay_drops = 0
        self.snapshot_anchors_sent = 0
        self.snapshot_anchors_received = 0
        self.inbox = List[RoomMessage]()
        self.rx_views = List[DatagramView](capacity=UDP_RING_CAPACITY)

        if is_host:
            self.peers[0] = RoomPeerEntry(True, 0, self.transport.local_endpoint(), 0.0, 0.0, True)

    def __deinit__(deinit self):
        zeroize_bytes(self.ctrl_auth_key)
        zeroize_bytes(self.room_psk_bytes)
        zeroize_bytes(self.noise_static_priv)
        zeroize_bytes(self.host_group_secret)
        zeroize_key(self.room_key)
        zeroize_key(self.pfs_cookie_secret)
        for i in range(len(self.joiner_hs)):
            self.joiner_hs[i].zeroize_secrets()
        for i in range(len(self.host_hs_states)):
            self.host_hs_states[i].zeroize_secrets()

    @staticmethod
    def host(
        var transport: Self.T,
        relay_endpoint: NetEndpoint,
        seed: UInt64,
        host_timeout_ms: Float64 = ROOM_DEFAULT_HOST_TIMEOUT_MS,
        max_peers: Int = ROOM_MAX_PEERS,
        require_noise_pfs: Bool = True,
        require_cookie_and_token: Bool = True,
        require_ctrl_hmac: Bool = True,
    ) -> Self:
        var code = RoomCode.from_seed(seed)
        var sess = Self(
            transport^,
            relay_endpoint,
            code,
            True,
            0,
            host_timeout_ms,
            max_peers,
            require_noise_pfs,
            require_cookie_and_token,
            require_ctrl_hmac,
        )
        sess._send_ctrl(ROOM_MSG_CREATE, UInt32(0), UInt16(sess.max_peers))
        return sess^

    @staticmethod
    def join(
        var transport: Self.T,
        relay_endpoint: NetEndpoint,
        code: RoomCode,
        desired_peer_id: Int = -1,
        host_timeout_ms: Float64 = ROOM_DEFAULT_HOST_TIMEOUT_MS,
        max_peers: Int = ROOM_MAX_PEERS,
        require_noise_pfs: Bool = True,
        require_cookie_and_token: Bool = True,
        require_ctrl_hmac: Bool = True,
    ) -> Self:
        var sess = Self(
            transport^,
            relay_endpoint,
            code,
            False,
            desired_peer_id,
            host_timeout_ms,
            max_peers,
            require_noise_pfs,
            require_cookie_and_token,
            require_ctrl_hmac,
        )
        sess._send_ctrl(ROOM_MSG_JOIN, UInt32(0))
        return sess^

    def _send_pfs_packet(mut self, subtype: Int, target_peer_id: Int, body: List[UInt8]) -> Bool:
        if self.muted or self.local_peer_id < 0 or self.local_peer_id >= self.max_peers:
            return False
        if ROOM_CTRL_HEADER_BYTES + len(body) > UDP_MAX_DATAGRAM_BYTES:
            return False
        var pkt = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES + len(body))
        _rm_put_u32_le(pkt, ROOM_WIRE_MAGIC)
        _rm_put_u64_le(pkt, self.session_token)
        pkt.append(ROOM_MSG_NOISE_PFS)
        pkt.append(UInt8(self.local_peer_id & 0xFF))
        var extra = UInt16(((subtype & 0xFF) << 8) | (target_peer_id & 0xFF))
        _rm_put_u16_le(pkt, extra)
        _rm_put_u32_le(pkt, self.host_epoch)
        for i in range(len(body)):
            pkt.append(body[i])
        var ok = self.transport.send_raw(self.relay_endpoint, Int(pkt.unsafe_ptr()), len(pkt))
        _ = len(pkt)
        return ok

    def _start_joiner_noise_pfs(mut self, now_ms: Float64):
        """Joiner: initiates ephemeral X25519 `Noise_XX` PFS handshake with host, mixing PSK entropy."""
        if (
            not self.require_noise_pfs
            or self.is_host
            or self.pfs_established
            or not self.connected
            or len(self.noise_static_priv) != X25519_KEY_BYTES
        ):
            return
        self.joiner_hs.clear()
        var hs = NoiseHandshakeState(NOISE_PATTERN_XX, True, self.noise_static_priv)
        hs._mix_hash(self.room_psk_bytes)
        # `#094`: Send an EMPTY payload in cleartext Noise_XX Msg1 (`-> e`) so the 25-bit
        # RoomCode PSK MAC is NEVER exposed to offline brute-force from eavesdropped Msg1!
        var empty_m1 = List[UInt8]()
        var m1 = hs.write_message(empty_m1)
        if not m1[0]:
            self.pfs_handshakes_failed += 1
            return
        self.joiner_hs.append(hs^)
        self.joiner_hs_last_sent_ms = now_ms
        _ = self._send_pfs_packet(ROOM_PFS_MSG1, self.host_peer_id, m1[1])

    def _find_host_hs(self, peer_id: Int) -> Int:
        for i in range(len(self.host_hs_peers)):
            if self.host_hs_peers[i] == peer_id:
                return i
        return -1

    def _remove_host_hs(mut self, idx: Int):
        if idx < 0 or idx >= len(self.host_hs_peers):
            return
        self.host_hs_states[idx].zeroize_secrets()
        _ = self.host_hs_peers.pop(idx)
        _ = self.host_hs_states.pop(idx)
        _ = self.host_hs_cookies.pop(idx)

    def _handle_pfs_packet(
        mut self,
        src_pid: Int,
        subtype: Int,
        target_pid: Int,
        data_ptr: Int,
        length: Int,
        now_ms: Float64,
    ):
        if not self.require_noise_pfs or length <= ROOM_CTRL_HEADER_BYTES:
            return
        if target_pid != self.local_peer_id:
            return
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_ptr)
        var body_len = length - ROOM_CTRL_HEADER_BYTES
        var body = List[UInt8](capacity=body_len)
        for i in range(body_len):
            body.append(p[unsafe_offset=ROOM_CTRL_HEADER_BYTES + i])

        if subtype == ROOM_PFS_MSG1 and self.is_host:
            if len(self.noise_static_priv) != X25519_KEY_BYTES or len(self.host_group_secret) != 32:
                self.pfs_handshakes_failed += 1
                return
            var prev_idx = self._find_host_hs(src_pid)
            if prev_idx >= 0:
                self._remove_host_hs(prev_idx)
            var hs = NoiseHandshakeState(NOISE_PATTERN_XX, False, self.noise_static_priv)
            hs._mix_hash(self.room_psk_bytes)
            var r1 = hs.read_message(body)
            # `#094`: Cleartext Msg1 MUST carry an empty payload (PSK MAC verified only in encrypted Msg2/Msg3).
            if not r1[0] or len(r1[1]) != 0:
                self.pfs_handshakes_failed += 1
                return
            # Build Msg2 payload encrypted under ephemeral X25519 Noise_XX (ee + es):
            # [psk_mac_m2(32) | host_group_secret(32) | stateless_cookie(16)]
            var m2_mac = _room_pfs_psk_mac(
                self.room_psk_bytes, "flint-room-m2", self.session_token, src_pid, self.join_token
            )
            var cookie = _room_pfs_cookie(
                self.pfs_cookie_secret, self.session_token, src_pid, self.host_epoch
            )
            var m2_pt = List[UInt8](capacity=32 + 32 + ROOM_PFS_COOKIE_BYTES)
            for i in range(32):
                m2_pt.append(m2_mac[i])
            for i in range(32):
                m2_pt.append(self.host_group_secret[i])
            for i in range(ROOM_PFS_COOKIE_BYTES):
                m2_pt.append(cookie[i])
            zeroize_bytes(m2_mac)
            var m2 = hs.write_message(m2_pt)
            zeroize_bytes(m2_pt)
            if not m2[0]:
                self.pfs_handshakes_failed += 1
                return
            self.host_hs_peers.append(src_pid)
            self.host_hs_states.append(hs^)
            self.host_hs_cookies.append(cookie^)
            _ = self._send_pfs_packet(ROOM_PFS_MSG2, src_pid, m2[1])
        elif subtype == ROOM_PFS_MSG2 and not self.is_host:
            if src_pid != self.host_peer_id or len(self.joiner_hs) == 0:
                return
            var r2 = self.joiner_hs[0].read_message(body)
            if not r2[0] or len(r2[1]) != 32 + 32 + ROOM_PFS_COOKIE_BYTES:
                self.pfs_handshakes_failed += 1
                self.joiner_hs.clear()
                return
            var recv_mac = List[UInt8](capacity=32)
            for i in range(32):
                recv_mac.append(r2[1][i])
            var expected_m2 = _room_pfs_psk_mac(
                self.room_psk_bytes, "flint-room-m2", self.session_token, self.local_peer_id, self.join_token
            )
            var mac_ok = constant_time_eq(recv_mac, expected_m2)
            zeroize_bytes(recv_mac)
            zeroize_bytes(expected_m2)
            if not mac_ok:
                self.pfs_handshakes_failed += 1
                self.joiner_hs.clear()
                return
            var secret = List[UInt8](capacity=32)
            for i in range(32):
                secret.append(r2[1][32 + i])
            if is_all_zero(secret):
                self.pfs_handshakes_failed += 1
                self.joiner_hs.clear()
                return
            # Send Noise_XX Msg3 (s, se) encrypted payload: [stateless_cookie(16) | psk_mac_m3(32)] (`#094`)
            var m3_mac = _room_pfs_psk_mac(
                self.room_psk_bytes, "flint-room-m3", self.session_token, self.local_peer_id, self.join_token
            )
            var m3_pt = List[UInt8](capacity=ROOM_PFS_COOKIE_BYTES + 32)
            for i in range(ROOM_PFS_COOKIE_BYTES):
                m3_pt.append(r2[1][64 + i])
            for i in range(32):
                m3_pt.append(m3_mac[i])
            zeroize_bytes(m3_mac)
            var m3 = self.joiner_hs[0].write_message(m3_pt)
            zeroize_bytes(m3_pt)
            if not m3[0]:
                self.pfs_handshakes_failed += 1
                self.joiner_hs.clear()
                return
            _ = self.joiner_hs[0].split_transport_keys()
            self.joiner_hs[0].zeroize_secrets()
            self.joiner_hs.clear()
            self.host_group_secret = secret^
            self.room_key = _derive_room_pfs_key(
                self.host_group_secret, self.room_psk_bytes, self.session_token
            )
            self.pfs_established = True
            self.pfs_handshakes_completed += 1
            self.last_host_heard_ms = now_ms
            _ = self._send_pfs_packet(ROOM_PFS_MSG3, self.host_peer_id, m3[1])
        elif subtype == ROOM_PFS_MSG3 and self.is_host:
            var hidx = self._find_host_hs(src_pid)
            if hidx < 0:
                return
            var r3 = self.host_hs_states[hidx].read_message(body)
            if not r3[0] or len(r3[1]) != ROOM_PFS_COOKIE_BYTES + 32:
                self.pfs_handshakes_failed += 1
                self._remove_host_hs(hidx)
                return
            if self.require_cookie_and_token:
                var recv_cookie = List[UInt8](capacity=ROOM_PFS_COOKIE_BYTES)
                for i in range(ROOM_PFS_COOKIE_BYTES):
                    recv_cookie.append(r3[1][i])
                var cookie_ok = constant_time_eq(recv_cookie, self.host_hs_cookies[hidx])
                zeroize_bytes(recv_cookie)
                if not cookie_ok:
                    self.pfs_handshakes_failed += 1
                    self._remove_host_hs(hidx)
                    return
            var recv_m3_mac = List[UInt8](capacity=32)
            for i in range(32):
                recv_m3_mac.append(r3[1][ROOM_PFS_COOKIE_BYTES + i])
            var expected_m3 = _room_pfs_psk_mac(
                self.room_psk_bytes, "flint-room-m3", self.session_token, src_pid, self.join_token
            )
            var m3_mac_ok = constant_time_eq(recv_m3_mac, expected_m3)
            zeroize_bytes(recv_m3_mac)
            zeroize_bytes(expected_m3)
            if not m3_mac_ok:
                self.pfs_handshakes_failed += 1
                self._remove_host_hs(hidx)
                return
            _ = self.host_hs_states[hidx].split_transport_keys()
            self._remove_host_hs(hidx)
            self.pfs_handshakes_completed += 1

    def uses_pfs_key_distinct_from_room_code(self) -> Bool:
        """Returns True when `self.room_key` is established and cryptographically distinct from the 25-bit RoomCode key."""
        if not self.pfs_established:
            return False
        var legacy_key = self.room_code.room_aead_key()
        return not _aead_key_equals(self.room_key, legacy_key)

    def _append_ctrl_hmac_trailer(mut self, mut pkt: List[UInt8]):
        """Appends `[nonce(8) | HMAC-SHA256(ctrl_auth_key, domain || pkt || nonce)(32)]` (`#094`)."""
        var nonce = self.ctrl_nonce_seq
        self.ctrl_nonce_seq += UInt64(1)
        var mac = room_ctrl_envelope_mac(self.ctrl_auth_key, pkt, nonce)
        _rm_put_u64_le(pkt, nonce)
        for mi in range(ROOM_CTRL_MAC_BYTES):
            pkt.append(mac[mi])
        zeroize_bytes(mac)

    def _send_ctrl(mut self, kind: UInt8, u32_arg: UInt32, u16_extra: UInt16 = 0):
        if self.muted:
            return
        # Never leak raw 25-bit RoomCode or static join_token in plaintext on CREATE/JOIN (`#094`)
        var eff_u32 = UInt32(0) if (kind == ROOM_MSG_CREATE or kind == ROOM_MSG_JOIN) else u32_arg
        var pkt = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES)
        _rm_put_u32_le(pkt, ROOM_WIRE_MAGIC)
        _rm_put_u64_le(pkt, self.session_token)
        pkt.append(kind)
        var pid_byte = UInt8(self.local_peer_id & 0xFF) if self.local_peer_id >= 0 else UInt8(0xFF)
        pkt.append(pid_byte)
        _rm_put_u16_le(pkt, u16_extra)
        _rm_put_u32_le(pkt, eff_u32)
        self._append_ctrl_hmac_trailer(pkt)
        _ = self.transport.send_raw(self.relay_endpoint, Int(pkt.unsafe_ptr()), len(pkt))
        _ = len(pkt)

    def _send_encrypted(mut self, kind: UInt8, plaintext: List[UInt8]) -> Bool:
        """Encrypts `plaintext` with `self.room_key` via RFC 8439 ChaCha20-Poly1305 AEAD (fail-closed until PFS completes)."""
        if self.muted or self.local_peer_id < 0 or self.local_peer_id >= self.max_peers:
            return False
        if self.require_noise_pfs and not self.pfs_established:
            return False
        if len(plaintext) > ROOM_MAX_PAYLOAD_BYTES:
            return False
        var body_len = 8 + len(plaintext) + AEAD_TAG_BYTES
        var pkt = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES + body_len)
        _rm_put_u32_le(pkt, ROOM_WIRE_MAGIC)
        _rm_put_u64_le(pkt, self.session_token)
        pkt.append(kind)
        pkt.append(UInt8(self.local_peer_id & 0xFF))
        _rm_put_u16_le(pkt, UInt16(body_len & 0xFFFF))
        _rm_put_u32_le(pkt, self.host_epoch)
        # Copy the 20-byte header as authenticated associated data (AAD)
        var aad = pkt.copy()
        var nonce64 = (UInt64(self.local_peer_id & 0xFF) << 48) | self.tx_nonce_seq
        self.tx_nonce_seq += 1
        _rm_put_u64_le(pkt, nonce64)
        aead_seal(self.room_key, nonce64, aad, plaintext, pkt, salt=self.host_epoch)
        var ok = self.transport.send_raw(self.relay_endpoint, Int(pkt.unsafe_ptr()), len(pkt))
        _ = len(pkt)
        if ok:
            self.aead_packets_sent += 1
        return ok

    def _decrypt_body(
        mut self,
        data_ptr: Int,
        length: Int,
        extra_u16: Int,
        epoch: UInt32,
        mut out_pt: List[UInt8],
    ) -> Bool:
        """Authenticates the 20-byte header AAD and decrypts ChaCha20-Poly1305 body (fail-closed until PFS completes)."""
        if self.require_noise_pfs and not self.pfs_established:
            self.aead_auth_failures += 1
            return False
        var body_len = min(extra_u16, length - ROOM_CTRL_HEADER_BYTES)
        if body_len < 8 + AEAD_TAG_BYTES:
            self.aead_auth_failures += 1
            return False
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_ptr)
        var aad = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES)
        for i in range(ROOM_CTRL_HEADER_BYTES):
            aad.append(p[unsafe_offset=i])
        var nonce64 = _rm_u64_le(data_ptr, ROOM_CTRL_HEADER_BYTES)
        var ct_len = body_len - 8
        var ct_and_tag = List[UInt8](capacity=ct_len)
        for i in range(ct_len):
            ct_and_tag.append(p[unsafe_offset=ROOM_CTRL_HEADER_BYTES + 8 + i])
        out_pt.clear()
        var ok = aead_open(self.room_key, nonce64, aad, ct_and_tag, out_pt, salt=epoch)
        if ok:
            self.aead_packets_received += 1
        else:
            self.aead_auth_failures += 1
        return ok

    def broadcast_data(mut self, payload: List[UInt8]) -> Bool:
        return self._send_encrypted(ROOM_MSG_DATA, payload)

    def broadcast_snapshot_anchor(mut self) -> Bool:
        """Transmits an AEAD-encrypted `ROOM_MSG_SNAPSHOT_ANCHOR` carrying confirmed tick, hash & snapshot."""
        var pt = List[UInt8](capacity=12 + len(self.last_snapshot_blob))
        _rm_put_u32_le(pt, self.last_confirmed_tick)
        _rm_put_u64_le(pt, self.last_state_hash)
        for i in range(len(self.last_snapshot_blob)):
            pt.append(self.last_snapshot_blob[i])
        var ok = self._send_encrypted(ROOM_MSG_SNAPSHOT_ANCHOR, pt)
        if ok:
            self.snapshot_anchors_sent += 1
        return ok

    def record_confirmed_snapshot(mut self, tick: UInt32, state_hash: UInt64, snapshot: List[UInt8]):
        self.last_confirmed_tick = tick
        self.last_state_hash = state_hash
        self.last_snapshot_blob = snapshot.copy()

    def active_peer_count(self) -> Int:
        var cnt = 0
        for i in range(self.max_peers):
            if self.peers[i].active:
                cnt += 1
        return cnt

    def _elect_next_host(self) -> Int:
        """Deterministically chooses the lowest-`peer_id` active survivor (excluding timed-out host)."""
        for i in range(self.max_peers):
            if self.peers[i].active and i != self.host_peer_id:
                return i
        return self.local_peer_id

    def _broadcast_host_election(mut self, new_epoch: UInt32):
        var aead_body_len = 8 + 12 + AEAD_TAG_BYTES
        var use_aead = self.pfs_established or not self.require_noise_pfs
        var pkt = List[UInt8](
            capacity=ROOM_CTRL_HEADER_BYTES
            + (aead_body_len if use_aead else 12)
            + ROOM_CTRL_AUTH_TRAILER_BYTES
        )
        _rm_put_u32_le(pkt, ROOM_WIRE_MAGIC)
        _rm_put_u64_le(pkt, self.session_token)
        pkt.append(ROOM_MSG_HOST_ELECT)
        pkt.append(UInt8(self.local_peer_id & 0xFF))
        _rm_put_u16_le(pkt, UInt16(aead_body_len) if use_aead else UInt16(0))
        _rm_put_u32_le(pkt, new_epoch)
        if use_aead:
            var aad = pkt.copy()
            var pt = List[UInt8](capacity=12)
            _rm_put_u32_le(pt, self.last_confirmed_tick)
            _rm_put_u64_le(pt, self.last_state_hash)
            var nonce64 = (UInt64(self.local_peer_id & 0xFF) << 48) | self.tx_nonce_seq
            self.tx_nonce_seq += 1
            _rm_put_u64_le(pkt, nonce64)
            aead_seal(self.room_key, nonce64, aad, pt, pkt, salt=new_epoch)
            self.aead_packets_sent += 1
        else:
            _rm_put_u32_le(pkt, self.last_confirmed_tick)
            _rm_put_u64_le(pkt, self.last_state_hash)
        self._append_ctrl_hmac_trailer(pkt)
        _ = self.transport.send_raw(self.relay_endpoint, Int(pkt.unsafe_ptr()), len(pkt))
        _ = len(pkt)

    def poll(mut self, now_ms: Float64):
        if self.muted:
            return
        # Retry create/join until initial roster confirms connection (resilient to jitter/loss)
        if not self.connected and (now_ms - self.last_heartbeat_sent_ms) >= self.heartbeat_interval_ms:
            if self.is_host:
                self._send_ctrl(ROOM_MSG_CREATE, UInt32(0), UInt16(self.max_peers))
            else:
                self._send_ctrl(ROOM_MSG_JOIN, UInt32(0))
            self.last_heartbeat_sent_ms = now_ms
        # Periodic heartbeat once connected
        if self.connected and (now_ms - self.last_heartbeat_sent_ms) >= self.heartbeat_interval_ms:
            self._send_ctrl(ROOM_MSG_HEARTBEAT, self.host_epoch)
            self.last_heartbeat_sent_ms = now_ms
            if self.is_host:
                self.last_host_heard_ms = now_ms
        # Retry joiner Noise_XX PFS handshake until established (resilient to 4G/WiFi packet loss)
        if (
            self.require_noise_pfs
            and self.connected
            and not self.is_host
            and not self.pfs_established
            and (now_ms - self.joiner_hs_last_sent_ms) >= self.heartbeat_interval_ms
        ):
            self._start_joiner_noise_pfs(now_ms)

        var n = self.transport.recv_batch(self.rx_views)
        var my_ep = self.transport.local_endpoint()
        for i in range(n):
            var v = self.rx_views[i]
            if v.data_ptr == 0 or v.length <= 0 or v.length > UDP_MAX_DATAGRAM_BYTES:
                continue
            if v.length < ROOM_CTRL_HEADER_BYTES:
                if v.length >= 4 and _rm_u32_le(v.data_ptr, 0) == ROOM_WIRE_MAGIC:
                    self.ctrl_hmac_failures += 1
                continue
            if self.relay_endpoint.port != 0 and v.sender != self.relay_endpoint:
                continue
            if _rm_u32_le(v.data_ptr, 0) != ROOM_WIRE_MAGIC:
                continue
            var tok = _rm_u64_le(v.data_ptr, 4)
            if tok != self.session_token:
                continue
            var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=v.data_ptr)
            var kind = p[unsafe_offset=12]
            var arg_pid = Int(p[unsafe_offset=13])
            var extra_u16 = Int(_rm_u16_le(v.data_ptr, 14))
            var epoch = _rm_u32_le(v.data_ptr, 16)

            if kind == ROOM_MSG_ROSTER:
                if v.length < ROOM_CTRL_HEADER_BYTES + 4:
                    self.ctrl_hmac_failures += 1
                    continue
                if extra_u16 > self.max_peers or arg_pid < 0 or arg_pid >= self.max_peers:
                    continue
                var count = extra_u16
                var roster_body_len = ROOM_CTRL_HEADER_BYTES + 4 + count * 24
                if v.length == roster_body_len + ROOM_CTRL_AUTH_TRAILER_BYTES:
                    var rver = room_ctrl_verify_envelope(
                        self.ctrl_auth_key, v.data_ptr, v.length, self.roster_replay_win
                    )
                    if not rver[0]:
                        if rver[1]:
                            self.ctrl_replay_drops += 1
                        self.ctrl_hmac_failures += 1
                        continue
                    self.ctrl_hmac_verified += 1
                elif self.require_ctrl_hmac or v.length != roster_body_len:
                    # `#094`: Reject short/truncated/unauthenticated ROOM_MSG_ROSTER frames!
                    self.ctrl_hmac_failures += 1
                    continue
                var rseq = _rm_u32_le(v.data_ptr, ROOM_CTRL_HEADER_BYTES)
                if rseq < self.roster_seq:
                    continue
                if self.roster_seq > 0 and epoch > self.host_epoch + ROOM_MAX_EPOCH_JUMP:
                    continue
                var is_new_seq = rseq > self.roster_seq
                self.roster_seq = rseq
                if epoch > self.host_epoch:
                    self.migrations_completed += 1
                    self.last_host_heard_ms = now_ms
                if epoch >= self.host_epoch:
                    self.host_epoch = epoch
                    self.host_peer_id = arg_pid
                var off = ROOM_CTRL_HEADER_BYTES + 4
                if is_new_seq:
                    for slot in range(self.max_peers):
                        self.peers[slot].active = False
                for _ in range(count):
                    if off + 24 > roster_body_len:
                        break
                    var pid = Int(p[unsafe_offset=off])
                    var is_h = p[unsafe_offset=off + 1] != 0
                    var ep = _rm_get_ep(v.data_ptr, off + 2)
                    off += 24
                    if pid >= 0 and pid < self.max_peers:
                        self.peers[pid] = RoomPeerEntry(True, pid, ep, now_ms, 0.0, is_h)
                        if ep == my_ep:
                            self.local_peer_id = pid
                            self.connected = True
                self.is_host = (self.local_peer_id == self.host_peer_id)
                if self.last_host_heard_ms == 0.0:
                    self.last_host_heard_ms = now_ms
                if (
                    self.require_noise_pfs
                    and self.connected
                    and not self.is_host
                    and not self.pfs_established
                    and len(self.joiner_hs) == 0
                ):
                    self._start_joiner_noise_pfs(now_ms)
            elif kind == ROOM_MSG_NOISE_PFS:
                var pfs_sub = (extra_u16 >> 8) & 0xFF
                var pfs_dst = extra_u16 & 0xFF
                self._handle_pfs_packet(arg_pid, pfs_sub, pfs_dst, v.data_ptr, v.length, now_ms)
            elif kind == ROOM_MSG_HEARTBEAT:
                if arg_pid < 0 or arg_pid >= self.max_peers:
                    continue
                if v.length == ROOM_CTRL_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES:
                    var hver = room_ctrl_verify_envelope(
                        self.ctrl_auth_key, v.data_ptr, v.length, self.peer_ctrl_replay_windows[arg_pid]
                    )
                    if not hver[0]:
                        if hver[1]:
                            self.ctrl_replay_drops += 1
                        self.ctrl_hmac_failures += 1
                        continue
                    self.ctrl_hmac_verified += 1
                elif self.require_ctrl_hmac or v.length != ROOM_CTRL_HEADER_BYTES:
                    # `#094`: Reject short/truncated/unauthenticated ROOM_MSG_HEARTBEAT frames!
                    self.ctrl_hmac_failures += 1
                    continue
                if self.peers[arg_pid].active:
                    self.peers[arg_pid].last_seen_ms = now_ms
                if arg_pid == self.host_peer_id:
                    self.last_host_heard_ms = now_ms
            elif kind == ROOM_MSG_HOST_ELECT:
                if arg_pid < 0 or arg_pid >= self.max_peers:
                    continue
                var aead_body_len = 8 + 12 + AEAD_TAG_BYTES
                var has_hmac_aead = (
                    v.length == ROOM_CTRL_HEADER_BYTES + aead_body_len + ROOM_CTRL_AUTH_TRAILER_BYTES
                    and extra_u16 == aead_body_len
                )
                var has_hmac_plain = (
                    v.length == ROOM_CTRL_HEADER_BYTES + 12 + ROOM_CTRL_AUTH_TRAILER_BYTES
                    and extra_u16 == 0
                )
                if has_hmac_aead or has_hmac_plain:
                    var ever = room_ctrl_verify_envelope(
                        self.ctrl_auth_key, v.data_ptr, v.length, self.peer_ctrl_replay_windows[arg_pid]
                    )
                    if not ever[0]:
                        if ever[1]:
                            self.ctrl_replay_drops += 1
                        self.ctrl_hmac_failures += 1
                        continue
                    self.ctrl_hmac_verified += 1
                elif self.require_ctrl_hmac or v.length != ROOM_CTRL_HEADER_BYTES + 12:
                    # `#094`: Reject short/truncated/unauthenticated ROOM_MSG_HOST_ELECT frames!
                    self.ctrl_hmac_failures += 1
                    continue
                var elect_tick: UInt32
                var elect_hash: UInt64
                if has_hmac_aead:
                    var nonce64 = _rm_u64_le(v.data_ptr, ROOM_CTRL_HEADER_BYTES)
                    var nonce_pid = Int((nonce64 >> 48) & UInt64(0xFF))
                    var nonce_seq = nonce64 & UInt64(0x0000FFFFFFFFFFFF)
                    if nonce_pid != arg_pid:
                        self.aead_auth_failures += 1
                        continue
                    if not self.peer_replay_windows[arg_pid].would_accept(nonce_seq):
                        self.aead_replay_drops += 1
                        continue
                    var pt = List[UInt8]()
                    if not self._decrypt_body(
                        v.data_ptr, ROOM_CTRL_HEADER_BYTES + aead_body_len, extra_u16, epoch, pt
                    ) or len(pt) != 12:
                        continue
                    self.peer_replay_windows[arg_pid].record(nonce_seq)
                    var pt_ptr = Int(pt.unsafe_ptr())
                    elect_tick = _rm_u32_le(pt_ptr, 0)
                    elect_hash = _rm_u64_le(pt_ptr, 4)
                    _ = len(pt)
                elif self.require_noise_pfs or self.pfs_established:
                    # `#094`: Reject plaintext ROOM_MSG_HOST_ELECT when PFS AEAD is active!
                    self.aead_auth_failures += 1
                    self.ctrl_hmac_failures += 1
                    continue
                else:
                    elect_tick = _rm_u32_le(v.data_ptr, ROOM_CTRL_HEADER_BYTES)
                    elect_hash = _rm_u64_le(v.data_ptr, ROOM_CTRL_HEADER_BYTES + 4)
                # `#094`: Host-timeout gate — reject premature host-stealing elections while current host is alive!
                if self.is_host:
                    self.ctrl_hmac_failures += 1
                    continue
                if (
                    self.host_peer_id >= 0
                    and self.host_peer_id < self.max_peers
                    and self.peers[self.host_peer_id].active
                    and arg_pid != self.host_peer_id
                    and (now_ms - self.last_host_heard_ms) < self.host_timeout_ms * 0.5
                ):
                    self.ctrl_hmac_failures += 1
                    continue
                if (
                    epoch > self.host_epoch
                    and epoch <= self.host_epoch + ROOM_MAX_EPOCH_JUMP
                ):
                    var old_host = self.host_peer_id
                    if old_host >= 0 and old_host < self.max_peers:
                        self.peers[old_host].active = False
                    self.host_epoch = epoch
                    self.host_peer_id = arg_pid
                    self.is_host = (self.local_peer_id == arg_pid)
                    self.last_host_heard_ms = now_ms
                    self.migrations_completed += 1
                    self.last_confirmed_tick = elect_tick
                    self.last_state_hash = elect_hash
            elif kind == ROOM_MSG_DATA:
                if arg_pid < 0 or arg_pid >= self.max_peers or v.length < ROOM_CTRL_HEADER_BYTES + 8 + AEAD_TAG_BYTES:
                    self.aead_auth_failures += 1
                    continue
                var nonce64 = _rm_u64_le(v.data_ptr, ROOM_CTRL_HEADER_BYTES)
                var nonce_pid = Int((nonce64 >> 48) & UInt64(0xFF))
                var nonce_seq = nonce64 & UInt64(0x0000FFFFFFFFFFFF)
                if nonce_pid != arg_pid:
                    self.aead_auth_failures += 1
                    continue
                if not self.peer_replay_windows[arg_pid].would_accept(nonce_seq):
                    self.aead_replay_drops += 1
                    continue
                var pt = List[UInt8]()
                if self._decrypt_body(v.data_ptr, v.length, extra_u16, epoch, pt):
                    self.peer_replay_windows[arg_pid].record(nonce_seq)
                    if arg_pid == self.host_peer_id:
                        self.last_host_heard_ms = now_ms
                    if len(self.inbox) < ROOM_MAX_INBOX_MESSAGES:
                        self.inbox.append(RoomMessage(arg_pid, pt^))
            elif kind == ROOM_MSG_SNAPSHOT_ANCHOR:
                if arg_pid < 0 or arg_pid >= self.max_peers or v.length < ROOM_CTRL_HEADER_BYTES + 8 + AEAD_TAG_BYTES:
                    self.aead_auth_failures += 1
                    continue
                var nonce64 = _rm_u64_le(v.data_ptr, ROOM_CTRL_HEADER_BYTES)
                var nonce_pid = Int((nonce64 >> 48) & UInt64(0xFF))
                var nonce_seq = nonce64 & UInt64(0x0000FFFFFFFFFFFF)
                if nonce_pid != arg_pid:
                    self.aead_auth_failures += 1
                    continue
                if not self.peer_replay_windows[arg_pid].would_accept(nonce_seq):
                    self.aead_replay_drops += 1
                    continue
                var pt = List[UInt8]()
                if self._decrypt_body(v.data_ptr, v.length, extra_u16, epoch, pt) and len(pt) >= 12:
                    self.peer_replay_windows[arg_pid].record(nonce_seq)
                    if epoch >= self.host_epoch and epoch <= self.host_epoch + ROOM_MAX_EPOCH_JUMP:
                        var pt_ptr = Int(pt.unsafe_ptr())
                        self.last_confirmed_tick = _rm_u32_le(pt_ptr, 0)
                        self.last_state_hash = _rm_u64_le(pt_ptr, 4)
                        var snap = List[UInt8](capacity=len(pt) - 12)
                        for b in range(12, len(pt)):
                            snap.append(pt[b])
                        self.last_snapshot_blob = snap^
                        self.snapshot_anchors_received += 1
                        self.last_host_heard_ms = now_ms
                        _ = len(pt)

        # Check host timeout & trigger deterministic Host Migration
        if self.connected and not self.is_host and (now_ms - self.last_host_heard_ms) > self.host_timeout_ms:
            var old_host = self.host_peer_id
            var elected = self._elect_next_host()
            if elected >= 0 and elected == self.local_peer_id:
                if old_host >= 0 and old_host < self.max_peers:
                    self.peers[old_host].active = False
                self.host_epoch += 1
                self.host_peer_id = self.local_peer_id
                self.is_host = True
                self.last_host_heard_ms = now_ms
                self.migrations_completed += 1
                self._broadcast_host_election(self.host_epoch)
                _ = self.broadcast_snapshot_anchor()

    def drain_messages(mut self) -> List[RoomMessage]:
        var out = List[RoomMessage]()
        swap(out, self.inbox)
        return out^


struct VirtualNetPieHarness(Movable):
    """4-peer deterministic `VirtualNetSim` PIE harness for room join, state sync & host migration tests."""
    var sim: VirtualNetSim
    var relay: RoomDirectoryRelay[VirtualEndpoint]
    var peers: List[RoomSession[VirtualEndpoint]]
    var peer_checksums: Array[UInt64, ROOM_MAX_PEERS]
    var profile: Int

    def __init__(
        out self,
        peer_count: Int = 4,
        profile: Int = NET_PROFILE_LAN,
        seed: UInt64 = UInt64(0x50494534),
        host_timeout_ms: Float64 = 600.0,
    ):
        var latency = 2.0
        var jitter = 0.5
        var loss = 0.0
        if profile == NET_PROFILE_4G_JITTER:
            latency = 28.0
            jitter = 18.0
            loss = 0.02
        elif profile == NET_PROFILE_WIFI_LOSS:
            latency = 12.0
            jitter = 8.0
            loss = 0.04
        self.profile = profile
        self.sim = VirtualNetSim(
            seed=seed,
            one_way_latency_ms=latency,
            jitter_ms=jitter,
            loss_rate=loss,
            dup_rate=0.0,
            mtu_bytes=1200,
            jitter_mode=JITTER_TRIANGULAR if profile != NET_PROFILE_LAN else JITTER_UNIFORM,
        )
        var relay_ep_tr = self.sim.create_ipv4_peer(99, 7777)
        var relay_addr = relay_ep_tr.local_endpoint()
        var clamped_n = max(2, min(ROOM_MAX_DYNAMIC_PEERS, peer_count))
        self.relay = RoomDirectoryRelay[VirtualEndpoint](
            relay_ep_tr^,
            default_max_peers=max(ROOM_MAX_PEERS, clamped_n),
            host_elect_timeout_ms=max(150.0, host_timeout_ms * 0.5),
        )
        self.peers = List[RoomSession[VirtualEndpoint]](capacity=clamped_n)
        self.peer_checksums = Array[UInt64, ROOM_MAX_PEERS](fill=0)

        var room_code = RoomCode.from_seed(seed)
        _ = self.relay.provision_room(room_code, max_peers=max(ROOM_MAX_PEERS, clamped_n))
        var host_tr = self.sim.create_ipv4_peer(0, 9000)
        var host_sess = RoomSession[VirtualEndpoint].host(
            host_tr^, relay_addr, seed, host_timeout_ms, max_peers=max(ROOM_MAX_PEERS, clamped_n)
        )
        self.peers.append(host_sess^)
        for i in range(1, clamped_n):
            var p_tr = self.sim.create_ipv4_peer(i, 9000)
            var p_sess = RoomSession[VirtualEndpoint].join(
                p_tr^, relay_addr, room_code, i, host_timeout_ms, max_peers=max(ROOM_MAX_PEERS, clamped_n)
            )
            self.peers.append(p_sess^)

    def step_ms(mut self, delta_ms: Float64):
        self.sim.advance_ms(delta_ms)
        var now = self.sim.now_ms()
        _ = self.relay.poll(now)
        for i in range(len(self.peers)):
            self.peers[i].poll(now)

    def kill_host(mut self):
        """Simulates sudden host disconnect (laptop lid close) to trigger deterministic Host Migration."""
        for i in range(len(self.peers)):
            if self.peers[i].is_host:
                self.peers[i].muted = True
                break
