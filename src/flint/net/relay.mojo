"""NAT Hole-Punching & Relay Fallback Topology (`flint.net.relay`).

Implements:
- `RelayForwardHeader`: 18-byte little-endian relay envelope (`RELAY_WIRE_MAGIC = "RLY5"`)
  with `hop_ttl` loop prevention and `session_token` / `(src_peer, dst_peer)` routing
- `RelayServer`: two-pass zero-allocation batch relay server with peer registration,
  anti-hijack endpoint binding, optional `StatelessCookieAuth`, peer-endpoint discovery,
  and TTL-bounded packet forwarding
- `NATPunchProbe`: direct UDP hole-punching state machine (`IDLE -> PROBING -> DIRECT |
  RELAY_FALLBACK`) with nonce-authenticated `PROBE`/`ACK`/`KEEPALIVE` packets and
  idle-timeout fallback.
"""
from std.collections import List
from std.ffi import external_call
from std.math import max
from std.time import monotonic
from flint.core.detsort import mix64
from flint.net.crypto import AeadKey, StatelessCookieAuth, constant_time_eq, hmac_sha256
from flint.net.socket_udp import DatagramView, NetEndpoint, NetTransport

comptime RELAY_WIRE_MAGIC: UInt32 = 0x35594C52  # LE "RLY5"
comptime RELAY_HEADER_BYTES: Int = 18
comptime RELAY_ENDPOINT_PAYLOAD_BYTES: Int = 22
comptime RELAY_FLAG_DATA: UInt8 = 0x00
comptime RELAY_FLAG_REGISTER: UInt8 = 0x01
comptime RELAY_FLAG_KEEPALIVE: UInt8 = 0x02
comptime RELAY_FLAG_REGISTER_ACK: UInt8 = 0x04
comptime RELAY_FLAG_PEER_ENDPOINT: UInt8 = 0x08
comptime RELAY_FLAG_COOKIE_CHALLENGE: UInt8 = 0x10

comptime NAT_PUNCH_MAGIC: UInt32 = 0x3550544E  # LE "NTP5"
comptime NAT_PUNCH_PACKET_BYTES: Int = 24
comptime PUNCH_KIND_PROBE: UInt8 = 1
comptime PUNCH_KIND_ACK: UInt8 = 2
comptime PUNCH_KIND_KEEPALIVE: UInt8 = 3

comptime PUNCH_STATE_IDLE: Int = 0
comptime PUNCH_STATE_PROBING: Int = 1
comptime PUNCH_STATE_DIRECT: Int = 2
comptime PUNCH_STATE_RELAY_FALLBACK: Int = 3

comptime RELAY_DEFAULT_MAX_PEERS: Int = 512
comptime RELAY_DEFAULT_PEER_TIMEOUT_MS: Float64 = 15000.0
comptime RELAY_DEFAULT_SESSION_TOKEN: UInt64 = 0x464C4E545F524235
comptime NAT_PUNCH_DEFAULT_INTERVAL_MS: Float64 = 50.0
comptime NAT_PUNCH_DEFAULT_TIMEOUT_MS: Float64 = 1000.0
comptime NAT_PUNCH_KEEPALIVE_MS: Float64 = 2000.0
comptime NAT_DIRECT_IDLE_FALLBACK_MS: Float64 = 5000.0

comptime UDP_DEMUX_UNKNOWN: Int = 0
comptime UDP_DEMUX_STUN: Int = 1
comptime UDP_DEMUX_DTLS: Int = 2
comptime UDP_DEMUX_RELAY: Int = 3


@always_inline
def classify_udp_datagram(first_byte: UInt8) -> Int:
    """RFC 7983 UDP packet demultiplexer: `[0..3]` = STUN, `[20..63]` = DTLS (SCTP/WebRTC)."""
    if first_byte <= UInt8(3):
        return UDP_DEMUX_STUN
    if first_byte >= UInt8(20) and first_byte <= UInt8(63):
        return UDP_DEMUX_DTLS
    return UDP_DEMUX_RELAY


@always_inline
def _r_load_u16_le(base: Int, off: Int) -> UInt16:
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=base + off)
    return UInt16(p[unsafe_offset=0]) | (UInt16(p[unsafe_offset=1]) << 8)


@always_inline
def _r_store_u16_le(base: Int, off: Int, val: UInt16):
    var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base + off)
    p[unsafe_offset=0] = UInt8(val & 0xFF)
    p[unsafe_offset=1] = UInt8((val >> 8) & 0xFF)


@always_inline
def _r_load_u32_le(base: Int, off: Int) -> UInt32:
    return Pointer[UInt32, ImmutAnyOrigin](
        unsafe_from_address=base + off
    ).unsafe_load[alignment=1]()


@always_inline
def _r_store_u32_le(base: Int, off: Int, val: UInt32):
    Pointer[UInt32, MutAnyOrigin](unsafe_from_address=base + off).unsafe_store[
        alignment=1
    ](val)


@always_inline
def _r_load_u64_le(base: Int, off: Int) -> UInt64:
    return Pointer[UInt64, ImmutAnyOrigin](
        unsafe_from_address=base + off
    ).unsafe_load[alignment=1]()


@always_inline
def _r_store_u64_le(base: Int, off: Int, val: UInt64):
    Pointer[UInt64, MutAnyOrigin](unsafe_from_address=base + off).unsafe_store[
        alignment=1
    ](val)


@always_inline
def _encode_endpoint_at(base: Int, off: Int, ep: NetEndpoint):
    _r_store_u64_le(base, off, ep.addr_hi)
    _r_store_u64_le(base, off + 8, ep.addr_lo)
    _r_store_u16_le(base, off + 16, ep.port)
    _r_store_u32_le(base, off + 18, ep.scope_id)


@always_inline
def decode_relay_endpoint_at(base: Int, off: Int) -> NetEndpoint:
    return NetEndpoint(
        _r_load_u64_le(base, off),
        _r_load_u64_le(base, off + 8),
        _r_load_u16_le(base, off + 16),
        _r_load_u32_le(base, off + 18),
    )


@always_inline
def _decode_endpoint_at(base: Int, off: Int) -> NetEndpoint:
    return decode_relay_endpoint_at(base, off)


struct RelayForwardHeader(Copyable, ImplicitlyCopyable, Movable):
    """18-byte little-endian header prepended to relayed datagrams."""
    var magic: UInt32
    var session_token: UInt64
    var src_peer: Int
    var dst_peer: Int
    var flags: UInt8
    var hop_ttl: UInt8
    var seq: UInt16

    def __init__(
        out self,
        session_token: UInt64 = 0,
        src_peer: Int = 0,
        dst_peer: Int = 0,
        flags: UInt8 = RELAY_FLAG_DATA,
        seq: UInt16 = 0,
        hop_ttl: UInt8 = 1,
        magic: UInt32 = RELAY_WIRE_MAGIC,
    ):
        self.magic = magic
        self.session_token = session_token
        self.src_peer = src_peer
        self.dst_peer = dst_peer
        self.flags = flags
        self.hop_ttl = hop_ttl
        self.seq = seq

    def write_into(self, mut out: List[UInt8]):
        if len(out) < RELAY_HEADER_BYTES:
            out.resize(unsafe_uninit_length=RELAY_HEADER_BYTES)
        var base = Int(out.unsafe_ptr())
        _r_store_u32_le(base, 0, self.magic)
        _r_store_u64_le(base, 4, self.session_token)
        var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base)
        p[unsafe_offset=12] = UInt8(self.src_peer & 0xFF)
        p[unsafe_offset=13] = UInt8(self.dst_peer & 0xFF)
        p[unsafe_offset=14] = self.flags
        p[unsafe_offset=15] = self.hop_ttl
        _r_store_u16_le(base, 16, self.seq)

    def encode_bytes(self) -> List[UInt8]:
        var out = List[UInt8](unsafe_uninit_length=RELAY_HEADER_BYTES)
        self.write_into(out)
        return out^

    @staticmethod
    def parse_from_ptr(data_ptr: Int, length: Int) -> Tuple[Bool, Self]:
        if data_ptr == 0 or length < RELAY_HEADER_BYTES:
            return (False, Self())
        var magic = _r_load_u32_le(data_ptr, 0)
        if magic != RELAY_WIRE_MAGIC:
            return (False, Self())
        var tok = _r_load_u64_le(data_ptr, 4)
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_ptr)
        var src_p = Int(p[unsafe_offset=12])
        var dst_p = Int(p[unsafe_offset=13])
        var flags = p[unsafe_offset=14]
        var hop_ttl = p[unsafe_offset=15]
        var seq = _r_load_u16_le(data_ptr, 16)
        return (
            True,
            Self(
                session_token=tok,
                src_peer=src_p,
                dst_peer=dst_p,
                flags=flags,
                seq=seq,
                hop_ttl=hop_ttl,
                magic=magic,
            ),
        )


@fieldwise_init
struct _RelayPeerEntry(Copyable, ImplicitlyCopyable, Movable):
    var active: Bool
    var session_token: UInt64
    var peer_id: Int
    var endpoint: NetEndpoint
    var last_seen_ms: Float64

    def __init__(out self):
        self.active = False
        self.session_token = 0
        self.peer_id = -1
        self.endpoint = NetEndpoint()
        self.last_seen_ms = 0.0


struct RelayServer(Movable):
    """Stateful-endpoint packet relay server with anti-hijack binding and loop-free forwarding."""
    var listen_endpoint: NetEndpoint
    var max_peers: Int
    var peer_timeout_ms: Float64
    var peers: List[_RelayPeerEntry]
    var require_cookie: Bool
    var cookie_auth: StatelessCookieAuth
    var packets_forwarded: Int
    var bytes_forwarded: Int
    var registrations: Int
    var spoofed_packets_dropped: Int
    var invalid_packets_dropped: Int
    var unroutable_drops: Int
    var stun_hmac_key: List[UInt8]
    var stun_responses_sent: Int
    var dtls_inbox_senders: List[NetEndpoint]
    var dtls_inbox_packets: List[List[UInt8]]
    var dtls_inbox_head: Int
    var dtls_packets_demuxed: Int
    var dtls_packets_sent: Int
    var _rx_views: List[DatagramView]
    var _tx_scratch: List[UInt8]
    var _ctrl_scratch: List[UInt8]
    var _batch_ok: List[Bool]

    def __init__(
        out self,
        listen_endpoint: NetEndpoint = NetEndpoint(),
        max_peers: Int = RELAY_DEFAULT_MAX_PEERS,
        peer_timeout_ms: Float64 = RELAY_DEFAULT_PEER_TIMEOUT_MS,
    ):
        self.listen_endpoint = listen_endpoint
        self.max_peers = max(1, max_peers)
        self.peer_timeout_ms = max(100.0, peer_timeout_ms)
        self.peers = List[_RelayPeerEntry](capacity=min(64, self.max_peers))
        self.require_cookie = False
        self.cookie_auth = StatelessCookieAuth()
        self.packets_forwarded = 0
        self.bytes_forwarded = 0
        self.registrations = 0
        self.spoofed_packets_dropped = 0
        self.invalid_packets_dropped = 0
        self.unroutable_drops = 0
        self.stun_hmac_key = List[UInt8]()
        self.stun_responses_sent = 0
        self.dtls_inbox_senders = List[NetEndpoint]()
        self.dtls_inbox_packets = List[List[UInt8]]()
        self.dtls_inbox_head = 0
        self.dtls_packets_demuxed = 0
        self.dtls_packets_sent = 0
        self._rx_views = List[DatagramView](capacity=64)
        self._tx_scratch = List[UInt8](capacity=1500)
        self._ctrl_scratch = List[UInt8](
            unsafe_uninit_length=RELAY_HEADER_BYTES + RELAY_ENDPOINT_PAYLOAD_BYTES
        )
        self._batch_ok = List[Bool](capacity=64)

    def dtls_inbox_len(self) -> Int:
        """Returns the number of pending demuxed DTLS/SCTP datagrams waiting to be popped."""
        var rem = len(self.dtls_inbox_packets) - self.dtls_inbox_head
        return rem if rem > 0 else 0

    def pop_dtls_datagram(mut self) -> Tuple[Bool, NetEndpoint, List[UInt8]]:
        """Pops one RFC 7983 demuxed DTLS/SCTP UDP datagram in O(1) without per-pop reallocation."""
        if self.dtls_inbox_head >= len(self.dtls_inbox_packets):
            if len(self.dtls_inbox_packets) > 0:
                self.dtls_inbox_senders.clear()
                self.dtls_inbox_packets.clear()
                self.dtls_inbox_head = 0
            return (False, NetEndpoint(), List[UInt8]())
        var idx = self.dtls_inbox_head
        var ep = self.dtls_inbox_senders[idx]
        var pkt = self.dtls_inbox_packets[idx].copy()
        self.dtls_inbox_packets[idx] = List[UInt8]()
        self.dtls_inbox_head = idx + 1
        if self.dtls_inbox_head >= len(self.dtls_inbox_packets):
            self.dtls_inbox_senders.clear()
            self.dtls_inbox_packets.clear()
            self.dtls_inbox_head = 0
        elif (
            self.dtls_inbox_head >= 64
            and self.dtls_inbox_head * 2 >= len(self.dtls_inbox_packets)
        ):
            var n_rem = len(self.dtls_inbox_packets) - self.dtls_inbox_head
            for i in range(n_rem):
                self.dtls_inbox_senders[i] = self.dtls_inbox_senders[
                    self.dtls_inbox_head + i
                ]
                self.dtls_inbox_packets[i] = self.dtls_inbox_packets[
                    self.dtls_inbox_head + i
                ].copy()
            while len(self.dtls_inbox_senders) > n_rem:
                _ = self.dtls_inbox_senders.pop()
            while len(self.dtls_inbox_packets) > n_rem:
                _ = self.dtls_inbox_packets.pop()
            self.dtls_inbox_head = 0
        return (True, ep, pkt^)

    def send_dtls_datagram[
        TransT: NetTransport
    ](
        mut self,
        mut transport: TransT,
        dst: NetEndpoint,
        dtls_record: List[UInt8],
    ) -> Bool:
        """Transmits a DTLS/SCTP UDP datagram directly to `dst` on the shared relay socket."""
        if len(dtls_record) == 0 or dst.port == 0:
            return False
        var ok = transport.send_raw(
            dst, Int(dtls_record.unsafe_ptr()), len(dtls_record)
        )
        _ = len(dtls_record)
        if ok:
            self.dtls_packets_sent += 1
        return ok

    def enable_cookie_auth(
        mut self, secret: AeadKey, bucket_ms: Float64 = 10000.0
    ):
        self.require_cookie = True
        self.cookie_auth = StatelessCookieAuth(secret, bucket_ms)

    def _find_peer_slot(self, session_token: UInt64, peer_id: Int) -> Int:
        for i in range(len(self.peers)):
            if (
                self.peers[i].active
                and self.peers[i].session_token == session_token
                and self.peers[i].peer_id == peer_id
            ):
                return i
        return -1

    def register_peer(
        mut self,
        session_token: UInt64,
        peer_id: Int,
        endpoint: NetEndpoint,
        now_ms: Float64 = 0.0,
    ) -> Bool:
        if session_token == 0 or peer_id < 0 or peer_id >= 255 or endpoint.port == 0:
            return False
        var existing = self._find_peer_slot(session_token, peer_id)
        if existing >= 0:
            if (
                self.peers[existing].endpoint != endpoint
                and (now_ms - self.peers[existing].last_seen_ms)
                < self.peer_timeout_ms
            ):
                self.spoofed_packets_dropped += 1
                return False
            self.peers[existing].endpoint = endpoint
            self.peers[existing].last_seen_ms = now_ms
            return True

        var free_slot = -1
        for i in range(len(self.peers)):
            if not self.peers[i].active:
                free_slot = i
                break
        if free_slot < 0:
            if len(self.peers) >= self.max_peers:
                return False
            free_slot = len(self.peers)
            self.peers.append(_RelayPeerEntry())

        self.peers[free_slot].active = True
        self.peers[free_slot].session_token = session_token
        self.peers[free_slot].peer_id = peer_id
        self.peers[free_slot].endpoint = endpoint
        self.peers[free_slot].last_seen_ms = now_ms
        self.registrations += 1
        return True

    def lookup_peer(
        self, session_token: UInt64, peer_id: Int
    ) -> Tuple[Bool, NetEndpoint]:
        var slot = self._find_peer_slot(session_token, peer_id)
        if slot < 0:
            return (False, NetEndpoint())
        return (True, self.peers[slot].endpoint)

    def active_peer_count(self) -> Int:
        var c = 0
        for i in range(len(self.peers)):
            if self.peers[i].active:
                c += 1
        return c

    def _send_control[TransT: NetTransport](
        mut self,
        mut transport: TransT,
        dst_ep: NetEndpoint,
        hdr: RelayForwardHeader,
    ):
        hdr.write_into(self._ctrl_scratch)
        _ = transport.queue_send_raw(
            dst_ep, Int(self._ctrl_scratch.unsafe_ptr()), RELAY_HEADER_BYTES
        )

    def _send_peer_endpoint[TransT: NetTransport](
        mut self,
        mut transport: TransT,
        dst_ep: NetEndpoint,
        session_token: UInt64,
        about_peer_id: Int,
        dst_peer_id: Int,
        about_ep: NetEndpoint,
    ):
        var hdr = RelayForwardHeader(
            session_token=session_token,
            src_peer=about_peer_id,
            dst_peer=dst_peer_id,
            flags=RELAY_FLAG_PEER_ENDPOINT,
            seq=0,
            hop_ttl=0,
        )
        hdr.write_into(self._ctrl_scratch)
        _encode_endpoint_at(
            Int(self._ctrl_scratch.unsafe_ptr()), RELAY_HEADER_BYTES, about_ep
        )
        _ = transport.queue_send_raw(
            dst_ep,
            Int(self._ctrl_scratch.unsafe_ptr()),
            RELAY_HEADER_BYTES + RELAY_ENDPOINT_PAYLOAD_BYTES,
        )

    def poll[TransT: NetTransport](
        mut self, mut transport: TransT, now_ms: Float64
    ):
        """Drains incoming relay traffic: binds endpoints, prevents spoofing, and forwards DATA."""
        # Evict stale peer bindings before accepting registrations or advertising peer endpoints
        for i in range(len(self.peers)):
            if (
                self.peers[i].active
                and (now_ms - self.peers[i].last_seen_ms) >= self.peer_timeout_ms
            ):
                self.peers[i].active = False

        while True:
            var n = transport.recv_batch(self._rx_views)
            if n <= 0:
                break
            self._batch_ok.clear()
            for _ in range(n):
                self._batch_ok.append(False)

            # Pass 1: authenticate & register endpoints before forwarding DATA in the same batch
            for i in range(n):
                var view = self._rx_views[i]
                # RFC 5389 STUN Binding Request dispatch (dual-port reflexive endpoint discovery)
                if view.length >= STUN_HEADER_BYTES and view.data_ptr != 0:
                    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=view.data_ptr)
                    var cookie_be = (
                        (UInt32(p[unsafe_offset=4]) << 24)
                        | (UInt32(p[unsafe_offset=5]) << 16)
                        | (UInt32(p[unsafe_offset=6]) << 8)
                        | UInt32(p[unsafe_offset=7])
                    )
                    if (p[unsafe_offset=0] & UInt8(0xC0)) == 0 and cookie_be == STUN_MAGIC_COOKIE:
                        var sraw = List[UInt8](capacity=view.length)
                        for b in range(view.length):
                            sraw.append(p[unsafe_offset=b])
                        var sdec = StunMessage.decode(sraw, self.stun_hmac_key)
                        if sdec[0] and sdec[1].msg_type == STUN_BINDING_REQUEST:
                            var resp = StunMessage.encode_binding_response(
                                sdec[1].transaction_id, view.sender, self.stun_hmac_key
                            )
                            if transport.send_raw(
                                view.sender, Int(resp.unsafe_ptr()), len(resp)
                            ):
                                self.stun_responses_sent += 1
                            _ = len(resp)
                        else:
                            self.invalid_packets_dropped += 1
                        continue
                # RFC 7983 DTLS/SCTP UDP packet demux (content types 20..63, >= 13-byte DTLS header)
                if view.length >= 13 and view.data_ptr != 0:
                    var p_dtls = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=view.data_ptr)
                    if classify_udp_datagram(p_dtls[unsafe_offset=0]) == UDP_DEMUX_DTLS:
                        var rec = List[UInt8](capacity=view.length)
                        for b in range(view.length):
                            rec.append(p_dtls[unsafe_offset=b])
                        self.dtls_inbox_senders.append(view.sender)
                        self.dtls_inbox_packets.append(rec^)
                        self.dtls_packets_demuxed += 1
                        continue
                var parsed = RelayForwardHeader.parse_from_ptr(
                    view.data_ptr, view.length
                )
                if not parsed[0]:
                    self.invalid_packets_dropped += 1
                    continue
                var hdr = parsed[1]
                if (
                    hdr.session_token == 0
                    or hdr.src_peer < 0
                    or hdr.src_peer >= 255
                ):
                    self.invalid_packets_dropped += 1
                    continue

                var slot = self._find_peer_slot(hdr.session_token, hdr.src_peer)
                if slot >= 0:
                    if (
                        self.peers[slot].endpoint != view.sender
                        and (now_ms - self.peers[slot].last_seen_ms)
                        < self.peer_timeout_ms
                    ):
                        self.spoofed_packets_dropped += 1
                        continue
                    self.peers[slot].endpoint = view.sender
                    self.peers[slot].last_seen_ms = now_ms
                else:
                    if self.require_cookie:
                        var has_cookie = (
                            (hdr.flags & RELAY_FLAG_REGISTER) != 0
                            and view.length >= RELAY_HEADER_BYTES + 16
                            and self.cookie_auth.verify_cookie(
                                view.sender,
                                view.data_ptr + RELAY_HEADER_BYTES,
                                now_ms,
                            )
                        )
                        if not has_cookie:
                            if (hdr.flags & RELAY_FLAG_REGISTER) != 0:
                                var c = self.cookie_auth.issue_cookie(
                                    view.sender, now_ms
                                )
                                var ch_hdr = RelayForwardHeader(
                                    session_token=hdr.session_token,
                                    src_peer=hdr.src_peer,
                                    dst_peer=hdr.src_peer,
                                    flags=RELAY_FLAG_COOKIE_CHALLENGE,
                                    seq=hdr.seq,
                                    hop_ttl=0,
                                )
                                ch_hdr.write_into(self._ctrl_scratch)
                                for b in range(16):
                                    self._ctrl_scratch[RELAY_HEADER_BYTES + b] = c[b]
                                _ = transport.queue_send_raw(
                                    view.sender,
                                    Int(self._ctrl_scratch.unsafe_ptr()),
                                    RELAY_HEADER_BYTES + 16,
                                )
                            else:
                                self.spoofed_packets_dropped += 1
                            continue
                    if not self.register_peer(
                        hdr.session_token, hdr.src_peer, view.sender, now_ms
                    ):
                        self.invalid_packets_dropped += 1
                        continue

                self._batch_ok[i] = True
                if (hdr.flags & RELAY_FLAG_REGISTER) != 0:
                    var ack = RelayForwardHeader(
                        session_token=hdr.session_token,
                        src_peer=hdr.src_peer,
                        dst_peer=hdr.src_peer,
                        flags=RELAY_FLAG_REGISTER_ACK,
                        seq=hdr.seq,
                        hop_ttl=0,
                    )
                    self._send_control(transport, view.sender, ack)
                    # Advertise known peers in the same session to enable direct NAT hole punching
                    for p_i in range(len(self.peers)):
                        if not self.peers[p_i].active:
                            continue
                        if (
                            self.peers[p_i].session_token == hdr.session_token
                            and self.peers[p_i].peer_id != hdr.src_peer
                        ):
                            var peer_id = self.peers[p_i].peer_id
                            var peer_ep = self.peers[p_i].endpoint
                            self._send_peer_endpoint(
                                transport,
                                view.sender,
                                hdr.session_token,
                                peer_id,
                                hdr.src_peer,
                                peer_ep,
                            )
                            self._send_peer_endpoint(
                                transport,
                                peer_ep,
                                hdr.session_token,
                                hdr.src_peer,
                                peer_id,
                                view.sender,
                            )

            # Pass 2: forward authenticated DATA packets
            for i in range(n):
                if not self._batch_ok[i]:
                    continue
                var view = self._rx_views[i]
                var hdr = RelayForwardHeader.parse_from_ptr(
                    view.data_ptr, view.length
                )[1]
                if hdr.flags != RELAY_FLAG_DATA:
                    continue
                if hdr.hop_ttl == 0 or hdr.dst_peer == hdr.src_peer or hdr.dst_peer >= 255:
                    self.invalid_packets_dropped += 1
                    continue
                var dst = self.lookup_peer(hdr.session_token, hdr.dst_peer)
                if not dst[0]:
                    self.unroutable_drops += 1
                    continue
                if view.length <= RELAY_HEADER_BYTES:
                    self.invalid_packets_dropped += 1
                    continue
                self._tx_scratch.resize(unsafe_uninit_length=view.length)
                _ = external_call["memcpy", Int](
                    Int(self._tx_scratch.unsafe_ptr()),
                    view.data_ptr,
                    Int64(view.length),
                )
                self._tx_scratch[15] = hdr.hop_ttl - 1
                if transport.queue_send_raw(
                    dst[1],
                    Int(self._tx_scratch.unsafe_ptr()),
                    view.length,
                ):
                    self.packets_forwarded += 1
                    self.bytes_forwarded += view.length

        _ = transport.flush_sends()


struct NATPunchProbe(Copyable, Movable):
    """UDP NAT hole-punching state machine with relay fallback and idle downgrade."""
    var local_peer: Int
    var target_peer: Int
    var relay_endpoint: NetEndpoint
    var target_endpoint: NetEndpoint
    var session_token: UInt64
    var state: Int
    var local_nonce: UInt64
    var first_probe_ms: Float64
    var last_probe_sent_ms: Float64
    var last_direct_rx_ms: Float64
    var probe_interval_ms: Float64
    var probe_timeout_ms: Float64
    var keepalive_interval_ms: Float64
    var direct_idle_fallback_ms: Float64
    var probes_sent: Int
    var acks_sent: Int
    var probes_received: Int
    var acks_received: Int
    var direct_upgrades: Int
    var relay_fallbacks: Int
    var has_relay_cookie: Bool
    var relay_cookie: Array[UInt8, 16]
    var tx_scratch: List[UInt8]
    var nat_detector: NatTypeDetector
    var stun_hmac_key: List[UInt8]
    var stun_probes_sent: Int
    var stun_responses_received: Int

    def __init__(
        out self,
        local_peer: Int = 0,
        relay_endpoint: NetEndpoint = NetEndpoint(),
        target_peer: Int = -1,
        target_endpoint: NetEndpoint = NetEndpoint(),
        session_token: UInt64 = RELAY_DEFAULT_SESSION_TOKEN,
        probe_interval_ms: Float64 = NAT_PUNCH_DEFAULT_INTERVAL_MS,
        probe_timeout_ms: Float64 = NAT_PUNCH_DEFAULT_TIMEOUT_MS,
        direct_idle_fallback_ms: Float64 = NAT_DIRECT_IDLE_FALLBACK_MS,
    ):
        self.local_peer = local_peer
        self.target_peer = target_peer
        self.relay_endpoint = relay_endpoint
        self.target_endpoint = target_endpoint
        self.session_token = (
            session_token
            if session_token != UInt64(0)
            else RELAY_DEFAULT_SESSION_TOKEN
        )
        self.state = PUNCH_STATE_IDLE
        self.local_nonce = UInt64(1)
        self.first_probe_ms = -1.0
        self.last_probe_sent_ms = -1.0e9
        self.last_direct_rx_ms = -1.0
        self.probe_interval_ms = max(5.0, probe_interval_ms)
        self.probe_timeout_ms = max(20.0, probe_timeout_ms)
        self.keepalive_interval_ms = NAT_PUNCH_KEEPALIVE_MS
        self.direct_idle_fallback_ms = max(50.0, direct_idle_fallback_ms)
        self.probes_sent = 0
        self.acks_sent = 0
        self.probes_received = 0
        self.acks_received = 0
        self.direct_upgrades = 0
        self.relay_fallbacks = 0
        self.has_relay_cookie = False
        self.relay_cookie = Array[UInt8, 16](fill=UInt8(0))
        self.tx_scratch = List[UInt8](
            unsafe_uninit_length=RELAY_HEADER_BYTES + 16
        )
        self.nat_detector = NatTypeDetector()
        self.stun_hmac_key = List[UInt8]()
        self.stun_probes_sent = 0
        self.stun_responses_received = 0
        var seed = (
            self.session_token
            ^ (UInt64(local_peer + 1) * UInt64(0x9E3779B97F4A7C15))
            ^ (UInt64(target_peer + 2) * UInt64(0xBF58476D1CE4E5B9))
            ^ mix64(UInt64(monotonic()))
            ^ mix64(UInt64(Int(Pointer(to=self))))
        )
        self.local_nonce = mix64(seed) | UInt64(1)

    def set_relay_cookie(mut self, cookie: Array[UInt8, 16]):
        self.relay_cookie = cookie.copy()
        self.has_relay_cookie = True

    def set_target(mut self, target_peer: Int, target_endpoint: NetEndpoint):
        self.target_peer = target_peer
        self.target_endpoint = target_endpoint

    def restart_probe(mut self, now_ms: Float64):
        self.state = PUNCH_STATE_PROBING
        self.first_probe_ms = now_ms
        self.last_probe_sent_ms = -1.0e9

    @always_inline
    def is_direct(self) -> Bool:
        return self.state == PUNCH_STATE_DIRECT

    @always_inline
    def is_relay_fallback(self) -> Bool:
        return self.state == PUNCH_STATE_RELAY_FALLBACK

    def _pack_punch(
        mut self, kind: UInt8, dst_peer: Int, nonce: UInt64
    ):
        self.tx_scratch.resize(unsafe_uninit_length=NAT_PUNCH_PACKET_BYTES)
        var base = Int(self.tx_scratch.unsafe_ptr())
        _r_store_u32_le(base, 0, NAT_PUNCH_MAGIC)
        _r_store_u64_le(base, 4, self.session_token)
        var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base)
        p[unsafe_offset=12] = kind
        p[unsafe_offset=13] = UInt8(self.local_peer & 0xFF)
        p[unsafe_offset=14] = UInt8(dst_peer & 0xFF)
        p[unsafe_offset=15] = 0
        _r_store_u64_le(base, 16, nonce)

    def send_probe[TransT: NetTransport](
        mut self, mut transport: TransT, now_ms: Float64
    ) -> Bool:
        """Sends a direct UDP NAT punch probe (or relay registration if target endpoint is unknown)."""
        if self.target_endpoint.port != 0:
            if self.state == PUNCH_STATE_IDLE:
                self.state = PUNCH_STATE_PROBING
            if self.first_probe_ms < 0.0:
                self.first_probe_ms = now_ms
            var dst_p = self.target_peer if self.target_peer >= 0 else 0
            self._pack_punch(PUNCH_KIND_PROBE, dst_p, self.local_nonce)
            if transport.send_raw(
                self.target_endpoint,
                Int(self.tx_scratch.unsafe_ptr()),
                NAT_PUNCH_PACKET_BYTES,
            ):
                self.probes_sent += 1
                self.last_probe_sent_ms = now_ms
                return True
            return False

        if self.relay_endpoint.port != 0:
            if self.state == PUNCH_STATE_IDLE:
                self.state = PUNCH_STATE_PROBING
            if self.first_probe_ms < 0.0:
                self.first_probe_ms = now_ms
            var reg = RelayForwardHeader(
                session_token=self.session_token,
                src_peer=self.local_peer,
                dst_peer=self.local_peer,
                flags=RELAY_FLAG_REGISTER,
                seq=0,
                hop_ttl=0,
            )
            var reg_len = RELAY_HEADER_BYTES + (
                16 if self.has_relay_cookie else 0
            )
            if len(self.tx_scratch) < reg_len:
                self.tx_scratch.resize(unsafe_uninit_length=reg_len)
            reg.write_into(self.tx_scratch)
            if self.has_relay_cookie:
                for b in range(16):
                    self.tx_scratch[RELAY_HEADER_BYTES + b] = self.relay_cookie[b]
            if transport.send_raw(
                self.relay_endpoint,
                Int(self.tx_scratch.unsafe_ptr()),
                reg_len,
            ):
                self.probes_sent += 1
                self.last_probe_sent_ms = now_ms
                return True
            return False

        return False

    def send_keepalive[TransT: NetTransport](
        mut self, mut transport: TransT, now_ms: Float64
    ) -> Bool:
        if self.target_endpoint.port == 0:
            return False
        var dst_p = self.target_peer if self.target_peer >= 0 else 0
        self._pack_punch(PUNCH_KIND_KEEPALIVE, dst_p, self.local_nonce)
        if transport.send_raw(
            self.target_endpoint,
            Int(self.tx_scratch.unsafe_ptr()),
            NAT_PUNCH_PACKET_BYTES,
        ):
            self.last_probe_sent_ms = now_ms
            return True
        return False

    def send_stun_probe[TransT: NetTransport](
        mut self,
        mut transport: TransT,
        stun_server: NetEndpoint,
        probe_slot: Int = 0,
        username: String = String(""),
    ) -> Bool:
        """Sends an RFC 5389 STUN Binding Request to `stun_server` for NAT classification."""
        var tx_id = Array[UInt8, 12](fill=UInt8(0))
        var n = self.local_nonce ^ UInt64(probe_slot + 1)
        for i in range(8):
            tx_id[i] = UInt8((n >> UInt64(i * 8)) & UInt64(0xFF))
        tx_id[11] = UInt8(probe_slot & 0xFF)
        var req = StunMessage.encode_binding_request(tx_id, username, self.stun_hmac_key)
        var ok = transport.send_raw(stun_server, Int(req.unsafe_ptr()), len(req))
        _ = len(req)
        if ok:
            self.stun_probes_sent += 1
        return ok

    def ingest_datagram[TransT: NetTransport](
        mut self, view: DatagramView, mut transport: TransT, now_ms: Float64
    ) -> Bool:
        if view.data_ptr == 0:
            return False
        # Intercept RFC 5389 STUN Binding Response to feed `NatTypeDetector`
        if view.length >= STUN_HEADER_BYTES:
            var sp = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=view.data_ptr)
            var cookie_be = (
                (UInt32(sp[unsafe_offset=4]) << 24)
                | (UInt32(sp[unsafe_offset=5]) << 16)
                | (UInt32(sp[unsafe_offset=6]) << 8)
                | UInt32(sp[unsafe_offset=7])
            )
            if (sp[unsafe_offset=0] & UInt8(0xC0)) == 0 and cookie_be == STUN_MAGIC_COOKIE:
                var sraw = List[UInt8](capacity=view.length)
                for b in range(view.length):
                    sraw.append(sp[unsafe_offset=b])
                var sdec = StunMessage.decode(sraw, self.stun_hmac_key)
                if sdec[0] and sdec[1].msg_type == STUN_BINDING_RESPONSE and sdec[1].has_xor_mapped:
                    self.stun_responses_received += 1
                    if not self.nat_detector.has_probe_a or sdec[1].transaction_id[11] == UInt8(0):
                        self.nat_detector.record_probe_a(sdec[1].xor_mapped_addr)
                    else:
                        self.nat_detector.record_probe_b(sdec[1].xor_mapped_addr)
                    if self.nat_detector.is_symmetric_nat() and self.state != PUNCH_STATE_RELAY_FALLBACK:
                        self.state = PUNCH_STATE_RELAY_FALLBACK
                        self.relay_fallbacks += 1
                    return True
                return False
        if view.length < NAT_PUNCH_PACKET_BYTES:
            return False
        if _r_load_u32_le(view.data_ptr, 0) != NAT_PUNCH_MAGIC:
            return False
        var tok = _r_load_u64_le(view.data_ptr, 4)
        if tok != self.session_token:
            return False
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=view.data_ptr)
        var kind = p[unsafe_offset=12]
        var src_p = Int(p[unsafe_offset=13])
        var dst_p = Int(p[unsafe_offset=14])
        var nonce = _r_load_u64_le(view.data_ptr, 16)

        if dst_p != self.local_peer:
            return False
        if self.target_peer >= 0 and src_p != self.target_peer:
            return False

        if kind == PUNCH_KIND_PROBE:
            if (
                self.state == PUNCH_STATE_DIRECT
                and view.sender != self.target_endpoint
            ):
                return False
            self.target_endpoint = view.sender
            self.last_direct_rx_ms = now_ms
            self.probes_received += 1
            self._pack_punch(PUNCH_KIND_ACK, src_p, nonce)
            if transport.send_raw(
                view.sender,
                Int(self.tx_scratch.unsafe_ptr()),
                NAT_PUNCH_PACKET_BYTES,
            ):
                self.acks_sent += 1
            return True

        if kind == PUNCH_KIND_ACK:
            if nonce != self.local_nonce:
                return False
            self.target_endpoint = view.sender
            self.last_direct_rx_ms = now_ms
            self.acks_received += 1
            if self.state != PUNCH_STATE_DIRECT:
                self.state = PUNCH_STATE_DIRECT
                self.direct_upgrades += 1
            return True

        if kind == PUNCH_KIND_KEEPALIVE:
            if view.sender == self.target_endpoint:
                self.last_direct_rx_ms = now_ms
                return True
            return False

        return False

    def poll[TransT: NetTransport](
        mut self, mut transport: TransT, now_ms: Float64
    ):
        if self.state == PUNCH_STATE_IDLE or self.state == PUNCH_STATE_PROBING:
            if self.nat_detector.is_symmetric_nat():
                self.state = PUNCH_STATE_RELAY_FALLBACK
                self.relay_fallbacks += 1
                return
            if (
                self.first_probe_ms >= 0.0
                and (now_ms - self.first_probe_ms) >= self.probe_timeout_ms
            ):
                self.state = PUNCH_STATE_RELAY_FALLBACK
                self.relay_fallbacks += 1
                return
            if (now_ms - self.last_probe_sent_ms) >= self.probe_interval_ms:
                _ = self.send_probe(transport, now_ms)
            return

        if self.state == PUNCH_STATE_DIRECT:
            if (
                self.last_direct_rx_ms >= 0.0
                and (now_ms - self.last_direct_rx_ms)
                >= self.direct_idle_fallback_ms
            ):
                self.state = PUNCH_STATE_RELAY_FALLBACK
                self.relay_fallbacks += 1
                return
            if (now_ms - self.last_probe_sent_ms) >= self.keepalive_interval_ms:
                _ = self.send_keepalive(transport, now_ms)


# ============================================================================
# RFC 5389 Authenticated STUN Binding & Symmetric-NAT Dual-Port Detection
# ============================================================================

comptime STUN_MAGIC_COOKIE: UInt32 = 0x2112A442
comptime STUN_HEADER_BYTES: Int = 20
comptime STUN_BINDING_REQUEST: UInt16 = 0x0001
comptime STUN_BINDING_RESPONSE: UInt16 = 0x0101
comptime STUN_BINDING_ERROR: UInt16 = 0x0111

comptime STUN_ATTR_USERNAME: UInt16 = 0x0006
comptime STUN_ATTR_MESSAGE_INTEGRITY: UInt16 = 0x0008
comptime STUN_ATTR_MESSAGE_INTEGRITY_SHA256: UInt16 = 0x001C
comptime STUN_ATTR_XOR_MAPPED_ADDRESS: UInt16 = 0x0020
comptime STUN_ATTR_USE_CANDIDATE: UInt16 = 0x0025

comptime NAT_TYPE_UNKNOWN: Int = 0
comptime NAT_TYPE_CONE: Int = 1
comptime NAT_TYPE_SYMMETRIC: Int = 2


@always_inline
def _stun_put_u16_be(mut out: List[UInt8], v: UInt16):
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


@always_inline
def _stun_put_u32_be(mut out: List[UInt8], v: UInt32):
    out.append(UInt8((v >> 24) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


@always_inline
def _stun_get_u16_be(buf: List[UInt8], off: Int) -> UInt16:
    return (UInt16(buf[off]) << 8) | UInt16(buf[off + 1])


@always_inline
def _stun_get_u32_be(buf: List[UInt8], off: Int) -> UInt32:
    return (
        (UInt32(buf[off]) << 24)
        | (UInt32(buf[off + 1]) << 16)
        | (UInt32(buf[off + 2]) << 8)
        | UInt32(buf[off + 3])
    )


struct StunMessage(Copyable, Movable):
    """RFC 5389 / RFC 8489 STUN Binding message with XOR-MAPPED-ADDRESS and HMAC-SHA256 integrity."""
    var msg_type: UInt16
    var transaction_id: Array[UInt8, 12]
    var has_xor_mapped: Bool
    var xor_mapped_addr: NetEndpoint
    var username: String
    var use_candidate: Bool
    var authenticated: Bool

    def __init__(out self, msg_type: UInt16 = STUN_BINDING_REQUEST):
        self.msg_type = msg_type
        self.transaction_id = Array[UInt8, 12](fill=UInt8(0))
        self.has_xor_mapped = False
        self.xor_mapped_addr = NetEndpoint()
        self.username = String("")
        self.use_candidate = False
        self.authenticated = False

    def __init__(out self, *, copy: Self):
        self.msg_type = copy.msg_type
        self.transaction_id = copy.transaction_id.copy()
        self.has_xor_mapped = copy.has_xor_mapped
        self.xor_mapped_addr = copy.xor_mapped_addr
        self.username = copy.username
        self.use_candidate = copy.use_candidate
        self.authenticated = copy.authenticated

    @staticmethod
    def encode_binding_request(
        tx_id: Array[UInt8, 12],
        username: String = String(""),
        hmac_key: List[UInt8] = List[UInt8](),
        use_candidate: Bool = False,
    ) -> List[UInt8]:
        """Encodes an RFC 5389 STUN Binding Request with optional ICE USERNAME, USE-CANDIDATE & HMAC-SHA256."""
        var attrs = List[UInt8](capacity=96)
        if username.byte_length() > 0:
            var ub = username.as_bytes()
            _stun_put_u16_be(attrs, STUN_ATTR_USERNAME)
            _stun_put_u16_be(attrs, UInt16(len(ub)))
            for i in range(len(ub)):
                attrs.append(ub[i])
            while (len(attrs) & 3) != 0:
                attrs.append(UInt8(0))
        if use_candidate:
            _stun_put_u16_be(attrs, STUN_ATTR_USE_CANDIDATE)
            _stun_put_u16_be(attrs, UInt16(0))

        var has_hmac = len(hmac_key) > 0
        var final_attr_len = len(attrs) + (36 if has_hmac else 0)
        var out = List[UInt8](capacity=STUN_HEADER_BYTES + final_attr_len)
        _stun_put_u16_be(out, STUN_BINDING_REQUEST)
        _stun_put_u16_be(out, UInt16(final_attr_len))
        _stun_put_u32_be(out, STUN_MAGIC_COOKIE)
        for i in range(12):
            out.append(tx_id[i])
        for i in range(len(attrs)):
            out.append(attrs[i])
        if has_hmac:
            var mac = hmac_sha256(hmac_key, out)
            _stun_put_u16_be(out, STUN_ATTR_MESSAGE_INTEGRITY_SHA256)
            _stun_put_u16_be(out, UInt16(32))
            for i in range(32):
                out.append(mac[i])
        return out^

    @staticmethod
    def encode_binding_response(
        tx_id: Array[UInt8, 12],
        mapped_ep: NetEndpoint,
        hmac_key: List[UInt8] = List[UInt8](),
    ) -> List[UInt8]:
        """Encodes an RFC 5389 STUN Binding Response with XOR-MAPPED-ADDRESS (IPv4 or IPv6) & HMAC-SHA256."""
        var attrs = List[UInt8](capacity=64)
        var is_v4_mapped = (
            mapped_ep.addr_hi == UInt64(0)
            and (mapped_ep.addr_lo >> UInt64(32)) == UInt64(0x0000FFFF)
        )
        var xport = mapped_ep.port ^ UInt16(STUN_MAGIC_COOKIE >> 16)
        if is_v4_mapped:
            var ip4 = UInt32(mapped_ep.addr_lo & UInt64(0xFFFFFFFF))
            var xip4 = ip4 ^ STUN_MAGIC_COOKIE
            _stun_put_u16_be(attrs, STUN_ATTR_XOR_MAPPED_ADDRESS)
            _stun_put_u16_be(attrs, UInt16(8))
            attrs.append(UInt8(0))
            attrs.append(UInt8(0x01))  # IPv4
            _stun_put_u16_be(attrs, xport)
            _stun_put_u32_be(attrs, xip4)
        else:
            # IPv6: XOR 16-byte address with magic cookie (4B) || tx_id (12B)
            _stun_put_u16_be(attrs, STUN_ATTR_XOR_MAPPED_ADDRESS)
            _stun_put_u16_be(attrs, UInt16(20))
            attrs.append(UInt8(0))
            attrs.append(UInt8(0x02))  # IPv6
            _stun_put_u16_be(attrs, xport)
            var mask = Array[UInt8, 16](fill=UInt8(0))
            mask[0] = UInt8((STUN_MAGIC_COOKIE >> 24) & 0xFF)
            mask[1] = UInt8((STUN_MAGIC_COOKIE >> 16) & 0xFF)
            mask[2] = UInt8((STUN_MAGIC_COOKIE >> 8) & 0xFF)
            mask[3] = UInt8(STUN_MAGIC_COOKIE & 0xFF)
            for i in range(12):
                mask[4 + i] = tx_id[i]
            for i in range(8):
                var b = UInt8((mapped_ep.addr_hi >> UInt64(56 - i * 8)) & 0xFF)
                attrs.append(b ^ mask[i])
            for i in range(8):
                var b = UInt8((mapped_ep.addr_lo >> UInt64(56 - i * 8)) & 0xFF)
                attrs.append(b ^ mask[8 + i])

        var has_hmac = len(hmac_key) > 0
        var final_attr_len = len(attrs) + (36 if has_hmac else 0)
        var out = List[UInt8](capacity=STUN_HEADER_BYTES + final_attr_len)
        _stun_put_u16_be(out, STUN_BINDING_RESPONSE)
        _stun_put_u16_be(out, UInt16(final_attr_len))
        _stun_put_u32_be(out, STUN_MAGIC_COOKIE)
        for i in range(12):
            out.append(tx_id[i])
        for i in range(len(attrs)):
            out.append(attrs[i])
        if has_hmac:
            var mac = hmac_sha256(hmac_key, out)
            _stun_put_u16_be(out, STUN_ATTR_MESSAGE_INTEGRITY_SHA256)
            _stun_put_u16_be(out, UInt16(32))
            for i in range(32):
                out.append(mac[i])
        return out^

    @staticmethod
    def decode(
        data: List[UInt8], hmac_key: List[UInt8] = List[UInt8]()
    ) -> Tuple[Bool, Self]:
        """Decodes and optionally verifies HMAC-SHA256 MESSAGE-INTEGRITY of an RFC 5389 STUN packet."""
        var out = Self()
        if len(data) < STUN_HEADER_BYTES:
            return (False, out^)
        if (data[0] & UInt8(0xC0)) != 0:
            return (False, out^)
        if _stun_get_u32_be(data, 4) != STUN_MAGIC_COOKIE:
            return (False, out^)
        out.msg_type = _stun_get_u16_be(data, 0)
        var msg_len = Int(_stun_get_u16_be(data, 2))
        if STUN_HEADER_BYTES + msg_len > len(data) or (msg_len & 3) != 0:
            return (False, out^)
        for i in range(12):
            out.transaction_id[i] = data[8 + i]

        var cur = STUN_HEADER_BYTES
        var end = STUN_HEADER_BYTES + msg_len
        var saw_hmac = False
        while cur + 4 <= end:
            var atype = _stun_get_u16_be(data, cur)
            var alen = Int(_stun_get_u16_be(data, cur + 2))
            var val_off = cur + 4
            if val_off + alen > end:
                return (False, out^)
            if atype == STUN_ATTR_USERNAME:
                var ub = List[UInt8](capacity=alen)
                for i in range(alen):
                    ub.append(data[val_off + i])
                out.username = String(unsafe_from_utf8=ub)
            elif atype == STUN_ATTR_USE_CANDIDATE:
                out.use_candidate = True
            elif atype == STUN_ATTR_XOR_MAPPED_ADDRESS and alen >= 8:
                var fam = data[val_off + 1]
                var port = _stun_get_u16_be(data, val_off + 2) ^ UInt16(STUN_MAGIC_COOKIE >> 16)
                if fam == UInt8(0x01):
                    var ip4 = _stun_get_u32_be(data, val_off + 4) ^ STUN_MAGIC_COOKIE
                    out.xor_mapped_addr = NetEndpoint(
                        UInt64(0),
                        (UInt64(0x0000FFFF) << UInt64(32)) | UInt64(ip4),
                        port,
                        0,
                    )
                    out.has_xor_mapped = True
                elif fam == UInt8(0x02) and alen >= 20:
                    var mask = Array[UInt8, 16](fill=UInt8(0))
                    mask[0] = UInt8((STUN_MAGIC_COOKIE >> 24) & 0xFF)
                    mask[1] = UInt8((STUN_MAGIC_COOKIE >> 16) & 0xFF)
                    mask[2] = UInt8((STUN_MAGIC_COOKIE >> 8) & 0xFF)
                    mask[3] = UInt8(STUN_MAGIC_COOKIE & 0xFF)
                    for i in range(12):
                        mask[4 + i] = out.transaction_id[i]
                    var hi = UInt64(0)
                    var lo = UInt64(0)
                    for i in range(8):
                        var b = data[val_off + 4 + i] ^ mask[i]
                        hi |= UInt64(b) << UInt64(56 - i * 8)
                    for i in range(8):
                        var b = data[val_off + 12 + i] ^ mask[8 + i]
                        lo |= UInt64(b) << UInt64(56 - i * 8)
                    out.xor_mapped_addr = NetEndpoint(hi, lo, port, 0)
                    out.has_xor_mapped = True
            elif atype == STUN_ATTR_MESSAGE_INTEGRITY_SHA256 and alen == 32:
                saw_hmac = True
                if len(hmac_key) > 0:
                    var prefix = List[UInt8](capacity=cur)
                    for i in range(cur):
                        prefix.append(data[i])
                    var expected = hmac_sha256(hmac_key, prefix)
                    var got = List[UInt8](capacity=32)
                    for i in range(32):
                        got.append(data[val_off + i])
                    if not constant_time_eq(expected, got):
                        return (False, out^)
                    out.authenticated = True
            var padded = (alen + 3) & ~3
            cur = val_off + padded

        if len(hmac_key) > 0 and not saw_hmac:
            return (False, out^)
        return (True, out^)


struct NatTypeDetector(Copyable, ImplicitlyCopyable, Movable):
    """Dual-port STUN NAT classifier distinguishing Cone NAT (punchable) vs Symmetric NAT (relay required)."""
    var has_probe_a: Bool
    var has_probe_b: Bool
    var reflexive_a: NetEndpoint
    var reflexive_b: NetEndpoint
    var nat_type: Int

    def __init__(out self):
        self.has_probe_a = False
        self.has_probe_b = False
        self.reflexive_a = NetEndpoint()
        self.reflexive_b = NetEndpoint()
        self.nat_type = NAT_TYPE_UNKNOWN

    def record_probe_a(mut self, reflexive: NetEndpoint):
        self.reflexive_a = reflexive
        self.has_probe_a = True
        self._classify()

    def record_probe_b(mut self, reflexive: NetEndpoint):
        self.reflexive_b = reflexive
        self.has_probe_b = True
        self._classify()

    def _classify(mut self):
        if not self.has_probe_a or not self.has_probe_b:
            self.nat_type = NAT_TYPE_UNKNOWN
            return
        if self.reflexive_a.port != self.reflexive_b.port or self.reflexive_a.addr_lo != self.reflexive_b.addr_lo or self.reflexive_a.addr_hi != self.reflexive_b.addr_hi:
            self.nat_type = NAT_TYPE_SYMMETRIC
        else:
            self.nat_type = NAT_TYPE_CONE

    def is_symmetric_nat(self) -> Bool:
        return self.nat_type == NAT_TYPE_SYMMETRIC
