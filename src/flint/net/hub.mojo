"""Flint v5 `NetHub`: one datagram transport shared by a reliable-ordered `NetChannel` per peer.

A game usually has one socket and several peers. `NetHub[T: NetTransport]` owns the transport
(`UdpSocket` or a `VirtualEndpoint` on `VirtualNetSim`) and one `NetChannel` per remote address:

- `poll(now_ms)` drains the transport once, routes every valid Flint datagram to its sender's
  channel via an O(1) `Dict[NetEndpoint, Int]` index, evicts idle peers, then lets every channel
  queue its resends/acks and flushes `sendmmsg` once per `poll()`.
- `accept = True` (a host / server) opens a channel the first time an unknown address sends a
  valid packet (or completes the optional stateless cookie handshake when `require_cookie = True`);
  those ids are listed in `accepted` until the next `poll()`. With `accept = False` (a client),
  datagrams from unknown senders are ignored (except `CHAN_HANDSHAKE_COOKIE` replies).
- `connect(endpoint)` opens (or finds) a channel by hand; `drop(cid)` forgets one, and a later
  packet from that address starts a fresh channel in the same slot.
- Channel ids are small stable integers (slots are reused after `drop`), at most `max_channels`.
- `enable_secure_handshake(cookie_secret, x25519_private)` (server) + `begin_secure_connect(dst,
  x25519_private, token)` (client) run an X25519 exchange inside the cookie handshake: the cookie
  reply carries the server public key, the echo carries the client public key and an optional
  HMAC-SHA256 connect token (`require_connect_tokens`), and both ends derive per-direction
  ChaCha20-Poly1305 keys with HKDF-SHA256 (`flint.net.kex.derive_session_keys`).
"""
from std.collections import Dict, List
from flint.net.crypto import (
    AeadKey,
    StatelessCookieAuth,
    constant_time_eq,
    zeroize_bytes,
    zeroize_key,
)
from flint.net.kex import (
    ED25519_PUBLIC_BYTES,
    ED25519_SEED_BYTES,
    ENCRYPTED_CONNECT_TOKEN_BYTES,
    NOISE_PATTERN_IK,
    NOISE_PATTERN_XX,
    NoiseHandshakeState,
    X25519_KEY_BYTES,
    derive_session_keys,
    ed25519_public_key,
    fill_secure_random,
    is_all_zero,
    verify_connect_token,
    verify_encrypted_connect_token,
    x25519,
    x25519_public_key,
)
from flint.net.socket_udp import DatagramView, NetEndpoint, NetTransport, UDP_RING_CAPACITY
from flint.net.channel import (
    CHAN_HANDSHAKE_COOKIE,
    CHAN_HANDSHAKE_ECHO,
    CHAN_HANDSHAKE_INIT,
    IPV6_SAFE_MTU_BYTES,
    NetChannel,
    PacketWireHeader,
    WIRE_HEADER_BYTES,
    WIRE_MAGIC_VER,
)

comptime NET_HUB_DEFAULT_MAX_CHANNELS: Int = 256
comptime NET_HUB_DEFAULT_IDLE_TIMEOUT_MS: Float64 = 30000.0
comptime NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS: UInt64 = 4096
comptime CHAN_NOISE_MSG1: UInt8 = 8
comptime CHAN_NOISE_MSG2: UInt8 = 9
comptime CHAN_NOISE_MSG3: UInt8 = 10
comptime _NOISE_MAX_PENDING_HS: Int = 64
comptime _COOKIE_BYTES: Int = 16
comptime _KX_NONCE_BYTES: Int = 16
comptime _KX_COOKIE_MSG_BYTES: Int = (
    WIRE_HEADER_BYTES + _COOKIE_BYTES + X25519_KEY_BYTES + _KX_NONCE_BYTES
)
comptime _KX_ECHO_MIN_BYTES: Int = (
    WIRE_HEADER_BYTES
    + _COOKIE_BYTES
    + X25519_KEY_BYTES
    + _KX_NONCE_BYTES
    + _KX_NONCE_BYTES
    + 1
)
comptime NET_HUB_MAX_TOKEN_BYTES: Int = 255
comptime _TOKEN_REPLAY_CACHE_MAX: Int = 4096
comptime _KX_COOKIE_REPLAY_MAX: Int = 4096
comptime _PENDING_COOKIE_MAX: Int = 32


@always_inline
def _copy_ptr_bytes(base_ptr: Int, off: Int, n: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=max(0, n))
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=base_ptr + off)
    for i in range(n):
        out.append(p[unsafe_offset=i])
    return out^


@always_inline
def _read_u64_le_ptr(base_ptr: Int, off: Int) -> UInt64:
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=base_ptr + off)
    var v = UInt64(0)
    for i in range(8):
        v |= UInt64(p[unsafe_offset=i]) << UInt64(8 * i)
    return v


@always_inline
def _read_u64_le_list(buf: List[UInt8], off: Int) -> UInt64:
    var v = UInt64(0)
    for i in range(8):
        v |= UInt64(buf[off + i]) << UInt64(8 * i)
    return v


@fieldwise_init
struct _TokenReplayEntry(Copyable, ImplicitlyCopyable, Movable):
    var key_lo: UInt64
    var key_hi: UInt64
    var is_explicit_nonce: Bool
    var expire_ms: Float64


@fieldwise_init
struct _KxCookieReplayEntry(Copyable, ImplicitlyCopyable, Movable):
    var c0: UInt64
    var c1: UInt64
    var expire_ms: Float64


@fieldwise_init
struct _PendingCookieEntry(Copyable, ImplicitlyCopyable, Movable):
    var dst: NetEndpoint
    var echoes_left: Int


struct NetHub[T: NetTransport & Deinitable](Movable):
    """One transport, a `NetChannel` per peer, O(1) endpoint routing & single-flush batching."""
    var transport: Self.T
    var chans: List[NetChannel]
    var alive: List[Bool]
    var last_rx_ms: List[Float64]
    var endpoint_to_cid: Dict[NetEndpoint, Int]
    var count: Int
    var accept: Bool
    var max_channels: Int
    var mtu_bytes: Int
    var idle_timeout_ms: Float64
    var accepted: List[Int]
    var evicted: List[Int]
    var datagrams_routed: Int
    var datagrams_ignored: Int
    var cookies_sent: Int
    var cookies_rejected: Int
    var require_cookie: Bool
    var cookie_auth: StatelessCookieAuth
    var default_crypto_enabled: Bool
    var default_aead_key: AeadKey
    var default_crypto_is_initiator: Bool
    var _psk_channel_epoch: UInt32
    # X25519 + HKDF-SHA256 per-session keys negotiated inside the cookie handshake
    var kx_enabled: Bool
    var kx_private: List[UInt8]
    var kx_public: List[UInt8]
    var require_token: Bool
    var token_key: List[UInt8]
    var token_protocol_id: UInt32
    var token_bind_server_pub: Bool
    var tokens_rejected: Int
    var kx_rejected: Int
    var secure_sessions: Int
    var rekey_interval_packets: UInt64
    var peer_client_ids: List[UInt64]
    var peer_ed_pubs: List[List[UInt8]]
    var kx_pending: Bool
    var kx_established: Bool
    var kx_dst: NetEndpoint
    var kx_server_public: List[UInt8]
    var kx_expected_server_public: List[UInt8]
    var kx_client_nonce: List[UInt8]
    var kx_server_nonce: List[UInt8]
    var kx_token: List[UInt8]
    var kx_cid: Int
    var _token_replay_cache: List[_TokenReplayEntry]
    var _kx_cookie_replay_cache: List[_KxCookieReplayEntry]
    var _pending_cookie_dsts: List[_PendingCookieEntry]
    var _views: List[DatagramView]
    var _hs_scratch: List[UInt8]
    # Live Noise_XX / Noise_IK PFS wire handshake state
    var noise_enabled: Bool
    var noise_pattern: Int
    var noise_ed_seed: List[UInt8]
    var noise_ed_pub: List[UInt8]
    var noise_require_client_ed: Bool
    var noise_expected_client_ed_pub: List[UInt8]
    var noise_client_hs: List[NoiseHandshakeState]
    var noise_client_hs_eps: List[NetEndpoint]
    var noise_client_ids: List[UInt64]
    var noise_client_m1s: List[List[UInt8]]
    var noise_client_framed_m1s: List[List[UInt8]]
    var noise_client_tokens: List[List[UInt8]]
    var noise_client_hs_ts: List[Float64]
    var noise_client_last_tx_ts: List[Float64]
    var noise_client_retries: List[Int]
    var noise_client_retransmit_ms: Float64
    var noise_client_retransmits: Int
    var noise_client_dst: NetEndpoint
    var noise_client_id: UInt64
    var noise_client_m1: List[UInt8]
    var noise_server_hs_eps: List[NetEndpoint]
    var noise_server_hs: List[NoiseHandshakeState]
    var noise_server_cids: List[UInt64]
    var noise_server_hs_ts: List[Float64]
    var noise_hs_ttl_ms: Float64
    var noise_hs_expired: Int
    var noise_pfs_sessions: Int

    def __init__(
        out self,
        var transport: Self.T,
        accept: Bool,
        max_channels: Int = NET_HUB_DEFAULT_MAX_CHANNELS,
        mtu_bytes: Int = IPV6_SAFE_MTU_BYTES,
        idle_timeout_ms: Float64 = NET_HUB_DEFAULT_IDLE_TIMEOUT_MS,
    ):
        self.transport = transport^
        self.chans = List[NetChannel]()
        self.alive = List[Bool]()
        self.last_rx_ms = List[Float64]()
        self.endpoint_to_cid = Dict[NetEndpoint, Int]()
        self.count = 0
        self.accept = accept
        self.max_channels = max(1, max_channels)
        self.mtu_bytes = mtu_bytes
        self.idle_timeout_ms = idle_timeout_ms
        self.accepted = List[Int]()
        self.evicted = List[Int]()
        self.datagrams_routed = 0
        self.datagrams_ignored = 0
        self.cookies_sent = 0
        self.cookies_rejected = 0
        self.require_cookie = False
        self.cookie_auth = StatelessCookieAuth()
        self.default_crypto_enabled = False
        self.default_aead_key = AeadKey()
        self.default_crypto_is_initiator = not accept
        self._psk_channel_epoch = 0
        self.kx_enabled = False
        self.kx_private = List[UInt8]()
        self.kx_public = List[UInt8]()
        self.require_token = False
        self.token_key = List[UInt8]()
        self.token_protocol_id = 0
        self.token_bind_server_pub = False
        self.tokens_rejected = 0
        self.kx_rejected = 0
        self.secure_sessions = 0
        self.rekey_interval_packets = NET_HUB_DEFAULT_REKEY_INTERVAL_PACKETS
        self.peer_client_ids = List[UInt64]()
        self.peer_ed_pubs = List[List[UInt8]]()
        self.kx_pending = False
        self.kx_established = False
        self.kx_dst = NetEndpoint()
        self.kx_server_public = List[UInt8]()
        self.kx_expected_server_public = List[UInt8]()
        self.kx_client_nonce = List[UInt8]()
        self.kx_server_nonce = List[UInt8]()
        self.kx_token = List[UInt8]()
        self.kx_cid = -1
        self._token_replay_cache = List[_TokenReplayEntry]()
        self._kx_cookie_replay_cache = List[_KxCookieReplayEntry]()
        self._pending_cookie_dsts = List[_PendingCookieEntry]()
        self._views = List[DatagramView](capacity=UDP_RING_CAPACITY)
        self._hs_scratch = List[UInt8](capacity=128)
        self.noise_enabled = False
        self.noise_pattern = NOISE_PATTERN_XX
        self.noise_ed_seed = List[UInt8]()
        self.noise_ed_pub = List[UInt8]()
        self.noise_require_client_ed = False
        self.noise_expected_client_ed_pub = List[UInt8]()
        self.noise_client_hs = List[NoiseHandshakeState]()
        self.noise_client_hs_eps = List[NetEndpoint]()
        self.noise_client_ids = List[UInt64]()
        self.noise_client_m1s = List[List[UInt8]]()
        self.noise_client_framed_m1s = List[List[UInt8]]()
        self.noise_client_tokens = List[List[UInt8]]()
        self.noise_client_hs_ts = List[Float64]()
        self.noise_client_last_tx_ts = List[Float64]()
        self.noise_client_retries = List[Int]()
        self.noise_client_retransmit_ms = 250.0
        self.noise_client_retransmits = 0
        self.noise_client_dst = NetEndpoint()
        self.noise_client_id = 0
        self.noise_client_m1 = List[UInt8]()
        self.noise_server_hs_eps = List[NetEndpoint]()
        self.noise_server_hs = List[NoiseHandshakeState]()
        self.noise_server_cids = List[UInt64]()
        self.noise_server_hs_ts = List[Float64]()
        self.noise_hs_ttl_ms = 10000.0
        self.noise_hs_expired = 0
        self.noise_pfs_sessions = 0

    def zeroize_secrets(mut self):
        """Wipes all long-term private keys, AEAD keys, token keys, channel session keys, and pending Noise handshakes."""
        zeroize_bytes(self.kx_private)
        zeroize_bytes(self.token_key)
        zeroize_bytes(self.noise_ed_seed)
        zeroize_bytes(self.noise_client_m1)
        zeroize_key(self.default_aead_key)
        for i in range(self.count):
            self.chans[i].zeroize_secrets()
        for i in range(len(self.noise_client_hs)):
            self.noise_client_hs[i].zeroize_secrets()
        self.noise_client_hs.clear()
        for i in range(len(self.noise_client_m1s)):
            zeroize_bytes(self.noise_client_m1s[i])
        self.noise_client_m1s.clear()
        for i in range(len(self.noise_client_framed_m1s)):
            zeroize_bytes(self.noise_client_framed_m1s[i])
        self.noise_client_framed_m1s.clear()
        for i in range(len(self.noise_client_tokens)):
            zeroize_bytes(self.noise_client_tokens[i])
        self.noise_client_tokens.clear()
        self.noise_client_hs_eps.clear()
        self.noise_client_ids.clear()
        self.noise_client_hs_ts.clear()
        self.noise_client_last_tx_ts.clear()
        self.noise_client_retries.clear()
        self.noise_client_dst = NetEndpoint()
        self.noise_client_id = 0
        for i in range(len(self.noise_server_hs)):
            self.noise_server_hs[i].zeroize_secrets()
        self.noise_server_hs.clear()
        self.noise_server_hs_eps.clear()
        self.noise_server_cids.clear()
        self.noise_server_hs_ts.clear()

    def __deinit__(deinit self):
        zeroize_bytes(self.kx_private)
        zeroize_bytes(self.token_key)
        zeroize_bytes(self.noise_ed_seed)
        zeroize_bytes(self.noise_client_m1)
        zeroize_key(self.default_aead_key)
        for i in range(self.count):
            self.chans[i].zeroize_secrets()
        for i in range(len(self.noise_client_hs)):
            self.noise_client_hs[i].zeroize_secrets()
        for i in range(len(self.noise_client_m1s)):
            zeroize_bytes(self.noise_client_m1s[i])
        for i in range(len(self.noise_client_framed_m1s)):
            zeroize_bytes(self.noise_client_framed_m1s[i])
        for i in range(len(self.noise_client_tokens)):
            zeroize_bytes(self.noise_client_tokens[i])
        for i in range(len(self.noise_server_hs)):
            self.noise_server_hs[i].zeroize_secrets()

    def enable_cookie_handshake(
        mut self, secret: AeadKey, bucket_ms: Float64 = 10000.0
    ):
        """Requires unknown peers to echo a stateless HMAC-SHA256 cookie before allocating a slot."""
        self.require_cookie = True
        self.cookie_auth = StatelessCookieAuth(secret, bucket_ms)

    def enable_secure_handshake(
        mut self,
        cookie_secret: AeadKey,
        x25519_private: List[UInt8],
        bucket_ms: Float64 = 10000.0,
    ) -> Bool:
        """Server: stateless cookie handshake + X25519 key exchange with per-connection CSPRNG
        nonces. Every accepted channel gets fresh ChaCha20-Poly1305 keys from
        HKDF-SHA256(client_pub || server_pub || client_nonce || server_nonce, X25519 shared)."""
        if len(x25519_private) != X25519_KEY_BYTES or is_all_zero(x25519_private):
            return False
        var pub = x25519_public_key(x25519_private)
        if is_all_zero(pub):
            return False
        self.enable_cookie_handshake(cookie_secret, bucket_ms)
        self.kx_enabled = True
        self.kx_private = x25519_private.copy()
        self.kx_public = pub^
        self._kx_cookie_replay_cache.clear()
        return True

    def require_connect_tokens(
        mut self,
        token_key: List[UInt8],
        protocol_id: UInt32,
        bind_server_pub: Bool = False,
    ):
        """Server: only admit clients whose handshake echo carries a valid, unexpired, non-replayed
        HMAC-SHA256 connect token (`flint.net.kex.issue_connect_token`) for `protocol_id`. When
        `bind_server_pub=True`, the token MAC must also authenticate this server's X25519 pubkey."""
        self.require_token = True
        self.token_key = token_key.copy()
        self.token_protocol_id = protocol_id
        self.token_bind_server_pub = bind_server_pub
        self._token_replay_cache.clear()

    def begin_secure_connect(
        mut self,
        dst: NetEndpoint,
        x25519_private: List[UInt8],
        connect_token: List[UInt8] = List[UInt8](),
        expected_server_pub: List[UInt8] = List[UInt8](),
    ) -> Bool:
        """Client: starts the cookie + X25519 handshake with a `enable_secure_handshake` server.
        When `expected_server_pub` (32 bytes) is provided, the server's public key is pinned and
        any mismatch is rejected before deriving keys or sending the connect token. Fresh CSPRNG
        nonces ensure reconnections never reuse `(key, nonce=1)`."""
        if (
            len(x25519_private) != X25519_KEY_BYTES
            or is_all_zero(x25519_private)
            or len(connect_token) > NET_HUB_MAX_TOKEN_BYTES
        ):
            return False
        if len(expected_server_pub) > 0:
            if (
                len(expected_server_pub) != X25519_KEY_BYTES
                or is_all_zero(expected_server_pub)
            ):
                return False
        var pub = x25519_public_key(x25519_private)
        if is_all_zero(pub):
            return False
        var client_nonce = List[UInt8]()
        if not fill_secure_random(client_nonce, _KX_NONCE_BYTES):
            return False
        self.kx_private = x25519_private.copy()
        self.kx_public = pub^
        self.kx_token = connect_token.copy()
        self.kx_expected_server_public = expected_server_pub.copy()
        self.kx_client_nonce = client_nonce^
        self.kx_server_nonce = List[UInt8]()
        self.kx_dst = dst
        self.kx_pending = True
        self.kx_established = False
        self.kx_server_public = List[UInt8]()
        self.kx_cid = -1
        return self._send_handshake_init_raw(dst)

    def peer_client_id(self, cid: Int) -> UInt64:
        """Server: authenticated `client_id` from a verified connect token or bound peer Ed25519/Noise public key."""
        if cid < 0 or cid >= len(self.peer_client_ids):
            return 0
        return self.peer_client_ids[cid]

    def peer_ed25519_pub(self, cid: Int) -> List[UInt8]:
        """Returns the verified 32-byte Ed25519 public key authenticated for channel `cid` (empty if none)."""
        if cid < 0 or cid >= len(self.peer_ed_pubs):
            return List[UInt8]()
        return self.peer_ed_pubs[cid].copy()

    def set_rekey_interval(mut self, rekey_interval_packets: UInt64):
        """Configures automatic periodic session rekeying (in packets) for all future & active channels."""
        self.rekey_interval_packets = rekey_interval_packets
        for cid in range(len(self.chans)):
            if self.alive[cid]:
                self.chans[cid].enable_auto_rekey(rekey_interval_packets)

    def install_noise_pfs_session(
        mut self,
        dst: NetEndpoint,
        mut noise_hs: NoiseHandshakeState,
        client_id: UInt64 = 0,
    ) -> Int:
        """Installs transport keys split from a completed `Noise_XX` / `Noise_IK` PFS handshake onto a channel.
        Derives peer identity strictly from a verified connect token (`client_id != 0`) or the authenticated
        Ed25519/Noise peer public key (`noise_hs.authenticated_peer_id()`) — never self-asserted IDs (`#094`)."""
        if not noise_hs.complete:
            self.kx_rejected += 1
            return -1
        var cid = self.connect(dst)
        if cid < 0:
            return -1
        var auth_id = client_id if client_id != UInt64(0) else noise_hs.authenticated_peer_id()
        var auth_ed_pub = noise_hs.peer_ed_pub.copy() if noise_hs.remote_ed_verified else List[UInt8]()
        var keys = noise_hs.split_transport_keys()
        var tx_salt = UInt32(1) if noise_hs.is_initiator else UInt32(2)
        var rx_salt = UInt32(2) if noise_hs.is_initiator else UInt32(1)
        self.chans[cid].enable_session_encryption(
            keys[0], keys[1], tx_salt=tx_salt, rx_salt=rx_salt
        )
        if self.rekey_interval_packets > 0:
            self.chans[cid].enable_auto_rekey(self.rekey_interval_packets)
        self.peer_client_ids[cid] = auth_id
        self.peer_ed_pubs[cid] = auth_ed_pub^
        self.secure_sessions += 1
        self.noise_pfs_sessions += 1
        noise_hs.zeroize_secrets()
        return cid

    def _send_noise_frame(mut self, dst: NetEndpoint, kind: UInt8, body: List[UInt8]) -> Bool:
        var pkt = List[UInt8](capacity=WIRE_HEADER_BYTES + len(body))
        var hdr = PacketWireHeader(WIRE_MAGIC_VER, kind, UInt16(0), UInt16(0), UInt64(0))
        hdr.write_into(pkt)
        for i in range(len(body)):
            pkt.append(body[i])
        var ok = self.transport.queue_send_raw(dst, Int(pkt.unsafe_ptr()), len(pkt))
        _ = self.transport.flush_sends()
        _ = len(pkt)
        return ok

    @staticmethod
    def _encode_noise_client_payload(client_id: UInt64, token: List[UInt8]) -> List[UInt8]:
        var out = List[UInt8](capacity=8 + len(token))
        for s in range(8):
            out.append(UInt8((client_id >> UInt64(s * 8)) & UInt64(0xFF)))
        for i in range(len(token)):
            out.append(token[i])
        return out^

    def _verify_noise_client_payload(
        mut self, payload: List[UInt8], now_ms: Float64
    ) -> Tuple[Bool, UInt64]:
        """Verifies optional connect token inside a Noise client payload. NEVER trusts self-asserted
        `client_id` bytes (`#094`): returns `0` when no token is required so caller derives peer ID
        strictly from the authenticated Ed25519 / Noise public key."""
        if len(payload) < 8:
            return (not self.require_token, UInt64(0))
        if not self.require_token:
            return (True, UInt64(0))
        var tok_len = len(payload) - 8
        if tok_len <= 0:
            self.tokens_rejected += 1
            return (False, UInt64(0))
        var token = List[UInt8](capacity=tok_len)
        for i in range(tok_len):
            token.append(payload[8 + i])
        var bind_pub = (
            self.kx_public.copy() if self.token_bind_server_pub else List[UInt8]()
        )
        var info = (
            verify_encrypted_connect_token(
                self.token_key, token, self.token_protocol_id, now_ms, bind_pub
            )
            if len(token) == ENCRYPTED_CONNECT_TOKEN_BYTES
            else verify_connect_token(
                self.token_key, token, self.token_protocol_id, now_ms, bind_pub
            )
        )
        if not info.valid:
            self.tokens_rejected += 1
            return (False, UInt64(0))
        var tok_key_lo: UInt64
        var tok_key_hi: UInt64
        var tok_is_explicit: Bool
        if info.nonce != UInt64(0):
            tok_key_lo = info.nonce
            tok_key_hi = UInt64(0)
            tok_is_explicit = True
        elif len(token) >= 56:
            tok_key_lo = _read_u64_le_list(token, 40)
            tok_key_hi = _read_u64_le_list(token, 48)
            tok_is_explicit = False
        else:
            tok_key_lo = _read_u64_le_list(token, 0) if len(token) >= 8 else UInt64(0)
            tok_key_hi = UInt64(len(token))
            tok_is_explicit = False
        if not self._check_token_replay(tok_key_lo, tok_key_hi, tok_is_explicit, now_ms):
            self.tokens_rejected += 1
            return (False, UInt64(0))
        self._token_replay_cache.append(
            _TokenReplayEntry(tok_key_lo, tok_key_hi, tok_is_explicit, Float64(info.expire_ms))
        )
        return (True, info.client_id)

    def _find_noise_client_hs(self, ep: NetEndpoint) -> Int:
        for i in range(len(self.noise_client_hs_eps)):
            if self.noise_client_hs_eps[i] == ep:
                return i
        return -1

    def has_pending_noise_handshake(self, ep: NetEndpoint) -> Bool:
        """Returns True if a client Noise-PFS handshake is currently pending for `ep` (`#094`)."""
        return self._find_noise_client_hs(ep) >= 0

    def pending_noise_client_count(self) -> Int:
        """Returns the number of concurrent pending client Noise-PFS handshakes."""
        return len(self.noise_client_hs)

    def _sync_legacy_noise_client_fields(mut self):
        """Keeps legacy scalar `noise_client_dst`/`noise_client_id`/`noise_client_m1` synced with the
        most recent pending client handshake entry for callers inspecting single-endpoint fields."""
        var n = len(self.noise_client_hs_eps)
        if n > 0:
            var last = n - 1
            self.noise_client_dst = self.noise_client_hs_eps[last]
            self.noise_client_id = self.noise_client_ids[last]
            self.noise_client_m1 = self.noise_client_m1s[last].copy()
        else:
            self.noise_client_dst = NetEndpoint()
            self.noise_client_id = 0
            zeroize_bytes(self.noise_client_m1)

    def _remove_noise_client_hs_at(mut self, idx: Int, zeroize_hs: Bool = True):
        if idx < 0 or idx >= len(self.noise_client_hs):
            return
        var old_hs = self.noise_client_hs.pop(idx)
        if zeroize_hs:
            old_hs.zeroize_secrets()
        _ = self.noise_client_hs_eps.pop(idx)
        _ = self.noise_client_ids.pop(idx)
        var old_m1 = self.noise_client_m1s.pop(idx)
        zeroize_bytes(old_m1)
        var old_fm1 = self.noise_client_framed_m1s.pop(idx)
        zeroize_bytes(old_fm1)
        var old_tok = self.noise_client_tokens.pop(idx)
        zeroize_bytes(old_tok)
        _ = self.noise_client_hs_ts.pop(idx)
        _ = self.noise_client_last_tx_ts.pop(idx)
        _ = self.noise_client_retries.pop(idx)
        self._sync_legacy_noise_client_fields()

    def _evict_expired_noise_handshakes(mut self, now_ms: Float64):
        """Evicts stale pending server & client Noise handshakes past `noise_hs_ttl_ms` (wiping secrets)
        and retransmits pending client `CHAN_NOISE_MSG1` frames over UDP every `noise_client_retransmit_ms` (`#094`)."""
        var i = len(self.noise_server_hs) - 1
        while i >= 0:
            if (now_ms - self.noise_server_hs_ts[i]) >= self.noise_hs_ttl_ms:
                var expired_hs = self.noise_server_hs.pop(i)
                expired_hs.zeroize_secrets()
                _ = self.noise_server_hs_eps.pop(i)
                _ = self.noise_server_cids.pop(i)
                _ = self.noise_server_hs_ts.pop(i)
                self.noise_hs_expired += 1
            i -= 1

        var ci = len(self.noise_client_hs) - 1
        while ci >= 0:
            if self.noise_client_hs_ts[ci] < 0.0:
                self.noise_client_hs_ts[ci] = now_ms
                self.noise_client_last_tx_ts[ci] = now_ms
            elif (now_ms - self.noise_client_hs_ts[ci]) >= self.noise_hs_ttl_ms:
                self._remove_noise_client_hs_at(ci, zeroize_hs=True)
                self.noise_hs_expired += 1
            elif (
                self.noise_client_retransmit_ms > 0.0
                and (now_ms - self.noise_client_last_tx_ts[ci]) >= self.noise_client_retransmit_ms
            ):
                var dst_ep = self.noise_client_hs_eps[ci]
                var tx_payload = (
                    self.noise_client_framed_m1s[ci].copy()
                    if len(self.noise_client_framed_m1s[ci]) > 0
                    else self.noise_client_m1s[ci].copy()
                )
                if len(tx_payload) > 0:
                    _ = self._send_noise_frame(dst_ep, CHAN_NOISE_MSG1, tx_payload)
                    self.noise_client_last_tx_ts[ci] = now_ms
                    self.noise_client_retries[ci] += 1
                    self.noise_client_retransmits += 1
            ci -= 1

    def enable_noise_pfs_handshake(
        mut self,
        static_priv: List[UInt8],
        ed25519_seed: List[UInt8] = List[UInt8](),
        pattern: Int = NOISE_PATTERN_XX,
        require_cookie: Bool = True,
        require_client_ed25519: Bool = False,
        expected_client_ed_pub: List[UInt8] = List[UInt8](),
    ) -> Bool:
        """Server: enables live in-band `Noise_XX` / `Noise_IK` PFS handshake with mutual Ed25519 identity.
        Fail-closed default: enables stateless HMAC-SHA256 cookie gating (`require_cookie=True`) unless
        explicitly opted out, auto-seeding a CSPRNG cookie key if `enable_cookie_handshake` was not called.
        When `require_client_ed25519=True` or `expected_client_ed_pub` is non-empty, unsigned or mismatched
        clients are rejected fail-closed (`#094`)."""
        if len(static_priv) != X25519_KEY_BYTES or is_all_zero(static_priv):
            self.kx_rejected += 1
            return False
        if len(ed25519_seed) > 0 and (
            len(ed25519_seed) != ED25519_SEED_BYTES or is_all_zero(ed25519_seed)
        ):
            self.kx_rejected += 1
            return False
        if len(expected_client_ed_pub) > 0 and (
            len(expected_client_ed_pub) != ED25519_PUBLIC_BYTES
            or is_all_zero(expected_client_ed_pub)
        ):
            self.kx_rejected += 1
            return False
        var pub = x25519_public_key(static_priv)
        if is_all_zero(pub):
            self.kx_rejected += 1
            return False
        self.kx_private = static_priv.copy()
        self.kx_public = pub^
        self.noise_enabled = True
        self.noise_pattern = pattern
        self.noise_ed_seed = ed25519_seed.copy()
        self.noise_ed_pub = (
            ed25519_public_key(ed25519_seed)
            if len(ed25519_seed) == ED25519_SEED_BYTES
            else List[UInt8]()
        )
        self.noise_require_client_ed = (
            require_client_ed25519 or len(expected_client_ed_pub) == ED25519_PUBLIC_BYTES
        )
        self.noise_expected_client_ed_pub = expected_client_ed_pub.copy()
        if require_cookie and not self.require_cookie:
            var ck_bytes = List[UInt8]()
            if not fill_secure_random(ck_bytes, 32) or len(ck_bytes) != 32:
                return False
            self.enable_cookie_handshake(AeadKey.from_bytes(ck_bytes))
            zeroize_bytes(ck_bytes)
        for i in range(len(self.noise_server_hs)):
            self.noise_server_hs[i].zeroize_secrets()
        self.noise_server_hs_eps.clear()
        self.noise_server_hs.clear()
        self.noise_server_cids.clear()
        self.noise_server_hs_ts.clear()
        return True

    def begin_noise_pfs_connect(
        mut self,
        dst: NetEndpoint,
        static_priv: List[UInt8],
        client_id: UInt64 = 0,
        expected_server_ed_pub: List[UInt8] = List[UInt8](),
        remote_static_pub: List[UInt8] = List[UInt8](),
        connect_token: List[UInt8] = List[UInt8](),
        pattern: Int = NOISE_PATTERN_XX,
        client_ed25519_seed: List[UInt8] = List[UInt8](),
        require_server_ed25519: Bool = False,
        now_ms: Float64 = -1.0,
    ) -> Bool:
        """Client: initiates live in-band `Noise_XX` / `Noise_IK` PFS handshake with `dst`.
        Signs the client handshake transcript with `client_ed25519_seed` (or `self.noise_ed_seed` if set)
        and enforces server Ed25519 verification fail-closed when `expected_server_ed_pub` or
        `require_server_ed25519=True` is provided (`#094`)."""
        if len(static_priv) != X25519_KEY_BYTES or is_all_zero(static_priv):
            self.kx_rejected += 1
            return False
        if len(expected_server_ed_pub) > 0 and (
            len(expected_server_ed_pub) != ED25519_PUBLIC_BYTES
            or is_all_zero(expected_server_ed_pub)
        ):
            self.kx_rejected += 1
            return False
        var eff_ed_seed = (
            client_ed25519_seed.copy()
            if len(client_ed25519_seed) > 0
            else self.noise_ed_seed.copy()
        )
        if len(eff_ed_seed) > 0 and (
            len(eff_ed_seed) != ED25519_SEED_BYTES or is_all_zero(eff_ed_seed)
        ):
            self.kx_rejected += 1
            return False
        var hs = NoiseHandshakeState(
            pattern=pattern,
            is_initiator=True,
            static_priv=static_priv,
            remote_static_pub=remote_static_pub,
            ed25519_seed=eff_ed_seed,
            expected_remote_ed_pub=expected_server_ed_pub,
            require_remote_ed_sig=require_server_ed25519,
        )
        # Never expose client_id/connect_token in cleartext XX MSG1; IK encrypts MSG1 under server static key.
        var m1_payload = (
            Self._encode_noise_client_payload(client_id, connect_token)
            if pattern == NOISE_PATTERN_IK
            else List[UInt8]()
        )
        var m1 = hs.write_message(m1_payload)
        if not m1[0]:
            self.kx_rejected += 1
            return False
        var existing_ci = self._find_noise_client_hs(dst)
        if existing_ci >= 0:
            self._remove_noise_client_hs_at(existing_ci, zeroize_hs=True)
        elif len(self.noise_client_hs) >= _NOISE_MAX_PENDING_HS:
            self._remove_noise_client_hs_at(0, zeroize_hs=True)
        self.noise_client_hs.append(hs^)
        self.noise_client_hs_eps.append(dst)
        self.noise_client_ids.append(client_id)
        self.noise_client_m1s.append(m1[1].copy())
        self.noise_client_framed_m1s.append(List[UInt8]())
        self.noise_client_tokens.append(connect_token.copy())
        self.noise_client_hs_ts.append(now_ms)
        self.noise_client_last_tx_ts.append(now_ms)
        self.noise_client_retries.append(0)
        self._sync_legacy_noise_client_fields()
        self.kx_token = connect_token.copy()
        self.kx_dst = dst
        self.kx_pending = True
        self.kx_established = False
        self.kx_cid = -1
        return self._send_noise_frame(dst, CHAN_NOISE_MSG1, m1[1])

    def enable_channel_encryption(
        mut self,
        key: AeadKey,
        is_initiator: Int = -1,
    ):
        """Enables ChaCha20-Poly1305 AEAD on all existing and future channels in this hub
        with HKDF-SHA256 server-vs-client directional keys, distinct directional 32-bit
        nonce salts (`n0`), and unique per-peer CSPRNG `tx_nonce` epochs.

        `is_initiator = -1` (default) infers role from `not self.accept` (server/accepting
        hub = responder, client hub = initiator); pass `1` or `0` to override explicitly.
        """
        self.default_crypto_enabled = True
        self.default_aead_key = key
        if is_initiator < 0:
            self.default_crypto_is_initiator = not self.accept
        else:
            self.default_crypto_is_initiator = is_initiator != 0
        for i in range(self.count):
            if self.alive[i]:
                self._psk_channel_epoch += 1
                self.chans[i].enable_directional_encryption(
                    key,
                    self.default_crypto_is_initiator,
                    nonce_mix=self._psk_channel_epoch,
                )

    def local_endpoint(self) -> NetEndpoint:
        return self.transport.local_endpoint()

    def is_open(self, cid: Int) -> Bool:
        return cid >= 0 and cid < self.count and self.alive[cid]

    def open_count(self) -> Int:
        var n = 0
        for i in range(self.count):
            if self.alive[i]:
                n += 1
        return n

    def find(self, e: NetEndpoint) -> Int:
        """O(1) lookup of the open channel for that address, or -1."""
        return self.endpoint_to_cid.get(e, -1)

    def _init_channel(mut self, e: NetEndpoint) -> NetChannel:
        var ch = NetChannel(e, self.mtu_bytes)
        if self.default_crypto_enabled:
            self._psk_channel_epoch += 1
            ch.enable_directional_encryption(
                self.default_aead_key,
                self.default_crypto_is_initiator,
                nonce_mix=self._psk_channel_epoch,
            )
        return ch^

    def connect(mut self, e: NetEndpoint) -> Int:
        """The channel id for that address (opened if new, reusing a dropped slot); -1 when
        `max_channels` are already open."""
        var found = self.find(e)
        if found >= 0:
            return found
        for i in range(self.count):
            if not self.alive[i]:
                var ch = self._init_channel(e)
                self.chans[i] = ch^
                self.alive[i] = True
                self.last_rx_ms[i] = -1.0
                self.peer_client_ids[i] = 0
                self.peer_ed_pubs[i] = List[UInt8]()
                self.endpoint_to_cid[e] = i
                return i
        if self.count >= self.max_channels:
            return -1
        var cid = self.count
        var ch_new = self._init_channel(e)
        self.chans.append(ch_new^)
        self.alive.append(True)
        self.peer_client_ids.append(0)
        self.peer_ed_pubs.append(List[UInt8]())
        self.last_rx_ms.append(-1.0)
        self.endpoint_to_cid[e] = cid
        self.count += 1
        return cid

    def drop(mut self, cid: Int):
        """Forget a channel (its queued messages and AEAD session keys too)."""
        if self.is_open(cid):
            var ep = self.chans[cid].peer_endpoint
            self.chans[cid].zeroize_secrets()
            self.alive[cid] = False
            self.last_rx_ms[cid] = -1.0
            _ = self.endpoint_to_cid.pop(ep, -1)
            if cid == self.kx_cid:
                self.kx_pending = False
                self.kx_established = False
                self.kx_cid = -1

    def _evict_idle_channels(mut self, now_ms: Float64):
        if self.idle_timeout_ms <= 0.0:
            return
        for i in range(self.count):
            if (
                self.alive[i]
                and self.last_rx_ms[i] >= 0.0
                and (now_ms - self.last_rx_ms[i]) >= self.idle_timeout_ms
            ):
                var ep = self.chans[i].peer_endpoint
                self.chans[i].zeroize_secrets()
                self.alive[i] = False
                self.last_rx_ms[i] = -1.0
                _ = self.endpoint_to_cid.pop(ep, -1)
                if i == self.kx_cid:
                    self.kx_pending = False
                    self.kx_established = False
                    self.kx_cid = -1
                self.evicted.append(i)

    def _record_pending_cookie(mut self, dst: NetEndpoint):
        for i in range(len(self._pending_cookie_dsts)):
            if self._pending_cookie_dsts[i].dst == dst:
                self._pending_cookie_dsts[i].echoes_left = 2
                return
        if len(self._pending_cookie_dsts) >= _PENDING_COOKIE_MAX:
            for i in range(1, len(self._pending_cookie_dsts)):
                self._pending_cookie_dsts[i - 1] = self._pending_cookie_dsts[i]
            self._pending_cookie_dsts[len(self._pending_cookie_dsts) - 1] = (
                _PendingCookieEntry(dst, 2)
            )
        else:
            self._pending_cookie_dsts.append(_PendingCookieEntry(dst, 2))

    def _consume_pending_cookie(mut self, dst: NetEndpoint) -> Bool:
        for i in range(len(self._pending_cookie_dsts)):
            if self._pending_cookie_dsts[i].dst == dst:
                self._pending_cookie_dsts[i].echoes_left -= 1
                if self._pending_cookie_dsts[i].echoes_left <= 0:
                    var last = len(self._pending_cookie_dsts) - 1
                    self._pending_cookie_dsts[i] = self._pending_cookie_dsts[last]
                    _ = self._pending_cookie_dsts.pop()
                return True
        return False

    def _clear_pending_cookie(mut self, dst: NetEndpoint):
        for i in range(len(self._pending_cookie_dsts)):
            if self._pending_cookie_dsts[i].dst == dst:
                var last = len(self._pending_cookie_dsts) - 1
                self._pending_cookie_dsts[i] = self._pending_cookie_dsts[last]
                _ = self._pending_cookie_dsts.pop()
                return

    def _send_handshake_init_raw(mut self, dst: NetEndpoint) -> Bool:
        self._hs_scratch.clear()
        var hdr = PacketWireHeader(WIRE_MAGIC_VER, CHAN_HANDSHAKE_INIT, 0, 0, 0)
        hdr.write_into(self._hs_scratch)
        var ok = self.transport.queue_send_raw(
            dst, Int(self._hs_scratch.unsafe_ptr()), len(self._hs_scratch)
        )
        _ = len(self._hs_scratch)
        _ = self.transport.flush_sends()
        return ok

    def send_handshake_init(mut self, dst: NetEndpoint) -> Bool:
        """Client helper: sends a stateless `CHAN_HANDSHAKE_INIT` probe to a cookie-gated server."""
        self._record_pending_cookie(dst)
        return self._send_handshake_init_raw(dst)

    def _queue_cookie_reply(mut self, dst: NetEndpoint, now_ms: Float64):
        self._hs_scratch.clear()
        var hdr = PacketWireHeader(
            WIRE_MAGIC_VER, CHAN_HANDSHAKE_COOKIE, 0, 0, 0
        )
        hdr.write_into(self._hs_scratch)
        if self.kx_enabled:
            var server_nonce = List[UInt8]()
            if not fill_secure_random(server_nonce, _KX_NONCE_BYTES):
                return
            var cookie = self.cookie_auth.issue_cookie_with_nonce(
                dst, now_ms, server_nonce
            )
            for i in range(_COOKIE_BYTES):
                self._hs_scratch.append(cookie[i])
            for i in range(len(self.kx_public)):
                self._hs_scratch.append(self.kx_public[i])
            for i in range(_KX_NONCE_BYTES):
                self._hs_scratch.append(server_nonce[i])
        else:
            var cookie = self.cookie_auth.issue_cookie(dst, now_ms)
            for i in range(_COOKIE_BYTES):
                self._hs_scratch.append(cookie[i])
        if self.transport.queue_send_raw(
            dst, Int(self._hs_scratch.unsafe_ptr()), len(self._hs_scratch)
        ):
            self.cookies_sent += 1
        _ = len(self._hs_scratch)

    def _queue_cookie_echo(mut self, dst: NetEndpoint, cookie_ptr: Int):
        self._hs_scratch.clear()
        var hdr = PacketWireHeader(WIRE_MAGIC_VER, CHAN_HANDSHAKE_ECHO, 0, 0, 0)
        hdr.write_into(self._hs_scratch)
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=cookie_ptr)
        for i in range(_COOKIE_BYTES):
            self._hs_scratch.append(p[unsafe_offset=i])
        if self.kx_pending and dst == self.kx_dst:
            for i in range(len(self.kx_public)):
                self._hs_scratch.append(self.kx_public[i])
            for i in range(len(self.kx_server_nonce)):
                self._hs_scratch.append(self.kx_server_nonce[i])
            for i in range(len(self.kx_client_nonce)):
                self._hs_scratch.append(self.kx_client_nonce[i])
            self._hs_scratch.append(UInt8(len(self.kx_token)))
            for i in range(len(self.kx_token)):
                self._hs_scratch.append(self.kx_token[i])
        _ = self.transport.queue_send_raw(
            dst, Int(self._hs_scratch.unsafe_ptr()), len(self._hs_scratch)
        )
        _ = len(self._hs_scratch)

    def _client_complete_kx(
        mut self,
        dst: NetEndpoint,
        server_pub: List[UInt8],
        server_nonce: List[UInt8],
    ) -> Bool:
        if (
            len(server_pub) != X25519_KEY_BYTES
            or len(server_nonce) != _KX_NONCE_BYTES
            or is_all_zero(server_pub)
        ):
            return False
        if len(self.kx_expected_server_public) == X25519_KEY_BYTES:
            if not constant_time_eq(server_pub, self.kx_expected_server_public):
                return False
        if self.kx_established:
            # Re-sent cookie: keep the session (re-keying would reset nonces under the same key).
            return constant_time_eq(
                server_pub, self.kx_server_public
            ) and constant_time_eq(server_nonce, self.kx_server_nonce)
        var shared = x25519(self.kx_private, server_pub)
        if is_all_zero(shared):
            return False
        var session_nonce = List[UInt8](capacity=2 * _KX_NONCE_BYTES)
        for i in range(len(self.kx_client_nonce)):
            session_nonce.append(self.kx_client_nonce[i])
        for i in range(len(server_nonce)):
            session_nonce.append(server_nonce[i])
        var keys = derive_session_keys(
            shared, self.kx_public, server_pub, session_nonce
        )
        zeroize_bytes(shared)
        var cid = self.connect(dst)
        if cid < 0:
            return False
        self.chans[cid].enable_session_encryption(
            keys[0], keys[1], tx_salt=UInt32(1), rx_salt=UInt32(2)
        )
        if self.rekey_interval_packets > 0:
            self.chans[cid].enable_auto_rekey(self.rekey_interval_packets)
        self.kx_server_public = server_pub.copy()
        self.kx_server_nonce = server_nonce.copy()
        self.kx_established = True
        self.kx_cid = cid
        self.secure_sessions += 1
        return True

    def _prune_token_replay_cache(mut self, now_ms: Float64):
        var w = 0
        for i in range(len(self._token_replay_cache)):
            if self._token_replay_cache[i].expire_ms > now_ms:
                self._token_replay_cache[w] = self._token_replay_cache[i]
                w += 1
        while len(self._token_replay_cache) > w:
            _ = self._token_replay_cache.pop()

    def _check_token_replay(
        mut self,
        key_lo: UInt64,
        key_hi: UInt64,
        is_explicit_nonce: Bool,
        now_ms: Float64,
    ) -> Bool:
        """Returns `True` if the token is fresh and cache has capacity; `False` on replay or saturation."""
        self._prune_token_replay_cache(now_ms)
        for i in range(len(self._token_replay_cache)):
            var e = self._token_replay_cache[i]
            if (
                e.is_explicit_nonce == is_explicit_nonce
                and e.key_lo == key_lo
                and e.key_hi == key_hi
            ):
                return False
        if len(self._token_replay_cache) >= _TOKEN_REPLAY_CACHE_MAX:
            return False
        return True

    def _prune_kx_cookie_replay_cache(mut self, now_ms: Float64):
        var w = 0
        for i in range(len(self._kx_cookie_replay_cache)):
            if self._kx_cookie_replay_cache[i].expire_ms > now_ms:
                self._kx_cookie_replay_cache[w] = self._kx_cookie_replay_cache[i]
                w += 1
        while len(self._kx_cookie_replay_cache) > w:
            _ = self._kx_cookie_replay_cache.pop()

    def _check_kx_cookie_replay(
        mut self, c0: UInt64, c1: UInt64, now_ms: Float64
    ) -> Bool:
        self._prune_kx_cookie_replay_cache(now_ms)
        for i in range(len(self._kx_cookie_replay_cache)):
            var e = self._kx_cookie_replay_cache[i]
            if e.c0 == c0 and e.c1 == c1:
                return False
        if len(self._kx_cookie_replay_cache) >= _KX_COOKIE_REPLAY_MAX:
            return False
        return True

    def _server_accept_kx(mut self, v: DatagramView, now_ms: Float64) -> Int:
        """Cookie echo carrying `cookie (16) | client_pub (32) | server_nonce (16) |
        client_nonce (16) | token_len (1) | token`: verifies cookie bound to `server_nonce`,
        checks replay caches and connect token, derives per-connection keys and opens the channel."""
        if v.length < _KX_ECHO_MIN_BYTES:
            self.kx_rejected += 1
            return -1
        var pub_off = WIRE_HEADER_BYTES + _COOKIE_BYTES
        var snonce_off = pub_off + X25519_KEY_BYTES
        var cnonce_off = snonce_off + _KX_NONCE_BYTES
        var tok_len_off = cnonce_off + _KX_NONCE_BYTES
        var client_pub = _copy_ptr_bytes(v.data_ptr, pub_off, X25519_KEY_BYTES)
        var server_nonce = _copy_ptr_bytes(
            v.data_ptr, snonce_off, _KX_NONCE_BYTES
        )
        var client_nonce = _copy_ptr_bytes(
            v.data_ptr, cnonce_off, _KX_NONCE_BYTES
        )
        var tok_len = Int(v.byte_at(tok_len_off))
        if v.length < _KX_ECHO_MIN_BYTES + tok_len:
            self.kx_rejected += 1
            return -1
        if not self.cookie_auth.verify_cookie_with_nonce(
            v.sender, v.data_ptr + WIRE_HEADER_BYTES, now_ms, server_nonce
        ):
            self.cookies_rejected += 1
            return -1
        var c0 = _read_u64_le_ptr(v.data_ptr, WIRE_HEADER_BYTES)
        var c1 = _read_u64_le_ptr(v.data_ptr, WIRE_HEADER_BYTES + 8)
        if not self._check_kx_cookie_replay(c0, c1, now_ms):
            self.kx_rejected += 1
            return -1

        var client_id = UInt64(0)
        var tok_key_lo = UInt64(0)
        var tok_key_hi = UInt64(0)
        var tok_is_explicit = False
        var tok_expire_ms = Float64(0.0)
        if self.require_token:
            var token = _copy_ptr_bytes(v.data_ptr, _KX_ECHO_MIN_BYTES, tok_len)
            var bind_pub = (
                self.kx_public.copy()
                if self.token_bind_server_pub
                else List[UInt8]()
            )
            var info = (
                verify_encrypted_connect_token(
                    self.token_key,
                    token,
                    self.token_protocol_id,
                    now_ms,
                    bind_pub,
                )
                if len(token) == ENCRYPTED_CONNECT_TOKEN_BYTES
                else verify_connect_token(
                    self.token_key,
                    token,
                    self.token_protocol_id,
                    now_ms,
                    bind_pub,
                )
            )
            if not info.valid:
                self.tokens_rejected += 1
                return -1
            if info.nonce != UInt64(0):
                tok_key_lo = info.nonce
                tok_key_hi = UInt64(0)
                tok_is_explicit = True
            else:
                tok_key_lo = _read_u64_le_list(token, 40)
                tok_key_hi = _read_u64_le_list(token, 48)
                tok_is_explicit = False
            tok_expire_ms = Float64(info.expire_ms)
            if not self._check_token_replay(
                tok_key_lo, tok_key_hi, tok_is_explicit, now_ms
            ):
                self.tokens_rejected += 1
                return -1
            client_id = info.client_id

        var shared = x25519(self.kx_private, client_pub)
        if is_all_zero(shared):
            self.kx_rejected += 1
            return -1
        var session_nonce = List[UInt8](capacity=2 * _KX_NONCE_BYTES)
        for i in range(_KX_NONCE_BYTES):
            session_nonce.append(client_nonce[i])
        for i in range(_KX_NONCE_BYTES):
            session_nonce.append(server_nonce[i])
        var keys = derive_session_keys(
            shared, client_pub, self.kx_public, session_nonce
        )
        zeroize_bytes(shared)
        var cid = self.connect(v.sender)
        if cid < 0 and self.idle_timeout_ms > 0.0:
            self._evict_idle_channels(now_ms)
            self._evict_expired_noise_handshakes(now_ms)
            cid = self.connect(v.sender)
        if cid < 0:
            return -1
        self.chans[cid].enable_session_encryption(
            keys[1], keys[0], tx_salt=UInt32(2), rx_salt=UInt32(1)
        )
        if self.rekey_interval_packets > 0:
            self.chans[cid].enable_auto_rekey(self.rekey_interval_packets)
        self.peer_client_ids[cid] = client_id
        self.secure_sessions += 1
        self._kx_cookie_replay_cache.append(
            _KxCookieReplayEntry(
                c0, c1, now_ms + 2.0 * self.cookie_auth.bucket_ms
            )
        )
        if self.require_token:
            self._token_replay_cache.append(
                _TokenReplayEntry(
                    tok_key_lo, tok_key_hi, tok_is_explicit, tok_expire_ms
                )
            )
        return cid

    def poll(mut self, now_ms: Float64):
        """Receive and route everything waiting, evict idle peers, resend/ack on every channel,
        and flush `sendmmsg` once per poll."""
        self.accepted.clear()
        self.evicted.clear()
        while True:
            var n = self.transport.recv_batch(self._views)
            if n <= 0:
                break
            for k in range(n):
                var v = self._views[k]
                if v.length < WIRE_HEADER_BYTES or v.byte_at(0) != WIRE_MAGIC_VER:
                    self.datagrams_ignored += 1
                    continue
                var kind = v.byte_at(1) & 0x0F

                # Live Noise_XX / Noise_IK PFS wire handshake dispatch
                if kind == CHAN_NOISE_MSG1:
                    if self.accept and self.noise_enabled and v.length > WIRE_HEADER_BYTES:
                        self._evict_expired_noise_handshakes(now_ms)
                        var body_off = WIRE_HEADER_BYTES
                        if self.require_cookie:
                            if (
                                v.length <= WIRE_HEADER_BYTES + _COOKIE_BYTES
                                or not self.cookie_auth.verify_cookie(
                                    v.sender,
                                    v.data_ptr + WIRE_HEADER_BYTES,
                                    now_ms,
                                )
                            ):
                                self._queue_cookie_reply(v.sender, now_ms)
                                self.cookies_rejected += 1
                                continue
                            body_off = WIRE_HEADER_BYTES + _COOKIE_BYTES
                        var body = _copy_ptr_bytes(v.data_ptr, body_off, v.length - body_off)
                        var hs = NoiseHandshakeState(
                            pattern=self.noise_pattern,
                            is_initiator=False,
                            static_priv=self.kx_private,
                            ed25519_seed=self.noise_ed_seed,
                            expected_remote_ed_pub=self.noise_expected_client_ed_pub,
                            require_remote_ed_sig=self.noise_require_client_ed,
                        )
                        var r1 = hs.read_message(body)
                        if not r1[0]:
                            hs.zeroize_secrets()
                            self.kx_rejected += 1
                            continue
                        var v_id = (
                            self._verify_noise_client_payload(r1[1], now_ms)
                            if self.noise_pattern == NOISE_PATTERN_IK
                            else (True, UInt64(0))
                        )
                        if not v_id[0]:
                            hs.zeroize_secrets()
                            self.kx_rejected += 1
                            continue
                        var m2 = hs.write_message()
                        if not m2[0]:
                            hs.zeroize_secrets()
                            self.kx_rejected += 1
                            continue
                        _ = self._send_noise_frame(v.sender, CHAN_NOISE_MSG2, m2[1])
                        if hs.complete:
                            var ncid = self.install_noise_pfs_session(v.sender, hs, v_id[1])
                            if ncid >= 0:
                                self.accepted.append(ncid)
                                self.last_rx_ms[ncid] = now_ms
                                self.datagrams_routed += 1
                        else:
                            # Store pending Noise_XX responder awaiting MSG3 (bounded by TTL & cap)
                            var existing_idx = -1
                            for pi in range(len(self.noise_server_hs_eps)):
                                if self.noise_server_hs_eps[pi] == v.sender:
                                    existing_idx = pi
                                    break
                            if existing_idx >= 0:
                                self.noise_server_hs[existing_idx].zeroize_secrets()
                                self.noise_server_hs[existing_idx] = hs^
                                self.noise_server_cids[existing_idx] = v_id[1]
                                self.noise_server_hs_ts[existing_idx] = now_ms
                            elif len(self.noise_server_hs) < _NOISE_MAX_PENDING_HS:
                                self.noise_server_hs_eps.append(v.sender)
                                self.noise_server_hs.append(hs^)
                                self.noise_server_cids.append(v_id[1])
                                self.noise_server_hs_ts.append(now_ms)
                            else:
                                hs.zeroize_secrets()
                                self.kx_rejected += 1
                    else:
                        self.datagrams_ignored += 1
                    continue

                if kind == CHAN_NOISE_MSG2:
                    var c_idx = self._find_noise_client_hs(v.sender)
                    if c_idx >= 0 and v.length > WIRE_HEADER_BYTES:
                        var body = _copy_ptr_bytes(v.data_ptr, WIRE_HEADER_BYTES, v.length - WIRE_HEADER_BYTES)
                        var hs = self.noise_client_hs.pop(c_idx)
                        _ = self.noise_client_hs_eps.pop(c_idx)
                        var entry_cid = self.noise_client_ids.pop(c_idx)
                        var entry_m1 = self.noise_client_m1s.pop(c_idx)
                        zeroize_bytes(entry_m1)
                        var entry_fm1 = self.noise_client_framed_m1s.pop(c_idx)
                        zeroize_bytes(entry_fm1)
                        var entry_tok = self.noise_client_tokens.pop(c_idx)
                        _ = self.noise_client_hs_ts.pop(c_idx)
                        _ = self.noise_client_last_tx_ts.pop(c_idx)
                        _ = self.noise_client_retries.pop(c_idx)
                        self._sync_legacy_noise_client_fields()
                        var r2 = hs.read_message(body)
                        if not r2[0]:
                            hs.zeroize_secrets()
                            zeroize_bytes(entry_tok)
                            self.kx_rejected += 1
                            continue
                        if not hs.complete:
                            var payload = Self._encode_noise_client_payload(entry_cid, entry_tok)
                            var m3 = hs.write_message(payload)
                            zeroize_bytes(entry_tok)
                            if not m3[0]:
                                hs.zeroize_secrets()
                                self.kx_rejected += 1
                                continue
                            _ = self._send_noise_frame(v.sender, CHAN_NOISE_MSG3, m3[1])
                        else:
                            zeroize_bytes(entry_tok)
                        var ncid = self.install_noise_pfs_session(v.sender, hs, entry_cid)
                        if ncid >= 0:
                            self.kx_established = True
                            self.kx_pending = len(self.noise_client_hs) > 0
                            self.kx_cid = ncid
                            self.last_rx_ms[ncid] = now_ms
                            self.datagrams_routed += 1
                    else:
                        self.datagrams_ignored += 1
                    continue

                if kind == CHAN_NOISE_MSG3:
                    if self.accept and self.noise_enabled and v.length > WIRE_HEADER_BYTES:
                        self._evict_expired_noise_handshakes(now_ms)
                        var found_idx = -1
                        for pi in range(len(self.noise_server_hs_eps)):
                            if self.noise_server_hs_eps[pi] == v.sender:
                                found_idx = pi
                                break
                        if found_idx < 0:
                            self.kx_rejected += 1
                            continue
                        var body = _copy_ptr_bytes(v.data_ptr, WIRE_HEADER_BYTES, v.length - WIRE_HEADER_BYTES)
                        var hs = self.noise_server_hs.pop(found_idx)
                        _ = self.noise_server_hs_eps.pop(found_idx)
                        var saved_cid = self.noise_server_cids.pop(found_idx)
                        _ = self.noise_server_hs_ts.pop(found_idx)
                        var r3 = hs.read_message(body)
                        if not r3[0] or not hs.complete:
                            hs.zeroize_secrets()
                            self.kx_rejected += 1
                            continue
                        var v_id = self._verify_noise_client_payload(r3[1], now_ms)
                        if not v_id[0]:
                            hs.zeroize_secrets()
                            self.kx_rejected += 1
                            continue
                        var final_cid = v_id[1] if v_id[1] != 0 else saved_cid
                        var ncid = self.install_noise_pfs_session(v.sender, hs, final_cid)
                        if ncid >= 0:
                            self.accepted.append(ncid)
                            self.last_rx_ms[ncid] = now_ms
                            self.datagrams_routed += 1
                    else:
                        self.datagrams_ignored += 1
                    continue

                # Client side: echo server handshake cookies ONLY when a handshake to `v.sender` is pending
                if kind == CHAN_HANDSHAKE_COOKIE:
                    var ck_cidx = self._find_noise_client_hs(v.sender)
                    if (
                        ck_cidx >= 0
                        and len(self.noise_client_m1s[ck_cidx]) > 0
                        and v.length >= WIRE_HEADER_BYTES + _COOKIE_BYTES
                    ):
                        # Re-send Noise MSG1 prefixed with the server's stateless 16-byte cookie & cache for retransmit
                        var raw_m1_len = len(self.noise_client_m1s[ck_cidx])
                        var framed = List[UInt8](capacity=_COOKIE_BYTES + raw_m1_len)
                        for ci in range(_COOKIE_BYTES):
                            framed.append(v.byte_at(WIRE_HEADER_BYTES + ci))
                        for mi in range(raw_m1_len):
                            framed.append(self.noise_client_m1s[ck_cidx][mi])
                        self.noise_client_framed_m1s[ck_cidx] = framed.copy()
                        self.noise_client_last_tx_ts[ck_cidx] = now_ms
                        _ = self._send_noise_frame(v.sender, CHAN_NOISE_MSG1, framed)
                        continue
                    if self.kx_pending and v.sender == self.kx_dst:
                        if v.length < _KX_COOKIE_MSG_BYTES:
                            self.kx_rejected += 1
                            continue
                        var srv_pub = _copy_ptr_bytes(
                            v.data_ptr,
                            WIRE_HEADER_BYTES + _COOKIE_BYTES,
                            X25519_KEY_BYTES,
                        )
                        var srv_nonce = _copy_ptr_bytes(
                            v.data_ptr,
                            WIRE_HEADER_BYTES + _COOKIE_BYTES + X25519_KEY_BYTES,
                            _KX_NONCE_BYTES,
                        )
                        if not self._client_complete_kx(
                            v.sender, srv_pub, srv_nonce
                        ):
                            self.kx_rejected += 1
                            continue
                        self._queue_cookie_echo(
                            v.sender, v.data_ptr + WIRE_HEADER_BYTES
                        )
                    elif (
                        not self.kx_pending
                        and v.length >= WIRE_HEADER_BYTES + _COOKIE_BYTES
                        and self._consume_pending_cookie(v.sender)
                    ):
                        self._queue_cookie_echo(
                            v.sender, v.data_ptr + WIRE_HEADER_BYTES
                        )
                    else:
                        self.datagrams_ignored += 1
                    continue

                var cid = self.find(v.sender)
                if cid < 0:
                    if not self.accept:
                        self.datagrams_ignored += 1
                        continue
                    if self.require_cookie:
                        if kind == CHAN_HANDSHAKE_ECHO:
                            if self.kx_enabled:
                                var kx_res = self._server_accept_kx(v, now_ms)
                                if kx_res >= 0:
                                    self.accepted.append(kx_res)
                                    self.last_rx_ms[kx_res] = now_ms
                                    self.datagrams_routed += 1
                                else:
                                    self.datagrams_ignored += 1
                                continue
                            if (
                                v.length < WIRE_HEADER_BYTES + _COOKIE_BYTES
                                or not self.cookie_auth.verify_cookie(
                                    v.sender,
                                    v.data_ptr + WIRE_HEADER_BYTES,
                                    now_ms,
                                )
                            ):
                                self.cookies_rejected += 1
                                self.datagrams_ignored += 1
                                continue
                        else:
                            # Stateless cookie challenge: zero channel slots allocated!
                            self._queue_cookie_reply(v.sender, now_ms)
                            continue
                    cid = self.connect(v.sender)
                    if cid < 0 and self.idle_timeout_ms > 0.0:
                        self._evict_idle_channels(now_ms)
                        self._evict_expired_noise_handshakes(now_ms)
                        cid = self.connect(v.sender)
                    if cid < 0:
                        self.datagrams_ignored += 1
                        continue
                    self.accepted.append(cid)
                    self.last_rx_ms[cid] = now_ms
                    if kind == CHAN_HANDSHAKE_ECHO:
                        self.datagrams_routed += 1
                        continue

                self.last_rx_ms[cid] = now_ms
                if (
                    kind == CHAN_HANDSHAKE_INIT
                    or kind == CHAN_HANDSHAKE_ECHO
                ):
                    self.datagrams_routed += 1
                    continue
                if self.chans[cid].ingest_datagram(v, now_ms):
                    self._clear_pending_cookie(v.sender)
                    if (
                        self.kx_pending
                        and self.kx_established
                        and cid == self.kx_cid
                        and v.sender == self.kx_dst
                    ):
                        self.kx_pending = False
                self.datagrams_routed += 1

        for i in range(self.count):
            if self.alive[i] and self.last_rx_ms[i] < 0.0:
                self.last_rx_ms[i] = now_ms
        self._evict_idle_channels(now_ms)
        self._evict_expired_noise_handshakes(now_ms)
        for i in range(self.count):
            if self.alive[i]:
                self.chans[i].poll(self.transport, now_ms, False, False)
        _ = self.transport.flush_sends()

    def send_reliable(mut self, cid: Int, message: List[UInt8]) -> Bool:
        """Queue a reliable-ordered message of any size (sent on the next `poll()`)."""
        if not self.is_open(cid):
            return False
        return self.chans[cid].send_reliable(message)

    def send_reliable_unordered(mut self, cid: Int, message: List[UInt8]) -> Bool:
        """Queue a reliable-unordered message (delivered immediately without HoL blocking)."""
        if not self.is_open(cid):
            return False
        return self.chans[cid].send_reliable_unordered(message)

    def send_unreliable(mut self, cid: Int, payload: List[UInt8], now_ms: Float64) -> Bool:
        """Send a latest-only datagram now (must fit one packet)."""
        if not self.is_open(cid):
            return False
        var ok = self.chans[cid].send_unreliable_sequenced(payload, self.transport, now_ms)[0]
        _ = self.transport.flush_sends()
        return ok

    def send_unreliable_raw(mut self, cid: Int, payload: List[UInt8], now_ms: Float64) -> Bool:
        """Send an unreliable-raw datagram now (must fit one packet)."""
        if not self.is_open(cid):
            return False
        var ok = self.chans[cid].send_unreliable_raw(payload, self.transport, now_ms)[0]
        _ = self.transport.flush_sends()
        return ok

    def pop_reliable(mut self, cid: Int) -> Tuple[Bool, List[UInt8]]:
        if not self.is_open(cid):
            return (False, List[UInt8]())
        return self.chans[cid].pop_reliable_message()

    def pop_reliable_unordered(mut self, cid: Int) -> Tuple[Bool, List[UInt8]]:
        if not self.is_open(cid):
            return (False, List[UInt8]())
        return self.chans[cid].pop_reliable_unordered_message()

    def pop_unreliable(mut self, cid: Int) -> Tuple[Bool, List[UInt8]]:
        if not self.is_open(cid):
            return (False, List[UInt8]())
        return self.chans[cid].pop_unreliable_message()

    def pop_unreliable_raw(mut self, cid: Int) -> Tuple[Bool, List[UInt8]]:
        if not self.is_open(cid):
            return (False, List[UInt8]())
        return self.chans[cid].pop_unreliable_raw_message()
