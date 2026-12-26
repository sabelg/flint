"""Pure-Mojo session key exchange primitives (`flint.net.kex`).

Implements:
- `sha256` / `Sha256`: FIPS 180-4 SHA-256.
- `hmac_sha256`: RFC 2104 HMAC over SHA-256.
- `hkdf_extract` / `hkdf_expand` / `hkdf_sha256`: RFC 5869 HKDF-SHA256.
- `x25519` / `x25519_public_key`: RFC 7748 Curve25519 Diffie-Hellman (16 x 16-bit limb field
  arithmetic, constant-time Montgomery ladder with conditional swaps).
- `derive_session_keys`: HKDF-SHA256 split of an X25519 shared secret into per-direction
  ChaCha20-Poly1305 `AeadKey`s (client->server, server->client).
- `issue_connect_token` / `verify_connect_token`: HMAC-SHA256 signed connect tokens a backend
  issues so a server admits only authorised clients during the cookie handshake.
"""
from std.collections import List
from std.ffi import external_call
from std.sys.info import CompilationTarget
from flint.net.crypto import (
    AEAD_TAG_BYTES,
    AeadKey,
    SHA256_BYTES,
    Sha256,
    aead_open,
    aead_seal,
    constant_time_eq,
    hmac_sha256,
    sha256,
    sha512,
    zeroize_bytes,
    zeroize_key,
)
from flint.platform.dynlib import dl_close, dl_open, dl_sym
from flint.platform.os import EINTR, last_errno

comptime X25519_KEY_BYTES: Int = 32
comptime CONNECT_TOKEN_BYTES: Int = 72  # 8 magic+protocol, 8 client_id, 8 expire, 8 user, 8 nonce, 32 mac
comptime _CONNECT_TOKEN_BODY: Int = 40
comptime _TOKEN_MAGIC: UInt64 = 0x31544B4354534C46  # "FLSTCKT1"


# ---------------------------------------------------------------------------
# HKDF-SHA256 (RFC 5869)
# ---------------------------------------------------------------------------

def hkdf_extract(salt: List[UInt8], ikm: List[UInt8]) -> List[UInt8]:
    """RFC 5869 HKDF-Extract (empty salt == 32 zero bytes)."""
    if len(salt) == 0:
        return hmac_sha256(List[UInt8](length=32, fill=UInt8(0)), ikm)
    return hmac_sha256(salt, ikm)


def hkdf_expand(prk: List[UInt8], info: List[UInt8], length: Int) -> List[UInt8]:
    """RFC 5869 HKDF-Expand (`length <= 255 * 32`)."""
    var out = List[UInt8](capacity=max(0, length))
    if length <= 0 or length > 255 * 32:
        return out^
    var t = List[UInt8]()
    var counter = 1
    while len(out) < length:
        var msg = List[UInt8](capacity=len(t) + len(info) + 1)
        for i in range(len(t)):
            msg.append(t[i])
        for i in range(len(info)):
            msg.append(info[i])
        msg.append(UInt8(counter))
        t = hmac_sha256(prk, msg)
        for i in range(len(t)):
            if len(out) < length:
                out.append(t[i])
        counter += 1
    return out^


def hkdf_sha256(
    salt: List[UInt8], ikm: List[UInt8], info: List[UInt8], length: Int
) -> List[UInt8]:
    """RFC 5869 HKDF-SHA256 (extract + expand)."""
    return hkdf_expand(hkdf_extract(salt, ikm), info, length)


# ---------------------------------------------------------------------------
# X25519 (RFC 7748) -- 16 x 16-bit signed limbs in Int64 (TweetNaCl layout)
# ---------------------------------------------------------------------------

comptime _Gf = Array[Int64, 16]


@always_inline
def _gf0() -> _Gf:
    return _Gf(fill=Int64(0))


def _car25519(mut o: _Gf):
    for i in range(16):
        o[i] += Int64(1) << 16
        var c = o[i] >> 16
        if i < 15:
            o[i + 1] += c - 1
        else:
            o[0] += 38 * (c - 1)
        o[i] -= c << 16


def _sel25519(mut p: _Gf, mut q: _Gf, b: Int64):
    var c = ~(b - 1)
    for i in range(16):
        var t = c & (p[i] ^ q[i])
        p[i] ^= t
        q[i] ^= t


def _pack25519(n: _Gf) -> List[UInt8]:
    var t = n.copy()
    _car25519(t)
    _car25519(t)
    _car25519(t)
    for _ in range(2):
        var m = _gf0()
        m[0] = t[0] - 0xFFED
        for i in range(1, 15):
            m[i] = t[i] - 0xFFFF - ((m[i - 1] >> 16) & 1)
            m[i - 1] &= 0xFFFF
        m[15] = t[15] - 0x7FFF - ((m[14] >> 16) & 1)
        var b = (m[15] >> 16) & 1
        m[14] &= 0xFFFF
        _sel25519(t, m, 1 - b)
    var out = List[UInt8](capacity=32)
    for i in range(16):
        out.append(UInt8(t[i] & 0xFF))
        out.append(UInt8((t[i] >> 8) & 0xFF))
    return out^


def _unpack25519(n: List[UInt8]) -> _Gf:
    var o = _gf0()
    for i in range(16):
        o[i] = Int64(n[2 * i]) + (Int64(n[2 * i + 1]) << 8)
    o[15] &= 0x7FFF
    return o^


@always_inline
def _fadd(a: _Gf, b: _Gf) -> _Gf:
    var o = _gf0()
    for i in range(16):
        o[i] = a[i] + b[i]
    return o^


@always_inline
def _fsub(a: _Gf, b: _Gf) -> _Gf:
    var o = _gf0()
    for i in range(16):
        o[i] = a[i] - b[i]
    return o^


def _fmul(a: _Gf, b: _Gf) -> _Gf:
    var t = Array[Int64, 31](fill=Int64(0))
    for i in range(16):
        for j in range(16):
            t[i + j] += a[i] * b[j]
    for i in range(15):
        t[i] += 38 * t[i + 16]
    var o = _gf0()
    for i in range(16):
        o[i] = t[i]
    _car25519(o)
    _car25519(o)
    return o^


def _finv(i: _Gf) -> _Gf:
    var c = i.copy()
    var a = 253
    while a >= 0:
        c = _fmul(c, c)
        if a != 2 and a != 4:
            c = _fmul(c, i)
        a -= 1
    return c^


def x25519(scalar: List[UInt8], u_point: List[UInt8]) -> List[UInt8]:
    """RFC 7748 X25519(k, u): 32-byte scalar x 32-byte u-coordinate -> 32-byte u-coordinate.
    Returns 32 zero bytes when either input is not 32 bytes."""
    if len(scalar) != 32 or len(u_point) != 32:
        return List[UInt8](length=32, fill=UInt8(0))
    var z = List[UInt8](capacity=32)
    for i in range(32):
        z.append(scalar[i])
    z[31] = (z[31] & 127) | 64
    z[0] &= 248
    var x = _unpack25519(u_point)
    var a = _gf0()
    var b = x.copy()
    var c = _gf0()
    var d = _gf0()
    a[0] = 1
    d[0] = 1
    var k121665 = _gf0()
    k121665[0] = 0xDB41
    k121665[1] = 1
    var i = 254
    while i >= 0:
        var r = Int64((z[i >> 3] >> UInt8(i & 7)) & 1)
        _sel25519(a, b, r)
        _sel25519(c, d, r)
        var e = _fadd(a, c)
        a = _fsub(a, c)
        c = _fadd(b, d)
        b = _fsub(b, d)
        d = _fmul(e, e)
        var f = _fmul(a, a)
        a = _fmul(c, a)
        c = _fmul(b, e)
        e = _fadd(a, c)
        a = _fsub(a, c)
        b = _fmul(a, a)
        c = _fsub(d, f)
        a = _fmul(c, k121665)
        a = _fadd(a, d)
        c = _fmul(c, a)
        a = _fmul(d, f)
        d = _fmul(b, x)
        b = _fmul(e, e)
        _sel25519(a, b, r)
        _sel25519(c, d, r)
        i -= 1
    var inv_c = _finv(c)
    return _pack25519(_fmul(a, inv_c))


def x25519_public_key(private_key: List[UInt8]) -> List[UInt8]:
    """X25519 public key = X25519(private, 9)."""
    var base = List[UInt8](length=32, fill=UInt8(0))
    base[0] = 9
    return x25519(private_key, base)


def is_all_zero(data: List[UInt8]) -> Bool:
    var acc = UInt8(0)
    for i in range(len(data)):
        acc |= data[i]
    return acc == 0


def fill_secure_random(mut out: List[UInt8], count: Int) -> Bool:
    """Fills `out` with `count` bytes from the OS kernel CSPRNG:
    - Linux: `getrandom(2)` (looping on `EINTR` and short reads)
    - macOS: `arc4random_buf`
    - Windows: `BCryptGenRandom` (`bcrypt.dll`, `BCRYPT_USE_SYSTEM_PREFERRED_RNG`)
    Fails closed: zeroes `out` and returns `False` on any error."""
    out.clear()
    if count == 0:
        return True
    if count < 0:
        return False
    out.resize(count, UInt8(0))
    var base = Int(out.unsafe_ptr())
    comptime if CompilationTarget.is_macos():
        external_call["arc4random_buf", NoneType](base, count)
        _ = len(out)
        return True
    elif CompilationTarget.is_linux():
        var off = 0
        while off < count:
            var got = external_call["getrandom", Int](base + off, count - off, UInt32(0))
            if got > 0:
                off += got
                continue
            if got < 0 and last_errno() == EINTR:
                continue
            for i in range(count):
                out[i] = 0
            out.clear()
            return False
        _ = len(out)
        return True
    else:
        # Windows: dynamically invoke bcrypt.dll!BCryptGenRandom(NULL, buf, len, BCRYPT_USE_SYSTEM_PREFERRED_RNG=2)
        var h_bcrypt = dl_open("bcrypt.dll")
        if h_bcrypt == 0:
            out.clear()
            return False
        var fn_addr = dl_sym(h_bcrypt, "BCryptGenRandom")
        var ok = False
        if fn_addr != 0:
            comptime _BCryptGenRandomFn = def(Int, Int, UInt32, UInt32) thin abi("C") -> Int32
            var call_fn = Pointer[_BCryptGenRandomFn, MutAnyOrigin](unsafe_from_address=fn_addr)
            var status = call_fn[unsafe_offset=0](0, base, UInt32(count), UInt32(2))
            ok = status == Int32(0)
        _ = dl_close(h_bcrypt)
        if not ok:
            for i in range(count):
                out[i] = 0
            out.clear()
            return False
        _ = len(out)
        return True


def secure_random_bytes(count: Int) raises -> List[UInt8]:
    """`count` bytes from the kernel CSPRNG (`getrandom(2)`). Loops on `EINTR` and short reads;
    fails closed by raising an error rather than falling back to weak entropy."""
    var out = List[UInt8]()
    if not fill_secure_random(out, count):
        raise Error("secure_random_bytes: getrandom(2) failed")
    return out^


def x25519_generate_private() raises -> List[UInt8]:
    """Fresh random 32-byte X25519 private key (clamped by `x25519`). Fails closed on CSPRNG error."""
    return secure_random_bytes(32)


def _aead_key_from_slice(data: List[UInt8], off: Int) -> AeadKey:
    var tmp = List[UInt8](capacity=32)
    for i in range(32):
        tmp.append(data[off + i])
    return AeadKey.from_bytes(tmp)


def derive_session_keys(
    shared_secret: List[UInt8],
    client_public: List[UInt8],
    server_public: List[UInt8],
    session_nonce: List[UInt8] = List[UInt8](),
) -> Tuple[AeadKey, AeadKey]:
    """HKDF-SHA256(salt = client_pub || server_pub || session_nonce, ikm = shared) -> (c2s, s2c)."""
    var salt = List[UInt8](
        capacity=len(client_public) + len(server_public) + len(session_nonce)
    )
    for i in range(len(client_public)):
        salt.append(client_public[i])
    for i in range(len(server_public)):
        salt.append(server_public[i])
    for i in range(len(session_nonce)):
        salt.append(session_nonce[i])
    var info_s = String("flint.net.v5 session keys")
    var info = List[UInt8](capacity=info_s.byte_length())
    for i in range(info_s.byte_length()):
        info.append(info_s.as_bytes()[i])
    var okm = hkdf_sha256(salt, shared_secret, info, 64)
    return (_aead_key_from_slice(okm, 0), _aead_key_from_slice(okm, 32))


# ---------------------------------------------------------------------------
# HMAC-signed connect tokens
# ---------------------------------------------------------------------------

@always_inline
def _put_u64_le(mut buf: List[UInt8], v: UInt64):
    for i in range(8):
        buf.append(UInt8((v >> UInt64(8 * i)) & 0xFF))


@always_inline
def _get_u64_le(buf: List[UInt8], off: Int) -> UInt64:
    var v = UInt64(0)
    for i in range(8):
        v |= UInt64(buf[off + i]) << UInt64(8 * i)
    return v


@fieldwise_init
struct ConnectTokenInfo(Copyable, ImplicitlyCopyable, Movable):
    """Decoded fields of a verified connect token."""
    var valid: Bool
    var protocol_id: UInt32
    var client_id: UInt64
    var expire_ms: UInt64
    var user_data: UInt64
    var nonce: UInt64


def issue_connect_token(
    token_key: List[UInt8],
    protocol_id: UInt32,
    client_id: UInt64,
    expire_ms: UInt64,
    user_data: UInt64 = 0,
    nonce: UInt64 = 0,
    server_public: List[UInt8] = List[UInt8](),
) -> List[UInt8]:
    """Backend side: a `CONNECT_TOKEN_BYTES` token = body || HMAC-SHA256(token_key, body [|| server_pub])."""
    var body = List[UInt8](capacity=CONNECT_TOKEN_BYTES)
    _put_u64_le(body, (_TOKEN_MAGIC & 0xFFFFFFFF) | (UInt64(protocol_id) << 32))
    _put_u64_le(body, client_id)
    _put_u64_le(body, expire_ms)
    _put_u64_le(body, user_data)
    _put_u64_le(body, nonce)
    var mac_input = body.copy()
    for i in range(len(server_public)):
        mac_input.append(server_public[i])
    var mac = hmac_sha256(token_key, mac_input)
    for i in range(len(mac)):
        body.append(mac[i])
    return body^


def verify_connect_token(
    token_key: List[UInt8],
    token: List[UInt8],
    protocol_id: UInt32,
    now_ms: Float64,
    server_public: List[UInt8] = List[UInt8](),
) -> ConnectTokenInfo:
    """Server side: checks length, MAC (constant time, optionally bound to `server_public`),
    protocol id and expiry (`now_ms < expire_ms`)."""
    var bad = ConnectTokenInfo(False, 0, 0, 0, 0, 0)
    if len(token) != CONNECT_TOKEN_BYTES:
        return bad
    var body = List[UInt8](capacity=_CONNECT_TOKEN_BODY + len(server_public))
    var mac = List[UInt8](capacity=32)
    for i in range(_CONNECT_TOKEN_BODY):
        body.append(token[i])
    for i in range(_CONNECT_TOKEN_BODY, CONNECT_TOKEN_BYTES):
        mac.append(token[i])
    for i in range(len(server_public)):
        body.append(server_public[i])
    if not constant_time_eq(hmac_sha256(token_key, body), mac):
        return bad
    var w0 = _get_u64_le(body, 0)
    if (w0 & 0xFFFFFFFF) != (_TOKEN_MAGIC & 0xFFFFFFFF):
        return bad
    var proto = UInt32(w0 >> 32)
    if proto != protocol_id:
        return bad
    var expire = _get_u64_le(body, 16)
    if not (now_ms >= 0.0) or now_ms >= Float64(expire):
        return bad
    return ConnectTokenInfo(
        True,
        proto,
        _get_u64_le(body, 8),
        expire,
        _get_u64_le(body, 24),
        _get_u64_le(body, 32),
    )


# ---------------------------------------------------------------------------
# AEAD-Encrypted Connect Tokens (zero cleartext metadata on the wire!)
# ---------------------------------------------------------------------------

comptime ENCRYPTED_CONNECT_TOKEN_BYTES: Int = 68  # magic(4) + nonce(8) + ciphertext(40) + tag(16)
comptime _ENC_TOKEN_MAGIC: UInt32 = 0x324B5445  # "ETK2"


def issue_encrypted_connect_token(
    token_key: List[UInt8],
    protocol_id: UInt32,
    client_id: UInt64,
    expire_ms: UInt64,
    user_data: UInt64 = 0,
    nonce: UInt64 = 0,
    server_public: List[UInt8] = List[UInt8](),
) -> List[UInt8]:
    """Backend side: AEAD-encrypts all connect-token metadata (`client_id`, `expire_ms`, `user_data`, `nonce`)
    under ChaCha20-Poly1305 keyed via HKDF-SHA256(token_key), binding `(protocol_id, server_public)` as AAD."""
    var info_s = String("flint.net.v6 encrypted connect token")
    var info = List[UInt8](capacity=info_s.byte_length())
    for i in range(info_s.byte_length()):
        info.append(info_s.as_bytes()[i])
    var aead_k = AeadKey.from_bytes(hkdf_sha256(List[UInt8](), token_key, info, 32))

    var wire_nonce = nonce
    if wire_nonce == 0:
        var rnd = List[UInt8]()
        if fill_secure_random(rnd, 8):
            wire_nonce = _get_u64_le(rnd, 0)
        if wire_nonce == 0:
            wire_nonce = UInt64(1)

    var pt = List[UInt8](capacity=_CONNECT_TOKEN_BODY)
    _put_u64_le(pt, (_TOKEN_MAGIC & 0xFFFFFFFF) | (UInt64(protocol_id) << 32))
    _put_u64_le(pt, client_id)
    _put_u64_le(pt, expire_ms)
    _put_u64_le(pt, user_data)
    _put_u64_le(pt, wire_nonce)

    var aad = List[UInt8](capacity=16 + len(server_public))
    aad.append(UInt8(_ENC_TOKEN_MAGIC & 0xFF))
    aad.append(UInt8((_ENC_TOKEN_MAGIC >> 8) & 0xFF))
    aad.append(UInt8((_ENC_TOKEN_MAGIC >> 16) & 0xFF))
    aad.append(UInt8((_ENC_TOKEN_MAGIC >> 24) & 0xFF))
    aad.append(UInt8(protocol_id & 0xFF))
    aad.append(UInt8((protocol_id >> 8) & 0xFF))
    aad.append(UInt8((protocol_id >> 16) & 0xFF))
    aad.append(UInt8((protocol_id >> 24) & 0xFF))
    _put_u64_le(aad, wire_nonce)
    for i in range(len(server_public)):
        aad.append(server_public[i])

    var out = List[UInt8](capacity=ENCRYPTED_CONNECT_TOKEN_BYTES)
    out.append(UInt8(_ENC_TOKEN_MAGIC & 0xFF))
    out.append(UInt8((_ENC_TOKEN_MAGIC >> 8) & 0xFF))
    out.append(UInt8((_ENC_TOKEN_MAGIC >> 16) & 0xFF))
    out.append(UInt8((_ENC_TOKEN_MAGIC >> 24) & 0xFF))
    _put_u64_le(out, wire_nonce)
    aead_seal(aead_k, wire_nonce, aad, pt, out, salt=protocol_id)
    zeroize_key(aead_k)
    return out^


def verify_encrypted_connect_token(
    token_key: List[UInt8],
    token: List[UInt8],
    protocol_id: UInt32,
    now_ms: Float64,
    server_public: List[UInt8] = List[UInt8](),
) -> ConnectTokenInfo:
    """Server side: AEAD-decrypts and verifies an encrypted connect token (returns `valid=False` on any tamper)."""
    var bad = ConnectTokenInfo(False, 0, 0, 0, 0, 0)
    if len(token) != ENCRYPTED_CONNECT_TOKEN_BYTES:
        return bad
    var magic = (
        UInt32(token[0])
        | (UInt32(token[1]) << 8)
        | (UInt32(token[2]) << 16)
        | (UInt32(token[3]) << 24)
    )
    if magic != _ENC_TOKEN_MAGIC:
        return bad
    var wire_nonce = _get_u64_le(token, 4)

    var info_s = String("flint.net.v6 encrypted connect token")
    var info = List[UInt8](capacity=info_s.byte_length())
    for i in range(info_s.byte_length()):
        info.append(info_s.as_bytes()[i])
    var aead_k = AeadKey.from_bytes(hkdf_sha256(List[UInt8](), token_key, info, 32))

    var aad = List[UInt8](capacity=16 + len(server_public))
    for i in range(4):
        aad.append(token[i])
    aad.append(UInt8(protocol_id & 0xFF))
    aad.append(UInt8((protocol_id >> 8) & 0xFF))
    aad.append(UInt8((protocol_id >> 16) & 0xFF))
    aad.append(UInt8((protocol_id >> 24) & 0xFF))
    _put_u64_le(aad, wire_nonce)
    for i in range(len(server_public)):
        aad.append(server_public[i])

    var ct_and_tag = List[UInt8](capacity=_CONNECT_TOKEN_BODY + AEAD_TAG_BYTES)
    for i in range(12, ENCRYPTED_CONNECT_TOKEN_BYTES):
        ct_and_tag.append(token[i])

    var pt = List[UInt8](capacity=_CONNECT_TOKEN_BODY)
    var ok = aead_open(aead_k, wire_nonce, aad, ct_and_tag, pt, salt=protocol_id)
    zeroize_key(aead_k)
    if not ok or len(pt) != _CONNECT_TOKEN_BODY:
        return bad

    var w0 = _get_u64_le(pt, 0)
    if (w0 & 0xFFFFFFFF) != (_TOKEN_MAGIC & 0xFFFFFFFF):
        return bad
    var proto = UInt32(w0 >> 32)
    if proto != protocol_id:
        return bad
    var expire = _get_u64_le(pt, 16)
    if not (now_ms >= 0.0) or now_ms >= Float64(expire):
        return bad
    return ConnectTokenInfo(
        True,
        proto,
        _get_u64_le(pt, 8),
        expire,
        _get_u64_le(pt, 24),
        _get_u64_le(pt, 32),
    )


# ---------------------------------------------------------------------------
# Forward-Secure Session Key Ratchet (`rekey_aead_key`)
# ---------------------------------------------------------------------------


def rekey_aead_key(key: AeadKey, epoch: UInt64) -> AeadKey:
    """One-way HKDF-SHA256 session key ratchet for automatic periodic session rekeying."""
    var ikm = key.to_bytes()
    var salt = List[UInt8](capacity=8)
    _put_u64_le(salt, epoch)
    var info_s = String("flint.net.v6 session rekey")
    var info = List[UInt8](capacity=info_s.byte_length())
    for i in range(info_s.byte_length()):
        info.append(info_s.as_bytes()[i])
    var next_bytes = hkdf_sha256(salt, ikm, info, 32)
    zeroize_bytes(ikm)
    return AeadKey.from_bytes(next_bytes)


# ---------------------------------------------------------------------------
# Pure-Mojo RFC 8032 Ed25519 Identity Signing (reusing `_Gf` + `sha512`)
# ---------------------------------------------------------------------------

comptime ED25519_SEED_BYTES: Int = 32
comptime ED25519_PUBLIC_BYTES: Int = 32
comptime ED25519_SIGNATURE_BYTES: Int = 64


struct _EdPoint(Copyable, Movable):
    """Extended twisted Edwards coordinates `(X, Y, Z, T)` on `-x^2 + y^2 = 1 + d*x^2*y^2`."""
    var x: _Gf
    var y: _Gf
    var z: _Gf
    var t: _Gf

    def __init__(out self):
        self.x = _gf0()
        self.y = _gf0()
        self.z = _gf0()
        self.t = _gf0()
        self.y[0] = 1
        self.z[0] = 1

    def __init__(out self, *, copy: Self):
        self.x = copy.x.copy()
        self.y = copy.y.copy()
        self.z = copy.z.copy()
        self.t = copy.t.copy()


def _ed_const_d() -> _Gf:
    var g = _gf0()
    g[0] = 0x78A3; g[1] = 0x1359; g[2] = 0x4DCA; g[3] = 0x75EB
    g[4] = 0xD8AB; g[5] = 0x4141; g[6] = 0x0A4D; g[7] = 0x0070
    g[8] = 0xE898; g[9] = 0x7779; g[10] = 0x4079; g[11] = 0x8CC7
    g[12] = 0xFE73; g[13] = 0x2B6F; g[14] = 0x6CEE; g[15] = 0x5203
    return g^


def _ed_const_d2() -> _Gf:
    var g = _gf0()
    g[0] = 0xF159; g[1] = 0x26B2; g[2] = 0x9B94; g[3] = 0xEBD6
    g[4] = 0xB156; g[5] = 0x8283; g[6] = 0x149A; g[7] = 0x00E0
    g[8] = 0xD130; g[9] = 0xEEF3; g[10] = 0x80F2; g[11] = 0x198E
    g[12] = 0xFCE7; g[13] = 0x56DF; g[14] = 0xD9DC; g[15] = 0x2406
    return g^


def _ed_const_i() -> _Gf:
    var g = _gf0()
    g[0] = 0xA0B0; g[1] = 0x4A0E; g[2] = 0x1B27; g[3] = 0xC4EE
    g[4] = 0xE478; g[5] = 0xAD2F; g[6] = 0x1806; g[7] = 0x2F43
    g[8] = 0xD7A7; g[9] = 0x3DFB; g[10] = 0x0099; g[11] = 0x2B4D
    g[12] = 0xDF0B; g[13] = 0x4FC1; g[14] = 0x2480; g[15] = 0x2B83
    return g^


def _ed_basepoint() -> _EdPoint:
    var p = _EdPoint()
    p.x[0] = 0xD51A; p.x[1] = 0x8F25; p.x[2] = 0x2D60; p.x[3] = 0xC956
    p.x[4] = 0xA7B2; p.x[5] = 0x9525; p.x[6] = 0xC760; p.x[7] = 0x692C
    p.x[8] = 0xDC5C; p.x[9] = 0xFDD6; p.x[10] = 0xE231; p.x[11] = 0xC0A4
    p.x[12] = 0x53FE; p.x[13] = 0xCD6E; p.x[14] = 0x36D3; p.x[15] = 0x2169
    p.y[0] = 0x6658
    for i in range(1, 16):
        p.y[i] = 0x6666
    p.z = _gf0()
    p.z[0] = 1
    p.t = _fmul(p.x, p.y)
    return p^


def _ed_cswap(mut p: _EdPoint, mut q: _EdPoint, b: Int64):
    _sel25519(p.x, q.x, b)
    _sel25519(p.y, q.y, b)
    _sel25519(p.z, q.z, b)
    _sel25519(p.t, q.t, b)


def _ed_add(mut p: _EdPoint, q: _EdPoint):
    var a = _fsub(p.y, p.x)
    var t = _fsub(q.y, q.x)
    a = _fmul(a, t)
    var b = _fadd(p.x, p.y)
    t = _fadd(q.x, q.y)
    b = _fmul(b, t)
    var c = _fmul(p.t, q.t)
    c = _fmul(c, _ed_const_d2())
    var d = _fmul(p.z, q.z)
    d = _fadd(d, d)
    var e = _fsub(b, a)
    var f = _fsub(d, c)
    var g = _fadd(d, c)
    var h = _fadd(b, a)
    p.x = _fmul(e, f)
    p.y = _fmul(h, g)
    p.t = _fmul(e, h)
    p.z = _fmul(f, g)


def _ed_scalarmult(q_in: _EdPoint, s: List[UInt8]) -> _EdPoint:
    var p = _EdPoint()
    var q = q_in.copy()
    var i = 255
    while i >= 0:
        var b = Int64((s[i >> 3] >> UInt8(i & 7)) & 1)
        _ed_cswap(p, q, b)
        _ed_add(q, p)
        var p_dup = p.copy()
        _ed_add(p, p_dup)
        _ed_cswap(p, q, b)
        i -= 1
    return p^


def _ed_scalarbase(s: List[UInt8]) -> _EdPoint:
    return _ed_scalarmult(_ed_basepoint(), s)


def _ed_par25519(a: _Gf) -> UInt8:
    var d = _pack25519(a)
    return d[0] & 1


def _ed_pack_point(p: _EdPoint) -> List[UInt8]:
    var zi = _finv(p.z)
    var tx = _fmul(p.x, zi)
    var ty = _fmul(p.y, zi)
    var r = _pack25519(ty)
    r[31] ^= _ed_par25519(tx) << 7
    return r^


def _ed_pow2523(i: _Gf) -> _Gf:
    var c = i.copy()
    var a = 250
    while a >= 0:
        c = _fmul(c, c)
        if a != 1:
            c = _fmul(c, i)
        a -= 1
    return c^


def _ed_neq25519(a: _Gf, b: _Gf) -> Bool:
    var c = _pack25519(a)
    var d = _pack25519(b)
    return not constant_time_eq(c, d)


def _ed_unpack_neg(r: List[UInt8]) -> Tuple[Bool, _EdPoint]:
    var p = _EdPoint()
    var gf1 = _gf0()
    gf1[0] = 1
    p.y = _unpack25519(r)
    p.z = gf1.copy()
    var num = _fmul(p.y, p.y)
    var den = _fmul(num, _ed_const_d())
    num = _fsub(num, p.z)
    den = _fadd(p.z, den)
    var den2 = _fmul(den, den)
    var den4 = _fmul(den2, den2)
    var chk = _fmul(den4, den2)
    chk = _fmul(chk, den)
    var t = _fmul(chk, num)
    t = _ed_pow2523(t)
    p.x = _fmul(t, _fmul(num, _fmul(den2, den)))

    chk = _fmul(_fmul(p.x, p.x), den)
    if _ed_neq25519(chk, num):
        p.x = _fmul(p.x, _ed_const_i())
    chk = _fmul(_fmul(p.x, p.x), den)
    if _ed_neq25519(chk, num):
        return (False, p^)
    if _ed_par25519(p.x) == ((r[31] >> 7) & 1):
        p.x = _fsub(_gf0(), p.x)
    p.t = _fmul(p.x, p.y)
    return (True, p^)


def _ed_mod_l(mut x: Array[Int64, 64]) -> List[UInt8]:
    var L: Array[Int64, 32] = [
        0xED, 0xD3, 0xF5, 0x5C, 0x1A, 0x63, 0x12, 0x58,
        0xD6, 0x9C, 0xF7, 0xA2, 0xDE, 0xF9, 0xDE, 0x14,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10,
    ]
    var i = 63
    while i >= 32:
        var carry = Int64(0)
        var j = i - 32
        var k = i - 12
        while j < k:
            x[j] += carry - Int64(16) * x[i] * L[j - (i - 32)]
            carry = (x[j] + 128) >> 8
            x[j] -= carry << 8
            j += 1
        x[j] += carry
        x[i] = 0
        i -= 1
    var carry = Int64(0)
    for j in range(32):
        x[j] += carry - (x[31] >> 4) * L[j]
        carry = x[j] >> 8
        x[j] &= 255
    for j in range(32):
        x[j] -= carry * L[j]
    var r = List[UInt8](length=32, fill=UInt8(0))
    for j in range(32):
        if j < 31:
            x[j + 1] += x[j] >> 8
        r[j] = UInt8(x[j] & 255)
    return r^


def _ed_reduce64(hash64: List[UInt8]) -> List[UInt8]:
    var x = Array[Int64, 64](fill=Int64(0))
    for i in range(64):
        x[i] = Int64(hash64[i])
    return _ed_mod_l(x)


def _ed_s_lt_l(s: List[UInt8]) -> Bool:
    var L: Array[UInt8, 32] = [
        0xED, 0xD3, 0xF5, 0x5C, 0x1A, 0x63, 0x12, 0x58,
        0xD6, 0x9C, 0xF7, 0xA2, 0xDE, 0xF9, 0xDE, 0x14,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10,
    ]
    var i = 31
    while i >= 0:
        if s[i] < L[i]:
            return True
        if s[i] > L[i]:
            return False
        i -= 1
    return False


def ed25519_public_key(seed: List[UInt8]) -> List[UInt8]:
    """RFC 8032 Ed25519 public key (32 bytes) derived from a 32-byte private seed."""
    if len(seed) != ED25519_SEED_BYTES:
        return List[UInt8](length=32, fill=UInt8(0))
    var d = sha512(seed)
    d[0] &= 248
    d[31] = (d[31] & 127) | 64
    var scalar = List[UInt8](capacity=32)
    for i in range(32):
        scalar.append(d[i])
    var pt = _ed_scalarbase(scalar)
    return _ed_pack_point(pt)


def ed25519_sign(seed: List[UInt8], message: List[UInt8]) -> List[UInt8]:
    """RFC 8032 Ed25519 detached signature (64 bytes `R || S`) over `message`."""
    if len(seed) != ED25519_SEED_BYTES:
        return List[UInt8]()
    var d = sha512(seed)
    d[0] &= 248
    d[31] = (d[31] & 127) | 64
    var a_scalar = List[UInt8](capacity=32)
    for i in range(32):
        a_scalar.append(d[i])
    var pub = _ed_pack_point(_ed_scalarbase(a_scalar))

    # r = SHA-512(prefix || message) mod L
    var r_in = List[UInt8](capacity=32 + len(message))
    for i in range(32, 64):
        r_in.append(d[i])
    for i in range(len(message)):
        r_in.append(message[i])
    var r_scalar = _ed_reduce64(sha512(r_in))
    var r_enc = _ed_pack_point(_ed_scalarbase(r_scalar))

    # h = SHA-512(R || A || message) mod L
    var h_in = List[UInt8](capacity=64 + len(message))
    for i in range(32):
        h_in.append(r_enc[i])
    for i in range(32):
        h_in.append(pub[i])
    for i in range(len(message)):
        h_in.append(message[i])
    var h_scalar = _ed_reduce64(sha512(h_in))

    # S = (r + h * a) mod L
    var x = Array[Int64, 64](fill=Int64(0))
    for i in range(32):
        x[i] = Int64(r_scalar[i])
    for i in range(32):
        for j in range(32):
            x[i + j] += Int64(h_scalar[i]) * Int64(a_scalar[j])
    var s_enc = _ed_mod_l(x)

    var sig = List[UInt8](capacity=ED25519_SIGNATURE_BYTES)
    for i in range(32):
        sig.append(r_enc[i])
    for i in range(32):
        sig.append(s_enc[i])
    return sig^


def ed25519_verify(
    public_key: List[UInt8], message: List[UInt8], signature: List[UInt8]
) -> Bool:
    """RFC 8032 Ed25519 signature verification (rejects non-canonical `S >= L` and forged signatures)."""
    if (
        len(public_key) != ED25519_PUBLIC_BYTES
        or len(signature) != ED25519_SIGNATURE_BYTES
    ):
        return False
    var s_bytes = List[UInt8](capacity=32)
    for i in range(32, 64):
        s_bytes.append(signature[i])
    if not _ed_s_lt_l(s_bytes):
        return False

    var unpacked = _ed_unpack_neg(public_key)
    if not unpacked[0]:
        return False
    var neg_a = unpacked[1].copy()

    var h_in = List[UInt8](capacity=64 + len(message))
    for i in range(32):
        h_in.append(signature[i])
    for i in range(32):
        h_in.append(public_key[i])
    for i in range(len(message)):
        h_in.append(message[i])
    var h_scalar = _ed_reduce64(sha512(h_in))

    # Compute R' = [S]B + [h](-A) = [S]B - [h]A and check R' == R
    var sb = _ed_scalarbase(s_bytes)
    var ha = _ed_scalarmult(neg_a, h_scalar)
    _ed_add(sb, ha)
    var r_check = _ed_pack_point(sb)
    var r_orig = List[UInt8](capacity=32)
    for i in range(32):
        r_orig.append(signature[i])
    return constant_time_eq(r_check, r_orig)


# ---------------------------------------------------------------------------
# Noise_XX & Noise_IK Ephemeral Perfect Forward Secrecy (PFS) Handshake
# ---------------------------------------------------------------------------

comptime NOISE_PATTERN_XX: Int = 0
comptime NOISE_PATTERN_IK: Int = 1


def derive_authenticated_peer_id(auth_public_key: List[UInt8]) -> UInt64:
    """Derives a non-zero deterministic 64-bit peer identity strictly from an authenticated
    peer Ed25519 (or verified Noise static X25519) public key (`#094`). Never trusts self-asserted IDs."""
    if len(auth_public_key) == 0 or is_all_zero(auth_public_key):
        return UInt64(0)
    var tag = String("flint.net.v11.peer_id:")
    var buf = List[UInt8](capacity=tag.byte_length() + len(auth_public_key))
    for i in range(tag.byte_length()):
        buf.append(tag.as_bytes()[i])
    for i in range(len(auth_public_key)):
        buf.append(auth_public_key[i])
    var digest = sha256(buf)
    var id = _get_u64_le(digest, 0)
    return id if id != UInt64(0) else UInt64(1)


struct NoiseHandshakeState(Movable):
    """Pure-Mojo Noise_XX / Noise_IK ephemeral-over-static X25519 + mutual Ed25519 + ChaCha20-Poly1305
    handshake providing Perfect Forward Secrecy and fail-closed mutual identity verification (`#094`)."""
    var pattern: Int
    var is_initiator: Bool
    var step: Int
    var complete: Bool
    var ck: List[UInt8]
    var h: List[UInt8]
    var k: AeadKey
    var has_k: Bool
    var nonce: UInt64

    var s_priv: List[UInt8]
    var s_pub: List[UInt8]
    var e_priv: List[UInt8]
    var e_pub: List[UInt8]
    var rs_pub: List[UInt8]
    var re_pub: List[UInt8]

    # Mutual Ed25519 long-term identity keys authenticating Noise_XX / Noise_IK transcripts
    var ed_seed: List[UInt8]
    var ed_pub: List[UInt8]
    var remote_ed_pub: List[UInt8]
    var peer_ed_pub: List[UInt8]
    var remote_ed_verified: Bool
    var require_remote_ed_sig: Bool
    var invalid_config: Bool

    def __init__(
        out self,
        pattern: Int,
        is_initiator: Bool,
        static_priv: List[UInt8],
        remote_static_pub: List[UInt8] = List[UInt8](),
        ed25519_seed: List[UInt8] = List[UInt8](),
        expected_remote_ed_pub: List[UInt8] = List[UInt8](),
        require_remote_ed_sig: Bool = False,
    ):
        self.pattern = pattern
        self.is_initiator = is_initiator
        self.step = 0
        self.complete = False
        self.invalid_config = False
        var proto = (
            String("Noise_XX_25519_ChaChaPoly_SHA256")
            if pattern == NOISE_PATTERN_XX
            else String("Noise_IK_25519_ChaChaPoly_SHA256")
        )
        var pb = List[UInt8](capacity=proto.byte_length())
        for i in range(proto.byte_length()):
            pb.append(proto.as_bytes()[i])
        self.h = sha256(pb)
        self.ck = self.h.copy()
        self.k = AeadKey()
        self.has_k = False
        self.nonce = 0

        if len(static_priv) != 32 or is_all_zero(static_priv):
            self.invalid_config = True
        if len(ed25519_seed) > 0 and (
            len(ed25519_seed) != ED25519_SEED_BYTES or is_all_zero(ed25519_seed)
        ):
            self.invalid_config = True
        if len(expected_remote_ed_pub) > 0 and (
            len(expected_remote_ed_pub) != ED25519_PUBLIC_BYTES
            or is_all_zero(expected_remote_ed_pub)
        ):
            self.invalid_config = True

        self.s_priv = static_priv.copy()
        self.s_pub = x25519_public_key(static_priv) if len(static_priv) == 32 else List[UInt8]()
        self.e_priv = List[UInt8]()
        self.e_pub = List[UInt8]()
        self.rs_pub = remote_static_pub.copy()
        self.re_pub = List[UInt8]()
        self.ed_seed = ed25519_seed.copy()
        self.ed_pub = (
            ed25519_public_key(ed25519_seed)
            if len(ed25519_seed) == ED25519_SEED_BYTES and not is_all_zero(ed25519_seed)
            else List[UInt8]()
        )
        self.remote_ed_pub = expected_remote_ed_pub.copy()
        self.peer_ed_pub = List[UInt8]()
        self.remote_ed_verified = False
        self.require_remote_ed_sig = (
            require_remote_ed_sig or len(expected_remote_ed_pub) == ED25519_PUBLIC_BYTES
        )

        # Noise_IK pre-message: <- s
        if pattern == NOISE_PATTERN_IK:
            if is_initiator and len(self.rs_pub) == 32:
                var rs = self.rs_pub.copy()
                self._mix_hash(rs)
            elif not is_initiator and len(self.s_pub) == 32:
                var sp = self.s_pub.copy()
                self._mix_hash(sp)

    def authenticated_peer_id(self) -> UInt64:
        """Returns the authenticated 64-bit peer ID bound to the verified peer Ed25519 key
        (or verified Noise static X25519 key when Ed25519 is not used)."""
        if self.remote_ed_verified and len(self.peer_ed_pub) == ED25519_PUBLIC_BYTES:
            return derive_authenticated_peer_id(self.peer_ed_pub)
        if len(self.rs_pub) == X25519_KEY_BYTES and not is_all_zero(self.rs_pub):
            return derive_authenticated_peer_id(self.rs_pub)
        return UInt64(0)

    def _wrap_ed25519_body(self, payload: List[UInt8]) -> List[UInt8]:
        """Signs the current Noise transcript hash `self.h` with `self.ed_seed` when configured:
        `[1 | ed_pub(32) | ed_sig(64) | payload]` or `[0 | payload]`."""
        var body = List[UInt8]()
        if len(self.ed_seed) == ED25519_SEED_BYTES and len(self.ed_pub) == ED25519_PUBLIC_BYTES:
            var sig = ed25519_sign(self.ed_seed, self.h)
            body.append(UInt8(1))
            for i in range(ED25519_PUBLIC_BYTES):
                body.append(self.ed_pub[i])
            for i in range(len(sig)):
                body.append(sig[i])
        else:
            body.append(UInt8(0))
        for i in range(len(payload)):
            body.append(payload[i])
        return body^

    def _unwrap_ed25519_body(
        mut self, h_before: List[UInt8], body: List[UInt8]
    ) -> Tuple[Bool, List[UInt8]]:
        """Fail-closed Ed25519 transcript verification. Rejects unsigned messages when
        `require_remote_ed_sig` or `remote_ed_pub` is set, and rejects mismatched or forged signatures."""
        if len(body) < 1:
            return (False, List[UInt8]())
        var flag = body[0]
        var payload_off = 1
        if flag == UInt8(1):
            if len(body) < 1 + ED25519_PUBLIC_BYTES + ED25519_SIGNATURE_BYTES:
                return (False, List[UInt8]())
            var pub = List[UInt8](capacity=ED25519_PUBLIC_BYTES)
            for i in range(ED25519_PUBLIC_BYTES):
                pub.append(body[1 + i])
            if is_all_zero(pub):
                return (False, List[UInt8]())
            var sig = List[UInt8](capacity=ED25519_SIGNATURE_BYTES)
            for i in range(ED25519_SIGNATURE_BYTES):
                sig.append(body[1 + ED25519_PUBLIC_BYTES + i])
            if len(self.remote_ed_pub) == ED25519_PUBLIC_BYTES:
                if not constant_time_eq(pub, self.remote_ed_pub):
                    return (False, List[UInt8]())
            if not ed25519_verify(pub, h_before, sig):
                return (False, List[UInt8]())
            self.peer_ed_pub = pub^
            self.remote_ed_verified = True
            payload_off = 1 + ED25519_PUBLIC_BYTES + ED25519_SIGNATURE_BYTES
        elif flag == UInt8(0):
            if self.require_remote_ed_sig or len(self.remote_ed_pub) == ED25519_PUBLIC_BYTES:
                return (False, List[UInt8]())
        else:
            return (False, List[UInt8]())
        var user_p = List[UInt8](capacity=len(body) - payload_off)
        for i in range(payload_off, len(body)):
            user_p.append(body[i])
        return (True, user_p^)

    def _mix_hash(mut self, data: List[UInt8]):
        var buf = List[UInt8](capacity=len(self.h) + len(data))
        for i in range(len(self.h)):
            buf.append(self.h[i])
        for i in range(len(data)):
            buf.append(data[i])
        self.h = sha256(buf)

    def _mix_key(mut self, dh_out: List[UInt8]):
        var okm = hkdf_sha256(self.ck, dh_out, List[UInt8](), 64)
        self.ck = List[UInt8](capacity=32)
        var kbytes = List[UInt8](capacity=32)
        for i in range(32):
            self.ck.append(okm[i])
            kbytes.append(okm[32 + i])
        self.k = AeadKey.from_bytes(kbytes)
        self.has_k = True
        self.nonce = 0
        zeroize_bytes(kbytes)

    def _encrypt_and_hash(mut self, pt: List[UInt8]) -> List[UInt8]:
        if not self.has_k:
            self._mix_hash(pt)
            return pt.copy()
        var out = List[UInt8](capacity=len(pt) + AEAD_TAG_BYTES)
        aead_seal(self.k, self.nonce, self.h, pt, out)
        self.nonce += 1
        self._mix_hash(out)
        return out^

    def _decrypt_and_hash(mut self, ct: List[UInt8]) -> Tuple[Bool, List[UInt8]]:
        if not self.has_k:
            self._mix_hash(ct)
            return (True, ct.copy())
        var pt = List[UInt8](capacity=max(0, len(ct) - AEAD_TAG_BYTES))
        var ok = aead_open(self.k, self.nonce, self.h, ct, pt)
        if not ok:
            return (False, List[UInt8]())
        self.nonce += 1
        self._mix_hash(ct)
        return (True, pt^)

    def _ensure_ephemeral(mut self) -> Bool:
        if len(self.e_priv) == 32:
            return True
        if not fill_secure_random(self.e_priv, 32):
            return False
        self.e_pub = x25519_public_key(self.e_priv)
        return not is_all_zero(self.e_pub)

    def write_message(mut self, payload: List[UInt8] = List[UInt8]()) -> Tuple[Bool, List[UInt8]]:
        """Generates the next Noise_XX or Noise_IK handshake message."""
        var out = List[UInt8]()
        if self.invalid_config:
            return (False, out^)
        if self.pattern == NOISE_PATTERN_XX:
            if self.step == 0 and self.is_initiator:
                # -> e
                if not self._ensure_ephemeral():
                    return (False, out^)
                for i in range(32):
                    out.append(self.e_pub[i])
                self._mix_hash(self.e_pub.copy())
                var enc_p = self._encrypt_and_hash(payload)
                for i in range(len(enc_p)):
                    out.append(enc_p[i])
                self.step = 1
                return (True, out^)
            if self.step == 1 and not self.is_initiator:
                # <- e, ee, s, es (+ optional Ed25519 signature over transcript)
                if not self._ensure_ephemeral() or len(self.re_pub) != 32:
                    return (False, out^)
                for i in range(32):
                    out.append(self.e_pub[i])
                self._mix_hash(self.e_pub.copy())
                var ee = x25519(self.e_priv, self.re_pub)
                if is_all_zero(ee):
                    return (False, out^)
                self._mix_key(ee)
                var enc_s = self._encrypt_and_hash(self.s_pub.copy())
                for i in range(len(enc_s)):
                    out.append(enc_s[i])
                var es = x25519(self.s_priv, self.re_pub)
                if is_all_zero(es):
                    return (False, out^)
                self._mix_key(es)
                var body = self._wrap_ed25519_body(payload)
                var enc_p = self._encrypt_and_hash(body)
                for i in range(len(enc_p)):
                    out.append(enc_p[i])
                self.step = 2
                return (True, out^)
            if self.step == 2 and self.is_initiator:
                # -> s, se (+ mutual Ed25519 signature over transcript)
                if len(self.re_pub) != 32:
                    return (False, out^)
                var enc_s = self._encrypt_and_hash(self.s_pub.copy())
                for i in range(len(enc_s)):
                    out.append(enc_s[i])
                var se = x25519(self.s_priv, self.re_pub)
                if is_all_zero(se):
                    return (False, out^)
                self._mix_key(se)
                var body = self._wrap_ed25519_body(payload)
                var enc_p = self._encrypt_and_hash(body)
                for i in range(len(enc_p)):
                    out.append(enc_p[i])
                self.step = 3
                self.complete = True
                return (True, out^)
        else:
            # Noise_IK: -> e, es, s, ss (+ client Ed25519 sig) ; <- e, ee, se (+ server Ed25519 sig)
            if self.step == 0 and self.is_initiator:
                if not self._ensure_ephemeral() or len(self.rs_pub) != 32:
                    return (False, out^)
                for i in range(32):
                    out.append(self.e_pub[i])
                self._mix_hash(self.e_pub.copy())
                var es = x25519(self.e_priv, self.rs_pub)
                if is_all_zero(es):
                    return (False, out^)
                self._mix_key(es)
                var enc_s = self._encrypt_and_hash(self.s_pub.copy())
                for i in range(len(enc_s)):
                    out.append(enc_s[i])
                var ss = x25519(self.s_priv, self.rs_pub)
                if is_all_zero(ss):
                    return (False, out^)
                self._mix_key(ss)
                var body = self._wrap_ed25519_body(payload)
                var enc_p = self._encrypt_and_hash(body)
                for i in range(len(enc_p)):
                    out.append(enc_p[i])
                self.step = 1
                return (True, out^)
            if self.step == 1 and not self.is_initiator:
                if not self._ensure_ephemeral() or len(self.re_pub) != 32 or len(self.rs_pub) != 32:
                    return (False, out^)
                for i in range(32):
                    out.append(self.e_pub[i])
                self._mix_hash(self.e_pub.copy())
                var ee = x25519(self.e_priv, self.re_pub)
                if is_all_zero(ee):
                    return (False, out^)
                self._mix_key(ee)
                var se = x25519(self.e_priv, self.rs_pub)
                if is_all_zero(se):
                    return (False, out^)
                self._mix_key(se)
                var body = self._wrap_ed25519_body(payload)
                var enc_p = self._encrypt_and_hash(body)
                for i in range(len(enc_p)):
                    out.append(enc_p[i])
                self.step = 2
                self.complete = True
                return (True, out^)
        return (False, out^)

    def read_message(mut self, msg: List[UInt8]) -> Tuple[Bool, List[UInt8]]:
        """Processes an incoming Noise_XX or Noise_IK handshake message and verifies identity/MACs."""
        if self.invalid_config:
            return (False, List[UInt8]())
        if self.pattern == NOISE_PATTERN_XX:
            if self.step == 0 and not self.is_initiator:
                if len(msg) < 32:
                    return (False, List[UInt8]())
                self.re_pub = List[UInt8](capacity=32)
                for i in range(32):
                    self.re_pub.append(msg[i])
                self._mix_hash(self.re_pub.copy())
                var rest = List[UInt8](capacity=len(msg) - 32)
                for i in range(32, len(msg)):
                    rest.append(msg[i])
                var dec = self._decrypt_and_hash(rest)
                if not dec[0]:
                    return (False, List[UInt8]())
                self.step = 1
                return (True, dec[1].copy())
            if self.step == 1 and self.is_initiator:
                if len(msg) < 32 + 48 + AEAD_TAG_BYTES:
                    return (False, List[UInt8]())
                self.re_pub = List[UInt8](capacity=32)
                for i in range(32):
                    self.re_pub.append(msg[i])
                self._mix_hash(self.re_pub.copy())
                var ee = x25519(self.e_priv, self.re_pub)
                if is_all_zero(ee):
                    return (False, List[UInt8]())
                self._mix_key(ee)
                var enc_s = List[UInt8](capacity=48)
                for i in range(32, 80):
                    enc_s.append(msg[i])
                var dec_s = self._decrypt_and_hash(enc_s)
                if not dec_s[0] or len(dec_s[1]) != 32:
                    return (False, List[UInt8]())
                self.rs_pub = dec_s[1].copy()
                var es = x25519(self.e_priv, self.rs_pub)
                if is_all_zero(es):
                    return (False, List[UInt8]())
                self._mix_key(es)
                var h_before_body = self.h.copy()
                var enc_p = List[UInt8](capacity=len(msg) - 80)
                for i in range(80, len(msg)):
                    enc_p.append(msg[i])
                var dec_p = self._decrypt_and_hash(enc_p)
                if not dec_p[0] or len(dec_p[1]) < 1:
                    return (False, List[UInt8]())
                var unwrapped = self._unwrap_ed25519_body(h_before_body, dec_p[1])
                if not unwrapped[0]:
                    return (False, List[UInt8]())
                self.step = 2
                return (True, unwrapped[1].copy())
            if self.step == 2 and not self.is_initiator:
                if len(msg) < 48 + AEAD_TAG_BYTES:
                    return (False, List[UInt8]())
                var enc_s = List[UInt8](capacity=48)
                for i in range(48):
                    enc_s.append(msg[i])
                var dec_s = self._decrypt_and_hash(enc_s)
                if not dec_s[0] or len(dec_s[1]) != 32:
                    return (False, List[UInt8]())
                self.rs_pub = dec_s[1].copy()
                var se = x25519(self.e_priv, self.rs_pub)
                if is_all_zero(se):
                    return (False, List[UInt8]())
                self._mix_key(se)
                var h_before_body = self.h.copy()
                var enc_p = List[UInt8](capacity=len(msg) - 48)
                for i in range(48, len(msg)):
                    enc_p.append(msg[i])
                var dec_p = self._decrypt_and_hash(enc_p)
                if not dec_p[0]:
                    return (False, List[UInt8]())
                var unwrapped = self._unwrap_ed25519_body(h_before_body, dec_p[1])
                if not unwrapped[0]:
                    return (False, List[UInt8]())
                self.step = 3
                self.complete = True
                return (True, unwrapped[1].copy())
        else:
            # Noise_IK (mutual Ed25519 verification on MSG1 & MSG2)
            if self.step == 0 and not self.is_initiator:
                if len(msg) < 32 + 48 + AEAD_TAG_BYTES:
                    return (False, List[UInt8]())
                self.re_pub = List[UInt8](capacity=32)
                for i in range(32):
                    self.re_pub.append(msg[i])
                self._mix_hash(self.re_pub.copy())
                var es = x25519(self.s_priv, self.re_pub)
                if is_all_zero(es):
                    return (False, List[UInt8]())
                self._mix_key(es)
                var enc_s = List[UInt8](capacity=48)
                for i in range(32, 80):
                    enc_s.append(msg[i])
                var dec_s = self._decrypt_and_hash(enc_s)
                if not dec_s[0] or len(dec_s[1]) != 32:
                    return (False, List[UInt8]())
                self.rs_pub = dec_s[1].copy()
                var ss = x25519(self.s_priv, self.rs_pub)
                if is_all_zero(ss):
                    return (False, List[UInt8]())
                self._mix_key(ss)
                var h_before_body = self.h.copy()
                var enc_p = List[UInt8](capacity=len(msg) - 80)
                for i in range(80, len(msg)):
                    enc_p.append(msg[i])
                var dec_p = self._decrypt_and_hash(enc_p)
                if not dec_p[0]:
                    return (False, List[UInt8]())
                var unwrapped = self._unwrap_ed25519_body(h_before_body, dec_p[1])
                if not unwrapped[0]:
                    return (False, List[UInt8]())
                self.step = 1
                return (True, unwrapped[1].copy())
            if self.step == 1 and self.is_initiator:
                if len(msg) < 32 + AEAD_TAG_BYTES:
                    return (False, List[UInt8]())
                self.re_pub = List[UInt8](capacity=32)
                for i in range(32):
                    self.re_pub.append(msg[i])
                self._mix_hash(self.re_pub.copy())
                var ee = x25519(self.e_priv, self.re_pub)
                if is_all_zero(ee):
                    return (False, List[UInt8]())
                self._mix_key(ee)
                var se = x25519(self.s_priv, self.re_pub)
                if is_all_zero(se):
                    return (False, List[UInt8]())
                self._mix_key(se)
                var h_before_body = self.h.copy()
                var enc_p = List[UInt8](capacity=len(msg) - 32)
                for i in range(32, len(msg)):
                    enc_p.append(msg[i])
                var dec_p = self._decrypt_and_hash(enc_p)
                if not dec_p[0]:
                    return (False, List[UInt8]())
                var unwrapped = self._unwrap_ed25519_body(h_before_body, dec_p[1])
                if not unwrapped[0]:
                    return (False, List[UInt8]())
                self.step = 2
                self.complete = True
                return (True, unwrapped[1].copy())
        return (False, List[UInt8]())

    def split_transport_keys(mut self) -> Tuple[AeadKey, AeadKey]:
        """Splits completed Noise chaining key into directional `(tx_key, rx_key)` and wipes ephemeral secret."""
        var okm = hkdf_sha256(self.ck, List[UInt8](), List[UInt8](), 64)
        var k1 = _aead_key_from_slice(okm, 0)
        var k2 = _aead_key_from_slice(okm, 32)
        zeroize_bytes(okm)
        zeroize_bytes(self.e_priv)
        zeroize_bytes(self.ck)
        zeroize_key(self.k)
        if self.is_initiator:
            return (k1, k2)
        return (k2, k1)

    def zeroize_secrets(mut self):
        """Explicitly wipes all static, ephemeral, Ed25519, chaining, and AEAD secrets."""
        zeroize_bytes(self.s_priv)
        zeroize_bytes(self.e_priv)
        zeroize_bytes(self.ed_seed)
        zeroize_bytes(self.ck)
        zeroize_bytes(self.h)
        zeroize_key(self.k)

    def __deinit__(deinit self):
        zeroize_bytes(self.s_priv)
        zeroize_bytes(self.e_priv)
        zeroize_bytes(self.ed_seed)
        zeroize_bytes(self.ck)
        zeroize_bytes(self.h)
        zeroize_key(self.k)
