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
    AeadKey,
    SHA256_BYTES,
    Sha256,
    constant_time_eq,
    hmac_sha256,
    sha256,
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
