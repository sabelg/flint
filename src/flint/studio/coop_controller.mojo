"""Flint Studio Live Multi-User Co-op Noise-PFS `NetHub` Transport & Unified Undo/Env/Tweak Controller
(`flint.studio.coop_controller`).

Extracted out of `studio_app.mojo` to provide:
  - `StudioCoopTransport`: fail-closed Noise-PFS `NetHub[UdpSocket]` transport + 20 Hz
    `CoopPeerPresence` heartbeat framing (`FLCP` magic), Ed25519 identity/pinning (`--coop-ed-seed` /
    `--coop-ed-pin`), and authenticated `EDLT` v2 MTU batch delivery (`#094`).
  - `encode_studio_art_env_patch` / `apply_studio_art_env_patch`: JSON serialization for
    `EDLT_OP_ENV_PATCH` replicating `StudioArtEnvState` exposure/mood/fog/bloom/IBL across peers.
  - `apply_coop_env_and_tweaks`: propagates `StudioCoopBridge.latest_env_patch` and
    `StudioCoopBridge.synced_tweaks` into live `StudioArtEnvState` and `TweakRegistry`.
"""
from std.collections import List
from std.math import isfinite, max, min
from flint.assets.json import parse_json
from flint.assets.json_write import json_quote
from flint.devtools.tweaks import TweakPanel
from flint.ecs.world import World
from flint.net.coop_oplog import (
    CoopOp,
    CoopPeerPresence,
    EDLT_V2_MTU_BYTES,
    decode_edlt_v2_batch,
    encode_edlt_v2_batch,
)
from flint.net.crypto import AeadKey, ReplayWindow64, zeroize_bytes
from flint.net.hub import NetHub
from flint.net.kex import (
    ED25519_PUBLIC_BYTES,
    ED25519_SEED_BYTES,
    NOISE_PATTERN_XX,
    X25519_KEY_BYTES,
    ed25519_public_key,
    fill_secure_random,
    is_all_zero,
)
from flint.net.socket_udp import DatagramView, NetEndpoint, NetTransport, UdpSocket
from flint.studio.studio_scene_io import StudioArtEnvState
from flint.studio.studio_undo import (
    OP_CAP_DEFAULT_NON_ADMIN,
    StudioCoopBridge,
    establish_coop_noise_pfs_pair,
)

comptime COOP_PRESENCE_INTERVAL_SEC: Float32 = 0.05  # 20 Hz viewport presence heartbeat
comptime _FLCP_B0: UInt8 = 0x46  # 'F'
comptime _FLCP_B1: UInt8 = 0x4C  # 'L'
comptime _FLCP_B2: UInt8 = 0x43  # 'C'
comptime _FLCP_B3: UInt8 = 0x50  # 'P'

# Late-join / reconnect catch-up framing (`FLCS` wire header + `FLCB` snapshot/binding bundle, `#101`)
comptime COOP_MSG_SNAPSHOT_CHUNK: UInt8 = 1
comptime COOP_MSG_OPLOG_TAIL: UInt8 = 2
comptime COOP_SNAPSHOT_MAX_PAYLOAD_BYTES: Int = 1100
comptime _FLCS_B0: UInt8 = 0x46  # 'F'
comptime _FLCS_B1: UInt8 = 0x4C  # 'L'
comptime _FLCS_B2: UInt8 = 0x43  # 'C'
comptime _FLCS_B3: UInt8 = 0x53  # 'S'
comptime _FLCB_B0: UInt8 = 0x46  # 'F'
comptime _FLCB_B1: UInt8 = 0x4C  # 'L'
comptime _FLCB_B2: UInt8 = 0x43  # 'C'
comptime _FLCB_B3: UInt8 = 0x42  # 'B'
comptime _COOP_SNAPSHOT_CHUNK_HDR_BYTES: Int = 27
comptime _COOP_OPLOG_TAIL_HDR_BYTES: Int = 17
comptime _COOP_MAX_SNAPSHOT_CHUNKS: Int = 4096


def _coop_fmt_3dp(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(1000.0) + Float32(0.5))
    var frac = scaled % 1000
    var fs = String(frac)
    if frac < 10:
        var updated_fs = "00" + fs
        fs = updated_fs^
    elif frac < 100:
        var updated_fs = "0" + fs
        fs = updated_fs^
    return ("-" if neg else "") + String(scaled // 1000) + "." + fs


def encode_coop_presence_packet(presence: CoopPeerPresence) -> List[UInt8]:
    """Frames a 20 Hz `CoopPeerPresence` heartbeat with 4-byte `FLCP` magic."""
    var body = presence.encode_bytes()
    var out = List[UInt8](capacity=4 + len(body))
    out.append(_FLCP_B0)
    out.append(_FLCP_B1)
    out.append(_FLCP_B2)
    out.append(_FLCP_B3)
    for i in range(len(body)):
        out.append(body[i])
    return out^


def decode_coop_presence_packet(pkt: List[UInt8]) -> Tuple[Bool, CoopPeerPresence]:
    """Decodes an `FLCP`-framed `CoopPeerPresence` datagram."""
    if len(pkt) < 55:
        return (False, CoopPeerPresence())
    if pkt[0] != _FLCP_B0 or pkt[1] != _FLCP_B1 or pkt[2] != _FLCP_B2 or pkt[3] != _FLCP_B3:
        return (False, CoopPeerPresence())
    var body = List[UInt8](capacity=len(pkt) - 4)
    for i in range(4, len(pkt)):
        body.append(pkt[i])
    return CoopPeerPresence.decode_bytes(body)


def encode_studio_art_env_patch(env: StudioArtEnvState) -> String:
    """Encodes key `StudioArtEnvState` lighting/mood/post-FX parameters as a compact JSON patch."""
    return (
        '{"mood":' + json_quote(env.mood_name)
        + ',"exposure":' + _coop_fmt_3dp(env.exposure)
        + ',"ibl":' + _coop_fmt_3dp(env.ibl_intensity)
        + ',"fog_density":' + _coop_fmt_3dp(env.fog_density)
        + ',"bloom":' + _coop_fmt_3dp(env.bloom_intensity)
        + ',"rain":' + _coop_fmt_3dp(env.rain_intensity)
        + ',"wetness":' + _coop_fmt_3dp(env.weather_wetness)
        + ',"override":' + ("true" if env.has_override else "false")
        + "}"
    )


def apply_studio_art_env_patch(patch_json: String, mut env: StudioArtEnvState) -> Bool:
    """Applies an `EDLT_OP_ENV_PATCH` JSON payload into a live `StudioArtEnvState`."""
    if patch_json.byte_length() == 0:
        return False
    var b = List[UInt8](capacity=patch_json.byte_length())
    for ch in patch_json.as_bytes():
        b.append(ch)
    var doc = parse_json(b)
    if not doc.valid or doc.root < 0:
        return False
    var changed = False
    var m_idx = doc.object_get(doc.root, "mood")
    if m_idx >= 0:
        env.mood_name = doc.text(m_idx)
        changed = True
    var ex_idx = doc.object_get(doc.root, "exposure")
    if ex_idx >= 0:
        var v = Float32(doc.number(ex_idx))
        if isfinite(v):
            env.exposure = max(Float32(0.05), min(Float32(16.0), v))
            changed = True
    var ibl_idx = doc.object_get(doc.root, "ibl")
    if ibl_idx >= 0:
        var v = Float32(doc.number(ibl_idx))
        if isfinite(v):
            env.ibl_intensity = max(Float32(0.0), min(Float32(10.0), v))
            changed = True
    var fog_idx = doc.object_get(doc.root, "fog_density")
    if fog_idx >= 0:
        var v = Float32(doc.number(fog_idx))
        if isfinite(v):
            env.fog_density = max(Float32(0.0), min(Float32(2.0), v))
            changed = True
    var bl_idx = doc.object_get(doc.root, "bloom")
    if bl_idx >= 0:
        var v = Float32(doc.number(bl_idx))
        if isfinite(v):
            env.bloom_intensity = max(Float32(0.0), min(Float32(4.0), v))
            changed = True
    var rn_idx = doc.object_get(doc.root, "rain")
    if rn_idx >= 0:
        var v = Float32(doc.number(rn_idx))
        if isfinite(v):
            env.rain_intensity = max(Float32(0.0), min(Float32(1.0), v))
            changed = True
    var wt_idx = doc.object_get(doc.root, "wetness")
    if wt_idx >= 0:
        var v = Float32(doc.number(wt_idx))
        if isfinite(v):
            env.weather_wetness = max(Float32(0.0), min(Float32(1.0), v))
            changed = True
    if changed:
        env.has_override = True
    return changed


def apply_coop_env_and_tweaks(
    bridge: StudioCoopBridge,
    mut art_env: StudioArtEnvState,
    mut tweaks: TweakPanel,
) -> Tuple[Bool, Int]:
    """Propagates `bridge.latest_env_patch` into `art_env` and `bridge.synced_tweaks` into `tweaks`."""
    var env_changed = False
    if bridge.latest_env_patch.byte_length() > 0:
        env_changed = apply_studio_art_env_patch(bridge.latest_env_patch, art_env)
    var tweaks_applied = 0
    for item in bridge.synced_tweaks.items():
        var k = item.key
        var v = item.value
        if k.byte_length() > 0 and isfinite(v):
            _ = tweaks.number(k, v, Float32(-10000.0), Float32(10000.0))
            _ = tweaks.set(k, v)
            tweaks_applied += 1
    return (env_changed, tweaks_applied)


def _hex_nibble(ch: UInt8) -> Int:
    if ch >= 48 and ch <= 57:
        return Int(ch - 48)
    if ch >= 97 and ch <= 102:
        return Int(ch - 87)
    if ch >= 65 and ch <= 70:
        return Int(ch - 55)
    return -1


def parse_coop_hex_bytes(hex_s: String, expected_bytes: Int = 32) -> List[UInt8]:
    """Parses a fixed-length hex string (e.g. 64 hex chars for Ed25519 seed/pubkey) into bytes."""
    var s = String(hex_s.strip())
    if s.startswith("0x") or s.startswith("0X"):
        var trimmed = String(s[byte=2:])
        s = trimmed^
    var sb = s.as_bytes()
    if len(sb) != expected_bytes * 2:
        return List[UInt8]()
    var out = List[UInt8](capacity=expected_bytes)
    for i in range(expected_bytes):
        var hi = _hex_nibble(sb[i * 2])
        var lo = _hex_nibble(sb[i * 2 + 1])
        if hi < 0 or lo < 0:
            return List[UInt8]()
        out.append(UInt8((hi << 4) | lo))
    return out^


def encode_coop_hex_bytes(data: List[UInt8]) -> String:
    comptime HEX = "0123456789abcdef"
    var hb = HEX.as_bytes()
    var out = List[UInt8](capacity=len(data) * 2)
    for i in range(len(data)):
        var b = Int(data[i])
        out.append(hb[(b >> 4) & 0xF])
        out.append(hb[b & 0xF])
    return String(unsafe_from_utf8=out)


def _cs_put_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & UInt16(0xFF)))
    out.append(UInt8((v >> UInt16(8)) & UInt16(0xFF)))


def _cs_put_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _cs_put_u64_le(mut out: List[UInt8], v: UInt64):
    for s in range(8):
        out.append(UInt8((v >> UInt64(s * 8)) & UInt64(0xFF)))


def _cs_get_u16_le(buf: List[UInt8], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << UInt16(8))


def _cs_get_u32_le(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << UInt32(8))
        | (UInt32(buf[off + 2]) << UInt32(16))
        | (UInt32(buf[off + 3]) << UInt32(24))
    )


def _cs_get_u64_le(buf: List[UInt8], off: Int) -> UInt64:
    var v = UInt64(0)
    for s in range(8):
        v |= UInt64(buf[off + s]) << UInt64(s * 8)
    return v


def encode_coop_catchup_bundle(
    epoch: UInt64,
    flscnb_bytes: List[UInt8],
    bridge: StudioCoopBridge,
) -> List[UInt8]:
    """Encodes an authoritative `.flscnb` snapshot + `coop_to_entity` binding table into an `FLCB` v1 bundle (`#101`)."""
    var n_bind = len(bridge.coop_to_entity)
    var out = List[UInt8](capacity=21 + len(flscnb_bytes) + n_bind * 16)
    out.append(_FLCB_B0)
    out.append(_FLCB_B1)
    out.append(_FLCB_B2)
    out.append(_FLCB_B3)
    out.append(UInt8(1))
    _cs_put_u64_le(out, epoch)
    _cs_put_u32_le(out, UInt32(len(flscnb_bytes)))
    for i in range(len(flscnb_bytes)):
        out.append(flscnb_bytes[i])
    _cs_put_u32_le(out, UInt32(n_bind))
    for item in bridge.coop_to_entity.items():
        _cs_put_u64_le(out, item.key)
        _cs_put_u64_le(out, item.value)
    return out^


def decode_coop_catchup_bundle(
    buf: List[UInt8],
) -> Tuple[Bool, UInt64, List[UInt8], List[Tuple[UInt64, UInt64]]]:
    """Decodes an `FLCB` v1 authoritative snapshot + `coop_to_entity` binding table (`#101`)."""
    if len(buf) < 21:
        return (False, UInt64(0), List[UInt8](), List[Tuple[UInt64, UInt64]]())
    if buf[0] != _FLCB_B0 or buf[1] != _FLCB_B1 or buf[2] != _FLCB_B2 or buf[3] != _FLCB_B3 or buf[4] != UInt8(1):
        return (False, UInt64(0), List[UInt8](), List[Tuple[UInt64, UInt64]]())
    var epoch = _cs_get_u64_le(buf, 5)
    var flscnb_len = Int(_cs_get_u32_le(buf, 13))
    var off = 17
    if flscnb_len < 0 or off + flscnb_len + 4 > len(buf):
        return (False, UInt64(0), List[UInt8](), List[Tuple[UInt64, UInt64]]())
    var flscnb = List[UInt8](capacity=flscnb_len)
    for i in range(flscnb_len):
        flscnb.append(buf[off + i])
    off += flscnb_len
    var n_bind = Int(_cs_get_u32_le(buf, off))
    off += 4
    if n_bind < 0 or off + n_bind * 16 > len(buf):
        return (False, UInt64(0), List[UInt8](), List[Tuple[UInt64, UInt64]]())
    var bindings = List[Tuple[UInt64, UInt64]](capacity=n_bind)
    for _ in range(n_bind):
        var cid = _cs_get_u64_le(buf, off)
        var ebits = _cs_get_u64_le(buf, off + 8)
        bindings.append((cid, ebits))
        off += 16
    return (True, epoch, flscnb^, bindings^)


def encode_coop_snapshot_chunks(
    epoch: UInt64,
    transfer_id: UInt32,
    bundle: List[UInt8],
    max_payload_bytes: Int = COOP_SNAPSHOT_MAX_PAYLOAD_BYTES,
) -> List[List[UInt8]]:
    """Splits an `FLCB` bundle into MTU-safe `COOP_MSG_SNAPSHOT_CHUNK` datagrams (`<= 1100 B` payload each, `#101`)."""
    var cap = max(64, min(COOP_SNAPSHOT_MAX_PAYLOAD_BYTES, max_payload_bytes))
    var total_bytes = len(bundle)
    var total_chunks = max(1, (total_bytes + cap - 1) // cap)
    var out = List[List[UInt8]](capacity=total_chunks)
    for ci in range(total_chunks):
        var start = ci * cap
        var end = min(total_bytes, start + cap)
        var plen = max(0, end - start)
        var pkt = List[UInt8](capacity=_COOP_SNAPSHOT_CHUNK_HDR_BYTES + plen)
        pkt.append(_FLCS_B0)
        pkt.append(_FLCS_B1)
        pkt.append(_FLCS_B2)
        pkt.append(_FLCS_B3)
        pkt.append(COOP_MSG_SNAPSHOT_CHUNK)
        _cs_put_u64_le(pkt, epoch)
        _cs_put_u32_le(pkt, transfer_id)
        _cs_put_u16_le(pkt, UInt16(ci))
        _cs_put_u16_le(pkt, UInt16(total_chunks))
        _cs_put_u32_le(pkt, UInt32(total_bytes))
        _cs_put_u16_le(pkt, UInt16(plen))
        for k in range(start, end):
            pkt.append(bundle[k])
        out.append(pkt^)
    return out^


def decode_coop_snapshot_chunk(
    pkt: List[UInt8],
) -> Tuple[Bool, UInt64, UInt32, Int, Int, Int, List[UInt8]]:
    """Decodes a `COOP_MSG_SNAPSHOT_CHUNK` packet into `(ok, epoch, transfer_id, chunk_idx, total_chunks, total_bytes, payload)`."""
    if len(pkt) < _COOP_SNAPSHOT_CHUNK_HDR_BYTES:
        return (False, UInt64(0), UInt32(0), 0, 0, 0, List[UInt8]())
    if (
        pkt[0] != _FLCS_B0
        or pkt[1] != _FLCS_B1
        or pkt[2] != _FLCS_B2
        or pkt[3] != _FLCS_B3
        or pkt[4] != COOP_MSG_SNAPSHOT_CHUNK
    ):
        return (False, UInt64(0), UInt32(0), 0, 0, 0, List[UInt8]())
    var epoch = _cs_get_u64_le(pkt, 5)
    var transfer_id = _cs_get_u32_le(pkt, 13)
    var chunk_idx = Int(_cs_get_u16_le(pkt, 17))
    var total_chunks = Int(_cs_get_u16_le(pkt, 19))
    var total_bytes = Int(_cs_get_u32_le(pkt, 21))
    var plen = Int(_cs_get_u16_le(pkt, 25))
    if (
        total_chunks <= 0
        or total_chunks > _COOP_MAX_SNAPSHOT_CHUNKS
        or chunk_idx < 0
        or chunk_idx >= total_chunks
        or plen > COOP_SNAPSHOT_MAX_PAYLOAD_BYTES
        or _COOP_SNAPSHOT_CHUNK_HDR_BYTES + plen > len(pkt)
    ):
        return (False, UInt64(0), UInt32(0), 0, 0, 0, List[UInt8]())
    var payload = List[UInt8](capacity=plen)
    for i in range(plen):
        payload.append(pkt[_COOP_SNAPSHOT_CHUNK_HDR_BYTES + i])
    return (True, epoch, transfer_id, chunk_idx, total_chunks, total_bytes, payload^)


def encode_coop_oplog_tail_chunks(
    epoch: UInt64,
    ops: List[CoopOp],
    max_payload_bytes: Int = COOP_SNAPSHOT_MAX_PAYLOAD_BYTES,
) -> List[List[UInt8]]:
    """Packs `CoopOpLog.log` tail ops into MTU-safe `COOP_MSG_OPLOG_TAIL` packets (`<= 1100 B` payload each, `#101`)."""
    var cap = max(128, min(COOP_SNAPSHOT_MAX_PAYLOAD_BYTES, max_payload_bytes))
    var raw_batches = List[List[UInt8]]()
    var cursor = 0
    var n_ops = len(ops)
    while cursor < n_ops:
        var slice = List[CoopOp](capacity=n_ops - cursor)
        for i in range(cursor, n_ops):
            slice.append(ops[i].copy())
        var enc = encode_edlt_v2_batch(slice, cap)
        var consumed = enc[1]
        if consumed <= 0:
            # Skip oversized single op if any so loop always terminates
            cursor += 1
            continue
        raw_batches.append(enc[0].copy())
        cursor += consumed
    var total = len(raw_batches)
    var out = List[List[UInt8]](capacity=total)
    for bi in range(total):
        ref batch = raw_batches[bi]
        var pkt = List[UInt8](capacity=_COOP_OPLOG_TAIL_HDR_BYTES + len(batch))
        pkt.append(_FLCS_B0)
        pkt.append(_FLCS_B1)
        pkt.append(_FLCS_B2)
        pkt.append(_FLCS_B3)
        pkt.append(COOP_MSG_OPLOG_TAIL)
        _cs_put_u64_le(pkt, epoch)
        _cs_put_u16_le(pkt, UInt16(bi))
        _cs_put_u16_le(pkt, UInt16(total))
        for k in range(len(batch)):
            pkt.append(batch[k])
        out.append(pkt^)
    return out^


def decode_coop_oplog_tail_chunk(
    pkt: List[UInt8],
) -> Tuple[Bool, UInt64, Int, Int, List[CoopOp]]:
    """Decodes a `COOP_MSG_OPLOG_TAIL` packet into `(ok, epoch, tail_idx, tail_total, ops)`."""
    if len(pkt) < _COOP_OPLOG_TAIL_HDR_BYTES:
        return (False, UInt64(0), 0, 0, List[CoopOp]())
    if (
        pkt[0] != _FLCS_B0
        or pkt[1] != _FLCS_B1
        or pkt[2] != _FLCS_B2
        or pkt[3] != _FLCS_B3
        or pkt[4] != COOP_MSG_OPLOG_TAIL
    ):
        return (False, UInt64(0), 0, 0, List[CoopOp]())
    var epoch = _cs_get_u64_le(pkt, 5)
    var tail_idx = Int(_cs_get_u16_le(pkt, 13))
    var tail_total = Int(_cs_get_u16_le(pkt, 15))
    if tail_total <= 0 or tail_idx < 0 or tail_idx >= tail_total:
        return (False, UInt64(0), 0, 0, List[CoopOp]())
    var body = List[UInt8](capacity=len(pkt) - _COOP_OPLOG_TAIL_HDR_BYTES)
    for i in range(_COOP_OPLOG_TAIL_HDR_BYTES, len(pkt)):
        body.append(pkt[i])
    var ops = decode_edlt_v2_batch(body)
    return (True, epoch, tail_idx, tail_total, ops^)


struct CoopPeerNoiseSession(Copyable, Movable):
    """Per-peer Noise-PFS session identity, AEAD keys, replay window, and capability state (`#101`)."""
    var authenticated: Bool
    var auth_client_id: UInt64
    var hub_cid: Int
    var tx_key: AeadKey
    var rx_key: AeadKey
    var tx_nonce: UInt64
    var rx_replay: ReplayWindow64
    var caps: UInt32
    var enforce_ownership: Bool
    var expected_ed_pub: List[UInt8]

    def __init__(out self):
        self.authenticated = False
        self.auth_client_id = UInt64(0)
        self.hub_cid = -1
        self.tx_key = AeadKey()
        self.rx_key = AeadKey()
        self.tx_nonce = UInt64(1)
        self.rx_replay = ReplayWindow64()
        self.caps = OP_CAP_DEFAULT_NON_ADMIN
        self.enforce_ownership = True
        self.expected_ed_pub = List[UInt8]()

    def __init__(out self, *, copy: Self):
        self.authenticated = copy.authenticated
        self.auth_client_id = copy.auth_client_id
        self.hub_cid = copy.hub_cid
        self.tx_key = copy.tx_key
        self.rx_key = copy.rx_key
        self.tx_nonce = copy.tx_nonce
        self.rx_replay = copy.rx_replay
        self.caps = copy.caps
        self.enforce_ownership = copy.enforce_ownership
        self.expected_ed_pub = copy.expected_ed_pub.copy()


struct CoopSnapshotReassembly(Copyable, Movable):
    """Per-peer MTU-chunked authoritative `.flscnb` + binding table reassembly buffer (`#101`)."""
    var active: Bool
    var transfer_id: UInt32
    var epoch: UInt64
    var total_chunks: Int
    var total_bytes: Int
    var received_count: Int
    var chunks: List[List[UInt8]]
    var received_mask: List[Bool]

    def __init__(out self):
        self.active = False
        self.transfer_id = UInt32(0)
        self.epoch = UInt64(0)
        self.total_chunks = 0
        self.total_bytes = 0
        self.received_count = 0
        self.chunks = List[List[UInt8]]()
        self.received_mask = List[Bool]()

    def __init__(out self, *, copy: Self):
        self.active = copy.active
        self.transfer_id = copy.transfer_id
        self.epoch = copy.epoch
        self.total_chunks = copy.total_chunks
        self.total_bytes = copy.total_bytes
        self.received_count = copy.received_count
        self.chunks = copy.chunks.copy()
        self.received_mask = copy.received_mask.copy()

    def reset(mut self):
        self.active = False
        self.transfer_id = UInt32(0)
        self.total_chunks = 0
        self.total_bytes = 0
        self.received_count = 0
        self.chunks.clear()
        self.received_mask.clear()

    def push_chunk(
        mut self,
        epoch: UInt64,
        transfer_id: UInt32,
        chunk_idx: Int,
        total_chunks: Int,
        total_bytes: Int,
        payload: List[UInt8],
    ) -> Tuple[Bool, List[UInt8]]:
        """Inserts a snapshot chunk and returns `(True, full_bundle)` once all chunks arrive."""
        if (
            total_chunks <= 0
            or total_chunks > _COOP_MAX_SNAPSHOT_CHUNKS
            or chunk_idx < 0
            or chunk_idx >= total_chunks
            or total_bytes < 0
        ):
            return (False, List[UInt8]())
        if self.active and epoch < self.epoch:
            return (False, List[UInt8]())
        if (not self.active) or transfer_id != self.transfer_id or epoch > self.epoch or total_chunks != self.total_chunks:
            self.active = True
            self.transfer_id = transfer_id
            self.epoch = epoch
            self.total_chunks = total_chunks
            self.total_bytes = total_bytes
            self.received_count = 0
            self.chunks = List[List[UInt8]](capacity=total_chunks)
            self.received_mask = List[Bool](capacity=total_chunks)
            for _ in range(total_chunks):
                self.chunks.append(List[UInt8]())
                self.received_mask.append(False)
        if not self.received_mask[chunk_idx]:
            self.chunks[chunk_idx] = payload.copy()
            self.received_mask[chunk_idx] = True
            self.received_count += 1
        if self.received_count < self.total_chunks:
            return (False, List[UInt8]())
        var out = List[UInt8](capacity=self.total_bytes)
        for i in range(self.total_chunks):
            ref ch = self.chunks[i]
            for j in range(len(ch)):
                out.append(ch[j])
        var ok_len = len(out) == self.total_bytes
        self.reset()
        if not ok_len:
            return (False, List[UInt8]())
        return (True, out^)


struct CoopPeerChannel(Copyable, Movable):
    """Per-peer co-op channel tracking identity, Noise-PFS session, sync epoch, and snapshot reassembly (`#101`)."""
    var peer_id: UInt16
    var addr: NetEndpoint
    var noise_session: CoopPeerNoiseSession
    var synced_epoch: UInt64
    var snapshot_reassembly: CoopSnapshotReassembly
    var catchup_sent_count: Int
    var catchup_received_count: Int
    var last_rx_ms: UInt64

    def __init__(out self, addr: NetEndpoint = NetEndpoint(), peer_id: UInt16 = UInt16(0)):
        self.peer_id = peer_id
        self.addr = addr
        self.noise_session = CoopPeerNoiseSession()
        self.synced_epoch = UInt64(0)
        self.snapshot_reassembly = CoopSnapshotReassembly()
        self.catchup_sent_count = 0
        self.catchup_received_count = 0
        self.last_rx_ms = UInt64(0)

    def __init__(out self, *, copy: Self):
        self.peer_id = copy.peer_id
        self.addr = copy.addr
        self.noise_session = copy.noise_session.copy()
        self.synced_epoch = copy.synced_epoch
        self.snapshot_reassembly = copy.snapshot_reassembly.copy()
        self.catchup_sent_count = copy.catchup_sent_count
        self.catchup_received_count = copy.catchup_received_count
        self.last_rx_ms = copy.last_rx_ms


struct StudioCoopTransport(Movable):
    """Fail-closed multi-peer Noise-PFS `NetHub[UdpSocket]` transport pumping `StudioCoopBridge`
    `EDLT` v2 op batches, MTU-chunked late-join/reconnect catch-up snapshots + oplog tails (`#101`),
    and 20 Hz `CoopPeerPresence` heartbeats directly inside Studio's frame loop (`#094`)."""
    var hub: NetHub[UdpSocket]
    var bound: Bool
    var local_port: Int
    var peers: List[CoopPeerChannel]
    var presence_accum_sec: Float32
    var packets_sent: Int
    var packets_received: Int
    var presence_sent: Int
    var presence_received: Int
    var last_applied_env_patch: String
    var noise_pfs_required: Bool
    var enforce_ownership_on_noise_pfs: Bool
    var authenticated_ops_applied: Int
    var unauthenticated_packets_dropped: Int
    var static_priv: List[UInt8]
    var ed_seed: List[UInt8]
    var ed_pub: List[UInt8]
    var expected_peer_ed_pub: List[UInt8]
    var _pump_ticks: Int
    # Multi-peer authoritative catch-up state (`#101`)
    var is_authoritative_host: Bool
    var authoritative_epoch: UInt64
    var authoritative_snapshot_flscnb: List[UInt8]
    var next_snapshot_transfer_id: UInt32
    var snapshots_sent: Int
    var snapshots_received: Int
    var snapshot_chunks_sent: Int
    var snapshot_chunks_received: Int
    var oplog_tail_chunks_sent: Int
    var oplog_tail_chunks_received: Int
    var local_synced_epoch: UInt64
    var has_pending_snapshot_apply: Bool
    var pending_snapshot_epoch: UInt64
    var pending_snapshot_flscnb: List[UInt8]
    var pending_snapshot_bindings: List[Tuple[UInt64, UInt64]]
    var pending_tail_ops_for_world: List[CoopOp]

    def __init__(out self):
        self.hub = NetHub[UdpSocket](UdpSocket(), accept=True)
        self.bound = False
        self.local_port = 0
        self.peers = List[CoopPeerChannel]()
        self.presence_accum_sec = Float32(0.0)
        self.packets_sent = 0
        self.packets_received = 0
        self.presence_sent = 0
        self.presence_received = 0
        self.last_applied_env_patch = String("")
        self.noise_pfs_required = True
        self.enforce_ownership_on_noise_pfs = True
        self.authenticated_ops_applied = 0
        self.unauthenticated_packets_dropped = 0
        self.static_priv = List[UInt8]()
        self.ed_seed = List[UInt8]()
        self.ed_pub = List[UInt8]()
        self.expected_peer_ed_pub = List[UInt8]()
        self._pump_ticks = 0
        self.is_authoritative_host = False
        self.authoritative_epoch = UInt64(0)
        self.authoritative_snapshot_flscnb = List[UInt8]()
        self.next_snapshot_transfer_id = UInt32(1)
        self.snapshots_sent = 0
        self.snapshots_received = 0
        self.snapshot_chunks_sent = 0
        self.snapshot_chunks_received = 0
        self.oplog_tail_chunks_sent = 0
        self.oplog_tail_chunks_received = 0
        self.local_synced_epoch = UInt64(0)
        self.has_pending_snapshot_apply = False
        self.pending_snapshot_epoch = UInt64(0)
        self.pending_snapshot_flscnb = List[UInt8]()
        self.pending_snapshot_bindings = List[Tuple[UInt64, UInt64]]()
        self.pending_tail_ops_for_world = List[CoopOp]()

    def _ensure_static_key(mut self) -> Bool:
        if len(self.static_priv) == X25519_KEY_BYTES and not is_all_zero(self.static_priv):
            return True
        var raw = List[UInt8]()
        if not fill_secure_random(raw, X25519_KEY_BYTES) or len(raw) != X25519_KEY_BYTES:
            return False
        raw[0] &= UInt8(248)
        raw[31] = (raw[31] & UInt8(127)) | UInt8(64)
        self.static_priv = raw^
        return True

    def set_ed25519_seed(mut self, seed: List[UInt8]) -> Bool:
        """Configures this peer's 32-byte Ed25519 Noise identity seed (`--coop-ed-seed`, `#094`)."""
        if len(seed) != ED25519_SEED_BYTES or is_all_zero(seed):
            return False
        self.ed_seed = seed.copy()
        self.ed_pub = ed25519_public_key(seed)
        if self.bound:
            _ = self._configure_hub_noise()
        return True

    def set_ed25519_seed_hex(mut self, hex_s: String) -> Bool:
        var parsed = parse_coop_hex_bytes(hex_s, ED25519_SEED_BYTES)
        if len(parsed) != ED25519_SEED_BYTES:
            return False
        return self.set_ed25519_seed(parsed)

    def set_expected_peer_ed_pub(mut self, pub_bytes: List[UInt8]) -> Bool:
        """Pins the remote peer's 32-byte Ed25519 public key (`--coop-ed-pin`, fail-closed `#094`)."""
        if len(pub_bytes) != ED25519_PUBLIC_BYTES or is_all_zero(pub_bytes):
            return False
        self.expected_peer_ed_pub = pub_bytes.copy()
        if self.bound:
            _ = self._configure_hub_noise()
        return True

    def set_expected_peer_ed_pub_hex(mut self, hex_s: String) -> Bool:
        var parsed = parse_coop_hex_bytes(hex_s, ED25519_PUBLIC_BYTES)
        if len(parsed) != ED25519_PUBLIC_BYTES:
            return False
        return self.set_expected_peer_ed_pub(parsed)

    def _configure_hub_noise(mut self) -> Bool:
        if not self._ensure_static_key():
            return False
        var pin_active = len(self.expected_peer_ed_pub) == ED25519_PUBLIC_BYTES
        return self.hub.enable_noise_pfs_handshake(
            self.static_priv,
            ed25519_seed=self.ed_seed,
            pattern=NOISE_PATTERN_XX,
            require_cookie=True,
            require_client_ed25519=pin_active,
            expected_client_ed_pub=self.expected_peer_ed_pub,
        )

    def set_authoritative_snapshot(mut self, epoch: UInt64, flscnb_bytes: List[UInt8]):
        """Registers the host's authoritative `.flscnb` snapshot & epoch for late-join/reconnect catch-up (`#101`)."""
        self.is_authoritative_host = True
        self.authoritative_epoch = epoch if epoch > UInt64(0) else UInt64(1)
        self.authoritative_snapshot_flscnb = flscnb_bytes.copy()

    def find_peer_by_addr(self, ep: NetEndpoint) -> Int:
        for i in range(len(self.peers)):
            if self.peers[i].addr == ep:
                return i
        return -1

    def find_peer_by_cid(self, cid: Int) -> Int:
        if cid < 0:
            return -1
        for i in range(len(self.peers)):
            if self.peers[i].noise_session.hub_cid == cid:
                return i
        return -1

    def find_peer_by_id(self, peer_id: UInt16) -> Int:
        if peer_id == UInt16(0):
            return -1
        for i in range(len(self.peers)):
            if self.peers[i].peer_id == peer_id:
                return i
        return -1

    def _endpoint_for_hub_cid(self, cid: Int) -> Tuple[Bool, NetEndpoint]:
        for item in self.hub.endpoint_to_cid.items():
            if item.value == cid:
                return (True, item.key)
        return (False, NetEndpoint())

    def ensure_peer_channel(mut self, ep: NetEndpoint, peer_id: UInt16 = UInt16(0)) -> Int:
        """Returns the existing `CoopPeerChannel` index for `ep` (or `peer_id`), or appends a new channel."""
        var idx = self.find_peer_by_addr(ep)
        if idx >= 0:
            if peer_id != UInt16(0) and self.peers[idx].peer_id == UInt16(0):
                self.peers[idx].peer_id = peer_id
            return idx
        if peer_id != UInt16(0):
            var pidx = self.find_peer_by_id(peer_id)
            if pidx >= 0:
                if Int(self.peers[pidx].addr.port) == 0 and Int(ep.port) > 0:
                    self.peers[pidx].addr = ep
                return pidx
        self.peers.append(CoopPeerChannel(ep, peer_id))
        return len(self.peers) - 1

    def mark_peer_reconnect(mut self, peer_idx: Int):
        """Marks `peers[peer_idx]` as reconnecting (`synced_epoch = 0`) so next `pump_frame` streams catch-up."""
        if peer_idx >= 0 and peer_idx < len(self.peers):
            self.peers[peer_idx].synced_epoch = UInt64(0)
            self.peers[peer_idx].snapshot_reassembly.reset()

    def take_pending_snapshot_apply(
        mut self,
    ) -> Tuple[Bool, UInt64, List[UInt8], List[Tuple[UInt64, UInt64]], List[CoopOp]]:
        """Consumes a reassembled late-join/reconnect snapshot bundle + tail ops for `FlintStudioState` (`#101`)."""
        if not self.has_pending_snapshot_apply:
            return (
                False,
                UInt64(0),
                List[UInt8](),
                List[Tuple[UInt64, UInt64]](),
                List[CoopOp](),
            )
        self.has_pending_snapshot_apply = False
        var ep = self.pending_snapshot_epoch
        var flscnb = self.pending_snapshot_flscnb.copy()
        var binds = self.pending_snapshot_bindings.copy()
        var tails = self.pending_tail_ops_for_world.copy()
        self.pending_snapshot_flscnb.clear()
        self.pending_snapshot_bindings.clear()
        self.pending_tail_ops_for_world.clear()
        return (True, ep, flscnb^, binds^, tails^)

    def install_noise_pfs_session_for_peer(
        mut self,
        mut bridge: StudioCoopBridge,
        addr: NetEndpoint,
        tx_key: AeadKey,
        rx_key: AeadKey,
        remote_peer_id: UInt16,
        remote_auth_client_id: UInt64,
        caps: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
        enforce_ownership: Bool = True,
    ) -> Int:
        """Installs a fail-closed Noise-PFS AEAD session on a specific `CoopPeerChannel` and `bridge` (`#094`/`#101`)."""
        bridge.install_noise_pfs_session(
            tx_key, rx_key, remote_peer_id, remote_auth_client_id, caps, enforce_ownership
        )
        bridge.oplog.enforce_capabilities = True
        bridge.oplog.enforce_ownership = enforce_ownership
        self.noise_pfs_required = True
        self.enforce_ownership_on_noise_pfs = enforce_ownership
        var idx = self.ensure_peer_channel(addr, remote_peer_id)
        self.peers[idx].peer_id = remote_peer_id
        self.peers[idx].noise_session.authenticated = remote_auth_client_id != UInt64(0)
        self.peers[idx].noise_session.auth_client_id = remote_auth_client_id
        self.peers[idx].noise_session.tx_key = tx_key
        self.peers[idx].noise_session.rx_key = rx_key
        self.peers[idx].noise_session.tx_nonce = UInt64(1)
        self.peers[idx].noise_session.rx_replay = ReplayWindow64()
        self.peers[idx].noise_session.caps = caps
        self.peers[idx].noise_session.enforce_ownership = enforce_ownership
        return idx

    def install_noise_pfs_session(
        mut self,
        mut bridge: StudioCoopBridge,
        tx_key: AeadKey,
        rx_key: AeadKey,
        remote_peer_id: UInt16,
        remote_auth_client_id: UInt64,
        caps: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
        enforce_ownership: Bool = True,
    ):
        """Backwards-compatible single-peer convenience wrapper installing a fail-closed Noise-PFS AEAD
        session on `bridge` and this transport's matching `CoopPeerChannel` (`#094`/`#101`)."""
        var ep = self.peers[0].addr if len(self.peers) > 0 else NetEndpoint()
        _ = self.install_noise_pfs_session_for_peer(
            bridge,
            ep,
            tx_key,
            rx_key,
            remote_peer_id,
            remote_auth_client_id,
            caps,
            enforce_ownership,
        )

    def bind_local(mut self, port: Int = 0, loopback_only: Bool = True) -> Bool:
        """Binds the non-blocking `NetHub[UdpSocket]` co-op transport on `port` with fail-closed Noise-PFS."""
        self.close()
        self.hub = NetHub[UdpSocket](UdpSocket(), accept=True)
        var ep = NetEndpoint.ipv4_loopback(port) if loopback_only else NetEndpoint.any_dual_stack(port)
        if not self.hub.transport.bind(ep):
            self.bound = False
            self.local_port = 0
            return False
        if not self._configure_hub_noise():
            self.hub.transport.close()
            self.bound = False
            self.local_port = 0
            return False
        self.bound = True
        self.local_port = self.hub.transport.local_port()
        self._pump_ticks = 0
        return True

    def _has_open_or_pending_handshake(self, ep: NetEndpoint) -> Bool:
        if ep in self.hub.endpoint_to_cid:
            return True
        if self.hub.has_pending_noise_handshake(ep):
            return True
        for i in range(len(self.hub.noise_server_hs_eps)):
            if self.hub.noise_server_hs_eps[i] == ep:
                return True
        return False

    def _initiate_peer_handshake(mut self, ep: NetEndpoint):
        if not self.bound or Int(ep.port) == 0 or self._has_open_or_pending_handshake(ep):
            return
        if not self._ensure_static_key():
            return
        var pin_active = len(self.expected_peer_ed_pub) == ED25519_PUBLIC_BYTES
        _ = self.hub.begin_noise_pfs_connect(
            ep,
            self.static_priv,
            client_id=UInt64(0),
            expected_server_ed_pub=self.expected_peer_ed_pub,
            pattern=NOISE_PATTERN_XX,
            client_ed25519_seed=self.ed_seed,
            require_server_ed25519=pin_active,
        )

    def add_peer(mut self, ep: NetEndpoint, peer_id: UInt16 = UInt16(0)):
        var idx = self.find_peer_by_addr(ep)
        if idx >= 0:
            if peer_id != UInt16(0):
                self.peers[idx].peer_id = peer_id
            return
        self.peers.append(CoopPeerChannel(ep, peer_id))
        if self.bound and Int(ep.port) > 0 and self.local_port <= Int(ep.port):
            self._initiate_peer_handshake(ep)

    def add_peer_ipv4(mut self, a: Int, b: Int, c: Int, d: Int, port: Int, peer_id: UInt16 = UInt16(0)):
        self.add_peer(NetEndpoint.ipv4(a, b, c, d, port), peer_id)

    def authenticated_peer_count(self) -> Int:
        var n = 0
        for cid in range(len(self.hub.chans)):
            if self.hub.is_open(cid) and self.hub.peer_client_id(cid) != UInt64(0):
                n += 1
        return n

    def has_authenticated_session(self) -> Bool:
        return self.authenticated_peer_count() > 0

    def close(mut self):
        if self.bound:
            self.hub.zeroize_secrets()
            self.hub.transport.close()
            self.bound = False
            self.local_port = 0
        for i in range(len(self.peers)):
            self.peers[i].noise_session.authenticated = False
            self.peers[i].noise_session.hub_cid = -1
            self.peers[i].snapshot_reassembly.reset()
        self._pump_ticks = 0

    def _sync_authenticated_peer_channels(mut self, bridge: StudioCoopBridge) -> Int:
        """Synchronizes open Noise-PFS `NetHub` channels with `self.peers` and streams MTU-chunked
        authoritative `.flscnb` snapshots + `coop_to_entity` table + `CoopOpLog.log` tail on new
        authentication or reconnect when `peer.synced_epoch < authoritative_epoch` (`#101`)."""
        var catchup_sent = 0
        for cid in range(len(self.hub.chans)):
            if not self.hub.is_open(cid):
                continue
            var auth_cid = self.hub.peer_client_id(cid)
            if auth_cid == UInt64(0):
                continue
            var ep_r = self._endpoint_for_hub_cid(cid)
            var pidx = self.find_peer_by_cid(cid)
            if pidx < 0 and ep_r[0]:
                pidx = self.ensure_peer_channel(ep_r[1])
            elif pidx < 0:
                self.peers.append(CoopPeerChannel(NetEndpoint(), UInt16(0)))
                pidx = len(self.peers) - 1
            var was_auth = self.peers[pidx].noise_session.authenticated
            var prev_cid = self.peers[pidx].noise_session.hub_cid
            var prev_auth_cid = self.peers[pidx].noise_session.auth_client_id
            if was_auth and (prev_cid != cid or prev_auth_cid != auth_cid):
                # Peer reconnected on a new Noise-PFS channel -> force catch-up re-sync
                self.peers[pidx].synced_epoch = UInt64(0)
                self.peers[pidx].snapshot_reassembly.reset()
            self.peers[pidx].noise_session.authenticated = True
            self.peers[pidx].noise_session.auth_client_id = auth_cid
            self.peers[pidx].noise_session.hub_cid = cid
            if ep_r[0]:
                self.peers[pidx].addr = ep_r[1]

            if (
                self.is_authoritative_host
                and self.authoritative_epoch > UInt64(0)
                and self.peers[pidx].synced_epoch < self.authoritative_epoch
            ):
                var bundle = encode_coop_catchup_bundle(
                    self.authoritative_epoch,
                    self.authoritative_snapshot_flscnb,
                    bridge,
                )
                var tid = self.next_snapshot_transfer_id
                self.next_snapshot_transfer_id += UInt32(1)
                var snap_chunks = encode_coop_snapshot_chunks(
                    self.authoritative_epoch,
                    tid,
                    bundle,
                    COOP_SNAPSHOT_MAX_PAYLOAD_BYTES,
                )
                var all_ok = True
                for si in range(len(snap_chunks)):
                    if self.hub.send_reliable(cid, snap_chunks[si]):
                        self.packets_sent += 1
                        self.snapshot_chunks_sent += 1
                        catchup_sent += 1
                    else:
                        all_ok = False
                        break
                if all_ok and len(bridge.oplog.log) > 0:
                    var tail_chunks = encode_coop_oplog_tail_chunks(
                        self.authoritative_epoch,
                        bridge.oplog.log,
                        COOP_SNAPSHOT_MAX_PAYLOAD_BYTES,
                    )
                    for ti in range(len(tail_chunks)):
                        if self.hub.send_reliable(cid, tail_chunks[ti]):
                            self.packets_sent += 1
                            self.oplog_tail_chunks_sent += 1
                            catchup_sent += 1
                        else:
                            all_ok = False
                            break
                if all_ok:
                    self.peers[pidx].synced_epoch = self.authoritative_epoch
                    self.peers[pidx].catchup_sent_count += 1
                    self.snapshots_sent += 1
        return catchup_sent

    @staticmethod
    def _ensure_authenticated_peer_binding(
        mut bridge: StudioCoopBridge,
        peer_id: UInt16,
        auth_cid: UInt64,
        caps: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
        enforce_ownership: Bool = True,
    ):
        """Binds `peer_id` -> `auth_cid` on first message from a verified Noise-PFS session
        with non-admin default capabilities (`OP_CAP_ALL & ~OP_CAP_ADMIN_ANY_ENTITY`) and
        `enforce_ownership = True` (never overwriting an existing binding, `#094`)."""
        if auth_cid == UInt64(0) or peer_id == UInt16(0):
            return
        if Int(peer_id) in bridge.oplog.peer_client_bindings:
            return
        # Ensure `auth_cid` isn't already bound to a different peer_id
        for item in bridge.oplog.peer_client_bindings.items():
            if item.value == auth_cid and item.key != Int(peer_id):
                return
        bridge.oplog.enforce_capabilities = True
        if enforce_ownership:
            bridge.oplog.enforce_ownership = True
        bridge.oplog.bind_peer_client_id(peer_id, auth_cid, caps)

    def pump_frame(
        mut self,
        mut bridge: StudioCoopBridge,
        mut world: World,
        dt: Float32,
        now_ms: UInt64,
        local_presence: CoopPeerPresence,
        mtu_bytes: Int = EDLT_V2_MTU_BYTES,
    ) -> Tuple[Int, Int, Int]:
        """Per-frame non-blocking multi-peer Noise-PFS `NetHub[UdpSocket]` co-op pump (`#094`/`#101`):
        1) Advances live in-band `Noise_XX` PFS handshakes across all `CoopPeerChannel`s.
        2) On new Noise-PFS channel auth or reconnect (`synced_epoch < authoritative_epoch`),
           streams MTU-chunked (`<= 1100 B`) authoritative `.flscnb` snapshot + `coop_to_entity`
           binding table (`COOP_MSG_SNAPSHOT_CHUNK`) + `CoopOpLog.log` tail (`COOP_MSG_OPLOG_TAIL`).
        3) Transmits live `EDLT` v2 batches & 20 Hz `FLCP` presence heartbeats over authenticated
           Noise-PFS `NetHub` channels (`hub.peer_client_id(cid) != 0`, fail-closed).
        4) Reassembles inbound catch-up snapshots/ID maps/tail ops & ingests live ops strictly
           via `CoopOpLog.apply_remote_authenticated`.
        Returns `(batches_sent, remote_ops_applied, presence_updates_received)`."""
        if not self.bound:
            return (0, 0, 0)
        self._pump_ticks += 1
        var now_f = Float64(now_ms)
        self.hub.poll(now_f)
        for pi in range(len(self.peers)):
            var ep_p = self.peers[pi].addr
            if Int(ep_p.port) > 0 and (self.local_port <= Int(ep_p.port) or self._pump_ticks >= 6):
                self._initiate_peer_handshake(ep_p)
        self.hub.poll(now_f)

        bridge.oplog.enforce_capabilities = True
        if self.enforce_ownership_on_noise_pfs:
            bridge.oplog.enforce_ownership = True

        var catchup_chunks = self._sync_authenticated_peer_channels(bridge)
        var open_auth = self.authenticated_peer_count()
        var sent_batches = 0
        if catchup_chunks > 0:
            sent_batches += catchup_chunks
        if open_auth > 0:
            var batches = bridge.drain_outbound_batches(mtu_bytes)
            for bi in range(len(batches)):
                var sent_any = False
                for cid in range(len(self.hub.chans)):
                    if not self.hub.is_open(cid):
                        continue
                    if self.hub.peer_client_id(cid) == UInt64(0):
                        continue
                    if self.hub.send_reliable(cid, batches[bi]):
                        self.packets_sent += 1
                        sent_any = True
                if sent_any:
                    sent_batches += 1

            var safe_dt = dt if (isfinite(dt) and dt > Float32(0.0)) else Float32(0.0)
            self.presence_accum_sec += safe_dt
            if self.presence_accum_sec >= COOP_PRESENCE_INTERVAL_SEC:
                self.presence_accum_sec = Float32(0.0)
                var pres_pkt = encode_coop_presence_packet(local_presence)
                for cid in range(len(self.hub.chans)):
                    if not self.hub.is_open(cid):
                        continue
                    if self.hub.peer_client_id(cid) == UInt64(0):
                        continue
                    if self.hub.send_reliable(cid, pres_pkt):
                        self.packets_sent += 1
                        self.presence_sent += 1
            if sent_batches > 0 or self.presence_sent > 0:
                self.hub.poll(now_f)

        var remote_ops = 0
        var pres_rx = 0
        for cid in range(len(self.hub.chans)):
            if not self.hub.is_open(cid):
                continue
            var auth_cid = self.hub.peer_client_id(cid)
            var pidx = self.find_peer_by_cid(cid)
            while True:
                var msg = self.hub.pop_reliable(cid)
                if not msg[0]:
                    break
                self.packets_received += 1
                if auth_cid == UInt64(0):
                    self.unauthenticated_packets_dropped += 1
                    bridge.noise_auth_rejected += 1
                    continue
                if pidx >= 0:
                    self.peers[pidx].last_rx_ms = now_ms
                ref pkt = msg[1]
                var dec_pres = decode_coop_presence_packet(pkt)
                if dec_pres[0]:
                    if pidx >= 0 and dec_pres[1].peer_id != UInt16(0):
                        self.peers[pidx].peer_id = dec_pres[1].peer_id
                    bridge.upsert_remote_presence(dec_pres[1])
                    self.presence_received += 1
                    pres_rx += 1
                    continue
                # Catch-up snapshot chunks & oplog tail (`FLCS`, `#101`)
                if (
                    len(pkt) >= 5
                    and pkt[0] == _FLCS_B0
                    and pkt[1] == _FLCS_B1
                    and pkt[2] == _FLCS_B2
                    and pkt[3] == _FLCS_B3
                ):
                    if pkt[4] == COOP_MSG_SNAPSHOT_CHUNK:
                        var sc = decode_coop_snapshot_chunk(pkt)
                        if sc[0]:
                            self.snapshot_chunks_received += 1
                            if pidx < 0:
                                var ep_r = self._endpoint_for_hub_cid(cid)
                                pidx = self.ensure_peer_channel(ep_r[1] if ep_r[0] else NetEndpoint())
                                self.peers[pidx].noise_session.authenticated = True
                                self.peers[pidx].noise_session.auth_client_id = auth_cid
                                self.peers[pidx].noise_session.hub_cid = cid
                            var done_r = self.peers[pidx].snapshot_reassembly.push_chunk(
                                sc[1], sc[2], sc[3], sc[4], sc[5], sc[6]
                            )
                            if done_r[0]:
                                var dec_b = decode_coop_catchup_bundle(done_r[1])
                                if dec_b[0]:
                                    var snap_ep = dec_b[1]
                                    for bi in range(len(dec_b[3])):
                                        var b_cid = dec_b[3][bi][0]
                                        var b_bits = dec_b[3][bi][1]
                                        if b_cid != UInt64(0):
                                            bridge.coop_to_entity[b_cid] = b_bits
                                            bridge.entity_to_coop[b_bits] = b_cid
                                    self.pending_snapshot_epoch = snap_ep
                                    self.pending_snapshot_flscnb = dec_b[2].copy()
                                    self.pending_snapshot_bindings = dec_b[3].copy()
                                    self.has_pending_snapshot_apply = True
                                    self.local_synced_epoch = max(self.local_synced_epoch, snap_ep)
                                    self.peers[pidx].synced_epoch = max(self.peers[pidx].synced_epoch, snap_ep)
                                    self.peers[pidx].catchup_received_count += 1
                                    self.snapshots_received += 1
                        continue
                    if pkt[4] == COOP_MSG_OPLOG_TAIL:
                        var tc = decode_coop_oplog_tail_chunk(pkt)
                        if tc[0]:
                            self.oplog_tail_chunks_received += 1
                            ref tail_ops = tc[4]
                            for oi in range(len(tail_ops)):
                                ref op = tail_ops[oi]
                                if op.hlc.peer_id == bridge.oplog.peer_id:
                                    continue
                                if pidx >= 0 and self.peers[pidx].peer_id == UInt16(0) and op.hlc.peer_id != UInt16(0):
                                    self.peers[pidx].peer_id = op.hlc.peer_id
                                Self._ensure_authenticated_peer_binding(bridge, op.hlc.peer_id, auth_cid)
                                if not bridge.oplog.apply_remote_authenticated(op, auth_cid, now_ms):
                                    continue
                                bridge.remote_ops_applied += 1
                                _ = bridge.apply_verified_remote_op(world, op)
                                if self.has_pending_snapshot_apply:
                                    self.pending_tail_ops_for_world.append(op.copy())
                                remote_ops += 1
                                self.authenticated_ops_applied += 1
                        continue
                if bridge.noise_pfs_enabled and len(pkt) >= 4 and pkt[0] == UInt8(0x46) and pkt[1] == UInt8(0x4E):
                    var n_app = bridge.ingest_remote_batch(world, pkt, now_ms)
                    remote_ops += n_app
                    self.authenticated_ops_applied += n_app
                    continue
                var ops = decode_edlt_v2_batch(pkt)
                for oi in range(len(ops)):
                    ref op = ops[oi]
                    if pidx >= 0 and self.peers[pidx].peer_id == UInt16(0) and op.hlc.peer_id != UInt16(0):
                        self.peers[pidx].peer_id = op.hlc.peer_id
                    Self._ensure_authenticated_peer_binding(bridge, op.hlc.peer_id, auth_cid)
                    if not bridge.oplog.apply_remote_authenticated(op, auth_cid, now_ms):
                        self.unauthenticated_packets_dropped += 1
                        bridge.noise_auth_rejected += 1
                        continue
                    bridge.remote_ops_applied += 1
                    _ = bridge.apply_verified_remote_op(world, op)
                    remote_ops += 1
                    self.authenticated_ops_applied += 1
        return (sent_batches, remote_ops, pres_rx)

    def __deinit__(deinit self):
        zeroize_bytes(self.static_priv)
        zeroize_bytes(self.ed_seed)
        self.close()


def establish_coop_noise_pfs_transport_pair(
    mut bridge_a: StudioCoopBridge,
    mut transport_a: StudioCoopTransport,
    mut bridge_b: StudioCoopBridge,
    mut transport_b: StudioCoopTransport,
    static_priv_a: List[UInt8],
    static_priv_b: List[UInt8],
    ed_seed_a: List[UInt8] = List[UInt8](),
    ed_seed_b: List[UInt8] = List[UInt8](),
    caps_for_a: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
    caps_for_b: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
    enforce_ownership: Bool = True,
) -> Bool:
    """Runs a mutual Noise-PFS handshake across `(bridge_a, transport_a)` and `(bridge_b, transport_b)`
    with non-admin default capabilities (`OP_CAP_ALL & ~OP_CAP_ADMIN_ANY_ENTITY`) and
    `enforce_ownership = True` + fail-closed `apply_remote_authenticated` (`#094`)."""
    if not establish_coop_noise_pfs_pair(
        bridge_a,
        bridge_b,
        static_priv_a,
        static_priv_b,
        ed_seed_a,
        ed_seed_b,
        caps_for_a,
        caps_for_b,
        enforce_ownership,
    ):
        return False
    bridge_a.oplog.enforce_capabilities = True
    bridge_b.oplog.enforce_capabilities = True
    bridge_a.oplog.enforce_ownership = enforce_ownership
    bridge_b.oplog.enforce_ownership = enforce_ownership
    transport_a.noise_pfs_required = True
    transport_b.noise_pfs_required = True
    transport_a.enforce_ownership_on_noise_pfs = enforce_ownership
    transport_b.enforce_ownership_on_noise_pfs = enforce_ownership
    return True


def pump_nethub_coop_authenticated[
    T: NetTransport & Deinitable
](
    mut hub: NetHub[T],
    mut bridge: StudioCoopBridge,
    mut world: World,
    now_ms: UInt64,
    enforce_ownership: Bool = True,
    mtu_bytes: Int = EDLT_V2_MTU_BYTES,
) -> Tuple[Int, Int, Int]:
    """Pumps `StudioCoopBridge` over a Noise-PFS authenticated `NetHub[T]` (`#094`),
    routing every inbound `EDLT` v2 op strictly through `CoopOpLog.apply_remote_authenticated`
    using the transport-verified `hub.peer_client_id(cid)` with `enforce_ownership = True` by default.

    Returns `(batches_sent, authenticated_ops_applied, rejected_ops)`.
    """
    hub.poll(Float64(now_ms))
    bridge.oplog.enforce_capabilities = True
    bridge.oplog.enforce_ownership = enforce_ownership

    var sent_batches = 0
    var batches = bridge.drain_outbound_batches(mtu_bytes)
    for bi in range(len(batches)):
        var sent_any = False
        for cid in range(len(hub.chans)):
            if not hub.is_open(cid):
                continue
            if hub.peer_client_id(cid) == UInt64(0):
                continue
            if hub.send_reliable(cid, batches[bi]):
                sent_any = True
        if sent_any:
            sent_batches += 1
    if sent_batches > 0:
        hub.poll(Float64(now_ms))

    var applied = 0
    var rejected = 0
    for cid in range(len(hub.chans)):
        if not hub.is_open(cid):
            continue
        var auth_cid = hub.peer_client_id(cid)
        while True:
            var msg = hub.pop_reliable(cid)
            if not msg[0]:
                break
            if auth_cid == UInt64(0):
                bridge.noise_auth_rejected += 1
                rejected += 1
                continue
            ref pkt = msg[1]
            var dec_pres = decode_coop_presence_packet(pkt)
            if dec_pres[0]:
                bridge.upsert_remote_presence(dec_pres[1])
                continue
            # If the bridge itself sealed an FNCP envelope, ingest via Noise-PFS path
            if bridge.noise_pfs_enabled and len(pkt) >= 4 and pkt[0] == UInt8(0x46) and pkt[1] == UInt8(0x4E):
                var n_app = bridge.ingest_remote_batch(world, pkt, now_ms)
                applied += n_app
                if n_app == 0:
                    rejected += 1
                continue
            # Otherwise verify each EDLT v2 op strictly against NetHub's authenticated client_id
            var ops = decode_edlt_v2_batch(pkt)
            for oi in range(len(ops)):
                ref op = ops[oi]
                if not bridge.oplog.apply_remote_authenticated(op, auth_cid, now_ms):
                    bridge.noise_auth_rejected += 1
                    rejected += 1
                    continue
                bridge.remote_ops_applied += 1
                _ = bridge.apply_verified_remote_op(world, op)
                applied += 1
    return (sent_batches, applied, rejected)
