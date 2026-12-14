"""Flint Studio Live Multi-User Co-op UDP Transport & Unified Undo/Env/Tweak Controller
(`flint.studio.coop_controller`).

Extracted out of `studio_app.mojo` to provide:
  - `StudioCoopTransport`: non-blocking Pure-Mojo `UdpSocket` send/recv pump + 20 Hz
    `CoopPeerPresence` heartbeat framing (`FLCP` magic) and `EDLT` v2 MTU batch delivery.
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
from flint.ecs.entity import Entity
from flint.ecs.world import World
from flint.net.coop_oplog import (
    CoopPeerPresence,
    EDLT_V2_MTU_BYTES,
    OP_CAP_ALL,
    decode_edlt_v2_batch,
)
from flint.net.crypto import AeadKey
from flint.net.hub import NetHub
from flint.net.socket_udp import DatagramView, NetEndpoint, NetTransport, UdpSocket
from flint.studio.studio_scene_io import StudioArtEnvState
from flint.studio.studio_undo import (
    StudioCoopBridge,
    apply_coop_edlt_v2_to_world,
    establish_coop_noise_pfs_pair,
)

comptime COOP_PRESENCE_INTERVAL_SEC: Float32 = 0.05  # 20 Hz viewport presence heartbeat
comptime _FLCP_B0: UInt8 = 0x46  # 'F'
comptime _FLCP_B1: UInt8 = 0x4C  # 'L'
comptime _FLCP_B2: UInt8 = 0x43  # 'C'
comptime _FLCP_B3: UInt8 = 0x50  # 'P'


def _coop_fmt_3dp(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(1000.0) + Float32(0.5))
    var frac = scaled % 1000
    var fs = String(frac)
    if frac < 10:
        fs = "00" + fs
    elif frac < 100:
        fs = "0" + fs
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


struct StudioCoopTransport(Movable):
    """Non-blocking `UdpSocket` transport pumping `StudioCoopBridge` `EDLT` v2 op batches
    and 20 Hz `CoopPeerPresence` heartbeats directly inside Studio's frame loop."""
    var socket: UdpSocket
    var bound: Bool
    var local_port: Int
    var peers: List[NetEndpoint]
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

    def __init__(out self):
        self.socket = UdpSocket()
        self.bound = False
        self.local_port = 0
        self.peers = List[NetEndpoint]()
        self.presence_accum_sec = Float32(0.0)
        self.packets_sent = 0
        self.packets_received = 0
        self.presence_sent = 0
        self.presence_received = 0
        self.last_applied_env_patch = String("")
        self.noise_pfs_required = False
        self.enforce_ownership_on_noise_pfs = True
        self.authenticated_ops_applied = 0
        self.unauthenticated_packets_dropped = 0

    def install_noise_pfs_session(
        mut self,
        mut bridge: StudioCoopBridge,
        tx_key: AeadKey,
        rx_key: AeadKey,
        remote_peer_id: UInt16,
        remote_auth_client_id: UInt64,
        caps: UInt32 = OP_CAP_ALL,
        enforce_ownership: Bool = True,
    ):
        """Installs a fail-closed Noise-PFS AEAD session on `bridge` and this transport (`#094`),
        defaulting `enforce_ownership = True` and `enforce_capabilities = True`."""
        bridge.install_noise_pfs_session(
            tx_key, rx_key, remote_peer_id, remote_auth_client_id, caps
        )
        bridge.oplog.enforce_capabilities = True
        bridge.oplog.enforce_ownership = enforce_ownership
        self.noise_pfs_required = True
        self.enforce_ownership_on_noise_pfs = enforce_ownership

    def bind_local(mut self, port: Int = 0, loopback_only: Bool = True) -> Bool:
        """Binds the non-blocking UDP co-op socket on `port` (`0` = OS-assigned ephemeral port)."""
        self.close()
        var ep = NetEndpoint.ipv4_loopback(port) if loopback_only else NetEndpoint.any_dual_stack(port)
        if not self.socket.bind(ep):
            self.bound = False
            self.local_port = 0
            return False
        self.bound = True
        self.local_port = self.socket.local_port()
        return True

    def add_peer(mut self, ep: NetEndpoint):
        for i in range(len(self.peers)):
            if self.peers[i] == ep:
                return
        self.peers.append(ep)

    def add_peer_ipv4(mut self, a: Int, b: Int, c: Int, d: Int, port: Int):
        self.add_peer(NetEndpoint.ipv4(a, b, c, d, port))

    def close(mut self):
        if self.bound:
            self.socket.close()
            self.bound = False
            self.local_port = 0

    def pump_frame(
        mut self,
        mut bridge: StudioCoopBridge,
        mut world: World,
        dt: Float32,
        now_ms: UInt64,
        local_presence: CoopPeerPresence,
        mtu_bytes: Int = EDLT_V2_MTU_BYTES,
    ) -> Tuple[Int, Int, Int]:
        """Per-frame non-blocking co-op UDP pump:
        1) Drains `bridge.drain_outbound_batches(mtu_bytes)` and transmits to all peers.
        2) Sends 20 Hz `FLCP` `CoopPeerPresence` heartbeat to all peers.
        3) Receives inbound datagrams, routing `FLCP` -> `upsert_remote_presence` and
           `EDLT` v2 -> `ingest_remote_batch`.
        Returns `(batches_sent, remote_ops_applied, presence_updates_received)`."""
        if not self.bound:
            return (0, 0, 0)
        var sent_batches = 0
        if len(self.peers) > 0:
            var batches = bridge.drain_outbound_batches(mtu_bytes)
            for bi in range(len(batches)):
                for pi in range(len(self.peers)):
                    if self.socket.send_to(self.peers[pi], batches[bi]):
                        self.packets_sent += 1
                sent_batches += 1

            var safe_dt = dt if (isfinite(dt) and dt > Float32(0.0)) else Float32(0.0)
            self.presence_accum_sec += safe_dt
            if self.presence_accum_sec >= COOP_PRESENCE_INTERVAL_SEC:
                self.presence_accum_sec = Float32(0.0)
                var pres_pkt = encode_coop_presence_packet(local_presence)
                for pi in range(len(self.peers)):
                    if self.socket.send_to(self.peers[pi], pres_pkt):
                        self.packets_sent += 1
                        self.presence_sent += 1

        var views = List[DatagramView]()
        var n_rx = self.socket.recv_batch(views)
        var remote_ops = 0
        var pres_rx = 0
        for vi in range(n_rx):
            ref v = views[vi]
            if v.length <= 0 or v.data_ptr == 0:
                continue
            self.packets_received += 1
            var pkt = List[UInt8](capacity=v.length)
            for bi in range(v.length):
                pkt.append(v.byte_at(bi))
            var dec_pres = decode_coop_presence_packet(pkt)
            if dec_pres[0]:
                bridge.upsert_remote_presence(dec_pres[1])
                self.presence_received += 1
                pres_rx += 1
            else:
                if self.noise_pfs_required and not bridge.noise_pfs_enabled:
                    self.unauthenticated_packets_dropped += 1
                    continue
                if bridge.noise_pfs_enabled:
                    bridge.oplog.enforce_capabilities = True
                    if self.enforce_ownership_on_noise_pfs:
                        bridge.oplog.enforce_ownership = True
                var n_app = bridge.ingest_remote_batch(world, pkt, now_ms)
                remote_ops += n_app
                if bridge.noise_pfs_enabled:
                    self.authenticated_ops_applied += n_app
        return (sent_batches, remote_ops, pres_rx)

    def __deinit__(deinit self):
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
    caps_for_a: UInt32 = OP_CAP_ALL,
    caps_for_b: UInt32 = OP_CAP_ALL,
    enforce_ownership: Bool = True,
) -> Bool:
    """Runs a mutual Noise-PFS handshake across `(bridge_a, transport_a)` and `(bridge_b, transport_b)`
    and enforces `enforce_ownership = True` + fail-closed `apply_remote_authenticated` by default (`#094`)."""
    if not establish_coop_noise_pfs_pair(
        bridge_a,
        bridge_b,
        static_priv_a,
        static_priv_b,
        ed_seed_a,
        ed_seed_b,
        caps_for_a,
        caps_for_b,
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
                var e_bits_opt = bridge.coop_to_entity.get(op.entity_id)
                if e_bits_opt:
                    var eh = Entity.from_bits(e_bits_opt.value())
                    if world.is_alive(eh):
                        _ = apply_coop_edlt_v2_to_world(world, eh, op)
                applied += 1
    return (sent_batches, applied, rejected)
