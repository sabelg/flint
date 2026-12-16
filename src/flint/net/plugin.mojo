"""Flint v5 Networking Plugin & ECS Component Schemas (`flint.net.plugin`).

Provides:
- `NetConfigResource`: networking mode (`OFFLINE`, `SERVER`, `CLIENT`, `VIRTUAL`),
  tick rate, virtual/wall clock, and packet telemetry.
- `NetReplicationResource`: `Resource` owning `SnapshotReplicator`,
  `SnapshotClientReceiver`, `SnapshotInterpolationBuffer`, `LagCompHistory`, and
  `net_id <-> Entity` lookup map.
- `NetTransportResource`: RAII `Resource` holding lazy `List`-boxed `NetHub[UdpSocket]`
  and `NetHub[VirtualEndpoint]` transports (zero OS sockets opened unless bound).
- Generic `NetHubResource[T]`, `RollbackSessionResource[InputT]`, and
  `PredictionResource[InputT]` wrappers.
- 3 POD `SerializableComponent` ECS schemas:
  `NetworkIdentityComponent`, `ReplicationComponent`, `RollbackInputComponent`.
- `register_net_components(mut world: World)` & `register_net_codecs(mut reg: ComponentRegistry)`.
- `NetPlugin`: polls hubs & applies client snapshots in `STAGE_FIRST`, records
  `LagCompHistory` in `STAGE_FIXED_UPDATE`, syncs replicated entities & sends
  AOI snapshot packets in `STAGE_POST_UPDATE` (after `TransformPlugin`), and
  closes transports cleanly in `STAGE_SHUTDOWN`.

Client/server session features:
- Spawn-on-first-sight: a snapshot for an unknown `net_id` builds the entity through the
  `NetSpawnFn` registered for its replicated `prefab_id` (`register_spawn_hook`), or a default
  `LocalTransform + GlobalTransform + ReplicationComponent` entity; server despawns remove it.
- Interpolation: with `NetConfigResource.interp_delay_ms > 0`, remote entities render from the
  `SnapshotInterpolationBuffer` on the server clock (`0` keeps legacy snap-to-latest).
- Input upstream: `submit_local_input(tick, bytes)` sends tick-stamped input frames with
  `input_redundancy`-deep redundancy; the server drains them with `pop_client_input(cid)`, which
  acks the tick so `PredictionResource.reconcile_from_server` can rewind/replay.
- Authority: client-authoritative state (`NET_AUTHORITY_CLIENT`/`SHARED`, owned, `is_local`) is
  sent upstream and only accepted when the sender peer owns the entity; RPCs that target an
  entity are only accepted from its owner.
- Extra POD components: `register_net_pod_component[C](rep, slot)` replicates up to
  `REPL_EXTRA_SLOTS` `NetPodComponent`s per entity (bit-packed, sent only when changed vs. the
  client's acked baseline). Reliable RPCs: `send_rpc` / `drain_rpcs`.
- Peer ids: the server is peer `0`; the client on channel `cid` is peer `cid + 1`
  (`net_peer_id_for_client`), announced to it with a reliable welcome message.
"""
from std.collections import Dict, List
from std.ffi import external_call
from std.math import isfinite, max, min
from std.reflection import reflect
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FixedTime,
    FrameTime,
    Resource,
    Resources,
    STAGE_FIRST,
    STAGE_FIXED_UPDATE,
    STAGE_POST_UPDATE,
    STAGE_PRE_UPDATE,
    STAGE_SHUTDOWN,
    STAGE_UPDATE,
    SystemFn,
    _StageGraph,
)
from flint.assets.json import JsonDocument
from flint.core.detsort import mix64
from flint.core.jobs import JobPool
from flint.core.math import Vec3, Quat
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import (
    ComponentBitSet,
    Entity,
    EntityRecord,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.ecs.world import Component
from flint.gameplay.combat import CombatStateComponent
from flint.net.bitpack import BitReader, BitWriter
from flint.net.crypto import AeadKey, zeroize_bytes
from flint.net.hub import NetHub
from flint.net.kex import (
    ED25519_PUBLIC_BYTES,
    ED25519_SEED_BYTES,
    NOISE_PATTERN_XX,
    X25519_KEY_BYTES,
    ed25519_public_key,
    fill_secure_random,
    is_all_zero,
    issue_connect_token,
    x25519_public_key,
)
from flint.net.lag_comp import HitboxPose, LagCompHistory
from flint.net.matchmaking import (
    MatchmakingQueue,
    ProvisionedMatchRoom,
    provision_room_from_match,
)
from flint.net.prediction import (
    ClientPredictionBuffer,
    PredictedState,
    PredictionStepper,
)
from flint.net.rep_graph import (
    REP_OP_REMOVE,
    REP_OP_UPDATE,
    RepChunkAssembler,
    RepGraphUpdate,
    ReplicationGraph,
    SparseClientEntityStore,
    SparseClientPose,
)
from flint.net.replicator import (
    REPL_EXTRA_SLOTS,
    ReplicatedEntity,
    SnapshotClientReceiver,
    SnapshotInterpolationBuffer,
    SnapshotReplicator,
)
from flint.net.rollback import (
    ROLLBACK_SNAPSHOT_MASK,
    ROLLBACK_SNAPSHOT_RING,
    ClockPacer,
    EcsColumnSpanBinding,
    EcsRollbackArena,
    PhysicsFlatBodyState,
    PhysicsRollbackAdapter,
    RollbackInput,
    RollbackSession,
    RollbackWorld,
    SnapshotReader,
    VisualSmoother,
    _ChunkSnapshotMeta,
    _CustomBinColSnapshot,
    _SparseSetSnapshot,
)
from flint.net.room import (
    ROOM_MAX_DYNAMIC_PEERS,
    ROOM_MAX_PEERS,
    RelayedTransport,
    RoomCode,
    RoomDirectoryRelay,
    RoomSession,
)
from flint.net.socket_udp import NetEndpoint, NetTransport, UdpSocket
from flint.net.spectator_fanout import CameraPathKnot, SpectatorFanoutChannel
from flint.net.virtual_sim import VirtualEndpoint
from flint.net.voip import VoipChannelPacket, VoipPeerAoi, filter_voip_aoi_recipients
from flint.net.ws_transport import (
    DataChannelFrame,
    SCTP_PPID_WEBRTC_BINARY,
    UDP_DEMUX_DTLS,
    UDP_DEMUX_STUN,
    WebBridgeGateway,
    WebRtcTransportSession,
    WsTransport,
    classify_udp_datagram,
)
from flint.audio.voip_plugin import VoipRuntimeResource
from flint.physics.events import CachedContact
from flint.physics.plugin import RigidBodyComponent
from flint.physics.world import PhysicsWorld
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    SerializableComponent,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

comptime NET_MODE_OFFLINE: Int = 0
comptime NET_MODE_SERVER: Int = 1
comptime NET_MODE_CLIENT: Int = 2
comptime NET_MODE_VIRTUAL: Int = 3

comptime NET_AUTHORITY_SERVER: UInt8 = 0
comptime NET_AUTHORITY_CLIENT: UInt8 = 1
comptime NET_AUTHORITY_SHARED: UInt8 = 2
comptime _NET_SNAP_ACK_MAGIC: UInt16 = 0x4135
comptime _NET_INPUT_MAGIC: UInt16 = 0x4936  # client -> server tick-stamped input frames (raw)
comptime _NET_CSTATE_MAGIC: UInt16 = 0x5336  # client -> server client-authoritative state (raw)
comptime _NET_MSG_MAGIC: UInt16 = 0x4D36  # reliable envelope
comptime _NET_VOIP_MAGIC: UInt16 = 0x5636  # unreliable sequenced VOIP datagram
comptime _NET_RG_CHUNK_MAGIC: UInt16 = 0x4736  # ReplicationGraph MTU snapshot chunk
comptime _NET_RG_ACK_MAGIC: UInt16 = 0x4836  # ReplicationGraph client sequence ACK
comptime _NET_MSG_WELCOME: UInt8 = 1
comptime _NET_MSG_RPC: UInt8 = 2
comptime NET_INPUT_RING: Int = 64
comptime NET_SERVER_INPUT_QUEUE: Int = 128
comptime NET_INPUT_MAX_BYTES: Int = 255
comptime NET_RPC_TARGET_NONE: Int = -1
comptime NET_PEER_ALL: Int = -1

comptime NetSpawnFn = def(Pointer[World, MutAnyOrigin], UInt32, Int) thin -> UInt64
"""Client spawn hook: `(world, prefab_id, net_id) -> Entity.to_bits()`. `NetworkIdentityComponent`
is inserted/overwritten by the plugin afterwards."""
comptime NetPodEncodeFn = def(Pointer[World, MutAnyOrigin], UInt64, Int) thin -> Bool
comptime NetPodDecodeFn = def(Pointer[World, MutAnyOrigin], UInt64, Int) thin -> Bool


trait NetPodComponent(Component):
    """Plain-old-data ECS component replicated as an extra snapshot payload slot."""
    def net_encode(self, mut writer: BitWriter): ...

    @staticmethod
    def net_decode(mut reader: BitReader) -> Self: ...


def _pod_encode[C: NetPodComponent](
    world_ptr: Pointer[World, MutAnyOrigin], entity_bits: UInt64, writer_addr: Int
) -> Bool:
    ref world = world_ptr[unsafe_offset=0]
    var c_opt = world.get_ptr[C](Entity.from_bits(entity_bits))
    if not c_opt:
        return False
    var wp = Pointer[BitWriter, MutAnyOrigin](unsafe_from_address=writer_addr)
    c_opt.value()[unsafe_offset=0].net_encode(wp[unsafe_offset=0])
    return True


def _pod_decode[C: NetPodComponent](
    world_ptr: Pointer[World, MutAnyOrigin], entity_bits: UInt64, reader_addr: Int
) -> Bool:
    ref world = world_ptr[unsafe_offset=0]
    var e = Entity.from_bits(entity_bits)
    if not world.is_alive(e):
        return False
    var rp = Pointer[BitReader, MutAnyOrigin](unsafe_from_address=reader_addr)
    var v = C.net_decode(rp[unsafe_offset=0])
    if rp[unsafe_offset=0].overflowed:
        return False
    var c_opt = world.get_ptr_mut[C](e)
    if c_opt:
        c_opt.value()[unsafe_offset=0] = v^
        return True
    return world.insert[C](e, v^)


def _noop_pod_encode(
    _world_ptr: Pointer[World, MutAnyOrigin], _entity_bits: UInt64, _addr: Int
) -> Bool:
    return False


def _noop_pod_decode(
    _world_ptr: Pointer[World, MutAnyOrigin], _entity_bits: UInt64, _addr: Int
) -> Bool:
    return False


def default_net_spawn(
    world_ptr: Pointer[World, MutAnyOrigin], prefab_id: UInt32, net_id: Int
) -> UInt64:
    """Default client spawn: `LocalTransform + GlobalTransform + ReplicationComponent`."""
    _ = prefab_id
    _ = net_id
    ref world = world_ptr[unsafe_offset=0]
    var e = world.spawn()
    _ = world.insert[LocalTransform](e, LocalTransform(Vec3()))
    _ = world.insert[GlobalTransform](e, GlobalTransform())
    _ = world.insert[ReplicationComponent](e, ReplicationComponent())
    return e.to_bits()


@always_inline
def net_peer_id_for_client(cid: Int) -> Int:
    """Peer id the server assigns to the client on channel `cid` (server itself is peer 0)."""
    return cid + 1


@fieldwise_init
struct NetRpcMessage(Copyable, Movable):
    """Reliable remote procedure call / event (validated against entity ownership on the server)."""
    var from_peer: Int
    var rpc_id: UInt16
    var target_net_id: Int
    var payload: List[UInt8]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@always_inline
def _f32_s(v: Float32) -> String:
    return String(Float64(v))


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------

struct NetConfigResource(Resource, Copyable, ImplicitlyCopyable, Movable):
    """Network mode, topology configuration, clock, and telemetry counters."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.net.NetConfigResource")
    var mode: Int
    var max_entities: Int
    var max_clients: Int
    var world_bounds: Float32
    var chunk_size: Float32
    var tick_hz: Float64
    var snapshot_phase: Float64
    var snapshot_due: Bool
    var now_ms: Float64
    var local_peer_id: Int
    var last_server_tick: UInt16
    var packets_sent: UInt64
    var packets_received: UInt64
    var interp_delay_ms: Float64
    var input_redundancy: Int
    var predict_owned_entities: Bool
    var use_replication_graph: Bool
    var clock_time_scale: Float32
    var clock_step_delta: Int

    def __init__(
        out self,
        mode: Int = NET_MODE_OFFLINE,
        max_entities: Int = 512,
        max_clients: Int = 16,
        world_bounds: Float32 = 512.0,
        chunk_size: Float32 = 64.0,
        tick_hz: Float64 = 60.0,
        local_peer_id: Int = 0,
    ):
        self.mode = mode
        self.max_entities = max_entities
        self.max_clients = max_clients
        self.world_bounds = world_bounds
        self.chunk_size = chunk_size
        self.tick_hz = tick_hz
        self.snapshot_phase = 0
        self.snapshot_due = False
        self.now_ms = 0.0
        self.local_peer_id = local_peer_id
        self.last_server_tick = 0
        self.packets_sent = 0
        self.packets_received = 0
        # `> 0`: remote entities render from the interpolation buffer this far behind the server.
        self.interp_delay_ms = 0.0
        # Input frames repeated per upstream packet (survives `input_redundancy - 1` lost packets).
        self.input_redundancy = 8
        # Owned, server-authoritative entities are marked `is_local` (predicted by the game via
        # `PredictionResource`) and are not overwritten by snapshots/interpolation.
        self.predict_owned_entities = False
        # v7 default: server sends sparse CoW chunked `ReplicationGraph` snapshots (`_NET_RG_CHUNK_MAGIC`).
        self.use_replication_graph = True
        self.clock_time_scale = Float32(1.0)
        self.clock_step_delta = 0


struct NetReplicationResource(Resource, Movable):
    """Owns AOI `SnapshotReplicator`, client receiver, interpolation buffer, and `LagCompHistory`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.net.NetReplicationResource")
    var replicator: SnapshotReplicator
    var receiver: SnapshotClientReceiver
    var interp: SnapshotInterpolationBuffer
    var sparse_store: SparseClientEntityStore
    var lag_comp: LagCompHistory
    var net_id_to_entity: Dict[Int, UInt64]
    # Spawn hooks (client)
    var spawn_hook_prefabs: List[UInt32]
    var spawn_hook_fns: List[NetSpawnFn]
    var default_spawn_fn: NetSpawnFn
    # Extra POD component slots
    var pod_slot_used: List[Bool]
    var pod_encode_fns: List[NetPodEncodeFn]
    var pod_decode_fns: List[NetPodDecodeFn]
    # Interpolation on the server clock (client)
    var interp_scratch: List[ReplicatedEntity]
    var has_clock_offset: Bool
    var clock_offset_ms: Float64
    var has_server_clock: Bool
    var last_raw_server_ms: UInt32
    var server_clock_ms: Float64
    # Input upstream (client)
    var local_input_ticks: List[Int]
    var local_input_data: List[List[UInt8]]
    var input_packets_sent: Int
    # Input downstream (server), indexed by channel id
    var client_input_ticks: List[List[Int]]
    var client_input_data: List[List[List[UInt8]]]
    var client_last_input_tick: List[Int]
    var client_acked_input_seq: List[Int]
    var peer_welcomed: List[Bool]
    # Reliable RPCs
    var rpc_out_peer: List[Int]
    var rpc_out_bytes: List[List[UInt8]]
    var rpc_in: List[NetRpcMessage]
    # Telemetry
    var rejected_writes: Int
    var accepted_writes: Int
    var rejected_rpcs: Int
    var spawned_remote: Int
    # Live VOIP AOI relay state & ReplicationGraph tick telemetry
    var voip_peer_pos: Dict[Int, Vec3]
    var voip_peer_team: Dict[Int, UInt16]
    var voip_peer_talker: Dict[Int, UInt32]
    var voip_peer_muted: Dict[Int, Bool]
    var voip_peer_radio: Dict[Int, Bool]
    var voip_packets_sent: Int
    var voip_packets_relayed: Int
    var voip_packets_received: Int
    var voip_spoofs_corrected: Int
    var rg_chunks_sent: Int
    var rg_snapshots_applied: Int
    var clock_pacer: ClockPacer
    # v10: Session-provisioned VOIP AEAD key + base nonce salt (per-talker derived via `voip_talker_nonce_salt`)
    var voip_session_key: AeadKey
    var voip_session_salt: UInt32
    var voip_session_key_ready: Bool

    def __init__(
        out self,
        max_entities: Int = 512,
        max_clients: Int = 16,
        world_bounds: Float32 = 512.0,
        chunk_size: Float32 = 64.0,
    ):
        self.replicator = SnapshotReplicator(
            max_entities=max_entities,
            max_clients=max_clients,
            world_bounds=world_bounds,
            chunk_size=chunk_size,
        )
        self.receiver = SnapshotClientReceiver(
            max_entities=max_entities,
            world_bounds=world_bounds,
            chunk_size=chunk_size,
        )
        self.interp = SnapshotInterpolationBuffer(max_entities=max_entities)
        self.sparse_store = SparseClientEntityStore(interp_capacity=16)
        self.lag_comp = LagCompHistory(max_entities=max_entities)
        self.net_id_to_entity = Dict[Int, UInt64]()
        self.spawn_hook_prefabs = List[UInt32]()
        self.spawn_hook_fns = List[NetSpawnFn]()
        self.default_spawn_fn = default_net_spawn
        self.pod_slot_used = List[Bool](length=REPL_EXTRA_SLOTS, fill=False)
        self.pod_encode_fns = List[NetPodEncodeFn]()
        self.pod_decode_fns = List[NetPodDecodeFn]()
        for _ in range(REPL_EXTRA_SLOTS):
            self.pod_encode_fns.append(_noop_pod_encode)
            self.pod_decode_fns.append(_noop_pod_decode)
        self.interp_scratch = List[ReplicatedEntity]()
        self.has_clock_offset = False
        self.clock_offset_ms = 0.0
        self.has_server_clock = False
        self.last_raw_server_ms = 0
        self.server_clock_ms = 0.0
        self.local_input_ticks = List[Int]()
        self.local_input_data = List[List[UInt8]]()
        self.input_packets_sent = 0
        var mc = max(1, max_clients)
        self.client_input_ticks = List[List[Int]](capacity=mc)
        self.client_input_data = List[List[List[UInt8]]](capacity=mc)
        for _ in range(mc):
            self.client_input_ticks.append(List[Int]())
            self.client_input_data.append(List[List[UInt8]]())
        self.client_last_input_tick = List[Int](length=mc, fill=-1)
        self.client_acked_input_seq = List[Int](length=mc, fill=-1)
        self.peer_welcomed = List[Bool](length=mc, fill=False)
        self.rpc_out_peer = List[Int]()
        self.rpc_out_bytes = List[List[UInt8]]()
        self.rpc_in = List[NetRpcMessage]()
        self.rejected_writes = 0
        self.accepted_writes = 0
        self.rejected_rpcs = 0
        self.spawned_remote = 0
        self.voip_peer_pos = Dict[Int, Vec3]()
        self.voip_peer_team = Dict[Int, UInt16]()
        self.voip_peer_talker = Dict[Int, UInt32]()
        self.voip_peer_muted = Dict[Int, Bool]()
        self.voip_peer_radio = Dict[Int, Bool]()
        self.voip_packets_sent = 0
        self.voip_packets_relayed = 0
        self.voip_packets_received = 0
        self.voip_spoofs_corrected = 0
        self.rg_chunks_sent = 0
        self.rg_snapshots_applied = 0
        self.clock_pacer = ClockPacer()
        var vrand = List[UInt8](length=36, fill=UInt8(0))
        var ok_rand = fill_secure_random(vrand, 36)
        if not ok_rand:
            # Deterministic non-zero fallback if OS entropy is unavailable in headless/WASM builds
            for i in range(36):
                vrand[i] = UInt8(((i * 73 + 0x5A) ^ 0xA7) & 0xFF)
        self.voip_session_key = AeadKey.from_bytes(vrand)
        var salt_u32 = (
            UInt32(vrand[32])
            | (UInt32(vrand[33]) << 8)
            | (UInt32(vrand[34]) << 16)
            | (UInt32(vrand[35]) << 24)
        )
        if salt_u32 == UInt32(0):
            salt_u32 = UInt32(0x564F4950)
        self.voip_session_salt = salt_u32
        self.voip_session_key_ready = True

    def set_voip_peer_authority(
        mut self,
        cid: Int,
        pos: Vec3,
        team_id: UInt16,
        muted: Bool = False,
        radio_subscribed: Bool = True,
        talker_id: UInt32 = 0,
    ):
        """Server: sets authoritative VOIP AOI metadata for client `cid` (never overwritten by client packets)."""
        self.voip_peer_pos[cid] = pos
        self.voip_peer_team[cid] = team_id
        self.voip_peer_muted[cid] = muted
        self.voip_peer_radio[cid] = radio_subscribed
        self.voip_peer_talker[cid] = (
            talker_id if talker_id != UInt32(0) else UInt32(net_peer_id_for_client(cid))
        )

    def register_spawn_hook(mut self, prefab_id: UInt32, hook: NetSpawnFn):
        """Client: builds entities whose replicated `prefab_id` matches (replaces an existing hook)."""
        for i in range(len(self.spawn_hook_prefabs)):
            if self.spawn_hook_prefabs[i] == prefab_id:
                self.spawn_hook_fns[i] = hook
                return
        self.spawn_hook_prefabs.append(prefab_id)
        self.spawn_hook_fns.append(hook)

    def set_default_spawn_hook(mut self, hook: NetSpawnFn):
        """Client: spawn hook used for prefab ids without a registered hook."""
        self.default_spawn_fn = hook

    def _spawn_hook_for(self, prefab_id: UInt32) -> NetSpawnFn:
        for i in range(len(self.spawn_hook_prefabs)):
            if self.spawn_hook_prefabs[i] == prefab_id:
                return self.spawn_hook_fns[i]
        return self.default_spawn_fn

    def register_pod_slot(
        mut self, slot: Int, enc: NetPodEncodeFn, dec: NetPodDecodeFn
    ) -> Bool:
        if slot < 0 or slot >= REPL_EXTRA_SLOTS:
            return False
        self.pod_slot_used[slot] = True
        self.pod_encode_fns[slot] = enc
        self.pod_decode_fns[slot] = dec
        return True

    def submit_local_input(mut self, tick: Int, payload: List[UInt8]) -> Bool:
        """Client: queues one tick-stamped input frame (`<= 255` bytes, strictly increasing ticks)
        for redundant upstream delivery in `STAGE_POST_UPDATE`."""
        if tick < 0 or len(payload) > NET_INPUT_MAX_BYTES:
            return False
        var n = len(self.local_input_ticks)
        if n > 0 and tick <= self.local_input_ticks[n - 1]:
            return False
        if n >= NET_INPUT_RING:
            var nt = List[Int](capacity=NET_INPUT_RING)
            var nd = List[List[UInt8]](capacity=NET_INPUT_RING)
            for i in range(1, n):
                nt.append(self.local_input_ticks[i])
                nd.append(self.local_input_data[i].copy())
            self.local_input_ticks = nt^
            self.local_input_data = nd^
        self.local_input_ticks.append(tick)
        self.local_input_data.append(payload.copy())
        return True

    def pending_client_inputs(self, cid: Int) -> Int:
        if cid < 0 or cid >= len(self.client_input_ticks):
            return 0
        return len(self.client_input_ticks[cid])

    def pop_client_input(mut self, cid: Int) -> Tuple[Bool, Int, List[UInt8]]:
        """Server: oldest unconsumed input frame from client `cid`. Consuming it acks the tick, which
        the next snapshot carries back for client reconciliation."""
        if cid < 0 or cid >= len(self.client_input_ticks):
            return (False, -1, List[UInt8]())
        if len(self.client_input_ticks[cid]) == 0:
            return (False, -1, List[UInt8]())
        var tick = self.client_input_ticks[cid][0]
        var data = self.client_input_data[cid][0].copy()
        var nt = List[Int]()
        var nd = List[List[UInt8]]()
        for i in range(1, len(self.client_input_ticks[cid])):
            nt.append(self.client_input_ticks[cid][i])
            nd.append(self.client_input_data[cid][i].copy())
        self.client_input_ticks[cid] = nt^
        self.client_input_data[cid] = nd^
        if cid < len(self.client_acked_input_seq):
            self.client_acked_input_seq[cid] = tick
        self.replicator.set_client_acked_input_seq(cid, tick)
        return (True, tick, data^)

    def send_rpc(
        mut self,
        target_peer: Int,
        rpc_id: UInt16,
        target_net_id: Int,
        payload: List[UInt8],
    ):
        """Queues a reliable RPC. Server: `target_peer` = client peer id or `NET_PEER_ALL`.
        Client: always goes to the server. `target_net_id` (or `NET_RPC_TARGET_NONE`) is checked
        against entity ownership by the server."""
        var w = BitWriter(16 + len(payload))
        w.write_u16(_NET_MSG_MAGIC)
        w.write_u8(_NET_MSG_RPC)
        w.write_u16(rpc_id)
        w.write_u32(UInt32(target_net_id & 0xFFFFFFFF))
        w.write_u32(UInt32(len(payload)))
        w.write_bytes_aligned(payload)
        self.rpc_out_peer.append(target_peer)
        self.rpc_out_bytes.append(w.finish())

    def drain_rpcs(mut self) -> List[NetRpcMessage]:
        """Takes every RPC received (and authorised) since the last call."""
        var out = self.rpc_in^
        self.rpc_in = List[NetRpcMessage]()
        return out^

    def _reset_client_slot(mut self, cid: Int):
        if cid < 0 or cid >= len(self.client_input_ticks):
            return
        self.client_input_ticks[cid].clear()
        self.client_input_data[cid].clear()
        self.client_last_input_tick[cid] = -1
        if cid < len(self.client_acked_input_seq):
            self.client_acked_input_seq[cid] = -1
        self.peer_welcomed[cid] = False

    def upsert_client_entity(mut self, snap: ReplicatedEntity) -> Int:
        """Upserts a client-side replicated entity into the unbounded sparse `Dict[Int, Int]` store (`#093`)."""
        var pose = SparseClientPose(
            snap.net_id,
            snap.active,
            snap.pos,
            snap.rot,
            snap.vel,
            snap.state_flags,
            snap.prefab_id,
            snap.owner_peer_id,
            snap.authority,
        )
        var slot = self.sparse_store.upsert(pose)
        if snap.net_id >= 0 and snap.net_id < len(self.receiver.entities):
            self.receiver.entities[snap.net_id] = snap
        return slot

    def remove_client_entity(mut self, net_id: Int):
        """Removes a client-side replicated entity from the sparse store (and mirrors dense receiver if in range)."""
        _ = self.sparse_store.remove(net_id)
        if net_id >= 0 and net_id < len(self.receiver.entities):
            self.receiver.entities[net_id].active = False

    def get_client_entity(self, net_id: Int) -> Tuple[Bool, ReplicatedEntity]:
        """Unbounded O(1) sparse client entity lookup replacing the 512-entity dense `receiver.entities` cap (`#093`)."""
        var sp = self.sparse_store.get(net_id)
        if sp[0]:
            var p = sp[1]
            var out = ReplicatedEntity(p.net_id)
            out.active = p.active
            out.pos = p.pos
            out.rot = p.rot
            out.vel = p.vel
            out.state_flags = p.state_flags
            out.prefab_id = p.prefab_id
            out.owner_peer_id = p.owner_peer_id
            out.authority = p.authority
            return (True, out)
        if net_id >= 0 and net_id < len(self.receiver.entities) and self.receiver.entities[net_id].active:
            return (True, self.receiver.entities[net_id])
        return (False, ReplicatedEntity(net_id))


struct ShardLoadMetric(Copyable, Movable):
    """Per-shard RTT and capacity telemetry used by RTT/shard-load-weighted matchmaking."""
    var shard_id: UInt32
    var region: String
    var rtt_ms: Float32
    var active_load: Float32
    var max_capacity: Float32
    var relay_endpoint: NetEndpoint
    var active: Bool

    def __init__(
        out self,
        shard_id: UInt32 = 1,
        region: String = "us-west",
        rtt_ms: Float32 = 25.0,
        active_load: Float32 = 0.0,
        max_capacity: Float32 = 100.0,
        relay_endpoint: NetEndpoint = NetEndpoint.any_dual_stack(0),
        active: Bool = True,
    ):
        self.shard_id = shard_id
        self.region = region
        self.rtt_ms = max(Float32(0.0), rtt_ms) if isfinite(rtt_ms) else Float32(999.0)
        self.active_load = max(Float32(0.0), active_load) if isfinite(active_load) else Float32(0.0)
        self.max_capacity = max(Float32(1.0), max_capacity) if isfinite(max_capacity) else Float32(100.0)
        self.relay_endpoint = relay_endpoint
        self.active = active

    def __init__(out self, *, copy: Self):
        self.shard_id = copy.shard_id
        self.region = copy.region
        self.rtt_ms = copy.rtt_ms
        self.active_load = copy.active_load
        self.max_capacity = copy.max_capacity
        self.relay_endpoint = copy.relay_endpoint
        self.active = copy.active

    def load_ratio(self) -> Float32:
        return self.active_load / max(Float32(1.0), self.max_capacity)

    def weighted_cost(
        self, rtt_weight: Float32 = Float32(1.0), load_weight: Float32 = Float32(100.0)
    ) -> Float32:
        return self.rtt_ms * rtt_weight + self.load_ratio() * load_weight


struct NetTransportResource(Resource, Movable):
    """RAII `Resource` lazily owning `NetHub`s, `RoomSession`, `RelayedTransport`, `WebBridgeGateway`,
    and RTT/shard-load-weighted `MatchmakingQueue` room provisioning."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.net.NetTransportResource")
    var udp_hubs: List[NetHub[UdpSocket]]
    var virtual_hubs: List[NetHub[VirtualEndpoint]]
    var relayed_hubs: List[NetHub[RelayedTransport[UdpSocket]]]
    var ws_hubs: List[NetHub[WsTransport]]
    var room_sessions: List[RoomSession[UdpSocket]]
    var ws_bridges: List[WebBridgeGateway[UdpSocket]]
    var ws_virtual_bridges: List[WebBridgeGateway[VirtualEndpoint]]
    var webrtc_sessions: List[WebRtcTransportSession]
    var webrtc_inbox: List[Tuple[Int, DataChannelFrame]]
    var webrtc_outbox: List[Tuple[Int, List[UInt8]]]
    var webrtc_polls: Int
    var _webrtc_last_poll_ms: Float64
    var directory_relays: List[RoomDirectoryRelay[UdpSocket]]
    var virtual_relays: List[RoomDirectoryRelay[VirtualEndpoint]]
    var rollback_udp: List[UdpSocket]
    var rollback_virtual: List[VirtualEndpoint]
    var peer_cids: List[Int]
    var matchmaking: MatchmakingQueue
    var shard_metrics: List[ShardLoadMetric]
    var provisioned_rooms: List[ProvisionedMatchRoom]
    var provisioned_room_shards: List[UInt32]
    var matchmaking_polls: Int
    var udp_noise_public: List[UInt8]
    var udp_ed25519_public: List[UInt8]
    var udp_token_key: List[UInt8]
    var udp_protocol_id: UInt32
    var udp_secure_default_enabled: Bool
    var room_secure_default_enabled: Bool

    def __init__(out self):
        self.udp_hubs = List[NetHub[UdpSocket]]()
        self.virtual_hubs = List[NetHub[VirtualEndpoint]]()
        self.relayed_hubs = List[NetHub[RelayedTransport[UdpSocket]]]()
        self.ws_hubs = List[NetHub[WsTransport]]()
        self.room_sessions = List[RoomSession[UdpSocket]]()
        self.ws_bridges = List[WebBridgeGateway[UdpSocket]]()
        self.ws_virtual_bridges = List[WebBridgeGateway[VirtualEndpoint]]()
        self.webrtc_sessions = List[WebRtcTransportSession]()
        self.webrtc_inbox = List[Tuple[Int, DataChannelFrame]]()
        self.webrtc_outbox = List[Tuple[Int, List[UInt8]]]()
        self.webrtc_polls = 0
        self._webrtc_last_poll_ms = -1.0
        self.directory_relays = List[RoomDirectoryRelay[UdpSocket]]()
        self.virtual_relays = List[RoomDirectoryRelay[VirtualEndpoint]]()
        self.rollback_udp = List[UdpSocket]()
        self.rollback_virtual = List[VirtualEndpoint]()
        self.peer_cids = List[Int]()
        self.matchmaking = MatchmakingQueue()
        self.shard_metrics = List[ShardLoadMetric]()
        self.provisioned_rooms = List[ProvisionedMatchRoom]()
        self.provisioned_room_shards = List[UInt32]()
        self.matchmaking_polls = 0
        self.udp_noise_public = List[UInt8]()
        self.udp_ed25519_public = List[UInt8]()
        self.udp_token_key = List[UInt8]()
        self.udp_protocol_id = UInt32(0x464C4E54)
        self.udp_secure_default_enabled = False
        self.room_secure_default_enabled = False

    def register_shard_metric(
        mut self,
        shard_id: UInt32,
        region: String,
        rtt_ms: Float32,
        active_load: Float32,
        max_capacity: Float32 = 100.0,
        relay_endpoint: NetEndpoint = NetEndpoint.any_dual_stack(0),
        active: Bool = True,
    ):
        """Registers or updates a shard's RTT and load telemetry for matchmaking provisioning."""
        var m = ShardLoadMetric(
            shard_id, region, rtt_ms, active_load, max_capacity, relay_endpoint, active
        )
        for i in range(len(self.shard_metrics)):
            if self.shard_metrics[i].shard_id == shard_id:
                self.shard_metrics[i] = m^
                return
        self.shard_metrics.append(m^)

    def select_best_shard(
        self,
        region: String,
        rtt_weight: Float32 = Float32(1.0),
        load_weight: Float32 = Float32(100.0),
    ) -> Tuple[Bool, Int, UInt32]:
        """Selects the lowest-cost active shard (preferring matching `region`, falling back globally)."""
        var best_idx = -1
        var best_cost = Float32(1.0e30)
        # First pass: exact region match with available capacity
        for i in range(len(self.shard_metrics)):
            ref sm = self.shard_metrics[i]
            if not sm.active or sm.region != region:
                continue
            if sm.active_load >= sm.max_capacity:
                continue
            var cost = sm.weighted_cost(rtt_weight, load_weight)
            if cost < best_cost:
                best_cost = cost
                best_idx = i
        if best_idx >= 0:
            return (True, best_idx, self.shard_metrics[best_idx].shard_id)
        # Second pass: cross-region fallback (with +150 ms cross-region penalty)
        for i in range(len(self.shard_metrics)):
            ref sm = self.shard_metrics[i]
            if not sm.active or sm.active_load >= sm.max_capacity:
                continue
            var penalty = Float32(0.0) if sm.region == region else Float32(150.0)
            var cost = sm.weighted_cost(rtt_weight, load_weight) + penalty
            if cost < best_cost:
                best_cost = cost
                best_idx = i
        if best_idx >= 0:
            return (True, best_idx, self.shard_metrics[best_idx].shard_id)
        return (False, -1, UInt32(0))

    def poll_matchmaking_provisioning[
        T: NetTransport & Deinitable
    ](
        mut self,
        now_sec: Float64,
        mut relay: RoomDirectoryRelay[T],
        seed_salt: UInt64 = UInt64(0x4D4D3652),
        rtt_weight: Float32 = Float32(1.0),
        load_weight: Float32 = Float32(100.0),
    ) -> Int:
        """Polls `self.matchmaking`, selects the best RTT/load-weighted shard for each match,
        and provisions dynamic rooms on `relay`. Returns the number of rooms provisioned."""
        var lobbies = self.matchmaking.poll_matches(now_sec)
        var added = 0
        for i in range(len(lobbies)):
            ref lobby = lobbies[i]
            var pick = self.select_best_shard(lobby.region, rtt_weight, load_weight)
            var chosen_shard = pick[2] if pick[0] else UInt32(1)
            var salt = seed_salt ^ (UInt64(chosen_shard) << 32)
            var prov = provision_room_from_match(
                lobby, relay, seed_salt=salt, now_ms=now_sec * 1000.0
            )
            if prov.provisioned:
                if pick[0] and pick[1] >= 0 and pick[1] < len(self.shard_metrics):
                    self.shard_metrics[pick[1]].active_load += Float32(lobby.total_players())
                self.provisioned_rooms.append(prov^)
                self.provisioned_room_shards.append(chosen_shard)
                added += 1
        self.matchmaking_polls += 1
        return added

    def poll_matchmaking_local(
        mut self,
        now_sec: Float64,
        seed_salt: UInt64 = UInt64(0x4D4D3652),
        rtt_weight: Float32 = Float32(1.0),
        load_weight: Float32 = Float32(100.0),
    ) -> Int:
        """Polls `self.matchmaking` without an external relay, selecting the lowest-cost shard
        and minting deterministic `ProvisionedMatchRoom` allocations directly (`#093`)."""
        var lobbies = self.matchmaking.poll_matches(now_sec)
        var added = 0
        for i in range(len(lobbies)):
            ref lobby = lobbies[i]
            var pick = self.select_best_shard(lobby.region, rtt_weight, load_weight)
            var chosen_shard = pick[2] if pick[0] else UInt32(1)
            var salt = seed_salt ^ (UInt64(chosen_shard) << 32)
            var code = RoomCode.from_seed(mix64(lobby.match_id ^ salt))
            var prov = ProvisionedMatchRoom()
            prov.match_id = lobby.match_id
            prov.region = lobby.region
            prov.room_code = code
            prov.room_slot = len(self.provisioned_rooms)
            prov.max_peers = max(ROOM_MAX_PEERS, min(ROOM_MAX_DYNAMIC_PEERS, lobby.total_players()))
            prov.session_token = code.session_token()
            prov.team_a = lobby.team_a.copy()
            prov.team_b = lobby.team_b.copy()
            prov.provisioned = True
            if pick[0] and pick[1] >= 0 and pick[1] < len(self.shard_metrics):
                self.shard_metrics[pick[1]].active_load += Float32(lobby.total_players())
            self.provisioned_rooms.append(prov^)
            self.provisioned_room_shards.append(chosen_shard)
            added += 1
        self.matchmaking_polls += 1
        return added

    def attach_virtual_ws_bridge(mut self, var gw: WebBridgeGateway[VirtualEndpoint]):
        self.ws_virtual_bridges.clear()
        self.ws_virtual_bridges.append(gw^)

    def attach_directory_relay(mut self, var relay: RoomDirectoryRelay[UdpSocket]):
        self.directory_relays.clear()
        self.directory_relays.append(relay^)

    def attach_virtual_relay(mut self, var relay: RoomDirectoryRelay[VirtualEndpoint]):
        self.virtual_relays.clear()
        self.virtual_relays.append(relay^)

    def attach_rollback_udp(mut self, var sock: UdpSocket):
        """Attaches a dedicated `UdpSocket` transport for `NetRollbackPlugin[InputT]` (`#092`)."""
        self.rollback_udp.clear()
        self.rollback_udp.append(sock^)

    def attach_rollback_virtual(mut self, var ep: VirtualEndpoint):
        """Attaches a dedicated `VirtualEndpoint` transport for `NetRollbackPlugin[InputT]` (`#092`)."""
        self.rollback_virtual.clear()
        self.rollback_virtual.append(ep^)

    def bind_udp(
        mut self,
        endpoint: NetEndpoint = NetEndpoint.any_dual_stack(0),
        accept: Bool = True,
        max_channels: Int = 64,
        require_secure_transport: Bool = True,
        require_connect_token: Bool = True,
        token_protocol_id: UInt32 = UInt32(0x464C4E54),
        noise_static_priv: List[UInt8] = List[UInt8](),
        connect_token_key: List[UInt8] = List[UInt8](),
        ed25519_seed: List[UInt8] = List[UInt8](),
    ) -> Bool:
        """Binds a UDP `NetHub` with fail-closed Noise-XX PFS + auto-generated Ed25519 server
        identity (`udp_ed25519_public` for client pinning) + stateless HMAC-SHA256 cookie +
        connect-token gating enabled by default (`#094`). Pass `require_secure_transport=False`
        only in legacy raw-framing tests."""
        var sock = UdpSocket()
        if not sock.bind(endpoint):
            return False
        var hub = NetHub[UdpSocket](sock^, accept=accept, max_channels=max_channels)
        zeroize_bytes(self.udp_token_key)
        self.udp_token_key.clear()
        self.udp_noise_public.clear()
        self.udp_ed25519_public.clear()
        self.udp_protocol_id = token_protocol_id
        self.udp_secure_default_enabled = False
        if require_secure_transport:
            var priv = noise_static_priv.copy()
            if len(priv) == 0:
                if not fill_secure_random(priv, X25519_KEY_BYTES):
                    return False
            if len(priv) != X25519_KEY_BYTES or is_all_zero(priv):
                zeroize_bytes(priv)
                return False
            var ed_seed = ed25519_seed.copy()
            if len(ed_seed) == 0:
                if not fill_secure_random(ed_seed, ED25519_SEED_BYTES):
                    zeroize_bytes(priv)
                    return False
            if len(ed_seed) != ED25519_SEED_BYTES or is_all_zero(ed_seed):
                zeroize_bytes(priv)
                zeroize_bytes(ed_seed)
                return False
            var pfs_ok = hub.enable_noise_pfs_handshake(
                priv, ed25519_seed=ed_seed, pattern=NOISE_PATTERN_XX, require_cookie=True
            )
            var pub = x25519_public_key(priv) if pfs_ok else List[UInt8]()
            var ed_pub = ed25519_public_key(ed_seed) if pfs_ok else List[UInt8]()
            zeroize_bytes(priv)
            zeroize_bytes(ed_seed)
            if (
                not pfs_ok
                or len(pub) != X25519_KEY_BYTES
                or len(ed_pub) != ED25519_PUBLIC_BYTES
            ):
                return False
            self.udp_noise_public = pub^
            self.udp_ed25519_public = ed_pub^
            if require_connect_token:
                var tkey = connect_token_key.copy()
                if len(tkey) == 0:
                    if not fill_secure_random(tkey, 32):
                        return False
                if len(tkey) < 32 or is_all_zero(tkey):
                    zeroize_bytes(tkey)
                    return False
                hub.require_connect_tokens(tkey, token_protocol_id, bind_server_pub=True)
                self.udp_token_key = tkey^
            self.udp_secure_default_enabled = True
        self.udp_hubs.clear()
        self.udp_hubs.append(hub^)
        return True

    def issue_udp_connect_token(
        self,
        client_id: UInt64,
        expire_ms: UInt64,
        user_data: UInt64 = 0,
        nonce: UInt64 = 0,
    ) -> List[UInt8]:
        """Mints a server-pubkey-bound HMAC-SHA256 connect token for the active fail-closed `udp_hubs[0]`."""
        if len(self.udp_token_key) < 32 or len(self.udp_noise_public) != X25519_KEY_BYTES:
            return List[UInt8]()
        return issue_connect_token(
            self.udp_token_key,
            self.udp_protocol_id,
            client_id,
            expire_ms,
            user_data=user_data,
            nonce=nonce,
            server_public=self.udp_noise_public,
        )

    def attach_virtual_hub(mut self, var hub: NetHub[VirtualEndpoint]):
        self.virtual_hubs.clear()
        self.virtual_hubs.append(hub^)

    def attach_relayed_hub(mut self, var hub: NetHub[RelayedTransport[UdpSocket]]):
        self.relayed_hubs.clear()
        self.relayed_hubs.append(hub^)

    def attach_ws_hub(mut self, var hub: NetHub[WsTransport]):
        self.ws_hubs.clear()
        self.ws_hubs.append(hub^)

    def attach_room_host(
        mut self,
        relay_endpoint: NetEndpoint,
        seed: UInt64,
        bind_endpoint: NetEndpoint = NetEndpoint.any_dual_stack(0),
        require_secure_transport: Bool = True,
    ) -> Tuple[Bool, RoomCode]:
        """Hosts a `RoomSession[UdpSocket]` with fail-closed Noise-XX PFS + cookie/token gating by default (`#094`)."""
        var sock = UdpSocket()
        if not sock.bind(bind_endpoint):
            return (False, RoomCode())
        var sess = RoomSession[UdpSocket].host(
            sock^,
            relay_endpoint,
            seed,
            require_noise_pfs=require_secure_transport,
            require_cookie_and_token=require_secure_transport,
        )
        if require_secure_transport and not sess.pfs_established:
            return (False, RoomCode())
        var code = sess.room_code
        self.room_sessions.clear()
        self.room_sessions.append(sess^)
        self.room_secure_default_enabled = require_secure_transport
        return (True, code)

    def attach_room_join(
        mut self,
        relay_endpoint: NetEndpoint,
        code: RoomCode,
        bind_endpoint: NetEndpoint = NetEndpoint.any_dual_stack(0),
        require_secure_transport: Bool = True,
    ) -> Bool:
        """Joins a `RoomSession[UdpSocket]` with fail-closed Noise-XX PFS + cookie/token gating by default (`#094`)."""
        var sock = UdpSocket()
        if not sock.bind(bind_endpoint):
            return False
        var sess = RoomSession[UdpSocket].join(
            sock^,
            relay_endpoint,
            code,
            require_noise_pfs=require_secure_transport,
            require_cookie_and_token=require_secure_transport,
        )
        self.room_sessions.clear()
        self.room_sessions.append(sess^)
        self.room_secure_default_enabled = require_secure_transport
        return True

    def attach_ws_bridge(
        mut self,
        ws_port: Int,
        native_relay_ep: NetEndpoint,
        udp_bind_ep: NetEndpoint = NetEndpoint.any_dual_stack(0),
    ) -> Bool:
        var ws = WsTransport.bind_tcp(ws_port)
        if ws.listen_fd < 0:
            return False
        var udp = UdpSocket()
        if not udp.bind(udp_bind_ep):
            return False
        self.ws_bridges.clear()
        self.ws_bridges.append(WebBridgeGateway[UdpSocket](ws^, udp^, native_relay_ep, auto_register_relay=True))
        return True

    def attach_webrtc_session(mut self, var session: WebRtcTransportSession) -> Int:
        """Attaches a `WebRtcTransportSession` to `NetPlugin` for live STUN/DTLS/SCTP polling."""
        var idx = len(self.webrtc_sessions)
        self.webrtc_sessions.append(session^)
        return idx

    def attach_p256_webrtc_server(
        mut self,
        ice_ufrag: String = String("flint-ice"),
        common_name: String = String("flint.local"),
    ) -> Int:
        """Creates and attaches a browser-interop P-256 (`secp256r1` + `0xC02B` + ECDSA-SHA256)
        `WebRtcTransportSession` server to `NetPlugin`."""
        var sess = WebRtcTransportSession(is_server=True, ice_ufrag=ice_ufrag, use_p256=True)
        if not sess.enable_p256_ecdsa(common_name):
            return -1
        var idx = len(self.webrtc_sessions)
        self.webrtc_sessions.append(sess^)
        return idx

    def webrtc_session_count(self) -> Int:
        return len(self.webrtc_sessions)

    def ingest_webrtc_datagram(
        mut self, session_idx: Int, datagram: List[UInt8], sender: NetEndpoint
    ) -> Bool:
        """Feeds an incoming RFC 7983 UDP datagram (STUN, DTLS handshake, or DTLS+SCTP data)
        into `webrtc_sessions[session_idx]`, queuing any replies in `webrtc_outbox` and decoded
        frames in `webrtc_inbox`."""
        if session_idx < 0 or session_idx >= len(self.webrtc_sessions) or len(datagram) == 0:
            return False
        ref sess = self.webrtc_sessions[session_idx]
        var kind = classify_udp_datagram(datagram[0])
        if kind == UDP_DEMUX_STUN:
            var sr = sess.handle_stun_binding(datagram, sender)
            if sr[0] and len(sr[1]) > 0:
                self.webrtc_outbox.append((session_idx, sr[1].copy()))
            return sr[0]
        if kind == UDP_DEMUX_DTLS:
            if not sess.dtls.handshake_complete:
                var hr = sess.handle_dtls_record(datagram, sender)
                if hr[0] and len(hr[1]) > 0:
                    self.webrtc_outbox.append((session_idx, hr[1].copy()))
                return hr[0]
            var ar = sess.handle_application_record(datagram)
            if not ar[0]:
                return False
            if len(ar[2]) > 0:
                self.webrtc_outbox.append((session_idx, ar[2].copy()))
            if len(ar[1].payload) > 0:
                self.webrtc_inbox.append((session_idx, ar[1].copy()))
            var extra = sess.pop_ready_frames()
            for fi in range(len(extra)):
                self.webrtc_inbox.append((session_idx, extra[fi].copy()))
            return True
        return False

    def send_webrtc_frame(
        mut self,
        session_idx: Int,
        channel_id: UInt16,
        payload: List[UInt8],
        ordered: Bool = False,
        reliable: Bool = False,
        now_ms: Float64 = 0.0,
    ) -> Bool:
        """Seals a `DataChannelFrame` over `webrtc_sessions[session_idx]` and queues the DTLS record."""
        if session_idx < 0 or session_idx >= len(self.webrtc_sessions):
            return False
        var res = self.webrtc_sessions[session_idx].seal_data_channel_frame(
            channel_id=channel_id,
            payload=payload,
            ordered=ordered,
            reliable=reliable,
            ppid=SCTP_PPID_WEBRTC_BINARY,
            now_ms=now_ms,
        )
        if not res[0]:
            return False
        self.webrtc_outbox.append((session_idx, res[1].copy()))
        return True

    def poll_webrtc_sessions(mut self, now_ms: Float64, dt_ms: Float64 = 16.666) -> Int:
        """Polls DTLS flight retransmission timers and SCTP reliable retransmit queues on all
        attached `WebRtcTransportSession`s, returning total datagrams emitted into `webrtc_outbox`."""
        var emitted = 0
        self.webrtc_polls += 1
        var eff_dt = dt_ms
        if self._webrtc_last_poll_ms >= 0.0 and now_ms > self._webrtc_last_poll_ms:
            eff_dt = now_ms - self._webrtc_last_poll_ms
        self._webrtc_last_poll_ms = now_ms
        for i in range(len(self.webrtc_sessions)):
            ref sess = self.webrtc_sessions[i]
            if not sess.dtls.handshake_complete:
                var drtx = sess.poll_dtls_retransmit(eff_dt)
                if drtx[0] and len(drtx[1]) > 0:
                    self.webrtc_outbox.append((i, drtx[1].copy()))
                    emitted += 1
            else:
                if sess.sctp_sack_pending:
                    var sack = sess.seal_sctp_sack()
                    if sack[0] and len(sack[1]) > 0:
                        self.webrtc_outbox.append((i, sack[1].copy()))
                        emitted += 1
                var srtx = sess.poll_sctp_retransmit(now_ms)
                for k in range(len(srtx)):
                    self.webrtc_outbox.append((i, srtx[k].copy()))
                    emitted += 1
        return emitted

    def drain_webrtc_outbox(mut self) -> List[Tuple[Int, List[UInt8]]]:
        var out = self.webrtc_outbox^
        self.webrtc_outbox = List[Tuple[Int, List[UInt8]]]()
        return out^

    def drain_webrtc_inbox(mut self) -> List[Tuple[Int, DataChannelFrame]]:
        var out = self.webrtc_inbox^
        self.webrtc_inbox = List[Tuple[Int, DataChannelFrame]]()
        return out^

    def measured_rtt_ms(self) -> Float64:
        """Returns the real measured smoothed RTT (`srtt_ms`) from the active transport channel, or `0.0`."""
        if len(self.udp_hubs) > 0 and self.udp_hubs[0].count > 0 and self.udp_hubs[0].is_open(0):
            return self.udp_hubs[0].chans[0].srtt_ms
        if len(self.virtual_hubs) > 0 and self.virtual_hubs[0].count > 0 and self.virtual_hubs[0].is_open(0):
            return self.virtual_hubs[0].chans[0].srtt_ms
        if len(self.relayed_hubs) > 0 and self.relayed_hubs[0].count > 0 and self.relayed_hubs[0].is_open(0):
            return self.relayed_hubs[0].chans[0].srtt_ms
        if len(self.ws_hubs) > 0 and self.ws_hubs[0].count > 0 and self.ws_hubs[0].is_open(0):
            return self.ws_hubs[0].chans[0].srtt_ms
        return Float64(0.0)

    def active_room_code(self) -> String:
        if len(self.room_sessions) == 0:
            return String()
        return self.room_sessions[0].room_code.to_string()

    def close(mut self):
        self.udp_hubs.clear()
        self.virtual_hubs.clear()
        self.relayed_hubs.clear()
        self.ws_hubs.clear()
        self.room_sessions.clear()
        self.ws_bridges.clear()
        self.ws_virtual_bridges.clear()
        self.webrtc_sessions.clear()
        self.webrtc_inbox.clear()
        self.webrtc_outbox.clear()
        self.directory_relays.clear()
        self.virtual_relays.clear()
        self.rollback_udp.clear()
        self.rollback_virtual.clear()
        self.peer_cids.clear()
        zeroize_bytes(self.udp_token_key)
        self.udp_token_key.clear()
        self.udp_noise_public.clear()
        self.udp_secure_default_enabled = False
        self.room_secure_default_enabled = False

    def __deinit__(deinit self):
        self.close()


struct NetHubResource[T: NetTransport & Deinitable](Resource, Movable):
    """Generic `Resource` wrapper for custom `NetHub[T]` instances."""
    comptime RESOURCE_ID: UInt64 = comp_hash64(reflect[Self].name())
    var hub: NetHub[Self.T]

    def __init__(out self, var hub: NetHub[Self.T]):
        self.hub = hub^


struct RollbackSessionResource[InputT: RollbackInput](Resource, Movable):
    """Generic `Resource` wrapper for GGPO `RollbackSession[InputT]`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64(reflect[Self].name())
    var session: RollbackSession[Self.InputT]

    def __init__(out self, var session: RollbackSession[Self.InputT]):
        self.session = session^


struct RollbackStepInputBuffer[InputT: RollbackInput](Resource, Movable):
    """Canonical per-tick input slice bound BEFORE every normal or rollback resimulation step (`#092`).

    Deterministic `STAGE_FIXED_UPDATE` systems read `buf.peer_inputs[peer_id]` and
    `buf.current_tick` / `buf.is_resimulating` directly from this resource so forward execution
    and multi-tick rollback resimulation consume bit-identical inputs.
    """
    comptime RESOURCE_ID: UInt64 = comp_hash64(reflect[Self].name())
    var current_tick: Int
    var is_resimulating: Bool
    var peer_count: Int
    var peer_inputs: List[Self.InputT]
    var pending_local_input: Self.InputT
    var has_pending_local_input: Bool
    var bound_ticks_count: Int
    var resim_ticks_bound: Int

    def __init__(out self, peer_count: Int = 2):
        var pc = max(1, min(8, peer_count))
        self.current_tick = 0
        self.is_resimulating = False
        self.peer_count = pc
        self.peer_inputs = List[Self.InputT](length=pc, fill=Self.InputT())
        self.pending_local_input = Self.InputT()
        self.has_pending_local_input = False
        self.bound_ticks_count = 0
        self.resim_ticks_bound = 0

    def set_local_input(mut self, inp: Self.InputT):
        """Stages the local player's input frame for `NetRollbackPlugin[InputT]` transmission & simulation."""
        self.pending_local_input = inp
        self.has_pending_local_input = True

    def bind_tick_inputs(
        mut self,
        tick: Int,
        is_resimulating: Bool,
        inputs: List[Self.InputT],
    ):
        """Binds the canonical per-peer `InputT` slice for `tick` prior to executing fixed-step systems."""
        self.current_tick = tick
        self.is_resimulating = is_resimulating
        self.peer_count = len(inputs)
        self.peer_inputs = inputs.copy()
        self.bound_ticks_count += 1
        if is_resimulating:
            self.resim_ticks_bound += 1

    @staticmethod
    def encode_tick_inputs(inputs: List[Self.InputT]) -> List[UInt8]:
        """Bit-packs a per-peer `InputT` slice into canonical bytes for `RollbackDriverResource.input_history`."""
        var w = BitWriter(32)
        var n = min(255, len(inputs))
        w.write_u8(UInt8(n))
        for i in range(n):
            inputs[i].encode_bits(w)
        return w.finish()

    def bind_from_encoded(
        mut self, tick: Int, is_resimulating: Bool, payload: List[UInt8]
    ) -> Bool:
        """Decodes a canonical `encode_tick_inputs` byte slice and binds it onto this buffer."""
        if len(payload) == 0:
            return False
        var r = BitReader(payload)
        var n = Int(r.read_u8())
        if r.overflowed or n <= 0 or n > 8:
            return False
        var decoded = List[Self.InputT](capacity=n)
        for _ in range(n):
            var inp = Self.InputT()
            inp.decode_bits(r)
            if r.overflowed:
                return False
            decoded.append(inp)
        self.bind_tick_inputs(tick, is_resimulating, decoded)
        return True

    def get_peer_input(self, peer_id: Int) -> Self.InputT:
        if peer_id >= 0 and peer_id < len(self.peer_inputs):
            return self.peer_inputs[peer_id]
        return Self.InputT()


comptime RollbackBindInputFn = def(
    Pointer[Resources, MutAnyOrigin], Int, Bool
) thin -> Bool
"""Typed callback registered by `NetRollbackPlugin[InputT]` to bind canonical per-peer inputs
for `(sim_t, is_resimulating)` into `RollbackStepInputBuffer[InputT]` before each resim step."""


struct ReplicationGraphResource(Resource, Movable):
    """ECS `Resource` hosting v7 default hierarchical `ReplicationGraph`, `RepChunkAssembler`,
    and live `SpectatorFanoutChannel` broadcast fan-out."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.net.ReplicationGraphResource")
    var graph: ReplicationGraph
    var assembler: RepChunkAssembler
    var spectator_fanout: SpectatorFanoutChannel
    var spectator_observer_pos: Vec3
    var spectator_aoi_radius: Float32
    var spectator_frames_published: Int
    var enforce_spectator_room_token: Bool

    def __init__(
        out self,
        shard_id: UInt32 = 1,
        cell_size: Float32 = Float32(32.0),
        active_radius: Float32 = Float32(64.0),
        low_freq_radius: Float32 = Float32(256.0),
    ):
        self.graph = ReplicationGraph(
            shard_id=shard_id,
            cell_size=cell_size,
            active_radius=active_radius,
            low_freq_radius=low_freq_radius,
        )
        self.assembler = RepChunkAssembler()
        self.spectator_fanout = SpectatorFanoutChannel()
        self.spectator_observer_pos = Vec3()
        self.spectator_aoi_radius = low_freq_radius
        self.spectator_frames_published = 0
        self.enforce_spectator_room_token = False

    def set_spectator_room_token(mut self, token: UInt64):
        """Enforces `room_token` authentication for spectator joins & DVR commands (`#093`)."""
        self.spectator_fanout.set_required_room_token(token)
        self.enforce_spectator_room_token = token != UInt64(0)

    def set_client_observer(
        mut self,
        client_id: Int,
        observer_pos: Vec3,
        interest_radius: Float32 = Float32(0.0),
        observer_fwd: Vec3 = Vec3(0.0, 0.0, -1.0),
        cos_half_fov: Float32 = Float32(-1.0),
        has_frustum: Bool = False,
        max_bytes_budget: Int = -1,
    ):
        """Configures per-client AOI observer, camera frustum & byte budget directly on `_RepGraphClient`."""
        self.graph.set_client_observer(
            client_id,
            observer_pos,
            interest_radius=interest_radius,
            observer_fwd=observer_fwd,
            cos_half_fov=cos_half_fov,
            has_frustum=has_frustum,
            max_bytes_budget=max_bytes_budget,
        )

    def set_client_budget(mut self, client_id: Int, max_bytes_budget: Int):
        self.graph.set_client_budget(client_id, max_bytes_budget)

    def set_client_acked_input_seq(mut self, client_id: Int, seq: Int):
        self.graph.set_client_acked_input_seq(client_id, seq)


@fieldwise_init
struct RollbackStepEntry(Copyable, Movable):
    """Flat value/handle entry for a deterministic rollback resimulation step (zero raw schedule pointers, `#092`)."""
    var handle: Int
    var name: String
    var fn_ptr: SystemFn
    var user_ctx: Int
    var order: Int
    var active: Bool


comptime _DRIVER_SNAPSHOT_MAGIC: UInt32 = 0x53565244  # "DRVS"


struct RollbackDriverResource(Resource, Movable):
    """Zero-allocation ECS + Physics rollback driver (`EcsRollbackArena` + `PhysicsRollbackAdapter`)
    built on a flat value/handle-based resimulation step table (zero raw `_StageGraph` pointer
    indirection, `#092`).

    Directly captures and restores `World` dense POD columns, entity slots, chunk row counts,
    `has_custom_bin` components, `sparse_sets`, and `PhysicsWorld` flat body buffers, and replays
    ticks `[pending_restore_tick .. current_tick - 1]` inside `_sys_net_rollback_driver`.
    """
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.net.RollbackDriverResource")
    # Prefix layout (`enabled`, `auto_capture`, `stall_this_frame`) is mirrored by
    # `flint.app.engine_app._RollbackDriverHeaderLayout` so `EngineApp.step_one_frame`
    # clamps `due_steps = 0` while stalled without a circular import (`#092`).
    var enabled: Bool
    var auto_capture: Bool
    var stall_this_frame: Bool
    var ecs_arena: EcsRollbackArena
    var physics_adapter: PhysicsRollbackAdapter
    var current_tick: Int
    var last_captured_tick: Int
    var last_ecs_hash: UInt64
    var last_physics_hash: UInt64
    var last_combined_hash: UInt64
    var has_physics_world: Bool
    var slot_combined_ticks: List[Int]
    var slot_combined_hashes: List[UInt64]
    var pending_restore_tick: Int
    var pending_resim_end_tick: Int
    var ecs_captures: Int
    var physics_captures: Int
    var ecs_restores: Int
    var physics_restores: Int
    var snapshot_blobs_written: Int
    var snapshot_blobs_loaded: Int
    # Flat value/handle-based multi-tick resimulation step table & buffered per-tick inputs (`#092`)
    var input_history: Dict[Int, List[UInt8]]
    var resim_steps: List[RollbackStepEntry]
    var next_step_handle: Int
    var step_physics_on_resim: Bool
    var is_resimulating: Bool
    var active_resim_tick: Int
    var resimulations_performed: Int
    var resim_ticks_executed: Int
    var last_resim_start_tick: Int
    var last_resim_end_tick: Int
    var bind_tick_input_fn: Optional[RollbackBindInputFn]
    var resim_inputs_bound: Int
    var stalled_frames: Int
    var auto_sync_fixed_systems: Bool
    var _synced_fixed_system_count: Int

    def __init__(out self, capacity: Int = 64, slot_bytes: Int = 65536):
        self.enabled = True
        self.auto_capture = True
        self.stall_this_frame = False
        self.ecs_arena = EcsRollbackArena(ring_capacity=capacity, raw_slot_capacity=slot_bytes)
        self.physics_adapter = PhysicsRollbackAdapter()
        self.current_tick = 0
        self.last_captured_tick = -1
        self.last_ecs_hash = UInt64(0)
        self.last_physics_hash = UInt64(0)
        self.last_combined_hash = UInt64(0)
        self.has_physics_world = False
        self.slot_combined_ticks = List[Int](length=ROLLBACK_SNAPSHOT_RING, fill=-1)
        self.slot_combined_hashes = List[UInt64](length=ROLLBACK_SNAPSHOT_RING, fill=UInt64(0))
        self.pending_restore_tick = -1
        self.pending_resim_end_tick = -1
        self.ecs_captures = 0
        self.physics_captures = 0
        self.ecs_restores = 0
        self.physics_restores = 0
        self.snapshot_blobs_written = 0
        self.snapshot_blobs_loaded = 0
        self.input_history = Dict[Int, List[UInt8]]()
        self.resim_steps = List[RollbackStepEntry]()
        self.next_step_handle = 1
        self.step_physics_on_resim = True
        self.is_resimulating = False
        self.active_resim_tick = -1
        self.resimulations_performed = 0
        self.resim_ticks_executed = 0
        self.last_resim_start_tick = -1
        self.last_resim_end_tick = -1
        self.bind_tick_input_fn = None
        self.resim_inputs_bound = 0
        self.stalled_frames = 0
        self.auto_sync_fixed_systems = True
        self._synced_fixed_system_count = 0

    def set_input_binder(mut self, fn_ptr: RollbackBindInputFn):
        """Registers the typed `RollbackStepInputBuffer[InputT]` pre-step binder called before every resim tick."""
        self.bind_tick_input_fn = Optional[RollbackBindInputFn](fn_ptr)

    def register_resim_step(
        mut self, name: String, fn_ptr: SystemFn, user_ctx: Int = 0, order: Int = 0
    ) -> Int:
        """Registers or updates a flat value/handle resimulation step and returns its stable handle (`#092`)."""
        for i in range(len(self.resim_steps)):
            if self.resim_steps[i].name == name:
                self.resim_steps[i].fn_ptr = fn_ptr
                self.resim_steps[i].user_ctx = user_ctx
                self.resim_steps[i].order = order
                self.resim_steps[i].active = True
                return self.resim_steps[i].handle
        var h = self.next_step_handle
        self.next_step_handle += 1
        self.resim_steps.append(RollbackStepEntry(h, name, fn_ptr, user_ctx, order, True))
        return h

    def unregister_resim_step(mut self, handle: Int) -> Bool:
        """Removes a registered resimulation step by its flat handle."""
        for i in range(len(self.resim_steps)):
            if self.resim_steps[i].handle == handle and self.resim_steps[i].active:
                self.resim_steps[i].active = False
                return True
        return False

    def active_resim_step_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.resim_steps)):
            if self.resim_steps[i].active:
                cnt += 1
        return cnt

    def clear_resim_steps(mut self):
        self.resim_steps.clear()

    def register_resim_system(mut self, name: String, fn_ptr: SystemFn, user_ctx: Int = 0):
        """Registers a deterministic `STAGE_FIXED_UPDATE` system into the flat resimulation table."""
        _ = self.register_resim_step(name, fn_ptr, user_ctx, len(self.resim_steps))

    def _auto_sync_fixed_systems_from_stage(mut self, stage: _StageGraph):
        """Dynamically syncs newly added `STAGE_FIXED_UPDATE` systems into `resim_steps` by value
        without resurrecting explicitly unregistered steps (`#092`)."""
        ref sys = stage.systems
        for i in range(len(sys)):
            var nm = sys[i].name
            if (
                nm == "flint.net.rollback_driver"
                or nm == "flint.net.fixed_step"
                or nm == "flint.net.rollback_bind_forward"
            ):
                continue
            var found_idx = -1
            for ri in range(len(self.resim_steps)):
                if self.resim_steps[ri].name == nm:
                    found_idx = ri
                    break
            if found_idx >= 0:
                if self.resim_steps[found_idx].active:
                    self.resim_steps[found_idx].fn_ptr = sys[i].fn_ptr
                    self.resim_steps[found_idx].user_ctx = sys[i].user_ctx
                    self.resim_steps[found_idx].order = i
            else:
                _ = self.register_resim_step(nm, sys[i].fn_ptr, sys[i].user_ctx, i)
        self._synced_fixed_system_count = len(sys)

    def sync_fixed_systems_from(mut self, app: EngineApp):
        """Safely snapshots all `STAGE_FIXED_UPDATE` systems by value into the flat `resim_steps`
        table without retaining any raw pointer to `app.schedule` (`#092`)."""
        ref sys = app.schedule.stages[STAGE_FIXED_UPDATE].systems
        for i in range(len(sys)):
            var nm = sys[i].name
            if (
                nm == "flint.net.rollback_driver"
                or nm == "flint.net.fixed_step"
                or nm == "flint.net.rollback_bind_forward"
            ):
                continue
            _ = self.register_resim_step(nm, sys[i].fn_ptr, sys[i].user_ctx, i)
        self._synced_fixed_system_count = len(sys)

    def record_tick_input(mut self, tick: Int, payload: List[UInt8]):
        """Buffers canonical input bytes for `tick` so rollback resimulation replays identical inputs."""
        self.input_history[tick] = payload.copy()

    def get_tick_input(self, tick: Int) -> Tuple[Bool, List[UInt8]]:
        var found = self.input_history.get(tick)
        if found:
            return (True, found.value().copy())
        return (False, List[UInt8]())

    def request_restore(mut self, tick: Int, resim_through_tick: Int = -1):
        """Queues a rollback restore to `tick` and multi-tick resimulation through `resim_through_tick`
        (defaults to `current_tick - 1` when `resim_through_tick < 0`) on the next `STAGE_FIXED_UPDATE`."""
        self.pending_restore_tick = tick
        self.pending_resim_end_tick = resim_through_tick

    @staticmethod
    def _combine_hashes(ecs_h: UInt64, phys_h: UInt64) -> UInt64:
        if phys_h == UInt64(0):
            return ecs_h if ecs_h != UInt64(0) else UInt64(1)
        var combined = mix64(ecs_h ^ mix64(phys_h ^ UInt64(0x504859535F524235)))
        return combined if combined != UInt64(0) else UInt64(1)

    def state_hash_for_tick(self, tick: Int) -> UInt64:
        """Returns the real combined ECS (+ Physics when present) checksum for `tick` (`#092`)."""
        if tick >= 0:
            var s = tick & ROLLBACK_SNAPSHOT_MASK
            if (
                s < len(self.slot_combined_ticks)
                and self.slot_combined_ticks[s] == tick
                and self.slot_combined_hashes[s] != UInt64(0)
            ):
                return self.slot_combined_hashes[s]
            var aslot = self.ecs_arena._slot_index(tick)
            if self.ecs_arena.slot_ticks[aslot] == tick and self.ecs_arena.slot_hashes[aslot] != UInt64(0):
                var eh = self.ecs_arena.slot_hashes[aslot]
                var ph = UInt64(0)
                if self.has_physics_world and self.physics_adapter.flat_ring[s].tick == tick:
                    ph = self.physics_adapter._hash_flat_ring_slot(tick)
                return Self._combine_hashes(eh, ph)
        if self.last_combined_hash != UInt64(0):
            return self.last_combined_hash
        return self.last_ecs_hash

    def capture_tick(
        mut self,
        tick: Int,
        mut world: World,
        pw_opt: Optional[Pointer[PhysicsWorld, MutAnyOrigin]] = None,
    ) -> Bool:
        """Captures `World` flat snapshot (POD columns, topology, `has_custom_bin`, `sparse_sets`) and
        `PhysicsWorld` at `tick`, computing the combined ECS + Physics state checksum (`#092`)."""
        var h = self.ecs_arena.save_flat_snapshot(tick, world)
        self.last_ecs_hash = h
        self.last_captured_tick = tick
        self.current_tick = tick
        self.ecs_captures += 1
        var phys_h = UInt64(0)
        if pw_opt:
            self.has_physics_world = True
            self.physics_adapter.capture_flat_ring_from(tick, pw_opt.value()[unsafe_offset=0])
            self.physics_captures += 1
            phys_h = self.physics_adapter._hash_flat_ring_slot(tick)
        self.last_physics_hash = phys_h
        var combined = Self._combine_hashes(h, phys_h)
        self.last_combined_hash = combined
        var s = tick & ROLLBACK_SNAPSHOT_MASK
        if s < len(self.slot_combined_ticks):
            self.slot_combined_ticks[s] = tick
            self.slot_combined_hashes[s] = combined
        return True

    def restore_now(
        mut self,
        tick: Int,
        mut world: World,
        pw_opt: Optional[Pointer[PhysicsWorld, MutAnyOrigin]] = None,
    ) -> Bool:
        """Immediately restores `World` flat snapshot (POD columns, topology, `has_custom_bin`, `sparse_sets`) and `PhysicsWorld` from `tick`."""
        var ok_ecs = self.ecs_arena.load_flat_snapshot(tick, world)
        if ok_ecs:
            self.ecs_restores += 1
        var ok_phys = True
        if pw_opt:
            self.has_physics_world = True
            ok_phys = self.physics_adapter.restore_flat_ring_into(
                tick, pw_opt.value()[unsafe_offset=0]
            )
            if ok_phys:
                self.physics_restores += 1
        if ok_ecs:
            self.current_tick = tick
            var aslot = self.ecs_arena._slot_index(tick)
            if self.ecs_arena.slot_ticks[aslot] == tick:
                self.last_ecs_hash = self.ecs_arena.slot_hashes[aslot]
            var s = tick & ROLLBACK_SNAPSHOT_MASK
            if pw_opt and self.physics_adapter.flat_ring[s].tick == tick:
                self.last_physics_hash = self.physics_adapter._hash_flat_ring_slot(tick)
            elif not pw_opt:
                self.last_physics_hash = UInt64(0)
            self.last_combined_hash = Self._combine_hashes(self.last_ecs_hash, self.last_physics_hash)
            if s < len(self.slot_combined_ticks):
                self.slot_combined_ticks[s] = tick
                self.slot_combined_hashes[s] = self.last_combined_hash
        return ok_ecs and ok_phys

    def write_snapshot_blob(self, tick: Int, mut writer: BlobWriter):
        """Serializes `EcsRollbackArena` + optional `PhysicsRollbackAdapter` flat slot at `tick`
        into `writer` for `RollbackSession` resync & replay keyframes (`#092`)."""
        var eff_tick = tick if tick >= 0 else (self.last_captured_tick if self.last_captured_tick >= 0 else self.current_tick)
        var aslot = self.ecs_arena._slot_index(eff_tick)
        var has_ecs = eff_tick >= 0 and self.ecs_arena.slot_ticks[aslot] == eff_tick
        var pslot = eff_tick & ROLLBACK_SNAPSHOT_MASK
        var has_phys = self.has_physics_world and eff_tick >= 0 and self.physics_adapter.flat_ring[pslot].tick == eff_tick
        var ecs_h = self.ecs_arena.slot_hashes[aslot] if has_ecs else self.last_ecs_hash
        var phys_h = self.physics_adapter._hash_flat_ring_slot(eff_tick) if has_phys else UInt64(0)
        var comb_h = Self._combine_hashes(ecs_h, phys_h)

        writer.u32(_DRIVER_SNAPSHOT_MAGIC)
        writer.u32(UInt32(1))
        writer.integer(eff_tick)
        writer.u64(ecs_h)
        writer.u64(phys_h)
        writer.u64(comb_h)
        writer.boolean(has_ecs)
        writer.boolean(has_phys)

        if has_ecs:
            var raw_len = self.ecs_arena.slot_raw_lengths[aslot]
            var raw_base = aslot * self.ecs_arena.raw_slot_capacity
            writer.integer(raw_len)
            if raw_len > 0:
                writer.write_bytes_raw(Int(self.ecs_arena.raw_flat.unsafe_ptr()) + raw_base, raw_len)
            ref bindings = self.ecs_arena.slot_bindings[aslot]
            writer.integer(len(bindings))
            for bi in range(len(bindings)):
                var bd = bindings[bi]
                writer.integer(bd.arch_idx)
                writer.integer(bd.chunk_idx)
                writer.integer(bd.col_idx)
                writer.integer(bd.comp_type_id)
                writer.integer(bd.byte_offset_in_slot)
                writer.integer(bd.byte_len)
                writer.integer(bd.row_count)

            ref topo = self.ecs_arena.slot_topologies[aslot]
            writer.boolean(topo.valid)
            writer.integer(topo.live_entities)
            writer.integer(len(topo.entities))
            for ei in range(len(topo.entities)):
                ref er = topo.entities[ei]
                writer.u32(er.generation)
                writer.boolean(er.alive)
                writer.integer(Int(er.archetype_id))
                writer.integer(Int(er.chunk_idx))
                writer.integer(Int(er.row_in_chunk))
                writer.u64(er.sparse_mask.w0)
                writer.u64(er.sparse_mask.w1)
                writer.u64(er.sparse_mask.w2)
                writer.u64(er.sparse_mask.w3)
                writer.integer(len(er.sparse_mask.overflow))
                for oi in range(len(er.sparse_mask.overflow)):
                    writer.u64(er.sparse_mask.overflow[oi])
            writer.integer(len(topo.free_indices))
            for fi in range(len(topo.free_indices)):
                writer.u32(topo.free_indices[fi])
            writer.integer(topo.chunk_count)
            for ci in range(topo.chunk_count):
                ref cm = topo.chunks[ci]
                writer.integer(cm.arch_idx)
                writer.integer(cm.chunk_idx)
                writer.integer(cm.row_count)
                writer.integer(len(cm.entities))
                for cei in range(len(cm.entities)):
                    writer.u64(cm.entities[cei].to_bits())
            writer.integer(topo.custom_bin_count)
            for cbi in range(topo.custom_bin_count):
                ref cb = topo.custom_bins[cbi]
                writer.integer(cb.arch_idx)
                writer.integer(cb.chunk_idx)
                writer.integer(cb.col_idx)
                writer.integer(cb.comp_type_id)
                writer.integer(cb.row_count)
                writer.integer(len(cb.payload))
                if len(cb.payload) > 0:
                    writer.write_bytes_raw(Int(cb.payload.unsafe_ptr()), len(cb.payload))
            writer.integer(topo.sparse_set_count)
            for ssi in range(topo.sparse_set_count):
                ref ss = topo.sparse_sets[ssi]
                writer.integer(ss.sparse_idx)
                writer.integer(ss.comp_type_id)
                writer.integer(ss.elem_size)
                writer.integer(ss.dense_count)
                writer.integer(ss.raw_data_offset)
                writer.integer(ss.raw_data_len)
                for di in range(ss.dense_count):
                    writer.u64(ss.dense_entities[di].to_bits())
                    writer.u32(ss.changed_ticks[di] if di < len(ss.changed_ticks) else UInt32(0))
                writer.integer(len(ss.custom_bin_payload))
                if len(ss.custom_bin_payload) > 0:
                    writer.write_bytes_raw(Int(ss.custom_bin_payload.unsafe_ptr()), len(ss.custom_bin_payload))

        if has_phys:
            ref pf = self.physics_adapter.flat_ring[pslot]
            writer.f32(pf.time_s)
            writer.integer(pf.body_count)
            for bi in range(pf.body_count):
                var fb = pf.bodies[bi]
                writer.vec3(fb.pos)
                writer.quat(fb.rot)
                writer.vec3(fb.linear_vel)
                writer.vec3(fb.angular_vel)
                writer.vec3(fb.force_accum)
                writer.vec3(fb.torque_accum)
                writer.boolean(fb.awake)
                writer.integer(fb.sleep_ticks)
                writer.boolean(fb.in_water)
                writer.integer(fb.water_volume_id)
                writer.boolean(fb.active)
            writer.integer(pf.cache_next_id)
            writer.integer(len(pf.cache_entries))
            for ci in range(len(pf.cache_entries)):
                ref c = pf.cache_entries[ci]
                writer.integer(c.a)
                writer.integer(c.b)
                writer.integer(c.feature)
                writer.integer(c.id)
                writer.integer(c.ticks)
                writer.vec3(c.normal)
                writer.vec3(c.anchor)
                writer.f32(c.impulse)
                writer.vec3(c.tangent)
                writer.boolean(c.seen)
            writer.integer(len(pf.touching_a))
            for ti in range(len(pf.touching_a)):
                writer.integer(pf.touching_a[ti])
                writer.integer(pf.touching_b[ti])
            writer.integer(len(pf.island_labels))
            for li in range(len(pf.island_labels)):
                writer.integer(pf.island_labels[li])
            writer.integer(len(pf.island_link_a))
            for lki in range(len(pf.island_link_a)):
                writer.integer(pf.island_link_a[lki])
                writer.integer(pf.island_link_b[lki])
            writer.integer(len(pf.island_pending))
            for pi in range(len(pf.island_pending)):
                writer.integer(pf.island_pending[pi])
            writer.integer(pf.island_splits)
            writer.integer(pf.island_merges)
            writer.integer(len(pf.graph_keys))
            for gi in range(len(pf.graph_keys)):
                writer.integer(pf.graph_keys[gi])
                writer.integer(pf.graph_colours[gi])
            writer.integer(pf.graph_overflow)
            writer.integer(pf.graph_used)

    def read_snapshot_blob(
        mut self,
        addr: Int,
        length: Int,
        world_opt: Optional[Pointer[World, MutAnyOrigin]] = None,
        pw_opt: Optional[Pointer[PhysicsWorld, MutAnyOrigin]] = None,
    ) -> Tuple[Bool, Int]:
        """Restores an `EcsRollbackArena` + optional `PhysicsRollbackAdapter` snapshot slot from
        `(addr, length)` and applies it into `world_opt`/`pw_opt` when provided (`#092`).
        Returns `(ok, snap_tick)`."""
        if addr == 0 or length < 42:
            return (False, -1)
        var r = SnapshotReader(addr, length)
        var magic = r.u32()
        var ver = r.u32()
        if r.failed or magic != _DRIVER_SNAPSHOT_MAGIC or ver != UInt32(1):
            return (False, -1)
        var snap_tick = r.integer()
        var ecs_h = r.u64()
        var phys_h = r.u64()
        var comb_h = r.u64()
        var has_ecs = r.boolean()
        var has_phys = r.boolean()
        if r.failed or snap_tick < 0:
            return (False, -1)

        var aslot = self.ecs_arena._slot_index(snap_tick)
        var pslot = snap_tick & ROLLBACK_SNAPSHOT_MASK

        if has_ecs:
            var raw_len = r.integer()
            if r.failed or raw_len < 0 or raw_len > r.remaining():
                return (False, -1)
            self.ecs_arena.ensure_raw_capacity(max(64, raw_len))
            var raw_base = aslot * self.ecs_arena.raw_slot_capacity
            if raw_len > 0:
                _ = external_call["memcpy", Int](
                    Int(self.ecs_arena.raw_flat.unsafe_ptr()) + raw_base,
                    r.addr + r.offset,
                    raw_len,
                )
                r.offset += raw_len
            self.ecs_arena.slot_raw_lengths[aslot] = raw_len

            var n_bind = r.integer()
            if r.failed or n_bind < 0 or n_bind > 65536:
                return (False, -1)
            ref sb = self.ecs_arena.slot_bindings[aslot]
            sb.clear()
            for _ in range(n_bind):
                var ai = r.integer()
                var chi = r.integer()
                var coi = r.integer()
                var tid = r.integer()
                var boff = r.integer()
                var blen = r.integer()
                var rcnt = r.integer()
                if r.failed:
                    return (False, -1)
                sb.append(EcsColumnSpanBinding(ai, chi, coi, tid, boff, blen, rcnt))

            ref topo = self.ecs_arena.slot_topologies[aslot]
            topo.valid = r.boolean()
            topo.live_entities = r.integer()
            var n_ent = r.integer()
            if r.failed or n_ent < 0 or n_ent > 1_048_576:
                return (False, -1)
            topo.entities.clear()
            for _ in range(n_ent):
                var gen = r.u32()
                var alive = r.boolean()
                var arch_id = Int32(r.integer())
                var ch_idx = Int32(r.integer())
                var row_i = Int32(r.integer())
                var w0 = r.u64()
                var w1 = r.u64()
                var w2 = r.u64()
                var w3 = r.u64()
                var n_ov = r.integer()
                if r.failed or n_ov < 0 or n_ov > 4096:
                    return (False, -1)
                var bs = ComponentBitSet(w0, w1, w2, w3)
                for _ in range(n_ov):
                    bs.overflow.append(r.u64())
                if r.failed:
                    return (False, -1)
                topo.entities.append(EntityRecord(gen, alive, arch_id, ch_idx, row_i, bs^))

            var n_free = r.integer()
            if r.failed or n_free < 0 or n_free > 1_048_576:
                return (False, -1)
            topo.free_indices.clear()
            for _ in range(n_free):
                topo.free_indices.append(r.u32())

            var n_ch = r.integer()
            if r.failed or n_ch < 0 or n_ch > 65536:
                return (False, -1)
            topo.chunk_count = n_ch
            for ci in range(n_ch):
                var ai = r.integer()
                var chi = r.integer()
                var rc = r.integer()
                var n_ce = r.integer()
                if r.failed or n_ce < 0 or n_ce > 1_048_576:
                    return (False, -1)
                if ci >= len(topo.chunks):
                    topo.chunks.append(_ChunkSnapshotMeta(ai, chi, rc))
                ref cm = topo.chunks[ci]
                cm.arch_idx = ai
                cm.chunk_idx = chi
                cm.row_count = rc
                cm.entities.clear()
                for _ in range(n_ce):
                    cm.entities.append(Entity.from_bits(r.u64()))
                if r.failed:
                    return (False, -1)

            var n_cb = r.integer()
            if r.failed or n_cb < 0 or n_cb > 65536:
                return (False, -1)
            topo.custom_bin_count = n_cb
            for cbi in range(n_cb):
                var ai = r.integer()
                var chi = r.integer()
                var coi = r.integer()
                var tid = r.integer()
                var rc = r.integer()
                var plen = r.integer()
                if r.failed or plen < 0 or plen > r.remaining():
                    return (False, -1)
                if cbi >= len(topo.custom_bins):
                    topo.custom_bins.append(_CustomBinColSnapshot(ai, chi, coi, tid, rc))
                ref cb = topo.custom_bins[cbi]
                cb.arch_idx = ai
                cb.chunk_idx = chi
                cb.col_idx = coi
                cb.comp_type_id = tid
                cb.row_count = rc
                cb.payload.resize(unsafe_uninit_length=plen)
                if plen > 0:
                    _ = external_call["memcpy", Int](
                        Int(cb.payload.unsafe_ptr()),
                        r.addr + r.offset,
                        plen,
                    )
                    r.offset += plen

            var n_ss = r.integer()
            if r.failed or n_ss < 0 or n_ss > 65536:
                return (False, -1)
            topo.sparse_set_count = n_ss
            for ssi in range(n_ss):
                var si = r.integer()
                var tid = r.integer()
                var esz = r.integer()
                var dcnt = r.integer()
                var roff = r.integer()
                var rlen = r.integer()
                if r.failed or dcnt < 0 or dcnt > 1_048_576:
                    return (False, -1)
                if ssi >= len(topo.sparse_sets):
                    topo.sparse_sets.append(_SparseSetSnapshot())
                ref ss = topo.sparse_sets[ssi]
                ss.sparse_idx = si
                ss.comp_type_id = tid
                ss.elem_size = esz
                ss.dense_count = dcnt
                ss.raw_data_offset = roff
                ss.raw_data_len = rlen
                ss.dense_entities.clear()
                ss.changed_ticks.clear()
                for _ in range(dcnt):
                    ss.dense_entities.append(Entity.from_bits(r.u64()))
                    ss.changed_ticks.append(r.u32())
                var cplen = r.integer()
                if r.failed or cplen < 0 or cplen > r.remaining():
                    return (False, -1)
                ss.custom_bin_payload.resize(unsafe_uninit_length=cplen)
                if cplen > 0:
                    _ = external_call["memcpy", Int](
                        Int(ss.custom_bin_payload.unsafe_ptr()),
                        r.addr + r.offset,
                        cplen,
                    )
                    r.offset += cplen

            self.ecs_arena.slot_ticks[aslot] = snap_tick
            self.ecs_arena.slot_hashes[aslot] = ecs_h if ecs_h != UInt64(0) else UInt64(1)

        if has_phys:
            var time_s = r.f32()
            var nb = r.integer()
            if r.failed or nb < 0 or nb > 65536:
                return (False, -1)
            ref pf = self.physics_adapter.flat_ring[pslot]
            if nb > len(pf.bodies):
                pf.bodies.resize(nb, PhysicsFlatBodyState())
            pf.tick = snap_tick
            pf.time_s = time_s
            pf.body_count = nb
            for bi in range(nb):
                var pos = r.vec3()
                var rot = r.quat()
                var lv = r.vec3()
                var av = r.vec3()
                var fa = r.vec3()
                var ta = r.vec3()
                var awk = r.boolean()
                var slp = r.integer()
                var inw = r.boolean()
                var wvid = r.integer()
                var act = r.boolean()
                if r.failed:
                    return (False, -1)
                pf.bodies[bi] = PhysicsFlatBodyState(
                    pos, rot, lv, av, fa, ta, awk, slp, inw, wvid, act
                )
            pf.cache_next_id = r.integer()
            var nc = r.integer()
            if r.failed or nc < 0 or nc > 65536:
                return (False, -1)
            pf.cache_entries.clear()
            for _ in range(nc):
                var ca = r.integer()
                var cb = r.integer()
                var cf = r.integer()
                var cid = r.integer()
                var ct = r.integer()
                var cn = r.vec3()
                var can = r.vec3()
                var cimp = r.f32()
                var ctan = r.vec3()
                var cseen = r.boolean()
                if r.failed:
                    return (False, -1)
                var cc = CachedContact(ca, cb, cf, cid, cn, can, cimp)
                cc.ticks = ct
                cc.tangent = ctan
                cc.seen = cseen
                pf.cache_entries.append(cc)
            var nt = r.integer()
            if r.failed or nt < 0 or nt > 65536:
                return (False, -1)
            pf.touching_a.clear()
            pf.touching_b.clear()
            for _ in range(nt):
                pf.touching_a.append(r.integer())
                pf.touching_b.append(r.integer())
            var nl = r.integer()
            if r.failed or nl < 0 or nl > 65536:
                return (False, -1)
            pf.island_labels.clear()
            for _ in range(nl):
                pf.island_labels.append(r.integer())
            var nlk = r.integer()
            if r.failed or nlk < 0 or nlk > 65536:
                return (False, -1)
            pf.island_link_a.clear()
            pf.island_link_b.clear()
            for _ in range(nlk):
                pf.island_link_a.append(r.integer())
                pf.island_link_b.append(r.integer())
            var np = r.integer()
            if r.failed or np < 0 or np > 65536:
                return (False, -1)
            pf.island_pending.clear()
            for _ in range(np):
                pf.island_pending.append(r.integer())
            pf.island_splits = r.integer()
            pf.island_merges = r.integer()
            var ng = r.integer()
            if r.failed or ng < 0 or ng > 65536:
                return (False, -1)
            pf.graph_keys.clear()
            pf.graph_colours.clear()
            for _ in range(ng):
                pf.graph_keys.append(r.integer())
                pf.graph_colours.append(r.integer())
            pf.graph_overflow = r.integer()
            pf.graph_used = r.integer()
            if r.failed:
                return (False, -1)
            self.has_physics_world = True

        self.last_ecs_hash = ecs_h
        self.last_physics_hash = phys_h
        self.last_combined_hash = comb_h if comb_h != UInt64(0) else Self._combine_hashes(ecs_h, phys_h)
        self.last_captured_tick = snap_tick
        self.current_tick = snap_tick
        if pslot < len(self.slot_combined_ticks):
            self.slot_combined_ticks[pslot] = snap_tick
            self.slot_combined_hashes[pslot] = self.last_combined_hash
        self.snapshot_blobs_loaded += 1

        if world_opt:
            _ = self.restore_now(snap_tick, world_opt.value()[unsafe_offset=0], pw_opt)
        elif has_phys and pw_opt:
            if self.physics_adapter.restore_flat_ring_into(snap_tick, pw_opt.value()[unsafe_offset=0]):
                self.physics_restores += 1
        return (True, snap_tick)


comptime PredictionPhysicsRestepFn = def(
    Pointer[World, MutAnyOrigin],
    Pointer[Resources, MutAnyOrigin],
    Int,
    PredictedState,
    Float32,
) thin -> None
"""Optional post-reconciliation physics re-step hook `(world_ptr, res_ptr, net_id, reconciled_state, dt)`."""


struct PredictionResource[InputT: RollbackInput](Resource, Movable):
    """Generic `Resource` wrapper for `ClientPredictionBuffer[InputT]`, `VisualSmoother`, and `ClockPacer`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64(reflect[Self].name())
    var buffer: ClientPredictionBuffer[Self.InputT]
    var smoother: VisualSmoother
    var clock_pacer: ClockPacer
    var tracked_net_id: Int
    var auto_apply_transform: Bool
    var reconciliations: Int
    var smoother_steps: Int
    var last_reconciled_state: PredictedState
    var last_reconciled_net_id: Int
    var last_rtt_ms: Float64
    var physics_restep_fn: Optional[PredictionPhysicsRestepFn]
    var physics_resteps: Int

    def __init__(
        out self,
        capacity: Int = 128,
        tracked_net_id: Int = -1,
        auto_apply_transform: Bool = True,
    ):
        self.buffer = ClientPredictionBuffer[Self.InputT](capacity=capacity)
        self.smoother = VisualSmoother()
        self.clock_pacer = ClockPacer()
        self.tracked_net_id = tracked_net_id
        self.auto_apply_transform = auto_apply_transform
        self.reconciliations = 0
        self.smoother_steps = 0
        self.last_reconciled_state = PredictedState()
        self.last_reconciled_net_id = -1
        self.last_rtt_ms = 0.0
        self.physics_restep_fn = None
        self.physics_resteps = 0

    def set_physics_restep_hook(mut self, fn_ptr: PredictionPhysicsRestepFn):
        """Registers an optional physics re-step callback invoked after server reconciliation."""
        self.physics_restep_fn = Optional[PredictionPhysicsRestepFn](fn_ptr)

    def clear_physics_restep_hook(mut self):
        self.physics_restep_fn = None

    def predict_local(
        mut self,
        mut rep: NetReplicationResource,
        tick: Int,
        input: Self.InputT,
        predicted: PredictedState,
        dt: Float32 = Float32(1.0 / 60.0),
    ) -> Bool:
        """Client: records the locally simulated result of `input` at `tick` and queues the input
        frame upstream (redundantly) for the server."""
        var w = BitWriter(64)
        input.encode_bits(w)
        if not rep.submit_local_input(tick, w.finish()):
            return False
        self.buffer.push_predicted(tick, input, predicted, tick, dt)
        return True

    def _auth_state(
        self,
        rep: NetReplicationResource,
        net_id: Int,
        auth_combat: Optional[CombatStateComponent] = None,
    ) -> Tuple[Bool, Int, PredictedState]:
        if not rep.receiver.has_acked_input_seq:
            return (False, -1, PredictedState())
        var acked = rep.receiver.last_acked_input_seq
        if self.buffer.has_acked and acked <= self.buffer.last_acked_input_seq:
            return (False, acked, PredictedState())
        var found = rep.get_client_entity(net_id)
        if not found[0] or not found[1].active:
            return (False, acked, PredictedState())
        var e = found[1]
        var st = PredictedState(e.pos, e.vel, e.rot, e.state_flags)
        if auth_combat:
            ref cs = auth_combat.value()
            st.hp = cs.hp
            st.max_hp = cs.max_hp
            st.poise = cs.poise
            st.team = cs.team
            st.hitstop_ticks = cs.hitstop_ticks
            st.state_hash = st.compute_hash()
        return (True, acked, st)

    def reconcile_from_server(
        mut self,
        rep: NetReplicationResource,
        net_id: Int,
        rtt_ms: Float64 = 0.0,
        auth_combat: Optional[CombatStateComponent] = None,
    ) -> Tuple[Bool, PredictedState]:
        """Client: when a snapshot acked a newer input tick, rewinds to the server state of `net_id`,
        updates `ClockPacer`, and replays the unacked inputs (delta replay + `VisualSmoother` correction)."""
        var a = self._auth_state(rep, net_id, auth_combat)
        if not a[0]:
            return (False, self.buffer.latest_predicted_state())
        var latest_seq = self.buffer.last_acked_input_seq
        if self.buffer.count > 0:
            var tail = (self.buffer.head + self.buffer.count - 1) % self.buffer.capacity
            latest_seq = self.buffer.entries[tail].input_seq
        _ = self.clock_pacer.observe_server_tick(latest_seq, a[1], rtt_ms)
        var st = self.buffer.reconcile_smoothed(a[1], a[2], self.smoother)
        self.reconciliations += 1
        self.last_reconciled_state = st
        self.last_reconciled_net_id = net_id
        return (True, st)

    def reconcile_from_server_with[
        StepperT: PredictionStepper
    ](
        mut self,
        rep: NetReplicationResource,
        net_id: Int,
        mut stepper: StepperT,
        default_dt: Float32 = Float32(1.0 / 60.0),
        rtt_ms: Float64 = 0.0,
    ) -> Tuple[Bool, PredictedState]:
        """As `reconcile_from_server`, but re-simulates unacked inputs with `stepper`."""
        var a = self._auth_state(rep, net_id)
        if not a[0]:
            return (False, self.buffer.latest_predicted_state())
        var latest_seq = self.buffer.last_acked_input_seq
        if self.buffer.count > 0:
            var tail = (self.buffer.head + self.buffer.count - 1) % self.buffer.capacity
            latest_seq = self.buffer.entries[tail].input_seq
        _ = self.clock_pacer.observe_server_tick(latest_seq, a[1], rtt_ms)
        var prev = self.buffer.latest_predicted_state()
        var had_prev = self.buffer.has_latest_state
        var prev_mis = self.buffer.mispredictions
        var st = self.buffer.reconcile_with[StepperT](a[1], a[2], stepper, default_dt)
        if had_prev and (
            self.buffer.mispredictions > prev_mis
            or not self.buffer._states_match(prev, st)
        ):
            self.smoother.record_correction(
                self.smoother.smooth_pos(prev.pos), st.pos,
                self.smoother.smooth_rot(prev.rot), st.rot,
            )
        self.reconciliations += 1
        self.last_reconciled_state = st
        self.last_reconciled_net_id = net_id
        return (True, st)

    def latest(self) -> PredictedState:
        return self.buffer.latest_predicted_state()

    def visual_pos(self) -> Vec3:
        """Presentation position: latest prediction plus the decaying correction offset."""
        return self.smoother.smooth_pos(self.buffer.latest_predicted_state().pos)


def pop_client_input_as[
    InputT: RollbackInput
](mut rep: NetReplicationResource, cid: Int) -> Tuple[Bool, Int, InputT]:
    """Server: `pop_client_input` decoded through `InputT.decode_bits`."""
    var res = rep.pop_client_input(cid)
    var inp = InputT()
    if not res[0]:
        return (False, -1, inp)
    var r = BitReader(res[2])
    inp.decode_bits(r)
    if r.overflowed:
        return (False, res[1], InputT())
    return (True, res[1], inp)


def register_net_pod_component[
    C: NetPodComponent
](mut rep: NetReplicationResource, slot: Int) -> Bool:
    """Replicates component `C` in extra payload `slot` (register identically on server and client)."""
    return rep.register_pod_slot(slot, _pod_encode[C], _pod_decode[C])


# ---------------------------------------------------------------------------
# 3 Serializable ECS Networking Components
# ---------------------------------------------------------------------------

struct NetworkIdentityComponent(SerializableComponent, ImplicitlyCopyable):
    """Network identity and authority ownership for a replicated ECS entity."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.net.NetworkIdentityComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "NetworkIdentityComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("NNID")
    comptime SCHEMA_VERSION: Int = 2

    var net_id: Int
    var owner_peer_id: Int
    var is_local: Bool
    var authority: UInt8
    var prefab_id: UInt32

    def __init__(
        out self,
        net_id: Int = 0,
        owner_peer_id: Int = 0,
        is_local: Bool = False,
        authority: UInt8 = NET_AUTHORITY_SERVER,
        prefab_id: UInt32 = 0,
    ):
        self.net_id = net_id
        self.owner_peer_id = owner_peer_id
        self.is_local = is_local
        self.authority = authority
        self.prefab_id = prefab_id

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.net_id)
        out.integer(self.owner_peer_id)
        out.boolean(self.is_local)
        out.u8(self.authority)
        out.u32(self.prefab_id)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var nid = reader.integer()
        var opid = reader.integer()
        var loc = reader.boolean()
        var auth = reader.u8()
        var pf = UInt32(0)
        if version >= 2:
            pf = reader.u32()
        if reader.failed:
            raise Error("NetworkIdentityComponent: truncated blob")
        return Self(nid, opid, loc, auth, pf)

    def write_json(self) -> String:
        return (
            "{\"net_id\": " + String(self.net_id)
            + ", \"owner_peer_id\": " + String(self.owner_peer_id)
            + ", \"is_local\": " + ("true" if self.is_local else "false")
            + ", \"authority\": " + String(Int(self.authority))
            + ", \"prefab_id\": " + String(Int(self.prefab_id))
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var nid = doc.integer(doc.object_get(node, "net_id"), 0)
        var opid = doc.integer(doc.object_get(node, "owner_peer_id"), 0)
        var loc = doc.boolean(doc.object_get(node, "is_local"), False)
        var auth = UInt8(doc.integer(doc.object_get(node, "authority"), Int(NET_AUTHORITY_SERVER)))
        var pf = UInt32(doc.integer(doc.object_get(node, "prefab_id"), 0))
        return Self(nid, opid, loc, auth, pf)


struct ReplicationComponent(SerializableComponent, ImplicitlyCopyable):
    """Per-entity snapshot replication masks, AOI priority, and lag-comp hitbox settings."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.net.ReplicationComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "ReplicationComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("NREP")
    comptime SCHEMA_VERSION: Int = 1

    var replicate_pos: Bool
    var replicate_rot: Bool
    var replicate_vel: Bool
    var replicate_state: Bool
    var state_flags: UInt32
    var base_priority: Float32
    var interest_radius: Float32
    var hitbox_radius: Float32
    var record_lag_comp: Bool

    def __init__(
        out self,
        replicate_pos: Bool = True,
        replicate_rot: Bool = True,
        replicate_vel: Bool = True,
        replicate_state: Bool = True,
        state_flags: UInt32 = 0,
        base_priority: Float32 = 1.0,
        interest_radius: Float32 = 110.0,
        hitbox_radius: Float32 = 0.5,
        record_lag_comp: Bool = True,
    ):
        self.replicate_pos = replicate_pos
        self.replicate_rot = replicate_rot
        self.replicate_vel = replicate_vel
        self.replicate_state = replicate_state
        self.state_flags = state_flags
        self.base_priority = base_priority
        self.interest_radius = interest_radius
        self.hitbox_radius = hitbox_radius
        self.record_lag_comp = record_lag_comp

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.replicate_pos)
        out.boolean(self.replicate_rot)
        out.boolean(self.replicate_vel)
        out.boolean(self.replicate_state)
        out.u32(self.state_flags)
        out.f32(self.base_priority)
        out.f32(self.interest_radius)
        out.f32(self.hitbox_radius)
        out.boolean(self.record_lag_comp)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var rp = reader.boolean()
        var rr = reader.boolean()
        var rv = reader.boolean()
        var rs = reader.boolean()
        var sf = reader.u32()
        var bp = reader.f32()
        var ir = reader.f32()
        var hr = reader.f32()
        var lc = reader.boolean()
        if reader.failed:
            raise Error("ReplicationComponent: truncated blob")
        return Self(rp, rr, rv, rs, sf, bp, ir, hr, lc)

    def write_json(self) -> String:
        return (
            "{\"replicate_pos\": " + ("true" if self.replicate_pos else "false")
            + ", \"replicate_rot\": " + ("true" if self.replicate_rot else "false")
            + ", \"replicate_vel\": " + ("true" if self.replicate_vel else "false")
            + ", \"replicate_state\": " + ("true" if self.replicate_state else "false")
            + ", \"state_flags\": " + String(Int(self.state_flags))
            + ", \"base_priority\": " + _f32_s(self.base_priority)
            + ", \"interest_radius\": " + _f32_s(self.interest_radius)
            + ", \"hitbox_radius\": " + _f32_s(self.hitbox_radius)
            + ", \"record_lag_comp\": " + ("true" if self.record_lag_comp else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var rp = doc.boolean(doc.object_get(node, "replicate_pos"), True)
        var rr = doc.boolean(doc.object_get(node, "replicate_rot"), True)
        var rv = doc.boolean(doc.object_get(node, "replicate_vel"), True)
        var rs = doc.boolean(doc.object_get(node, "replicate_state"), True)
        var sf = UInt32(doc.integer(doc.object_get(node, "state_flags"), 0))
        var bp = Float32(doc.number(doc.object_get(node, "base_priority"), 1.0))
        var ir = Float32(doc.number(doc.object_get(node, "interest_radius"), 110.0))
        var hr = Float32(doc.number(doc.object_get(node, "hitbox_radius"), 0.5))
        var lc = doc.boolean(doc.object_get(node, "record_lag_comp"), True)
        return Self(rp, rr, rv, rs, sf, bp, ir, hr, lc)


struct RollbackInputComponent(SerializableComponent, ImplicitlyCopyable):
    """Quantizable player input state for deterministic rollback / client prediction."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.net.RollbackInputComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "RollbackInputComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("NRIN")
    comptime SCHEMA_VERSION: Int = 1

    var peer_id: Int
    var last_input_seq: UInt32
    var steer: Float32
    var throttle: Float32
    var action_bits: UInt32

    def __init__(
        out self,
        peer_id: Int = 0,
        last_input_seq: UInt32 = 0,
        steer: Float32 = 0.0,
        throttle: Float32 = 0.0,
        action_bits: UInt32 = 0,
    ):
        self.peer_id = peer_id
        self.last_input_seq = last_input_seq
        self.steer = steer
        self.throttle = throttle
        self.action_bits = action_bits

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.peer_id)
        out.u32(self.last_input_seq)
        out.f32(self.steer)
        out.f32(self.throttle)
        out.u32(self.action_bits)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var pid = reader.integer()
        var seq = reader.u32()
        var st = reader.f32()
        var th = reader.f32()
        var ab = reader.u32()
        if reader.failed:
            raise Error("RollbackInputComponent: truncated blob")
        return Self(pid, seq, st, th, ab)

    def write_json(self) -> String:
        return (
            "{\"peer_id\": " + String(self.peer_id)
            + ", \"last_input_seq\": " + String(Int(self.last_input_seq))
            + ", \"steer\": " + _f32_s(self.steer)
            + ", \"throttle\": " + _f32_s(self.throttle)
            + ", \"action_bits\": " + String(Int(self.action_bits))
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var pid = doc.integer(doc.object_get(node, "peer_id"), 0)
        var seq = UInt32(doc.integer(doc.object_get(node, "last_input_seq"), 0))
        var st = Float32(doc.number(doc.object_get(node, "steer"), 0.0))
        var th = Float32(doc.number(doc.object_get(node, "throttle"), 0.0))
        var ab = UInt32(doc.integer(doc.object_get(node, "action_bits"), 0))
        return Self(pid, seq, st, th, ab)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register_net_components(mut world: World):
    """Idempotently registers all 3 networking components on `world`."""
    _ = world.register_component[NetworkIdentityComponent]()
    _ = world.register_component[ReplicationComponent]()
    _ = world.register_component[RollbackInputComponent]()


def register_net_codecs(mut reg: ComponentRegistry):
    """Registers all 3 networking `SerializableComponent` codecs on `ComponentRegistry`."""
    reg.register[NetworkIdentityComponent]()
    reg.register[ReplicationComponent]()
    reg.register[RollbackInputComponent]()


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------

def _encode_snap_ack(snap_seq: UInt16) -> List[UInt8]:
    var pkt = List[UInt8](capacity=4)
    pkt.append(UInt8(_NET_SNAP_ACK_MAGIC & 0xFF))
    pkt.append(UInt8((_NET_SNAP_ACK_MAGIC >> 8) & 0xFF))
    pkt.append(UInt8(snap_seq & 0xFF))
    pkt.append(UInt8((snap_seq >> 8) & 0xFF))
    return pkt^


def _decode_snap_ack(pkt: List[UInt8]) -> Tuple[Bool, UInt16]:
    if len(pkt) != 4:
        return (False, UInt16(0))
    var magic = UInt16(pkt[0]) | (UInt16(pkt[1]) << 8)
    if magic != _NET_SNAP_ACK_MAGIC:
        return (False, UInt16(0))
    var seq = UInt16(pkt[2]) | (UInt16(pkt[3]) << 8)
    return (True, seq)


@always_inline
def _u32_to_signed(v: UInt32) -> Int:
    var x = Int(v)
    if x >= 0x80000000:
        x -= 0x100000000
    return x


@always_inline
def _f32_ok(v: Float32) -> Bool:
    return (v - v) == Float32(0.0)


def _update_server_clock(mut rep: NetReplicationResource, now_ms: Float64) -> Float64:
    """Unwraps the 32-bit server millisecond clock and tracks the (min-latency) local offset."""
    var raw = rep.receiver.last_server_time_ms
    if not rep.has_server_clock:
        rep.server_clock_ms = Float64(Int(raw))
        rep.has_server_clock = True
    else:
        var diff = Int(raw) - Int(rep.last_raw_server_ms)
        if diff > 0x7FFFFFFF:
            diff -= 0x100000000
        elif diff < -0x80000000:
            diff += 0x100000000
        rep.server_clock_ms += Float64(diff)
    rep.last_raw_server_ms = raw
    var sample = now_ms - rep.server_clock_ms
    if not rep.has_clock_offset:
        rep.clock_offset_ms = sample
        rep.has_clock_offset = True
    elif sample < rep.clock_offset_ms:
        rep.clock_offset_ms = sample
    else:
        rep.clock_offset_ms += (sample - rep.clock_offset_ms) * 0.01
    return rep.server_clock_ms


def _local_flag(cfg: NetConfigResource, owner_peer_id: Int, authority: UInt8) -> Bool:
    if cfg.local_peer_id <= 0 or owner_peer_id != cfg.local_peer_id:
        return False
    if authority == NET_AUTHORITY_SERVER:
        return cfg.predict_owned_entities
    return True


def _sync_identity(
    mut world: World, e: Entity, cfg: NetConfigResource, snap: ReplicatedEntity
):
    var ident = NetworkIdentityComponent(
        snap.net_id,
        snap.owner_peer_id,
        _local_flag(cfg, snap.owner_peer_id, snap.authority),
        snap.authority,
        snap.prefab_id,
    )
    var nc_opt = world.get_ptr_mut[NetworkIdentityComponent](e)
    if nc_opt:
        nc_opt.value()[unsafe_offset=0] = ident
    else:
        _ = world.insert[NetworkIdentityComponent](e, ident)


def _is_local_entity(world: World, e: Entity) -> Bool:
    var nc_opt = world.get_ptr[NetworkIdentityComponent](e)
    if nc_opt:
        return nc_opt.value()[unsafe_offset=0].is_local
    return False


def _write_snap_transform(mut world: World, e: Entity, snap: ReplicatedEntity):
    var lt_opt = world.get_ptr_mut[LocalTransform](e)
    if not lt_opt:
        return
    var r_opt = world.get_ptr[ReplicationComponent](e)
    var do_pos = True
    var do_rot = True
    if r_opt:
        do_pos = r_opt.value()[unsafe_offset=0].replicate_pos
        do_rot = r_opt.value()[unsafe_offset=0].replicate_rot
    if do_pos:
        lt_opt.value()[unsafe_offset=0].translation = snap.pos
    if do_rot:
        lt_opt.value()[unsafe_offset=0].rotation = snap.rot


def _mapped_entity(world: World, rep: NetReplicationResource, net_id: Int) -> Tuple[Bool, Entity]:
    var found = rep.net_id_to_entity.get(net_id)
    if not found:
        return (False, Entity())
    var e = Entity.from_bits(found.value())
    if not world.is_alive(e):
        return (False, Entity())
    return (True, e)


def _apply_received_packet(
    world_ptr: Pointer[World, MutAnyOrigin],
    mut cfg: NetConfigResource,
    mut rep_res: NetReplicationResource,
    pkt: List[UInt8],
) -> Bool:
    ref world = world_ptr[unsafe_offset=0]
    var res = rep_res.receiver.apply_packet(pkt)
    if not res[0]:
        return False
    cfg.last_server_tick = res[1]
    cfg.packets_received += 1
    var snap_t = cfg.now_ms
    if rep_res.receiver.has_server_time:
        snap_t = _update_server_clock(rep_res, cfg.now_ms)
    rep_res.interp.push_snapshot(snap_t, rep_res.receiver.entities)

    for ri in range(len(rep_res.receiver._removed_eids)):
        var net_id = rep_res.receiver._removed_eids[ri]
        rep_res.remove_client_entity(net_id)
        var found = rep_res.net_id_to_entity.get(net_id)
        if found:
            var e = Entity.from_bits(found.value())
            if world.is_alive(e):
                _ = world.despawn(e)
            _ = rep_res.net_id_to_entity.pop(net_id, 0)

    # Ownership / authority / prefab changes on entities the client already has
    for si in range(len(rep_res.receiver._spawn_updates)):
        var net_id = rep_res.receiver._spawn_updates[si]
        var m = _mapped_entity(world, rep_res, net_id)
        if m[0]:
            _sync_identity(world, m[1], cfg, rep_res.receiver.entities[net_id])

    var interp_on = cfg.interp_delay_ms > 0.0
    for di in range(len(rep_res.receiver._decoded_eids)):
        var net_id = rep_res.receiver._decoded_eids[di]
        var snap = rep_res.receiver.entities[net_id]
        _ = rep_res.upsert_client_entity(snap)
        var m = _mapped_entity(world, rep_res, net_id)
        var e = m[1]
        if not m[0]:
            # Spawn-on-first-sight through the prefab's registered hook
            var hook = rep_res._spawn_hook_for(snap.prefab_id)
            e = Entity.from_bits(hook(world_ptr, snap.prefab_id, net_id))
            if not world.is_alive(e):
                continue
            _sync_identity(world, e, cfg, snap)
            rep_res.net_id_to_entity[net_id] = e.to_bits()
            rep_res.spawned_remote += 1
            # A fresh entity starts at the snapshot pose even when interpolating.
            _write_snap_transform(world, e, snap)
        if _is_local_entity(world, e):
            continue
        if not interp_on:
            _write_snap_transform(world, e, snap)
        var rc_opt = world.get_ptr_mut[ReplicationComponent](e)
        if rc_opt and rc_opt.value()[unsafe_offset=0].replicate_state:
            rc_opt.value()[unsafe_offset=0].state_flags = snap.state_flags
    rep_res.sparse_store.push_snapshot(snap_t)

    # Extra POD component payloads
    for xi in range(len(rep_res.receiver._extra_updates)):
        var idx = rep_res.receiver._extra_updates[xi]
        var eid = idx // REPL_EXTRA_SLOTS
        var slot = idx % REPL_EXTRA_SLOTS
        if not rep_res.pod_slot_used[slot]:
            continue
        if len(rep_res.receiver.extra_data[idx]) == 0:
            continue
        var m = _mapped_entity(world, rep_res, eid)
        if not m[0] or _is_local_entity(world, m[1]):
            continue
        var reader = BitReader(rep_res.receiver.extra_data[idx])
        var dec = rep_res.pod_decode_fns[slot]
        _ = dec(world_ptr, m[1].to_bits(), Int(Pointer(to=reader)))
        _ = reader.overflowed
    return True


def _apply_interpolation(
    mut world: World, cfg: NetConfigResource, mut rep: NetReplicationResource
):
    """Writes remote entity poses sampled `interp_delay_ms` behind the estimated server clock
    using the unbounded sparse `SparseClientEntityStore` (no 512-entity dense cap, `#093`)."""
    if cfg.interp_delay_ms <= 0.0:
        return
    var render_t = cfg.now_ms - (rep.clock_offset_ms if rep.has_clock_offset else 0.0)
    if rep.sparse_store.interp_count > 0:
        var sp_scratch = List[SparseClientPose]()
        if rep.sparse_store.sample(render_t, cfg.interp_delay_ms, sp_scratch):
            for i in range(len(sp_scratch)):
                if not sp_scratch[i].active:
                    continue
                var p = sp_scratch[i]
                var m = _mapped_entity(world, rep, p.net_id)
                if not m[0] or _is_local_entity(world, m[1]):
                    continue
                var tmp = ReplicatedEntity(p.net_id)
                tmp.active = True
                tmp.pos = p.pos
                tmp.rot = p.rot
                tmp.vel = p.vel
                tmp.state_flags = p.state_flags
                _write_snap_transform(world, m[1], tmp)
            return
    if rep.interp.count == 0:
        return
    rep.interp.interp_delay_ms = cfg.interp_delay_ms
    var scratch = List[ReplicatedEntity]()
    if not rep.interp.sample(render_t, scratch):
        return
    for nid in range(len(scratch)):
        if not scratch[nid].active:
            continue
        var m = _mapped_entity(world, rep, nid)
        if not m[0] or _is_local_entity(world, m[1]):
            continue
        _write_snap_transform(world, m[1], scratch[nid])


def _client_handle_reliable(
    mut world: World,
    mut cfg: NetConfigResource,
    mut rep: NetReplicationResource,
    pkt: List[UInt8],
    voip_opt: Optional[Pointer[VoipRuntimeResource, MutAnyOrigin]] = None,
):
    var r = BitReader(pkt)
    if r.read_u16() != _NET_MSG_MAGIC:
        return
    var kind = r.read_u8()
    if kind == _NET_MSG_WELCOME:
        var peer = Int(r.read_u16())
        if r.overflowed:
            return
        cfg.local_peer_id = peer
        # v10/v11: optional session VOIP AEAD key (32 B) + base nonce_salt (4 B) + server-assigned `auth_talker_id` (4 B)
        if len(pkt) >= 6:
            var has_voip_key = r.read_u8()
            if not r.overflowed and has_voip_key == UInt8(1) and len(pkt) >= 42:
                var w0 = r.read_u32()
                var w1 = r.read_u32()
                var w2 = r.read_u32()
                var w3 = r.read_u32()
                var w4 = r.read_u32()
                var w5 = r.read_u32()
                var w6 = r.read_u32()
                var w7 = r.read_u32()
                var vsalt = r.read_u32()
                var auth_tid = UInt32(0)
                if len(pkt) >= 46:
                    auth_tid = r.read_u32()
                if not r.overflowed:
                    var vkey = AeadKey(w0, w1, w2, w3, w4, w5, w6, w7)
                    rep.voip_session_key = vkey
                    rep.voip_session_salt = vsalt
                    rep.voip_session_key_ready = True
                    if voip_opt:
                        voip_opt.value()[unsafe_offset=0].set_voice_aead_key(
                            vkey, vsalt, per_talker_salt=True
                        )
                        if auth_tid != UInt32(0):
                            voip_opt.value()[unsafe_offset=0].set_local_talker_id(auth_tid)
            elif not r.overflowed and has_voip_key == UInt8(2) and len(pkt) >= 10:
                var auth_tid = r.read_u32()
                if not r.overflowed and auth_tid != UInt32(0) and voip_opt:
                    voip_opt.value()[unsafe_offset=0].set_local_talker_id(auth_tid)
        def _sync_local_peer(_e: Entity, nc_ptr: Pointer[NetworkIdentityComponent, MutAnyOrigin]) capturing:
            ref nc = nc_ptr[unsafe_offset=0]
            if nc.owner_peer_id == peer:
                nc.is_local = _local_flag(cfg, nc.owner_peer_id, nc.authority)

        _ = world.for_each1[NetworkIdentityComponent, _sync_local_peer]()
    elif kind == _NET_MSG_RPC:
        var rpc_id = r.read_u16()
        var target = _u32_to_signed(r.read_u32())
        var n = Int(r.read_u32())
        var payload = r.read_bytes_aligned(n)
        if r.overflowed:
            return
        # Server is the authority: every well-formed server RPC is accepted.
        rep.rpc_in.append(NetRpcMessage(0, rpc_id, target, payload^))


def _server_owner_check(
    world: World, rep: NetReplicationResource, net_id: Int, peer: Int, need_client_authority: Bool
) -> Bool:
    var m = _mapped_entity(world, rep, net_id)
    if not m[0]:
        return False
    var nc_opt = world.get_ptr[NetworkIdentityComponent](m[1])
    if not nc_opt:
        return False
    ref nc = nc_opt.value()[unsafe_offset=0]
    if nc.owner_peer_id != peer:
        return False
    if need_client_authority:
        return nc.authority == NET_AUTHORITY_CLIENT or nc.authority == NET_AUTHORITY_SHARED
    return True


def _server_handle_reliable(
    world: World, mut rep: NetReplicationResource, cid: Int, pkt: List[UInt8]
):
    var r = BitReader(pkt)
    if r.read_u16() != _NET_MSG_MAGIC:
        return
    var kind = r.read_u8()
    if kind != _NET_MSG_RPC:
        return
    var rpc_id = r.read_u16()
    var target = _u32_to_signed(r.read_u32())
    var n = Int(r.read_u32())
    var payload = r.read_bytes_aligned(n)
    if r.overflowed:
        return
    var peer = net_peer_id_for_client(cid)
    if target != NET_RPC_TARGET_NONE and not _server_owner_check(world, rep, target, peer, False):
        rep.rejected_rpcs += 1
        return
    rep.rpc_in.append(NetRpcMessage(peer, rpc_id, target, payload^))


def _server_ingest_inputs(mut rep: NetReplicationResource, cid: Int, pkt: List[UInt8]):
    if cid < 0 or cid >= len(rep.client_input_ticks):
        return
    var r = BitReader(pkt)
    _ = r.read_u16()
    var n = Int(r.read_u8())
    for _ in range(n):
        var tick = Int(r.read_u32())
        var ln = Int(r.read_u8())
        var data = r.read_bytes_aligned(ln)
        if r.overflowed:
            return
        if tick <= rep.client_last_input_tick[cid]:
            continue
        rep.client_last_input_tick[cid] = tick
        rep.client_input_ticks[cid].append(tick)
        rep.client_input_data[cid].append(data^)
    var q = len(rep.client_input_ticks[cid])
    if q > NET_SERVER_INPUT_QUEUE:
        var drop = q - NET_SERVER_INPUT_QUEUE
        var nt = List[Int](capacity=NET_SERVER_INPUT_QUEUE)
        var nd = List[List[UInt8]](capacity=NET_SERVER_INPUT_QUEUE)
        for i in range(drop, q):
            nt.append(rep.client_input_ticks[cid][i])
            nd.append(rep.client_input_data[cid][i].copy())
        rep.client_input_ticks[cid] = nt^
        rep.client_input_data[cid] = nd^


def _server_apply_client_state(
    mut world: World, mut rep: NetReplicationResource, cid: Int, pkt: List[UInt8]
):
    """Client-authoritative transforms: accepted only for entities the sender peer owns with
    `NET_AUTHORITY_CLIENT`/`SHARED`; everything else is counted in `rejected_writes`."""
    var r = BitReader(pkt)
    _ = r.read_u16()
    var n = Int(r.read_u8())
    var peer = net_peer_id_for_client(cid)
    for _ in range(n):
        var net_id = Int(r.read_u32())
        var px = r.read_f32_raw()
        var py = r.read_f32_raw()
        var pz = r.read_f32_raw()
        var qx = r.read_f32_raw()
        var qy = r.read_f32_raw()
        var qz = r.read_f32_raw()
        var qw = r.read_f32_raw()
        if r.overflowed:
            return
        var finite = (
            _f32_ok(px) and _f32_ok(py) and _f32_ok(pz)
            and _f32_ok(qx) and _f32_ok(qy) and _f32_ok(qz) and _f32_ok(qw)
        )
        if not finite or not _server_owner_check(world, rep, net_id, peer, True):
            rep.rejected_writes += 1
            continue
        var m = _mapped_entity(world, rep, net_id)
        var lt_opt = world.get_ptr_mut[LocalTransform](m[1])
        if not lt_opt:
            rep.rejected_writes += 1
            continue
        lt_opt.value()[unsafe_offset=0].translation = Vec3(px, py, pz)
        lt_opt.value()[unsafe_offset=0].rotation = Quat(qx, qy, qz, qw).normalized()
        rep.accepted_writes += 1


def _encode_voip_wire(voip_pkt: List[UInt8]) -> List[UInt8]:
    var out = List[UInt8](capacity=2 + len(voip_pkt))
    out.append(UInt8(_NET_VOIP_MAGIC & 0xFF))
    out.append(UInt8((_NET_VOIP_MAGIC >> 8) & 0xFF))
    for i in range(len(voip_pkt)):
        out.append(voip_pkt[i])
    return out^


def _strip_u16_magic(raw: List[UInt8]) -> List[UInt8]:
    var n = max(0, len(raw) - 2)
    var out = List[UInt8](capacity=n)
    for i in range(n):
        out.append(raw[2 + i])
    return out^


def _encode_rg_chunk_wire(chunk: List[UInt8]) -> List[UInt8]:
    var out = List[UInt8](capacity=2 + len(chunk))
    out.append(UInt8(_NET_RG_CHUNK_MAGIC & 0xFF))
    out.append(UInt8((_NET_RG_CHUNK_MAGIC >> 8) & 0xFF))
    for i in range(len(chunk)):
        out.append(chunk[i])
    return out^


def _encode_rg_ack(seq: UInt16) -> List[UInt8]:
    var pkt = List[UInt8](capacity=4)
    pkt.append(UInt8(_NET_RG_ACK_MAGIC & 0xFF))
    pkt.append(UInt8((_NET_RG_ACK_MAGIC >> 8) & 0xFF))
    pkt.append(UInt8(seq & 0xFF))
    pkt.append(UInt8((seq >> 8) & 0xFF))
    return pkt^


def _apply_rep_graph_updates(
    world_ptr: Pointer[World, MutAnyOrigin],
    mut cfg: NetConfigResource,
    mut rep: NetReplicationResource,
    tick: Int,
    input_ack_tick: Int,
    server_time_ms: UInt32,
    updates: List[RepGraphUpdate],
):
    ref world = world_ptr[unsafe_offset=0]
    cfg.last_server_tick = UInt16(tick & 0xFFFF)
    if input_ack_tick >= 0:
        rep.receiver.has_acked_input_seq = True
        rep.receiver.last_acked_input_seq = input_ack_tick
    if server_time_ms != UInt32(0):
        rep.receiver.has_server_time = True
        rep.receiver.last_server_time_ms = server_time_ms
    var snap_t = cfg.now_ms
    if rep.receiver.has_server_time:
        snap_t = _update_server_clock(rep, cfg.now_ms)

    var interp_on = cfg.interp_delay_ms > 0.0
    for i in range(len(updates)):
        ref u = updates[i]
        var e_opt = rep.net_id_to_entity.get(u.net_id)
        if u.op == REP_OP_REMOVE:
            rep.remove_client_entity(u.net_id)
            if e_opt:
                var e = Entity.from_bits(e_opt.value())
                if world.is_alive(e):
                    _ = world.despawn(e)
                try:
                    _ = rep.net_id_to_entity.pop(u.net_id)
                except:
                    pass
            continue
        var snap = ReplicatedEntity()
        snap.net_id = u.net_id
        snap.active = True
        snap.pos = u.pos
        snap.rot = u.rot
        snap.vel = u.vel
        snap.state_flags = u.state_flags
        snap.prefab_id = u.prefab_id
        snap.owner_peer_id = Int(u.owner_peer_id)
        snap.authority = u.authority
        _ = rep.upsert_client_entity(snap)
        var e: Entity
        var fresh = False
        if e_opt and world.is_alive(Entity.from_bits(e_opt.value())):
            e = Entity.from_bits(e_opt.value())
            _sync_identity(world, e, cfg, snap)
        else:
            var hook = rep._spawn_hook_for(u.prefab_id)
            var bits = hook(world_ptr, u.prefab_id, u.net_id)
            e = Entity.from_bits(bits)
            if not world.is_alive(e):
                continue
            _sync_identity(world, e, cfg, snap)
            rep.net_id_to_entity[u.net_id] = bits
            rep.spawned_remote += 1
            fresh = True
        if fresh:
            _write_snap_transform(world, e, snap)
        if _is_local_entity(world, e):
            continue
        if not interp_on:
            _write_snap_transform(world, e, snap)
            var gt_opt = world.get_ptr_mut[GlobalTransform](e)
            if gt_opt:
                gt_opt.value()[unsafe_offset=0].translation = u.pos
                gt_opt.value()[unsafe_offset=0].rotation = u.rot
        var rc_opt = world.get_ptr_mut[ReplicationComponent](e)
        if rc_opt and rc_opt.value()[unsafe_offset=0].replicate_state:
            rc_opt.value()[unsafe_offset=0].state_flags = u.state_flags
        # v10: Decode variable-length NetPodComponent dirty-slot payloads directly from FLR2
        for pi in range(len(u.pod_slots)):
            var slot = Int(u.pod_slots[pi].slot)
            if slot < 0 or slot >= REPL_EXTRA_SLOTS or not rep.pod_slot_used[slot]:
                continue
            if len(u.pod_slots[pi].data) == 0:
                continue
            var reader = BitReader(u.pod_slots[pi].data)
            var dec_fn = rep.pod_decode_fns[slot]
            _ = dec_fn(world_ptr, e.to_bits(), Int(Pointer(to=reader)))
            _ = reader.overflowed
    rep.sparse_store.push_snapshot(snap_t)
    rep.interp.push_snapshot(snap_t, rep.receiver.entities)
    rep.rg_snapshots_applied += 1
    cfg.packets_received += 1


def _resolve_auth_talker_id[T: NetTransport & Deinitable](
    hub: NetHub[T],
    rep: NetReplicationResource,
    cid: Int,
    voip_opt: Optional[Pointer[VoipRuntimeResource, MutAnyOrigin]] = None,
) -> UInt32:
    """Resolves the server-authoritative VOIP `talker_id` for connected client slot `cid` (`#057`)."""
    var s_tid_opt = rep.voip_peer_talker.get(cid)
    if s_tid_opt and s_tid_opt.value() != UInt32(0):
        return s_tid_opt.value()
    var cid_auth_id = hub.peer_client_id(cid)
    var masked_id = UInt32(cid_auth_id & UInt64(0xFFFFFFFF))
    if cid_auth_id != UInt64(0) and masked_id != UInt32(0):
        return masked_id
    var fallback_tid = UInt32(net_peer_id_for_client(cid))
    if voip_opt and voip_opt.value()[unsafe_offset=0].local_talker_id != UInt32(0):
        var srv_tid = voip_opt.value()[unsafe_offset=0].local_talker_id
        if fallback_tid >= srv_tid:
            fallback_tid += UInt32(1)
    return fallback_tid


def _server_relay_voip[T: NetTransport & Deinitable](
    mut hub: NetHub[T],
    cfg: NetConfigResource,
    mut rep: NetReplicationResource,
    src_cid: Int,
    wire_pkt: List[UInt8],
    voip_opt: Optional[Pointer[VoipRuntimeResource, MutAnyOrigin]],
):
    var inner = _strip_u16_magic(wire_pkt)
    var dec = VoipChannelPacket.decode(inner)
    if not dec[0]:
        return
    ref raw_vpkt = dec[1]
    # Server-authoritative VOIP sender metadata: NEVER trust client-reported talker_id, team_id, or pos.
    var auth_talker_id = raw_vpkt.talker_id
    var auth_team_id = raw_vpkt.team_id
    var auth_pos = raw_vpkt.pos
    if src_cid >= 0:
        var s_muted_opt = rep.voip_peer_muted.get(src_cid)
        if s_muted_opt and s_muted_opt.value():
            return
        auth_talker_id = _resolve_auth_talker_id(hub, rep, src_cid, voip_opt)
        var s_team_opt = rep.voip_peer_team.get(src_cid)
        auth_team_id = s_team_opt.value() if s_team_opt else UInt16(0)
        var s_pos_opt = rep.voip_peer_pos.get(src_cid)
        auth_pos = (
            s_pos_opt.value()
            if s_pos_opt
            else (
                rep.replicator.clients[src_cid].observer_pos
                if src_cid < len(rep.replicator.clients)
                else Vec3()
            )
        )
        if (
            raw_vpkt.talker_id != auth_talker_id
            or raw_vpkt.team_id != auth_team_id
            or (raw_vpkt.pos - auth_pos).length_squared() > Float32(1.0e-3)
        ):
            rep.voip_spoofs_corrected += 1
    var vpkt = VoipChannelPacket(
        auth_talker_id,
        raw_vpkt.channel,
        auth_team_id,
        raw_vpkt.seq,
        auth_pos,
        raw_vpkt.max_range,
        raw_vpkt.adpcm_payload.copy(),
    )
    var auth_inner = vpkt.encode()
    var auth_wire = _encode_voip_wire(auth_inner)
    var peers = List[VoipPeerAoi]()
    var peer_cids = List[Int]()
    for dst_cid in range(hub.count):
        if dst_cid == src_cid or not hub.is_open(dst_cid):
            continue
        var p_pos_opt = rep.voip_peer_pos.get(dst_cid)
        var p_pos = (
            p_pos_opt.value()
            if p_pos_opt
            else (
                rep.replicator.clients[dst_cid].observer_pos
                if dst_cid < len(rep.replicator.clients)
                else Vec3()
            )
        )
        var p_team_opt = rep.voip_peer_team.get(dst_cid)
        var p_team = p_team_opt.value() if p_team_opt else UInt16(0)
        var p_tid_opt = rep.voip_peer_talker.get(dst_cid)
        var p_tid = p_tid_opt.value() if p_tid_opt else UInt32(net_peer_id_for_client(dst_cid))
        var p_muted_opt = rep.voip_peer_muted.get(dst_cid)
        var p_muted = p_muted_opt.value() if p_muted_opt else False
        var p_radio_opt = rep.voip_peer_radio.get(dst_cid)
        var p_radio = p_radio_opt.value() if p_radio_opt else True
        peers.append(VoipPeerAoi(p_tid, p_team, p_pos, p_muted, p_radio))
        peer_cids.append(dst_cid)
    var recips = filter_voip_aoi_recipients(vpkt, peers)
    for ri in range(len(recips)):
        var target_pid = recips[ri]
        for pi in range(len(peers)):
            if peers[pi].peer_id == target_pid:
                if hub.send_unreliable(peer_cids[pi], auth_wire, cfg.now_ms):
                    rep.voip_packets_relayed += 1
                break
    # Listen-server host delivery if a local VoipRuntimeResource is active
    if voip_opt and src_cid >= 0:
        ref local_voip = voip_opt.value()[unsafe_offset=0]
        if local_voip.local_talker_id != vpkt.talker_id:
            local_voip.receive_packet(auth_inner)
            rep.voip_packets_received += 1


def _server_handle_unreliable(
    mut world: World,
    mut rep: NetReplicationResource,
    cid: Int,
    pkt: List[UInt8],
    rg_opt: Optional[Pointer[ReplicationGraphResource, MutAnyOrigin]] = None,
):
    if len(pkt) < 2:
        return
    var magic = UInt16(pkt[0]) | (UInt16(pkt[1]) << 8)
    if magic == _NET_SNAP_ACK_MAGIC:
        var ack = _decode_snap_ack(pkt)
        if ack[0]:
            rep.replicator.notify_client_ack(cid, ack[1])
        return
    if magic == _NET_RG_ACK_MAGIC and len(pkt) >= 4:
        var ack_seq = UInt16(pkt[2]) | (UInt16(pkt[3]) << 8)
        if rg_opt:
            rg_opt.value()[unsafe_offset=0].graph.ack_client_seq(cid, ack_seq)
        if cid >= 0 and cid < len(rep.replicator.clients):
            rep.replicator.clients[cid].has_acked_seq = True
            rep.replicator.clients[cid].last_acked_seq = ack_seq
        return
    # BitWriter u16 fields are little-endian on the wire
    if magic == _NET_INPUT_MAGIC:
        _server_ingest_inputs(rep, cid, pkt)
    elif magic == _NET_CSTATE_MAGIC:
        _server_apply_client_state(world, rep, cid, pkt)


def _encode_welcome(
    peer_id: Int,
    voip_key: AeadKey = AeadKey(),
    voip_salt: UInt32 = UInt32(0),
    include_voip_key: Bool = False,
    auth_talker_id: UInt32 = UInt32(0),
) -> List[UInt8]:
    var w = BitWriter(52 if include_voip_key else 12)
    w.write_u16(_NET_MSG_MAGIC)
    w.write_u8(_NET_MSG_WELCOME)
    w.write_u16(UInt16(peer_id & 0xFFFF))
    if include_voip_key:
        w.write_u8(UInt8(1))
        w.write_u32(voip_key.w0)
        w.write_u32(voip_key.w1)
        w.write_u32(voip_key.w2)
        w.write_u32(voip_key.w3)
        w.write_u32(voip_key.w4)
        w.write_u32(voip_key.w5)
        w.write_u32(voip_key.w6)
        w.write_u32(voip_key.w7)
        w.write_u32(voip_salt)
        w.write_u32(auth_talker_id)
    elif auth_talker_id != UInt32(0):
        w.write_u8(UInt8(2))
        w.write_u32(auth_talker_id)
    return w.finish()


def _server_after_hub_poll[T: NetTransport & Deinitable](
    hub: NetHub[T],
    mut rep: NetReplicationResource,
    rg_opt: Optional[Pointer[ReplicationGraphResource, MutAnyOrigin]] = None,
):
    """Fresh / reused channel slots start a clean replication + input session."""
    for i in range(len(hub.accepted)):
        var cid = hub.accepted[i]
        rep._reset_client_slot(cid)
        rep.replicator.reset_client(cid)
        if rg_opt:
            rg_opt.value()[unsafe_offset=0].graph.reset_client(cid)


def _poll_hub[T: NetTransport & Deinitable](
    mut hub: NetHub[T],
    world_ptr: Pointer[World, MutAnyOrigin],
    mut cfg: NetConfigResource,
    mut rep: NetReplicationResource,
    rg_opt: Optional[Pointer[ReplicationGraphResource, MutAnyOrigin]] = None,
    voip_opt: Optional[Pointer[VoipRuntimeResource, MutAnyOrigin]] = None,
):
    ref world = world_ptr[unsafe_offset=0]
    hub.poll(cfg.now_ms)
    var is_server_hub = (cfg.mode == NET_MODE_SERVER) or (cfg.mode == NET_MODE_VIRTUAL and hub.accept)
    var is_client_hub = (cfg.mode == NET_MODE_CLIENT) or (cfg.mode == NET_MODE_VIRTUAL and not hub.accept)
    if is_client_hub:
        for cid in range(hub.count):
            if not hub.is_open(cid):
                continue
            while True:
                var rel = hub.pop_reliable(cid)
                if not rel[0]:
                    break
                _client_handle_reliable(world, cfg, rep, rel[1], voip_opt)
            var ack_needed = False
            var ack_seq = UInt16(0)
            var rg_ack_needed = False
            var rg_ack_seq = UInt16(0)
            while True:
                var msg = hub.pop_unreliable(cid)
                if not msg[0]:
                    break
                if len(msg[1]) >= 2:
                    var magic = UInt16(msg[1][0]) | (UInt16(msg[1][1]) << 8)
                    if magic == _NET_VOIP_MAGIC:
                        if voip_opt:
                            voip_opt.value()[unsafe_offset=0].receive_packet(_strip_u16_magic(msg[1]))
                            rep.voip_packets_received += 1
                        continue
                    if magic == _NET_RG_CHUNK_MAGIC:
                        if rg_opt:
                            ref rg = rg_opt.value()[unsafe_offset=0]
                            var reasm = rg.assembler.ingest_chunk(_strip_u16_magic(msg[1]))
                            if reasm[0]:
                                var dec = ReplicationGraph.decode_updates_ext(reasm[2])
                                if dec[0]:
                                    _apply_rep_graph_updates(
                                        world_ptr, cfg, rep, dec[2], dec[3], dec[4], dec[5]
                                    )
                                    rg_ack_needed = True
                                    rg_ack_seq = dec[1]
                        continue
                if _apply_received_packet(world_ptr, cfg, rep, msg[1]):
                    ack_needed = True
                    ack_seq = rep.receiver.last_decoded_seq
            if ack_needed:
                _ = hub.send_unreliable(cid, _encode_snap_ack(ack_seq), cfg.now_ms)
            if rg_ack_needed:
                _ = hub.send_unreliable(cid, _encode_rg_ack(rg_ack_seq), cfg.now_ms)
    elif is_server_hub:
        if voip_opt and rep.voip_session_key_ready and not voip_opt.value()[unsafe_offset=0].voip_aead_enabled:
            voip_opt.value()[unsafe_offset=0].set_voice_aead_key(
                rep.voip_session_key, rep.voip_session_salt, per_talker_salt=True
            )
        _server_after_hub_poll(hub, rep, rg_opt)
        for cid in range(hub.count):
            if not hub.is_open(cid):
                if cid < len(rep.peer_welcomed) and (
                    rep.peer_welcomed[cid] or rep.client_last_input_tick[cid] >= 0
                ):
                    rep._reset_client_slot(cid)
                continue
            if cid < len(rep.peer_welcomed) and not rep.peer_welcomed[cid]:
                var auth_tid = _resolve_auth_talker_id(hub, rep, cid, voip_opt)
                if hub.send_reliable(
                    cid,
                    _encode_welcome(
                        net_peer_id_for_client(cid),
                        rep.voip_session_key,
                        rep.voip_session_salt,
                        rep.voip_session_key_ready,
                        auth_talker_id=auth_tid,
                    ),
                ):
                    rep.peer_welcomed[cid] = True
            while True:
                var msg = hub.pop_unreliable(cid)
                if not msg[0]:
                    break
                if len(msg[1]) >= 2 and (UInt16(msg[1][0]) | (UInt16(msg[1][1]) << 8)) == _NET_VOIP_MAGIC:
                    _server_relay_voip(hub, cfg, rep, cid, msg[1], voip_opt)
                else:
                    _server_handle_unreliable(world, rep, cid, msg[1], rg_opt)
            while True:
                var raw = hub.pop_unreliable_raw(cid)
                if not raw[0]:
                    break
                if len(raw[1]) >= 2 and (UInt16(raw[1][0]) | (UInt16(raw[1][1]) << 8)) == _NET_VOIP_MAGIC:
                    _server_relay_voip(hub, cfg, rep, cid, raw[1], voip_opt)
                else:
                    _server_handle_unreliable(world, rep, cid, raw[1], rg_opt)
            while True:
                var rel = hub.pop_reliable(cid)
                if not rel[0]:
                    break
                _server_handle_reliable(world, rep, cid, rel[1])


def _flush_voip_hub[T: NetTransport & Deinitable](
    mut hub: NetHub[T],
    cfg: NetConfigResource,
    mut rep: NetReplicationResource,
    voip_wire_pkts: List[List[UInt8]],
    voip_opt: Optional[Pointer[VoipRuntimeResource, MutAnyOrigin]],
):
    if len(voip_wire_pkts) == 0:
        return
    var is_server_hub = (cfg.mode == NET_MODE_SERVER) or (cfg.mode == NET_MODE_VIRTUAL and hub.accept)
    var is_client_hub = (cfg.mode == NET_MODE_CLIENT) or (cfg.mode == NET_MODE_VIRTUAL and not hub.accept)
    if is_client_hub:
        for cid in range(hub.count):
            if not hub.is_open(cid):
                continue
            for pi in range(len(voip_wire_pkts)):
                if hub.send_unreliable(cid, voip_wire_pkts[pi], cfg.now_ms):
                    rep.voip_packets_sent += 1
        hub.poll(cfg.now_ms)
    elif is_server_hub:
        for pi in range(len(voip_wire_pkts)):
            _server_relay_voip(hub, cfg, rep, -1, voip_wire_pkts[pi], voip_opt)
        hub.poll(cfg.now_ms)


def _sys_net_poll(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cfg_opt = resources.get_ptr_mut[NetConfigResource]()
    var rep_opt = resources.get_ptr_mut[NetReplicationResource]()
    var tr_opt = resources.get_ptr_mut[NetTransportResource]()
    if not cfg_opt or not rep_opt or not tr_opt:
        return
    ref cfg = cfg_opt.value()[unsafe_offset=0]
    ref rep = rep_opt.value()[unsafe_offset=0]
    ref tr = tr_opt.value()[unsafe_offset=0]

    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        cfg.now_ms += Float64(max(Float32(0.0), ft_opt.value()[unsafe_offset=0].delta_seconds)) * 1000.0

    # Refresh net_id -> entity map for local entities via zero-alloc `for_each1` (`#019`)
    def _index_net_id(e: Entity, nc_ptr: Pointer[NetworkIdentityComponent, MutAnyOrigin]) capturing:
        rep.net_id_to_entity[nc_ptr[unsafe_offset=0].net_id] = e.to_bits()

    _ = world.for_each1[NetworkIdentityComponent, _index_net_id](read_only=True)

    var rg_opt = resources.get_ptr_mut[ReplicationGraphResource]()
    var voip_opt = resources.get_ptr_mut[VoipRuntimeResource]()

    # Flush outbound VOIP voice packets immediately over unreliable sequenced datagrams
    var voip_wire = List[List[UInt8]]()
    if voip_opt and len(voip_opt.value()[unsafe_offset=0].outbound_queue) > 0:
        var out_pkts = voip_opt.value()[unsafe_offset=0].take_outbound_packets()
        for pi in range(len(out_pkts)):
            voip_wire.append(_encode_voip_wire(out_pkts[pi]))

    var any_client = cfg.mode == NET_MODE_CLIENT
    for hi in range(len(tr.virtual_hubs)):
        _flush_voip_hub(tr.virtual_hubs[hi], cfg, rep, voip_wire, voip_opt)
        _poll_hub(tr.virtual_hubs[hi], world_ptr, cfg, rep, rg_opt, voip_opt)
        if cfg.mode == NET_MODE_VIRTUAL and not tr.virtual_hubs[hi].accept:
            any_client = True
    for hi in range(len(tr.udp_hubs)):
        _flush_voip_hub(tr.udp_hubs[hi], cfg, rep, voip_wire, voip_opt)
        _poll_hub(tr.udp_hubs[hi], world_ptr, cfg, rep, rg_opt, voip_opt)
        if cfg.mode == NET_MODE_VIRTUAL and not tr.udp_hubs[hi].accept:
            any_client = True
    for hi in range(len(tr.relayed_hubs)):
        _flush_voip_hub(tr.relayed_hubs[hi], cfg, rep, voip_wire, voip_opt)
        _poll_hub(tr.relayed_hubs[hi], world_ptr, cfg, rep, rg_opt, voip_opt)
        if cfg.mode == NET_MODE_VIRTUAL and not tr.relayed_hubs[hi].accept:
            any_client = True
    for hi in range(len(tr.ws_hubs)):
        _flush_voip_hub(tr.ws_hubs[hi], cfg, rep, voip_wire, voip_opt)
        _poll_hub(tr.ws_hubs[hi], world_ptr, cfg, rep, rg_opt, voip_opt)
        if cfg.mode == NET_MODE_VIRTUAL and not tr.ws_hubs[hi].accept:
            any_client = True
    for ri in range(len(tr.room_sessions)):
        tr.room_sessions[ri].poll(cfg.now_ms)
    # Pump attached room directory relays automatically on every transport tick (#091/#093)
    for ri in range(len(tr.directory_relays)):
        _ = tr.directory_relays[ri].poll(cfg.now_ms)
    for ri in range(len(tr.virtual_relays)):
        _ = tr.virtual_relays[ri].poll(cfg.now_ms)
    if rg_opt:
        ref rg_tok = rg_opt.value()[unsafe_offset=0]
        if (
            rg_tok.enforce_spectator_room_token
            and rg_tok.spectator_fanout.required_room_token == UInt64(0)
            and len(tr.room_sessions) > 0
        ):
            rg_tok.spectator_fanout.set_required_room_token(
                tr.room_sessions[0].room_code.session_token()
            )
    for bi in range(len(tr.ws_bridges)):
        if rg_opt:
            _ = rg_opt.value()[unsafe_offset=0].spectator_fanout.poll_web_bridge(tr.ws_bridges[bi])
        _ = tr.ws_bridges[bi].poll()
    for bi in range(len(tr.ws_virtual_bridges)):
        if rg_opt:
            _ = rg_opt.value()[unsafe_offset=0].spectator_fanout.poll_web_bridge(tr.ws_virtual_bridges[bi])
        _ = tr.ws_virtual_bridges[bi].poll()
    if len(tr.webrtc_sessions) > 0:
        _ = tr.poll_webrtc_sessions(cfg.now_ms)
    # Drain queued spectator 'Fork Here' snapshots into attached RoomDirectoryRelays (`#093`)
    if (
        rg_opt
        and len(rg_opt.value()[unsafe_offset=0].spectator_fanout.pending_forks) > 0
        and (len(tr.directory_relays) > 0 or len(tr.virtual_relays) > 0)
    ):
        var forks = rg_opt.value()[unsafe_offset=0].spectator_fanout.drain_pending_forks()
        for fi in range(len(forks)):
            var parsed = RoomCode.parse(forks[fi].fork_room_code)
            if not parsed[0]:
                continue
            var provisioned_any = False
            for ri in range(len(tr.directory_relays)):
                if tr.directory_relays[ri].provision_room(parsed[1], now_ms=cfg.now_ms) >= 0:
                    provisioned_any = True
            for ri in range(len(tr.virtual_relays)):
                if tr.virtual_relays[ri].provision_room(parsed[1], now_ms=cfg.now_ms) >= 0:
                    provisioned_any = True
            if provisioned_any:
                rg_opt.value()[unsafe_offset=0].spectator_fanout.total_forks_provisioned += 1
    # Live matchmaking queue polling & shard-weighted room provisioning (`#093`)
    if len(tr.matchmaking.tickets) > 0:
        var now_sec = cfg.now_ms * 0.001
        if len(tr.directory_relays) > 0:
            _ = tr.poll_matchmaking_provisioning(now_sec, tr.directory_relays[0])
        elif len(tr.virtual_relays) > 0:
            _ = tr.poll_matchmaking_provisioning(now_sec, tr.virtual_relays[0])
        else:
            _ = tr.poll_matchmaking_local(now_sec)
    if any_client:
        _apply_interpolation(world, cfg, rep)


def _sys_net_fixed_step(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var rep_opt = resources.get_ptr_mut[NetReplicationResource]()
    var fix_opt = resources.get_ptr[FixedTime]()
    if not rep_opt or not fix_opt:
        return
    ref rep = rep_opt.value()[unsafe_offset=0]
    ref fixed = fix_opt.value()[]
    var tick = Int(fixed.tick_count)
    var cfg_opt = resources.get_ptr_mut[NetConfigResource]()
    if cfg_opt:
        ref cfg = cfg_opt.value()[]
        if isfinite(cfg.tick_hz) and cfg.tick_hz > 0:
            cfg.snapshot_phase += min(Float64(1), cfg.tick_hz * fixed.dt_f64)
            if cfg.snapshot_phase >= 1.0 - 1.0e-12:
                cfg.snapshot_phase = max(Float64(0), cfg.snapshot_phase - 1)
                # After a long frame send only the newest propagated world state.
                cfg.snapshot_due = True
        else:
            cfg.snapshot_phase = 0
            cfg.snapshot_due = False
        # Adaptive client-server clock pacing via `ClockPacer`
        if cfg.mode == NET_MODE_CLIENT or (
            cfg.mode == NET_MODE_VIRTUAL and rep.receiver.has_acked_input_seq
        ):
            var rtt_ms = Float64(0.0)
            var tr_opt = resources.get_ptr[NetTransportResource]()
            if tr_opt:
                ref tr = tr_opt.value()[unsafe_offset=0]
                if len(tr.udp_hubs) > 0 and tr.udp_hubs[0].count > 0 and tr.udp_hubs[0].is_open(0):
                    rtt_ms = tr.udp_hubs[0].chans[0].srtt_ms
                elif len(tr.virtual_hubs) > 0 and tr.virtual_hubs[0].count > 0 and tr.virtual_hubs[0].is_open(0):
                    rtt_ms = tr.virtual_hubs[0].chans[0].srtt_ms
                elif len(tr.relayed_hubs) > 0 and tr.relayed_hubs[0].count > 0 and tr.relayed_hubs[0].is_open(0):
                    rtt_ms = tr.relayed_hubs[0].chans[0].srtt_ms
                elif len(tr.ws_hubs) > 0 and tr.ws_hubs[0].count > 0 and tr.ws_hubs[0].is_open(0):
                    rtt_ms = tr.ws_hubs[0].chans[0].srtt_ms
            var srv_tick = (
                rep.receiver.last_acked_input_seq
                if rep.receiver.has_acked_input_seq
                else Int(cfg.last_server_tick)
            )
            var local_tick = (
                rep.local_input_ticks[len(rep.local_input_ticks) - 1]
                if len(rep.local_input_ticks) > 0
                else tick
            )
            var tick_dt_ms = max(1.0, fixed.dt_f64 * 1000.0)
            cfg.clock_time_scale = rep.clock_pacer.observe_server_tick(
                local_tick, srv_tick, rtt_ms, tick_dt_ms
            )
            cfg.clock_step_delta = rep.clock_pacer.recommended_step_delta()

    var poses = List[HitboxPose]()

    def _collect_lag_comp_pose(
        e: Entity,
        nc_ptr: Pointer[NetworkIdentityComponent, MutAnyOrigin],
        rc_ptr: Pointer[ReplicationComponent, MutAnyOrigin],
    ) capturing:
        if not rc_ptr[unsafe_offset=0].record_lag_comp:
            return
        var pos = Vec3()
        var gt_opt = world_ptr[unsafe_offset=0].get_ptr[GlobalTransform](e)
        if gt_opt:
            pos = gt_opt.value()[unsafe_offset=0].translation
        else:
            var lt_opt = world_ptr[unsafe_offset=0].get_ptr[LocalTransform](e)
            if lt_opt:
                pos = lt_opt.value()[unsafe_offset=0].translation
        poses.append(
            HitboxPose.sphere(
                nc_ptr[unsafe_offset=0].net_id,
                pos,
                rc_ptr[unsafe_offset=0].hitbox_radius,
            )
        )

    _ = world.for_each2[NetworkIdentityComponent, ReplicationComponent, _collect_lag_comp_pose](
        read_only=True
    )
    if len(poses) > 0:
        rep.lag_comp.record_tick(tick, poses)


def _server_send_hub[T: NetTransport & Deinitable](
    mut hub: NetHub[T],
    mut cfg: NetConfigResource,
    mut rep: NetReplicationResource,
    rg_opt: Optional[Pointer[ReplicationGraphResource, MutAnyOrigin]] = None,
):
    var is_server_hub = (cfg.mode == NET_MODE_SERVER) or (cfg.mode == NET_MODE_VIRTUAL and hub.accept)
    if not is_server_hub:
        return
    var use_rg = cfg.use_replication_graph and Bool(rg_opt)
    var srv_ms_u32 = UInt32(Int(cfg.now_ms) & 0xFFFFFFFF)
    for cid in range(hub.count):
        if not hub.is_open(cid):
            continue
        if not use_rg and cid >= rep.replicator.max_clients:
            continue
        if use_rg and rg_opt:
            ref rg = rg_opt.value()[unsafe_offset=0]
            rg.graph.register_client(cid)
            var slot = rg.graph.client_id_to_slot.get(cid).value()
            # Sync consumed input tick directly onto `_RepGraphClient` (decoupled from legacy `SnapshotReplicator`)
            if cid < len(rep.client_acked_input_seq) and rep.client_acked_input_seq[cid] >= 0:
                rg.graph.set_client_acked_input_seq(cid, rep.client_acked_input_seq[cid])
            elif (
                not rg.graph.client_slots[slot].has_acked_input_seq
                and cid < len(rep.replicator.clients)
                and rep.replicator.clients[cid].has_acked_input_seq
            ):
                rg.graph.set_client_acked_input_seq(
                    cid, Int(rep.replicator.clients[cid].last_acked_input_seq)
                )
            # Legacy fallback only if caller mutated `rep.replicator.clients[cid]` without calling `rg.set_client_observer`
            if not rg.graph.client_slots[slot].observer_configured and cid < len(rep.replicator.clients):
                var leg_obs = rep.replicator.clients[cid].observer_pos
                var leg_r = rep.replicator.clients[cid].interest_radius
                if leg_obs.length_squared() > Float32(0.0) or leg_r > Float32(0.0):
                    rg.graph.set_client_observer(cid, leg_obs, interest_radius=leg_r)
            var snap = rg.graph.build_client_snapshot_chunks_for_client(
                cid,
                Int(cfg.last_server_tick),
                server_time_ms=srv_ms_u32,
            )
            for ci in range(len(snap[2])):
                if hub.send_unreliable(cid, _encode_rg_chunk_wire(snap[2][ci]), cfg.now_ms):
                    cfg.packets_sent += 1
                    rep.rg_chunks_sent += 1
        else:
            var pkt_res = rep.replicator.build_client_packet(cid)
            if len(pkt_res[1]) > 0:
                if hub.send_unreliable(cid, pkt_res[1], cfg.now_ms):
                    cfg.packets_sent += 1
        var peer = net_peer_id_for_client(cid)
        for ri in range(len(rep.rpc_out_peer)):
            var tp = rep.rpc_out_peer[ri]
            if tp == NET_PEER_ALL or tp == peer:
                _ = hub.send_reliable(cid, rep.rpc_out_bytes[ri])
    hub.poll(cfg.now_ms)
    _server_after_hub_poll(hub, rep, rg_opt)


def _build_input_packet(cfg: NetConfigResource, mut rep: NetReplicationResource) -> List[UInt8]:
    # Acked frames never need resending
    if rep.receiver.has_acked_input_seq and len(rep.local_input_ticks) > 0:
        var acked = rep.receiver.last_acked_input_seq
        if rep.local_input_ticks[0] <= acked:
            var nt = List[Int]()
            var nd = List[List[UInt8]]()
            for i in range(len(rep.local_input_ticks)):
                if rep.local_input_ticks[i] > acked:
                    nt.append(rep.local_input_ticks[i])
                    nd.append(rep.local_input_data[i].copy())
            rep.local_input_ticks = nt^
            rep.local_input_data = nd^
    var n = len(rep.local_input_ticks)
    if n == 0:
        return List[UInt8]()
    var red = max(1, min(32, cfg.input_redundancy))
    var start = max(0, n - red)
    var w = BitWriter(256)
    w.write_u16(_NET_INPUT_MAGIC)
    w.write_u8(UInt8(n - start))
    for i in range(start, n):
        w.write_u32(UInt32(rep.local_input_ticks[i] & 0xFFFFFFFF))
        w.write_u8(UInt8(len(rep.local_input_data[i])))
        w.write_bytes_aligned(rep.local_input_data[i])
    return w.finish()


def _build_client_state_packet(mut world: World, cfg: NetConfigResource) -> List[UInt8]:
    if cfg.local_peer_id <= 0:
        return List[UInt8]()
    var ids = List[Int]()
    var poses = List[Vec3]()
    var rots = List[Quat]()

    def _gather_cstate(
        _e: Entity,
        nc_ptr: Pointer[NetworkIdentityComponent, MutAnyOrigin],
        lt_ptr: Pointer[LocalTransform, MutAnyOrigin],
    ) capturing:
        if len(ids) >= 30:  # 32 B each: stays inside one 1180 B datagram
            return
        ref nc = nc_ptr[unsafe_offset=0]
        if not nc.is_local or nc.owner_peer_id != cfg.local_peer_id:
            return
        if nc.authority != NET_AUTHORITY_CLIENT and nc.authority != NET_AUTHORITY_SHARED:
            return
        ids.append(nc.net_id)
        poses.append(lt_ptr[unsafe_offset=0].translation)
        rots.append(lt_ptr[unsafe_offset=0].rotation)

    _ = world.for_each2[NetworkIdentityComponent, LocalTransform, _gather_cstate](read_only=True)
    if len(ids) == 0:
        return List[UInt8]()
    var w = BitWriter(8 + 32 * len(ids))
    w.write_u16(_NET_CSTATE_MAGIC)
    w.write_u8(UInt8(len(ids)))
    for i in range(len(ids)):
        w.write_u32(UInt32(ids[i] & 0xFFFFFFFF))
        w.write_f32_raw(poses[i].x)
        w.write_f32_raw(poses[i].y)
        w.write_f32_raw(poses[i].z)
        w.write_f32_raw(rots[i].x)
        w.write_f32_raw(rots[i].y)
        w.write_f32_raw(rots[i].z)
        w.write_f32_raw(rots[i].w)
    return w.finish()


def _client_send_hub[T: NetTransport & Deinitable](
    mut hub: NetHub[T],
    cfg: NetConfigResource,
    rep: NetReplicationResource,
    input_pkt: List[UInt8],
    state_pkt: List[UInt8],
) -> Bool:
    var is_client_hub = (cfg.mode == NET_MODE_CLIENT) or (cfg.mode == NET_MODE_VIRTUAL and not hub.accept)
    if not is_client_hub:
        return False
    for cid in range(hub.count):
        if not hub.is_open(cid):
            continue
        if len(input_pkt) > 0:
            _ = hub.send_unreliable_raw(cid, input_pkt, cfg.now_ms)
        if len(state_pkt) > 0:
            _ = hub.send_unreliable_raw(cid, state_pkt, cfg.now_ms)
        for ri in range(len(rep.rpc_out_bytes)):
            _ = hub.send_reliable(cid, rep.rpc_out_bytes[ri])
    hub.poll(cfg.now_ms)
    return True


def _sys_net_replicate(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var cfg_opt = resources.get_ptr_mut[NetConfigResource]()
    var rep_opt = resources.get_ptr_mut[NetReplicationResource]()
    var tr_opt = resources.get_ptr_mut[NetTransportResource]()
    if not cfg_opt or not rep_opt or not tr_opt:
        return
    ref cfg = cfg_opt.value()[unsafe_offset=0]
    ref rep = rep_opt.value()[unsafe_offset=0]
    ref tr = tr_opt.value()[unsafe_offset=0]

    if not cfg.snapshot_due:
        return
    cfg.snapshot_due = False

    var any_server = False
    if cfg.mode == NET_MODE_SERVER:
        any_server = True
    elif cfg.mode == NET_MODE_VIRTUAL:
        for hi in range(len(tr.virtual_hubs)):
            if tr.virtual_hubs[hi].accept:
                any_server = True
                break
        if not any_server:
            for hi in range(len(tr.udp_hubs)):
                if tr.udp_hubs[hi].accept:
                    any_server = True
                    break
        if not any_server:
            for hi in range(len(tr.relayed_hubs)):
                if tr.relayed_hubs[hi].accept:
                    any_server = True
                    break
        if not any_server:
            for hi in range(len(tr.ws_hubs)):
                if tr.ws_hubs[hi].accept:
                    any_server = True
                    break
    if not any_server:
        if cfg.mode != NET_MODE_CLIENT and cfg.mode != NET_MODE_VIRTUAL:
            return
        # Client upstream: redundant input frames, client-authoritative state, queued RPCs
        var input_pkt = _build_input_packet(cfg, rep)
        var state_pkt = _build_client_state_packet(world, cfg)
        var sent_any = False
        for hi in range(len(tr.virtual_hubs)):
            if _client_send_hub(tr.virtual_hubs[hi], cfg, rep, input_pkt, state_pkt):
                sent_any = True
        for hi in range(len(tr.udp_hubs)):
            if _client_send_hub(tr.udp_hubs[hi], cfg, rep, input_pkt, state_pkt):
                sent_any = True
        for hi in range(len(tr.relayed_hubs)):
            if _client_send_hub(tr.relayed_hubs[hi], cfg, rep, input_pkt, state_pkt):
                sent_any = True
        for hi in range(len(tr.ws_hubs)):
            if _client_send_hub(tr.ws_hubs[hi], cfg, rep, input_pkt, state_pkt):
                sent_any = True
        if len(input_pkt) > 0 and sent_any:
            rep.input_packets_sent += 1
        if sent_any:
            rep.rpc_out_peer.clear()
            rep.rpc_out_bytes.clear()
        return

    var rg_opt = resources.get_ptr_mut[ReplicationGraphResource]()
    var use_rg = cfg.use_replication_graph and Bool(rg_opt)
    var pod_writer = BitWriter(64)
    if use_rg and rg_opt:
        # v10/v13 single-path FLR2 ReplicationGraph via zero-alloc `for_each2` (`#019`)
        ref rg = rg_opt.value()[unsafe_offset=0]
        var live_set = Dict[Int, Bool]()

        def _sync_rg_entity(
            e: Entity,
            nc_ptr: Pointer[NetworkIdentityComponent, MutAnyOrigin],
            rc_ptr: Pointer[ReplicationComponent, MutAnyOrigin],
        ) capturing:
            var nc = nc_ptr[unsafe_offset=0]
            var rc = rc_ptr[unsafe_offset=0]
            rep.net_id_to_entity[nc.net_id] = e.to_bits()
            if nc.net_id < 0:
                return
            live_set[nc.net_id] = True

            var pos = Vec3()
            var rot = Quat()
            var gt_opt = world_ptr[unsafe_offset=0].get_ptr[GlobalTransform](e)
            if gt_opt:
                pos = gt_opt.value()[unsafe_offset=0].translation
                rot = gt_opt.value()[unsafe_offset=0].rotation
            else:
                var lt_opt = world_ptr[unsafe_offset=0].get_ptr[LocalTransform](e)
                if lt_opt:
                    pos = lt_opt.value()[unsafe_offset=0].translation
                    rot = lt_opt.value()[unsafe_offset=0].rotation

            var vel = Vec3()
            if rc.replicate_vel:
                var rb_opt = world_ptr[unsafe_offset=0].get_ptr[RigidBodyComponent](e)
                if rb_opt:
                    vel = rb_opt.value()[unsafe_offset=0].linear_vel

            var eff_pos = pos if rc.replicate_pos else Vec3()
            var eff_rot = rot if rc.replicate_rot else Quat.identity()
            var eff_flags = rc.state_flags if rc.replicate_state else UInt32(0)
            rg.graph.upsert_entity(
                nc.net_id,
                eff_pos,
                eff_rot,
                vel,
                eff_flags,
                rc.base_priority,
                wake=True,
                prefab_id=nc.prefab_id,
                owner_peer_id=nc.owner_peer_id,
                authority=nc.authority,
            )
            for slot in range(REPL_EXTRA_SLOTS):
                if not rep.pod_slot_used[slot]:
                    continue
                pod_writer.clear()
                var enc = rep.pod_encode_fns[slot]
                if enc(world_ptr, e.to_bits(), Int(Pointer(to=pod_writer))):
                    _ = rg.graph.set_entity_pod_slot(nc.net_id, slot, pod_writer.finish())
                else:
                    _ = rg.graph.set_entity_pod_slot(nc.net_id, slot, List[UInt8]())

        _ = world.for_each2[NetworkIdentityComponent, ReplicationComponent, _sync_rg_entity](
            read_only=True
        )

        # Remove despawned entities from sparse ReplicationGraph only
        var to_remove = List[Int]()
        for item in rg.graph.entities.items():
            if not live_set.get(item.key):
                to_remove.append(item.key)
        for ri in range(len(to_remove)):
            var nid = to_remove[ri]
            _ = rg.graph.remove_entity(nid)
            _ = rep.net_id_to_entity.pop(nid, 0)
    else:
        rep.replicator.ext_enabled = True
        rep.replicator.server_time_ms = cfg.now_ms
        var live_ids = List[Bool](length=rep.replicator.max_entities, fill=False)

        def _sync_legacy_entity(
            e: Entity,
            nc_ptr: Pointer[NetworkIdentityComponent, MutAnyOrigin],
            rc_ptr: Pointer[ReplicationComponent, MutAnyOrigin],
        ) capturing:
            var nc = nc_ptr[unsafe_offset=0]
            var rc = rc_ptr[unsafe_offset=0]
            rep.net_id_to_entity[nc.net_id] = e.to_bits()
            if nc.net_id < 0 or nc.net_id >= rep.replicator.max_entities:
                return
            live_ids[nc.net_id] = True

            var pos = Vec3()
            var rot = Quat()
            var gt_opt = world_ptr[unsafe_offset=0].get_ptr[GlobalTransform](e)
            if gt_opt:
                pos = gt_opt.value()[unsafe_offset=0].translation
                rot = gt_opt.value()[unsafe_offset=0].rotation
            else:
                var lt_opt = world_ptr[unsafe_offset=0].get_ptr[LocalTransform](e)
                if lt_opt:
                    pos = lt_opt.value()[unsafe_offset=0].translation
                    rot = lt_opt.value()[unsafe_offset=0].rotation

            var vel = Vec3()
            if rc.replicate_vel:
                var rb_opt = world_ptr[unsafe_offset=0].get_ptr[RigidBodyComponent](e)
                if rb_opt:
                    vel = rb_opt.value()[unsafe_offset=0].linear_vel

            var eff_pos = pos if rc.replicate_pos else Vec3()
            var eff_rot = rot if rc.replicate_rot else Quat.identity()
            var eff_flags = rc.state_flags if rc.replicate_state else UInt32(0)
            rep.replicator.set_entity(
                nc.net_id,
                eff_pos,
                eff_rot,
                vel,
                eff_flags,
                rc.base_priority,
                nc.prefab_id,
                nc.owner_peer_id,
                nc.authority,
            )
            for slot in range(REPL_EXTRA_SLOTS):
                if not rep.pod_slot_used[slot]:
                    continue
                pod_writer.clear()
                var enc = rep.pod_encode_fns[slot]
                if enc(world_ptr, e.to_bits(), Int(Pointer(to=pod_writer))):
                    _ = rep.replicator.set_extra(nc.net_id, slot, pod_writer.finish())
                else:
                    _ = rep.replicator.set_extra(nc.net_id, slot, List[UInt8]())

        _ = world.for_each2[NetworkIdentityComponent, ReplicationComponent, _sync_legacy_entity](
            read_only=True
        )

        for nid in range(rep.replicator.max_entities):
            if rep.replicator.entities[nid].active and not live_ids[nid]:
                rep.replicator.destroy_entity(nid)
                _ = rep.net_id_to_entity.pop(nid, 0)

    cfg.last_server_tick = UInt16((Int(cfg.last_server_tick) + 1) & 0xFFFF)
    if not use_rg:
        rep.replicator.prepare_tick()

    for hi in range(len(tr.virtual_hubs)):
        _server_send_hub(tr.virtual_hubs[hi], cfg, rep, rg_opt)
    for hi in range(len(tr.udp_hubs)):
        _server_send_hub(tr.udp_hubs[hi], cfg, rep, rg_opt)
    for hi in range(len(tr.relayed_hubs)):
        _server_send_hub(tr.relayed_hubs[hi], cfg, rep, rg_opt)
    for hi in range(len(tr.ws_hubs)):
        _server_send_hub(tr.ws_hubs[hi], cfg, rep, rg_opt)
    if rg_opt:
        ref rg = rg_opt.value()[unsafe_offset=0]
        if rg.spectator_fanout.active_count > 0:
            var cam_knot = CameraPathKnot(
                Int(cfg.last_server_tick),
                rg.spectator_observer_pos,
                rg.spectator_observer_pos + Vec3(0.0, 0.0, 1.0),
                Float32(60.0),
            )
            _ = rg.spectator_fanout.publish_from_rep_graph(
                Int(cfg.last_server_tick),
                cfg.now_ms,
                rg.graph,
                rg.spectator_observer_pos,
                rg.spectator_aoi_radius,
                cam_knot,
            )
            for bi in range(len(tr.ws_bridges)):
                _ = rg.spectator_fanout.flush_spectators_to_gateway(tr.ws_bridges[bi])
            for bi in range(len(tr.ws_virtual_bridges)):
                _ = rg.spectator_fanout.flush_spectators_to_gateway(tr.ws_virtual_bridges[bi])
            rg.spectator_frames_published += 1
        rg.graph.clear_dirty_changelist()
    rep.rpc_out_peer.clear()
    rep.rpc_out_bytes.clear()


def _sys_net_rollback_driver(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Live multi-tick `STAGE_FIXED_UPDATE` rollback restore & input-buffered resimulation driver (`#092`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var rb_opt = resources.get_ptr_mut[RollbackDriverResource]()
    var fix_opt = resources.get_ptr_mut[FixedTime]()
    if not rb_opt or not fix_opt:
        return
    ref rb = rb_opt.value()[unsafe_offset=0]
    ref fix = fix_opt.value()[unsafe_offset=0]
    if not rb.enabled or rb.is_resimulating:
        return
    var tick = Int(fix.tick_count)
    if rb.auto_sync_fixed_systems and _ctx != 0:
        ref fixed_stage = Pointer[_StageGraph, ImmutAnyOrigin](unsafe_from_address=_ctx)[unsafe_offset=0]
        if tick == 0 or len(fixed_stage.systems) != rb._synced_fixed_system_count:
            rb._auto_sync_fixed_systems_from_stage(fixed_stage)
    var step_dt = fix.dt if fix.dt > Float32(1.0e-6) else Float32(1.0 / 60.0)
    var pw_opt = resources.get_ptr_mut[PhysicsWorld]()
    if rb.pending_restore_tick >= 0:
        var target = rb.pending_restore_tick
        var replay_end = (
            rb.pending_resim_end_tick
            if rb.pending_resim_end_tick >= 0
            else max(rb.current_tick, tick)
        )
        rb.pending_restore_tick = -1
        rb.pending_resim_end_tick = -1
        # NOTE: Never clear the shared `_cmds_ptr` here (other systems in the stage own pending
        # commands in `_cmds_ptr`). Resimulation ticks execute with an isolated local command buffer.
        if rb.restore_now(target, world, pw_opt):
            rb.last_resim_start_tick = target
            rb.last_resim_end_tick = replay_end
            fix.tick_count = UInt64(target)
            if replay_end > target:
                # Copy active flat value/handle steps in deterministic order (zero raw schedule pointers, #092)
                var steps = List[RollbackStepEntry](capacity=len(rb.resim_steps))
                for si in range(len(rb.resim_steps)):
                    if rb.resim_steps[si].active:
                        steps.append(rb.resim_steps[si].copy())
                # Stable insertion sort by `(order, handle)` for deterministic replay order
                for i in range(1, len(steps)):
                    var key = steps[i].copy()
                    var j = i - 1
                    while j >= 0 and (
                        steps[j].order > key.order
                        or (steps[j].order == key.order and steps[j].handle > key.handle)
                    ):
                        steps[j + 1] = steps[j].copy()
                        j -= 1
                    steps[j + 1] = key^
                rb.is_resimulating = True
                var resim_cmds = ParallelCommands()
                var resim_cmds_ptr = Pointer[ParallelCommands, MutAnyOrigin](
                    unsafe_from_address=Int(Pointer(to=resim_cmds))
                )
                for sim_t in range(target, replay_end):
                    rb.active_resim_tick = sim_t
                    rb.current_tick = sim_t
                    fix.tick_count = UInt64(sim_t)
                    if rb.bind_tick_input_fn:
                        if rb.bind_tick_input_fn.value()(res_ptr, sim_t, True):
                            rb.resim_inputs_bound += 1
                    var ran_phys = False
                    for si in range(len(steps)):
                        var sfn = steps[si].fn_ptr
                        sfn(world_ptr, res_ptr, _pool_ptr, resim_cmds_ptr, steps[si].user_ctx)
                        if steps[si].name == "flint.physics.fixed_step":
                            ran_phys = True
                    world.flush_commands(resim_cmds)
                    if pw_opt and rb.step_physics_on_resim and not ran_phys:
                        pw_opt.value()[unsafe_offset=0].step(step_dt)
                    rb.resim_ticks_executed += 1
                    _ = rb.capture_tick(sim_t + 1, world, pw_opt)
                rb.is_resimulating = False
                rb.active_resim_tick = -1
                rb.resimulations_performed += 1
                fix.tick_count = UInt64(replay_end)
                if rb.bind_tick_input_fn:
                    _ = rb.bind_tick_input_fn.value()(res_ptr, replay_end, False)
            tick = Int(fix.tick_count)
    if rb.auto_capture:
        _ = rb.capture_tick(tick, world, pw_opt)


def _sys_net_shutdown(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var tr_opt = resources.get_ptr_mut[NetTransportResource]()
    if tr_opt:
        tr_opt.value()[unsafe_offset=0].close()


def _has_net_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct NetPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers networking resources, ECS schemas, and poll/lag-comp/replication systems."""
    var max_entities: Int
    var max_clients: Int
    var world_bounds: Float32
    var chunk_size: Float32

    def __init__(
        out self,
        max_entities: Int = 512,
        max_clients: Int = 16,
        world_bounds: Float32 = 512.0,
        chunk_size: Float32 = 64.0,
    ):
        self.max_entities = max_entities
        self.max_clients = max_clients
        self.world_bounds = world_bounds
        self.chunk_size = chunk_size

    def build(self, mut app: EngineApp):
        register_net_components(app.world)
        if not app.resources.has[NetConfigResource]():
            app.insert_resource[NetConfigResource](
                NetConfigResource(
                    max_entities=self.max_entities,
                    max_clients=self.max_clients,
                    world_bounds=self.world_bounds,
                    chunk_size=self.chunk_size,
                )
            )
        if not app.resources.has[NetReplicationResource]():
            app.insert_resource[NetReplicationResource](
                NetReplicationResource(
                    self.max_entities,
                    self.max_clients,
                    self.world_bounds,
                    self.chunk_size,
                )
            )
        if not app.resources.has[NetTransportResource]():
            app.insert_resource[NetTransportResource](NetTransportResource())
        if not app.resources.has[ReplicationGraphResource]():
            app.insert_resource[ReplicationGraphResource](
                ReplicationGraphResource(
                    cell_size=self.chunk_size,
                    low_freq_radius=max(Float32(256.0), self.world_bounds),
                )
            )
        if not app.resources.has[RollbackDriverResource]():
            app.insert_resource[RollbackDriverResource](RollbackDriverResource())
        var rb_init_opt = app.resources.get_ptr_mut[RollbackDriverResource]()
        if rb_init_opt:
            rb_init_opt.value()[unsafe_offset=0].sync_fixed_systems_from(app)

        var b_nid = app.world.bit_for[NetworkIdentityComponent]()
        var b_rep = app.world.bit_for[ReplicationComponent]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var b_gt = app.world.bit_for[GlobalTransform]()

        if not _has_net_system(app, STAGE_FIRST, "flint.net.poll"):
            _ = app.add_system(
                STAGE_FIRST,
                "flint.net.poll",
                _sys_net_poll,
                reads=b_nid,
                writes=b_lt.union(b_rep),
                exclusive=True,
            )
        if not _has_net_system(app, STAGE_FIXED_UPDATE, "flint.net.fixed_step"):
            _ = app.add_system(
                STAGE_FIXED_UPDATE,
                "flint.net.fixed_step",
                _sys_net_fixed_step,
                reads=b_nid.union(b_rep).union(b_lt).union(b_gt),
                exclusive=True,
            )
        if not _has_net_system(app, STAGE_FIXED_UPDATE, "flint.net.rollback_driver"):
            var fixed_stage_addr = Int(Pointer(to=app.schedule.stages[STAGE_FIXED_UPDATE]))
            _ = app.add_system(
                STAGE_FIXED_UPDATE,
                "flint.net.rollback_driver",
                _sys_net_rollback_driver,
                exclusive=True,
                user_ctx=fixed_stage_addr,
            )
        if not _has_net_system(app, STAGE_POST_UPDATE, "flint.net.replicate"):
            var after_trans_id = -1
            ref post_sys = app.schedule.stages[STAGE_POST_UPDATE].systems
            for i in range(len(post_sys)):
                if post_sys[i].name == "flint.scene.propagate_transforms":
                    after_trans_id = post_sys[i].id
                    break
            _ = app.add_system(
                STAGE_POST_UPDATE,
                "flint.net.replicate",
                _sys_net_replicate,
                reads=b_nid.union(b_rep).union(b_lt).union(b_gt),
                exclusive=True,
                after_system_id=after_trans_id,
            )
        if not _has_net_system(app, STAGE_SHUTDOWN, "flint.net.shutdown"):
            _ = app.add_system(
                STAGE_SHUTDOWN,
                "flint.net.shutdown",
                _sys_net_shutdown,
                exclusive=True,
            )


# ---------------------------------------------------------------------------
# Live `NetRollbackPlugin[InputT]` (`#092`)
# ---------------------------------------------------------------------------

struct _DriverBridgeRollbackWorld[InputT: RollbackInput](RollbackWorld, Movable):
    """Real `RollbackWorld` bridge used by `NetRollbackPlugin[InputT]` in `STAGE_FIRST`
    to harvest misprediction restore ticks, canonical per-tick `InputT` slices, real combined
    ECS+Physics checksums, and full `EcsRollbackArena` + `PhysicsRollbackAdapter` snapshots
    for `RollbackSession[InputT]` desync detection & authoritative resync (`#092`)."""
    var rb_addr: Int
    var world_addr: Int
    var pw_addr: Int
    var restore_tick: Int
    var last_step_tick: Int
    var snapshot_loads: Int

    def __init__(out self, rb_addr: Int, world_addr: Int = 0, pw_addr: Int = 0):
        self.rb_addr = rb_addr
        self.world_addr = world_addr
        self.pw_addr = pw_addr
        self.restore_tick = -1
        self.last_step_tick = -1
        self.snapshot_loads = 0

    def save_snapshot(self, mut writer: BlobWriter):
        """Serializes the current `RollbackDriverResource` (`EcsRollbackArena` + optional
        `PhysicsRollbackAdapter`) snapshot slot into `writer` (`#092`)."""
        if self.rb_addr == 0:
            return
        ref rb = Pointer[RollbackDriverResource, MutAnyOrigin](
            unsafe_from_address=self.rb_addr
        )[unsafe_offset=0]
        var tick = rb.last_captured_tick if rb.last_captured_tick >= 0 else rb.current_tick
        if rb.last_captured_tick < 0 and self.world_addr != 0:
            ref w = Pointer[World, MutAnyOrigin](unsafe_from_address=self.world_addr)[unsafe_offset=0]
            var pw_opt = (
                Optional[Pointer[PhysicsWorld, MutAnyOrigin]](
                    Pointer[PhysicsWorld, MutAnyOrigin](unsafe_from_address=self.pw_addr)
                )
                if self.pw_addr != 0
                else None
            )
            tick = max(0, rb.current_tick)
            _ = rb.capture_tick(tick, w, pw_opt)
        rb.write_snapshot_blob(tick, writer)
        rb.snapshot_blobs_written += 1

    def load_snapshot(mut self, addr: Int, length: Int):
        """Restores `EcsRollbackArena` + optional `PhysicsRollbackAdapter` slot from `(addr, length)`,
        applying directly into `World`/`PhysicsWorld` when bound or queueing restore (`#092`)."""
        if self.rb_addr == 0 or addr == 0 or length <= 0:
            return
        ref rb = Pointer[RollbackDriverResource, MutAnyOrigin](
            unsafe_from_address=self.rb_addr
        )[unsafe_offset=0]
        var world_opt = (
            Optional[Pointer[World, MutAnyOrigin]](
                Pointer[World, MutAnyOrigin](unsafe_from_address=self.world_addr)
            )
            if self.world_addr != 0
            else None
        )
        var pw_opt = (
            Optional[Pointer[PhysicsWorld, MutAnyOrigin]](
                Pointer[PhysicsWorld, MutAnyOrigin](unsafe_from_address=self.pw_addr)
            )
            if self.pw_addr != 0
            else None
        )
        var res = rb.read_snapshot_blob(addr, length, world_opt, pw_opt)
        if res[0]:
            self.snapshot_loads += 1
            if self.world_addr == 0 and res[1] >= 0:
                rb.request_restore(res[1], res[1])

    def save_flat_snapshot(mut self, tick: Int) -> Tuple[Bool, UInt64]:
        if self.rb_addr != 0:
            ref rb = Pointer[RollbackDriverResource, MutAnyOrigin](
                unsafe_from_address=self.rb_addr
            )[unsafe_offset=0]
            var h = rb.state_hash_for_tick(tick)
            return (True, h if h != UInt64(0) else UInt64(tick + 1))
        return (True, UInt64(tick + 1))

    def load_flat_snapshot(mut self, tick: Int) -> Bool:
        if self.restore_tick < 0 or tick < self.restore_tick:
            self.restore_tick = tick
        return True

    def step_rollback_tick(mut self, inputs_ptr: Int, num_peers: Int, tick: Int):
        self.last_step_tick = tick
        if self.rb_addr == 0 or inputs_ptr == 0 or num_peers <= 0:
            return
        ref rb = Pointer[RollbackDriverResource, MutAnyOrigin](
            unsafe_from_address=self.rb_addr
        )[unsafe_offset=0]
        var p_in = Pointer[Self.InputT, ImmutAnyOrigin](unsafe_from_address=inputs_ptr)
        var slice = List[Self.InputT](capacity=num_peers)
        for p in range(num_peers):
            slice.append(p_in[unsafe_offset=p])
        rb.record_tick_input(
            tick, RollbackStepInputBuffer[Self.InputT].encode_tick_inputs(slice)
        )


def _sync_session_snapshot_hashes[InputT: RollbackInput](
    mut sess: RollbackSession[InputT], rb: RollbackDriverResource
):
    """Propagates all real combined ECS + Physics checksums captured in `RollbackDriverResource`
    into `sess.snapshots[slot].state_hash` so confirmed-tick desync detection hashes live state (`#092`)."""
    for s in range(ROLLBACK_SNAPSHOT_RING):
        var t = rb.slot_combined_ticks[s]
        var h = rb.slot_combined_hashes[s]
        if t >= 0 and h != UInt64(0):
            if sess.snapshots[s].tick == t or t <= sess.current_tick:
                if sess.snapshots[s].tick == t:
                    sess.snapshots[s].is_flat = True
                    sess.snapshots[s].state_hash = h


def _bind_rollback_step_inputs[InputT: RollbackInput](
    res_ptr: Pointer[Resources, MutAnyOrigin], sim_t: Int, is_resimulating: Bool
) -> Bool:
    """Binds tick `sim_t`'s canonical per-peer `InputT` slice into `RollbackStepInputBuffer[InputT]`
    prior to executing `RollbackDriverResource.resim_steps` (`#092`)."""
    ref resources = res_ptr[unsafe_offset=0]
    var buf_opt = resources.get_ptr_mut[RollbackStepInputBuffer[InputT]]()
    if not buf_opt:
        return False
    ref buf = buf_opt.value()[unsafe_offset=0]
    buf.current_tick = sim_t
    buf.is_resimulating = is_resimulating
    var rb_opt = resources.get_ptr[RollbackDriverResource]()
    if rb_opt:
        var hist = rb_opt.value()[unsafe_offset=0].get_tick_input(sim_t)
        if hist[0] and len(hist[1]) > 0:
            if buf.bind_from_encoded(sim_t, is_resimulating, hist[1]):
                return True
    var sess_opt = resources.get_ptr_mut[RollbackSessionResource[InputT]]()
    if sess_opt:
        ref sess = sess_opt.value()[unsafe_offset=0].session
        var slice = List[InputT](capacity=sess.num_peers)
        for p in range(sess.num_peers):
            slice.append(sess._predict_or_auth_input(p, sim_t))
        buf.bind_tick_inputs(sim_t, is_resimulating, slice)
        var rb_mut_opt = resources.get_ptr_mut[RollbackDriverResource]()
        if rb_mut_opt:
            rb_mut_opt.value()[unsafe_offset=0].record_tick_input(
                sim_t, RollbackStepInputBuffer[InputT].encode_tick_inputs(slice)
            )
        return True
    return False


def _poll_rollback_session_transport[
    InputT: RollbackInput, TransT: NetTransport
](
    mut sess: RollbackSession[InputT],
    mut rb: RollbackDriverResource,
    mut buf: RollbackStepInputBuffer[InputT],
    mut transport: TransT,
    now_ms: Float64,
    world_ptr: Pointer[World, MutAnyOrigin],
    pw_opt: Optional[Pointer[PhysicsWorld, MutAnyOrigin]],
):
    # Capture post-step state for `sess.current_tick` BEFORE polling/confirming so
    # `sess.snapshots[sess.current_tick & 63].state_hash` always holds the real ECS+Physics hash (`#092`).
    if rb.pending_restore_tick < 0 and rb.last_captured_tick < sess.current_tick:
        _ = rb.capture_tick(sess.current_tick, world_ptr[unsafe_offset=0], pw_opt)
    var cur_slot = sess.current_tick & ROLLBACK_SNAPSHOT_MASK
    var cur_h = rb.state_hash_for_tick(sess.current_tick)
    if cur_h != UInt64(0):
        sess.snapshots[cur_slot].tick = sess.current_tick
        sess.snapshots[cur_slot].is_flat = True
        sess.snapshots[cur_slot].state_hash = cur_h
    _sync_session_snapshot_hashes(sess, rb)

    var prev_confirmed = sess.confirmed_tick
    var prev_desync = sess.desync_detected
    var pw_addr = Int(pw_opt.value()) if pw_opt else 0
    var bridge = _DriverBridgeRollbackWorld[InputT](
        Int(Pointer(to=rb)), Int(world_ptr), pw_addr
    )
    sess.poll_network(bridge, transport, now_ms)

    # Forward misprediction restore tick & canonical per-tick input slices into RollbackDriverResource.
    # Defer confirming ticks >= bridge.restore_tick until `_sys_net_rollback_driver` completes ECS+Physics
    # resimulation so confirmed checksums never hash stale pre-resimulation state (`#092`).
    if bridge.restore_tick >= 0 and bridge.restore_tick < sess.current_tick:
        if sess.confirmed_tick >= bridge.restore_tick:
            sess.confirmed_tick = min(prev_confirmed, bridge.restore_tick - 1)
            for rt in range(bridge.restore_tick, sess.current_tick):
                var c_slot = rt & 255
                if sess.local_checksum_tick[c_slot] == rt:
                    sess.local_checksum_tick[c_slot] = -1
                    sess.local_checksum_hash[c_slot] = UInt64(0)
            var keep_hist = max(0, sess.confirmed_tick + 1)
            while len(sess.confirmed_hash_history) > keep_hist:
                _ = sess.confirmed_hash_history.pop()
        if not prev_desync and sess.desync_detected and sess.desync_tick >= bridge.restore_tick:
            sess.desync_detected = False
            sess.desync_tick = -1
            sess.desync_peer = -1
        for sim_t in range(bridge.restore_tick, sess.current_tick):
            var slice = List[InputT](capacity=sess.num_peers)
            for p in range(sess.num_peers):
                slice.append(sess._predict_or_auth_input(p, sim_t))
            rb.record_tick_input(
                sim_t, RollbackStepInputBuffer[InputT].encode_tick_inputs(slice)
            )
        rb.request_restore(bridge.restore_tick, sess.current_tick)

    # Enforce GGPO prediction-window cap & Rift drift pacing (`should_stall_frame()`, #092)
    # Only stall when no rollback restore is pending so `_sys_net_rollback_driver` always completes resim!
    if rb.pending_restore_tick < 0 and sess.should_stall_frame():
        rb.stall_this_frame = True
        rb.stalled_frames += 1
        sess.stall_frames += 1
        sess._broadcast_packet(transport, now_ms)
        return
    rb.stall_this_frame = False

    # Schedule & transmit local input frames for the upcoming tick
    var sched_t = sess.current_tick + sess.input_delay_ticks
    if buf.has_pending_local_input or sess.local_scheduled_tick < sched_t:
        var local_in = buf.pending_local_input if buf.has_pending_local_input else InputT()
        var canon_in = sess._canonicalize_input(local_in)
        sess._store_auth_input(sess.local_peer_id, sched_t, canon_in)
        if sched_t > sess.peer_confirmed_tick[sess.local_peer_id]:
            sess.peer_confirmed_tick[sess.local_peer_id] = sched_t
        sess.local_scheduled_tick = sched_t
        buf.has_pending_local_input = False
        sess._broadcast_packet(transport, now_ms)
    elif sess.local_scheduled_tick >= 0:
        sess._broadcast_packet(transport, now_ms)


def _sys_net_rollback_poll[InputT: RollbackInput](
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """`STAGE_FIRST` GGPO rollback transport poll: exchanges local/remote `InputT` frames against
    `NetTransportResource` and forwards mispredictions + canonical input history to `RollbackDriverResource` (`#092`)."""
    ref resources = res_ptr[unsafe_offset=0]
    var sess_opt = resources.get_ptr_mut[RollbackSessionResource[InputT]]()
    var rb_opt = resources.get_ptr_mut[RollbackDriverResource]()
    var buf_opt = resources.get_ptr_mut[RollbackStepInputBuffer[InputT]]()
    var tr_opt = resources.get_ptr_mut[NetTransportResource]()
    if not sess_opt or not rb_opt or not buf_opt or not tr_opt:
        return
    ref sess = sess_opt.value()[unsafe_offset=0].session
    ref rb = rb_opt.value()[unsafe_offset=0]
    ref buf = buf_opt.value()[unsafe_offset=0]
    ref tr = tr_opt.value()[unsafe_offset=0]
    var now_ms = 0.0
    var cfg_opt = resources.get_ptr[NetConfigResource]()
    if cfg_opt:
        now_ms = cfg_opt.value()[unsafe_offset=0].now_ms
    var pw_opt = resources.get_ptr_mut[PhysicsWorld]()
    rb.stall_this_frame = False

    if len(tr.rollback_virtual) > 0:
        _poll_rollback_session_transport(sess, rb, buf, tr.rollback_virtual[0], now_ms, world_ptr, pw_opt)
    elif len(tr.rollback_udp) > 0:
        _poll_rollback_session_transport(sess, rb, buf, tr.rollback_udp[0], now_ms, world_ptr, pw_opt)
    elif len(tr.virtual_hubs) > 0:
        _poll_rollback_session_transport(sess, rb, buf, tr.virtual_hubs[0].transport, now_ms, world_ptr, pw_opt)
    elif len(tr.udp_hubs) > 0:
        _poll_rollback_session_transport(sess, rb, buf, tr.udp_hubs[0].transport, now_ms, world_ptr, pw_opt)
    elif len(tr.relayed_hubs) > 0:
        _poll_rollback_session_transport(sess, rb, buf, tr.relayed_hubs[0].transport, now_ms, world_ptr, pw_opt)


def _sys_net_rollback_bind_forward[InputT: RollbackInput](
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """`STAGE_FIXED_UPDATE` forward-tick input binder: runs right after `_sys_net_rollback_driver`,
    binds canonical per-peer `InputT` for the live tick into `RollbackStepInputBuffer[InputT]`,
    records `RollbackDriverResource.input_history[tick]`, propagates real combined ECS+Physics
    checksums into `sess.snapshots[slot].state_hash`, and advances `RollbackSession` state (`#092`)."""
    ref resources = res_ptr[unsafe_offset=0]
    var rb_opt = resources.get_ptr_mut[RollbackDriverResource]()
    var buf_opt = resources.get_ptr_mut[RollbackStepInputBuffer[InputT]]()
    var fix_opt = resources.get_ptr[FixedTime]()
    if not rb_opt or not buf_opt or not fix_opt:
        return
    ref rb = rb_opt.value()[unsafe_offset=0]
    if rb.is_resimulating:
        return
    ref buf = buf_opt.value()[unsafe_offset=0]
    var tick = Int(fix_opt.value()[unsafe_offset=0].tick_count)
    var sess_opt = resources.get_ptr_mut[RollbackSessionResource[InputT]]()
    if sess_opt:
        ref sess = sess_opt.value()[unsafe_offset=0].session
        var sched_t = tick + sess.input_delay_ticks
        if not sess._has_auth_input(sess.local_peer_id, sched_t):
            var local_in = buf.pending_local_input if buf.has_pending_local_input else InputT()
            var canon_in = sess._canonicalize_input(local_in)
            sess._store_auth_input(sess.local_peer_id, sched_t, canon_in)
            if sched_t > sess.peer_confirmed_tick[sess.local_peer_id]:
                sess.peer_confirmed_tick[sess.local_peer_id] = sched_t
            if sched_t > sess.local_scheduled_tick:
                sess.local_scheduled_tick = sched_t
            buf.has_pending_local_input = False

        var slice = List[InputT](capacity=sess.num_peers)
        for p in range(sess.num_peers):
            var inp = sess._predict_or_auth_input(p, tick)
            slice.append(inp)
            var u_idx = sess._in_idx(p, tick)
            sess.used_inputs[u_idx] = inp
            sess.used_input_tick[u_idx] = tick
        buf.bind_tick_inputs(tick, False, slice)
        rb.record_tick_input(
            tick, RollbackStepInputBuffer[InputT].encode_tick_inputs(slice)
        )
        # Propagate real combined ECS + Physics checksums captured by RollbackDriverResource
        # (including every post-resimulation tick) into RollbackSession snapshot slots (`#092`).
        if rb.last_resim_start_tick >= 0 and rb.last_resim_end_tick > rb.last_resim_start_tick:
            for rt in range(rb.last_resim_start_tick, rb.last_resim_end_tick + 1):
                var rh = rb.state_hash_for_tick(rt)
                if rh != UInt64(0):
                    var rslot = rt & ROLLBACK_SNAPSHOT_MASK
                    sess.snapshots[rslot].tick = rt
                    sess.snapshots[rslot].is_flat = True
                    sess.snapshots[rslot].state_hash = rh
        var slot_t = tick & ROLLBACK_SNAPSHOT_MASK
        var h_t = rb.state_hash_for_tick(tick)
        sess.snapshots[slot_t].tick = tick
        sess.snapshots[slot_t].is_flat = True
        if h_t != UInt64(0):
            sess.snapshots[slot_t].state_hash = h_t
        _sync_session_snapshot_hashes(sess, rb)
        # Advance confirmed ticks up through `tick - 1` whose post-step `after_slot = tick` is now captured!
        sess.current_tick = tick
        sess._advance_confirmed_ticks()
        # Advance `current_tick` for the upcoming live step (`tick`); `slot_next` (`tick + 1`) will be
        # populated with its real post-step combined hash once `tick`'s simulation systems complete.
        sess.current_tick = tick + 1
        var slot_next = (tick + 1) & ROLLBACK_SNAPSHOT_MASK
        sess.snapshots[slot_next].tick = -1
        sess.snapshots[slot_next].state_hash = UInt64(0)
        sess.snapshots[slot_next].is_flat = True
    else:
        _ = _bind_rollback_step_inputs[InputT](res_ptr, tick, False)


struct NetRollbackPlugin[InputT: RollbackInput](EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Live GGPO rollback plugin wiring `RollbackSessionResource[InputT]`, `NetTransportResource`,
    `RollbackDriverResource`, and `RollbackStepInputBuffer[InputT]` across `STAGE_FIRST` and
    `STAGE_FIXED_UPDATE` (`#092`)."""
    var peer_count: Int
    var auto_sync_fixed_systems: Bool

    def __init__(out self, peer_count: Int = 2, auto_sync_fixed_systems: Bool = True):
        self.peer_count = max(1, min(8, peer_count))
        self.auto_sync_fixed_systems = auto_sync_fixed_systems

    def build(self, mut app: EngineApp):
        register_net_components(app.world)
        if not app.resources.has[NetConfigResource]():
            app.insert_resource[NetConfigResource](NetConfigResource())
        if not app.resources.has[NetTransportResource]():
            app.insert_resource[NetTransportResource](NetTransportResource())
        if not app.resources.has[RollbackDriverResource]():
            app.insert_resource[RollbackDriverResource](RollbackDriverResource())
        if not app.resources.has[RollbackStepInputBuffer[Self.InputT]]():
            app.insert_resource[RollbackStepInputBuffer[Self.InputT]](
                RollbackStepInputBuffer[Self.InputT](self.peer_count)
            )
        var rb_opt = app.resources.get_ptr_mut[RollbackDriverResource]()
        if rb_opt:
            rb_opt.value()[unsafe_offset=0].set_input_binder(_bind_rollback_step_inputs[Self.InputT])
            rb_opt.value()[unsafe_offset=0].auto_sync_fixed_systems = self.auto_sync_fixed_systems

        if not _has_net_system(app, STAGE_FIRST, "flint.net.rollback_poll"):
            _ = app.add_system(
                STAGE_FIRST,
                "flint.net.rollback_poll",
                _sys_net_rollback_poll[Self.InputT],
                exclusive=True,
            )
        var fixed_stage_addr = Int(Pointer(to=app.schedule.stages[STAGE_FIXED_UPDATE]))
        var drv_id = -1
        if not _has_net_system(app, STAGE_FIXED_UPDATE, "flint.net.rollback_driver"):
            drv_id = app.add_system(
                STAGE_FIXED_UPDATE,
                "flint.net.rollback_driver",
                _sys_net_rollback_driver,
                exclusive=True,
                user_ctx=fixed_stage_addr,
            )
        else:
            ref fsys = app.schedule.stages[STAGE_FIXED_UPDATE].systems
            for i in range(len(fsys)):
                if fsys[i].name == "flint.net.rollback_driver":
                    drv_id = fsys[i].id
                    if fsys[i].user_ctx == 0:
                        fsys[i].user_ctx = fixed_stage_addr
                    break
        if not _has_net_system(app, STAGE_FIXED_UPDATE, "flint.net.rollback_bind_forward"):
            _ = app.add_system(
                STAGE_FIXED_UPDATE,
                "flint.net.rollback_bind_forward",
                _sys_net_rollback_bind_forward[Self.InputT],
                exclusive=True,
                after_system_id=drv_id,
            )
        if rb_opt and self.auto_sync_fixed_systems:
            rb_opt.value()[unsafe_offset=0].sync_fixed_systems_from(app)


def _find_prediction_target(
    mut world: World, rep: NetReplicationResource, tracked_net_id: Int
) -> Tuple[Int, Entity]:
    """Resolves the target `(net_id, Entity)` for `PredictionPlugin[InputT]` reconciliation."""
    if tracked_net_id >= 0:
        var mapped = rep.net_id_to_entity.get(tracked_net_id)
        if mapped:
            var me = Entity.from_bits(mapped.value())
            if world.is_alive(me):
                return (tracked_net_id, me)
        var b_nid = world.bit_for[NetworkIdentityComponent]()
        var ents = world.query_entities(b_nid)
        for i in range(len(ents)):
            var nid_opt = world.get_ptr[NetworkIdentityComponent](ents[i])
            if nid_opt and nid_opt.value()[unsafe_offset=0].net_id == tracked_net_id:
                return (tracked_net_id, ents[i])
        return (tracked_net_id, Entity())

    var b_nid = world.bit_for[NetworkIdentityComponent]()
    var ents = world.query_entities(b_nid)
    for i in range(len(ents)):
        var nid_opt = world.get_ptr[NetworkIdentityComponent](ents[i])
        if nid_opt:
            ref nid = nid_opt.value()[unsafe_offset=0]
            if nid.is_local and nid.net_id >= 0:
                return (nid.net_id, ents[i])
    return (-1, Entity())


def _sys_net_prediction_reconcile[InputT: RollbackInput](
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """`STAGE_PRE_UPDATE` system driving `PredictionResource[InputT].reconcile_from_server`
    from `NetReplicationResource.receiver.last_acked_input_seq` + authoritative transform/combat state (`#092`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var pred_opt = resources.get_ptr_mut[PredictionResource[InputT]]()
    var rep_opt = resources.get_ptr[NetReplicationResource]()
    if not pred_opt or not rep_opt:
        return
    ref pred = pred_opt.value()[unsafe_offset=0]
    ref rep = rep_opt.value()[unsafe_offset=0]
    var tgt = _find_prediction_target(world, rep, pred.tracked_net_id)
    var target_nid = tgt[0]
    var target_e = tgt[1]
    if target_nid < 0:
        return
    var auth_combat: Optional[CombatStateComponent] = None
    if not target_e.is_null() and world.is_alive(target_e):
        var cs_opt = world.get_ptr[CombatStateComponent](target_e)
        if cs_opt:
            auth_combat = Optional[CombatStateComponent](cs_opt.value()[unsafe_offset=0].copy())
    var measured_rtt = Float64(0.0)
    var tr_opt = resources.get_ptr[NetTransportResource]()
    if tr_opt:
        measured_rtt = tr_opt.value()[unsafe_offset=0].measured_rtt_ms()
    pred.last_rtt_ms = measured_rtt
    var res = pred.reconcile_from_server(rep, target_nid, rtt_ms=measured_rtt, auth_combat=auth_combat)
    if res[0]:
        if pred.auto_apply_transform and not target_e.is_null() and world.is_alive(target_e):
            var lt_opt = world.get_ptr_mut[LocalTransform](target_e)
            if lt_opt:
                lt_opt.value()[unsafe_offset=0].translation = pred.smoother.smooth_pos(res[1].pos)
                lt_opt.value()[unsafe_offset=0].rotation = pred.smoother.smooth_rot(res[1].rot)
        if pred.physics_restep_fn:
            var step_dt = Float32(1.0 / 60.0)
            var fix_opt = resources.get_ptr[FixedTime]()
            if fix_opt and fix_opt.value()[unsafe_offset=0].dt > Float32(0.0):
                step_dt = fix_opt.value()[unsafe_offset=0].dt
            var pfn = pred.physics_restep_fn.value()
            pfn(world_ptr, res_ptr, target_nid, res[1], step_dt)
            pred.physics_resteps += 1


def _sys_net_prediction_smooth[InputT: RollbackInput](
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """`STAGE_UPDATE` system stepping `PredictionResource[InputT].smoother.step(dt)` and applying
    smoothed presentation poses onto the local predicted entity's `LocalTransform` (`#092`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var pred_opt = resources.get_ptr_mut[PredictionResource[InputT]]()
    if not pred_opt:
        return
    ref pred = pred_opt.value()[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt and ft_opt.value()[unsafe_offset=0].delta_seconds > Float32(0.0):
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds
    else:
        var fix_opt = resources.get_ptr[FixedTime]()
        if fix_opt and fix_opt.value()[unsafe_offset=0].dt > Float32(0.0):
            dt = fix_opt.value()[unsafe_offset=0].dt
    pred.smoother.step(dt)
    pred.smoother_steps += 1
    if not pred.auto_apply_transform or not pred.buffer.has_latest_state:
        return
    var rep_opt = resources.get_ptr[NetReplicationResource]()
    if not rep_opt:
        return
    var lookup_nid = pred.tracked_net_id if pred.tracked_net_id >= 0 else pred.last_reconciled_net_id
    var tgt = _find_prediction_target(world, rep_opt.value()[unsafe_offset=0], lookup_nid)
    var target_e = tgt[1]
    if not target_e.is_null() and world.is_alive(target_e):
        var lt_opt = world.get_ptr_mut[LocalTransform](target_e)
        if lt_opt:
            var latest = pred.buffer.latest_predicted_state()
            lt_opt.value()[unsafe_offset=0].translation = pred.smoother.smooth_pos(latest.pos)
            lt_opt.value()[unsafe_offset=0].rotation = pred.smoother.smooth_rot(latest.rot)


struct PredictionPlugin[InputT: RollbackInput](EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """ECS plugin driving `PredictionResource[InputT].reconcile_from_server` (in `STAGE_PRE_UPDATE`)
    and `VisualSmoother.step(dt)` (in `STAGE_UPDATE`) automatically across frames (`#092`)."""
    var capacity: Int
    var tracked_net_id: Int
    var auto_apply_transform: Bool

    def __init__(
        out self,
        capacity: Int = 128,
        tracked_net_id: Int = -1,
        auto_apply_transform: Bool = True,
    ):
        self.capacity = max(8, capacity)
        self.tracked_net_id = tracked_net_id
        self.auto_apply_transform = auto_apply_transform

    def build(self, mut app: EngineApp):
        register_net_components(app.world)
        if not app.resources.has[NetReplicationResource]():
            app.insert_resource[NetReplicationResource](NetReplicationResource())
        if not app.resources.has[PredictionResource[Self.InputT]]():
            app.insert_resource[PredictionResource[Self.InputT]](
                PredictionResource[Self.InputT](
                    capacity=self.capacity,
                    tracked_net_id=self.tracked_net_id,
                    auto_apply_transform=self.auto_apply_transform,
                )
            )
        else:
            var pred_opt = app.resources.get_ptr_mut[PredictionResource[Self.InputT]]()
            if pred_opt:
                if self.tracked_net_id >= 0:
                    pred_opt.value()[unsafe_offset=0].tracked_net_id = self.tracked_net_id
                pred_opt.value()[unsafe_offset=0].auto_apply_transform = self.auto_apply_transform

        var b_nid = app.world.bit_for[NetworkIdentityComponent]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var b_cs = app.world.bit_for[CombatStateComponent]()

        if not _has_net_system(app, STAGE_PRE_UPDATE, "flint.net.prediction_reconcile"):
            var r_reads = List[UInt64]()
            r_reads.append(NetReplicationResource.RESOURCE_ID)
            r_reads.append(NetTransportResource.RESOURCE_ID)
            r_reads.append(FixedTime.RESOURCE_ID)
            var r_writes = List[UInt64]()
            r_writes.append(PredictionResource[Self.InputT].RESOURCE_ID)
            _ = app.add_system(
                STAGE_PRE_UPDATE,
                "flint.net.prediction_reconcile",
                _sys_net_prediction_reconcile[Self.InputT],
                reads=b_nid.union(b_cs),
                writes=b_lt,
                res_reads=r_reads,
                res_writes=r_writes,
            )
        if not _has_net_system(app, STAGE_UPDATE, "flint.net.prediction_smooth"):
            var s_reads = List[UInt64]()
            s_reads.append(FrameTime.RESOURCE_ID)
            s_reads.append(FixedTime.RESOURCE_ID)
            s_reads.append(NetReplicationResource.RESOURCE_ID)
            var s_writes = List[UInt64]()
            s_writes.append(PredictionResource[Self.InputT].RESOURCE_ID)
            _ = app.add_system(
                STAGE_UPDATE,
                "flint.net.prediction_smooth",
                _sys_net_prediction_smooth[Self.InputT],
                reads=b_nid,
                writes=b_lt,
                res_reads=s_reads,
                res_writes=s_writes,
            )
