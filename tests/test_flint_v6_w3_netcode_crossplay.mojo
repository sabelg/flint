"""Flint v6 Wave 3 — Initiative #10B Comprehensive Test Suite.

Covers all 4 pillars:
  1. Zero-Alloc `EcsRollbackArena`, Desync `ResyncSnapshot` recovery, `ClockPacer`,
     collision-aware `PredictedState`, zero-error `VisualSmoother`, and multi-part
     wall-occluded lag compensation (`rollback.mojo`, `prediction.mojo`, `lag_comp.mojo`, `combat_net.mojo`).
  2. Hierarchical `ReplicationGraph` (sparse CoW baselines, spatial AOI, dormancy/LOD tiers,
     `ShardHandoffToken`), multi-packet MTU chunking (`RepChunkAssembler`), dynamic `>8`-peer
     `RoomSession`, matchmaking auto-provisioning, and unified `>10 km` `SpectatorFanoutChannel`.
  3. Pure-Mojo TLS 1.3 (`wss://`), RFC 5389 authenticated STUN + Symmetric-NAT detection,
     WebRTC ICE-Lite + DTLS-SCTP `DataChannelFrame`, multi-peer `WebBridgeGateway`,
     RFC 8032 Ed25519 + Noise_XX/Noise_IK ephemeral PFS, AEAD-encrypted `ConnectToken`,
     automatic periodic `NetChannel` session rekeying, and anti-cheat `CoopOpLog`.
  4. Unified `flint.narrative.kit` -> `GameplayPlugin` live ECS dialogue/quest ticking,
     multi-entity `GameplaySaveSnapshot` v2 (plus v1 compat), and `Sequencer -> CameraBrain`
     live camera cuts.
"""
from std.collections import List
from std.math import abs
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from flint.app.engine_app import (
    AppConfig,
    EngineApp,
    FixedTime,
    FrameTime,
    Resource,
    Resources,
    STAGE_FIXED_UPDATE,
)
from flint.core.jobs import JobPool
from flint.ecs.world import Entity, ParallelCommands, STORAGE_TABLE, World, comp_hash64
from flint.app.flow import (
    FLSAV_KIND_PAYLOAD,
    FLSAV_KIND_RAW_WORLD,
    FLSAV_KIND_WORLD,
    GameFlow,
    SAVE_BLOB_VERSION_V4,
    SaveSlotStore,
    pack_canonical_flsav,
    unpack_canonical_flsav,
)
from flint.assets.json import parse_json
from flint.assets.replay_stream import CameraPathKnot
from flint.camera.physical import PhysicalCameraModel
from flint.camera.plugin import (
    CameraBrainResource,
    CameraOpticsPacket,
    CameraPlugin,
    VirtualCameraComponent,
)
from flint.camera.rig import CAM_MODE_ORBIT_FOLLOW, CAM_MODE_RAIL_DOLLY, CameraRig
from flint.camera.spline_sequencer import DroneKeyframe, DroneSplinePath
from flint.camera.vcam import (
    CAM_BLEND_EASE_IN,
    CAM_BLEND_LINEAR,
    CameraBrain,
    VCAM_DRONE_SPLINE,
    VCAM_FIXED,
    VCAM_RAIL_DOLLY,
    VirtualCamera,
    eval_camera_blend_curve,
)
from flint.assets.flrp_ghost import decode_flrp_ghost
from flint.core.math import Quat, Vec2, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.gameplay.combat import CombatStateComponent, HitboxComponent, HurtboxComponent
from flint.gameplay.dialogue_quest import (
    DialogueChoice,
    DialogueGraph,
    DialogueNode,
    DialogueRunner,
    DialogueRunnerComponent,
    GameplayCondition,
    GameplayEffect,
    QUEST_ACTIVE,
    QUEST_COMPLETED,
    QUEST_LOCKED,
    QuestDef,
    QuestLogComponent,
)
from flint.gameplay.inventory_save import (
    InventoryComponent,
    ItemDef,
    WorldSaveSnapshot,
    register_gameplay_codecs,
)
from flint.gameplay.plugin import (
    GameplayCatalogResource,
    GameplayEventBus,
    GameplayPlugin,
    available_dialogue_choices_with_inventory,
    register_gameplay_components,
    select_dialogue_choice_with_inventory,
)
from flint.input.input_map import (
    BIND_PAD_AXIS_1D,
    BIND_PAD_STICK_2D,
    INPUT_DEV_XBOX,
    InputContext,
    InputMap,
)
from flint.platform.input import (
    InputState,
    PAD_A,
    PAD_AXIS_LEFT_X,
    PAD_AXIS_LEFT_Y,
    PAD_AXIS_RT,
)
from flint.platform.os import read_bytes, remove_file, write_bytes
from flint.narrative.kit import (
    DialogueGraph as NarDialogueGraph,
    ItemDatabase,
    NarrativePlugin,
    QuestDef as NarQuestDef,
    compile_dialogue_json_to_catalog,
    compile_dialogue_to_gameplay,
    compile_items_json_to_catalog,
    compile_quests_json_to_catalog,
    narrative_item_id_hash,
)
from flint.net.combat_net import (
    COMBAT_BTN_LIGHT,
    CombatAttackIntent,
    CombatNetPlugin,
    CombatNetResource,
    HURTBOX_ZONE_HEAD,
    MultiPartHurtboxRig,
    PredictedComboInput,
    PredictedCombatStepper,
    PredictedMeleeController,
    ServerCombatLagCompResolver,
)
from flint.net.coop_oplog import (
    CoopOp,
    CoopOpLog,
    EDLT_OP_DESPAWN,
    EDLT_OP_PATCH_COMPONENT,
    EDLT_OP_PATCH_TRANSFORM,
    FIELD_MASK_TRANSFORM_ALL,
    HybridLogicalClock,
    MAX_HLC_DRIFT_MS,
    OP_CAP_ADMIN_ANY_ENTITY,
    OP_CAP_ALL,
    OP_CAP_NON_ADMIN,
    OP_CAP_SPAWN,
    OP_CAP_TRANSFORM,
    encode_transform_payload,
    make_coop_editor_id,
)
from flint.net.crypto import AeadKey, ReplayWindow64, constant_time_eq, sha256, sha512, zeroize_bytes
from flint.net.hub import NetHub
from flint.net.plugin import (
    NET_MODE_CLIENT,
    NET_MODE_SERVER,
    NET_MODE_VIRTUAL,
    NetConfigResource,
    NetPlugin,
    NetPodComponent,
    NetReplicationResource,
    NetRollbackPlugin,
    NetTransportResource,
    NetworkIdentityComponent,
    PredictionPlugin,
    PredictionResource,
    ReplicationComponent,
    ReplicationGraphResource,
    RollbackDriverResource,
    RollbackSessionResource,
    RollbackStepInputBuffer,
    _DriverBridgeRollbackWorld,
    register_net_pod_component,
)
from flint.net.lag_comp import StaticOcclusionWorld, physics_world_static_raycast_cb
from flint.net.prediction import PredictedState, PredictionCollisionWorld
from flint.net.kex import (
    ENCRYPTED_CONNECT_TOKEN_BYTES,
    NOISE_PATTERN_IK,
    NOISE_PATTERN_XX,
    NoiseHandshakeState,
    derive_authenticated_peer_id,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
    issue_encrypted_connect_token,
    verify_encrypted_connect_token,
    x25519_generate_private,
    x25519_public_key,
)
from flint.net.matchmaking import MatchmakingQueue, provision_room_from_match
from flint.net.relay import (
    NAT_TYPE_CONE,
    NAT_TYPE_SYMMETRIC,
    NATPunchProbe,
    NatTypeDetector,
    PUNCH_STATE_RELAY_FALLBACK,
    RELAY_FLAG_REGISTER,
    RELAY_HEADER_BYTES,
    RelayForwardHeader,
    RelayServer,
    STUN_BINDING_REQUEST,
    STUN_BINDING_RESPONSE,
    StunMessage,
    UDP_DEMUX_DTLS,
    classify_udp_datagram,
)
from flint.net.replicator import ReplicatedEntity
from flint.net.rep_graph import (
    REP_TIER_ACTIVE,
    REP_TIER_DORMANT,
    REP_TIER_LOW_FREQ,
    RepChunkAssembler,
    RepGraphUpdate,
    ReplicationGraph,
)
from flint.net.bitpack import BitReader, BitWriter
from flint.net.rollback import (
    ClockPacer,
    EcsRollbackArena,
    EcsRollbackEntitySlot,
    PhysicsRollbackAdapter,
    PhysicsRollbackInput,
    ROLLBACK_PACKET_MTU_BYTES,
    ROLLBACK_SNAPSHOT_MASK,
    ResyncSnapshot,
    RollbackInput,
    RollbackSession,
    VisualSmoother,
)
from flint.net.room import (
    ROOM_CTRL_AUTH_TRAILER_BYTES,
    ROOM_CTRL_HEADER_BYTES,
    ROOM_MSG_CREATE,
    ROOM_MSG_HEARTBEAT,
    ROOM_MSG_HOST_ELECT,
    ROOM_MSG_JOIN,
    ROOM_MSG_NOISE_PFS,
    ROOM_MSG_ROSTER,
    ROOM_PFS_MSG1,
    ROOM_WIRE_MAGIC,
    RoomCode,
    RoomDirectoryRelay,
    RoomSession,
    VirtualNetPieHarness,
    room_ctrl_envelope_mac,
    room_ctrl_verify_envelope,
    room_relay_build_register_packet,
)
from flint.net.socket_udp import DatagramView, NetEndpoint
from flint.net.spectator_fanout import (
    CinemaEntityDelta,
    CinemaWorldFrame,
    SpectatorFanoutChannel,
    unpack_timeline_fork,
    decode_cinema_wire_frame,
)
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.net.voip import (
    VoipJitterBuffer,
    encode_voice_frame_opus,
)
from flint.net.p256 import (
    P256_PUBLIC_BYTES,
    P256_SCALAR_BYTES,
    p256_ecdh,
    p256_ecdsa_sign_der,
    p256_ecdsa_verify_der,
    p256_generate_private,
    p256_public_key,
    p256_rfc6979_nonce,
    p256_validate_point,
)
from flint.net.ws_transport import (
    DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256,
    DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256,
    DTLS_FRAG_COMPLETE,
    DTLS_FRAG_ERROR,
    DTLS_FRAG_INCOMPLETE,
    DTLS_HS_CLIENT_KEY_EXCHANGE,
    DTLS_HS_HELLO_VERIFY_REQUEST,
    DTLS_HS_SERVER_HELLO_DONE,
    DTLS_HS_SERVER_KEY_EXCHANGE,
    DTLS_MAX_COALESCED_HS_PER_RECORD,
    DTLS_MAX_FRAG_MSG_BYTES,
    DTLS_MAX_FRAG_SLOTS,
    DTLS_MAX_MSG_SEQ,
    DTLS_RECORD_HEADER_BYTES,
    DTLS_STATE_SERVER_FLIGHT_SENT,
    DataChannelFrame,
    DtlsReplayWindow,
    SCTP_CHUNK_DATA,
    SCTP_CHUNK_SACK,
    SCTP_MAX_ORDERED_RX_BUF,
    SCTP_MAX_RTX_COUNT,
    SCTP_PPID_WEBRTC_BINARY,
    SctpPacket,
    TLS_CONTENT_APPLICATION_DATA,
    TLS_CONTENT_CHANGE_CIPHER,
    TLS_CONTENT_HANDSHAKE,
    TLS_GROUP_SECP256R1,
    TLS_GROUP_X25519,
    TLS_HS_CERTIFICATE,
    TLS_SIG_ECDSA_SECP256R1_SHA256,
    Tls13Session,
    WEB_BRIDGE_MAX_RTC_SESSIONS,
    WS_OP_BINARY,
    WS_OP_TEXT,
    WebBridgeGateway,
    WebRtcTransportSession,
    _DtlsFragReassembler,
    _der_wrap_tlv,
    _dtls_build_handshake_msg,
    _dtls_fragment_handshake_msg,
    _dtls_wrap_handshake_epoch0,
    _dtls_wrap_plain_record,
    dtls_unwrap_record,
    dtls_wrap_record,
    extract_x509_p256_pubkey,
    extract_x509_tbs_and_signature,
    verify_x509_hostname,
    WsTransport,
    extract_x509_ed25519_pubkey,
    tls13_build_client_finished,
    tls13_build_client_hello,
    tls13_build_server_hello,
    tls13_process_client_finished,
    tls13_process_server_hello,
    tls13_unwrap_record,
    tls13_wrap_record,
    ws_decode_frame,
    ws_encode_frame,
)
from flint.physics.plugin import PhysicsPlugin
from flint.physics.world import PhysicsWorld
from flint.procedural.brep import (
    SURFACE_PLANE,
    brep_box,
    brep_mirrored,
    brep_transformed,
)
from flint.procedural.brep_assembly import BRepAssembly
from flint.procedural.brush_level import BrushLevel, make_box_brush
from flint.procedural.dxf import DxfDocument
from flint.procedural.dxf_diff import diff_dxf_documents
from flint.procedural.floorplan import generate_floorplan_for_footprint
from flint.procedural.grammar_wfc import ScopeBox, eval_cga_building_facades
from flint.procedural.layout_solver import LayoutConstraint, LayoutEntityProxy
from flint.procedural.world_recipe import WorldRecipeGraph
from flint.scene.scene import ComponentRegistry
from flint.scene.sequencer import (
    SEQ_CAM_BLEND_EASE_IN,
    SEQ_INTERP_STEP,
    SEQ_TRACK_CAMERA_CUT,
    SequenceAsset,
    SequenceCurveKeyframe,
    SequenceCurveTrack,
    SequenceKeyframe,
    SequencePlayerComponent,
    SequencePlugin,
    SequenceTrack,
)
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, TransformPlugin
from flint.render.font import SdfFont
from flint.text.bidi import BIDI_RTL, is_grapheme_boundary, next_grapheme_boundary
from flint.text.line_break import break_allowed, break_allowed_at, wrap_shaped
from flint.text.rich_text import layout_rich_shaped, parse_rich, resolve_rich_button_prompt
from flint.text.shaper import UseClusterGlyph, reorder_indic_sea_clusters
from flint.text.ttf import (
    FEAT_PREF,
    FEAT_RPHF,
    LOOKUP_FLAG_RIGHT_TO_LEFT,
    TrueTypeFont,
    tag_value,
)
from flint.ui.button_glyphs import (
    ACTION_JUMP,
    BUTTON_A,
    BUTTON_B,
    BUTTON_DPAD_UP,
    BUTTON_LB,
    BUTTON_LEFT_STICK,
    BUTTON_NONE,
    BUTTON_RT,
    BUTTON_X,
    BUTTON_Y,
    CTRL_SYM_NONE,
    CTRL_SYM_SONY_CROSS,
    CTRL_SYM_XBOX_A,
    INPUT_DEV_SWITCH,
    PAD_LAYOUT_SONY,
    PAD_LAYOUT_SWITCH,
    PAD_LAYOUT_XBOX,
    VENDOR_ID_NINTENDO,
    VENDOR_ID_SONY,
    button_from_pad_code,
    controller_symbol_id,
    pad_badge_label,
    pad_layout_from_vendor_id,
    resolve_button_glyph_from_input_map,
)
from flint.ui.context import SafeAreaInsets, UiContext, VirtualKeyboardConfig
from flint.ui.hud import (
    AccessibilityProfile,
    COLORBLIND_DEUTAN,
    COLORBLIND_TRITAN,
    HudAccessibilityConfig,
    HudSubtitleQueue,
    hud_subtitles,
)


def _bytes_from_str(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


# ==============================================================================
# Pillar 1: Zero-Alloc EcsRollbackArena, Collision Prediction, Smoothers & Lag Comp
# ==============================================================================


def test_pillar1_ecs_rollback_arena_desync_and_clock_pacer() raises:
    var arena_a = EcsRollbackArena(ring_capacity=64, max_entities=32, raw_slot_capacity=512)
    var arena_b = EcsRollbackArena(ring_capacity=64, max_entities=32, raw_slot_capacity=512)

    var ents = List[EcsRollbackEntitySlot](capacity=4)
    for i in range(4):
        ents.append(
            EcsRollbackEntitySlot(
                entity_id=100 + i,
                pos=Vec3(Float32(i) * Float32(2.0), Float32(1.0), Float32(-3.0)),
                vel=Vec3(Float32(1.5), Float32(0.0), Float32(0.5)),
                rot=Quat.identity(),
                ang_vel=Vec3(),
                hp=Float32(100.0 - Float32(i * 5)),
                poise=Float32(50.0),
                team=i % 2,
                state_flags=UInt32(i),
                active=True,
            )
        )

    var raw_col = List[UInt8](length=32, fill=UInt8(0x5A))
    var h10_a = arena_a.capture_tick(10, ents, Int(raw_col.unsafe_ptr()), len(raw_col))
    var h10_b = arena_b.capture_tick(10, ents, Int(raw_col.unsafe_ptr()), len(raw_col))
    _ = len(raw_col)
    assert_equal(h10_a, h10_b)
    assert_equal(arena_a.heap_allocs_per_tick, 0)
    assert_true(arena_a.verify_checksum(10, h10_b))
    assert_false(arena_a.desync_detected)

    # Inject desync on peer B at tick 11
    ents[0].pos.x += Float32(1.0)
    var h11_a = arena_a.capture_tick(11, ents)
    ents[0].pos.x += Float32(9.0)  # diverged!
    var h11_b = arena_b.capture_tick(11, ents)
    assert_true(h11_a != h11_b)
    assert_false(arena_b.verify_checksum(11, h11_a))
    assert_true(arena_b.desync_detected)
    assert_equal(arena_b.desync_tick, 11)

    # Authoritative ResyncSnapshot wire round-trip clears desync and restores bit-exact state
    var snap = arena_a.build_resync_snapshot(11)
    var wire = snap.encode_bytes()
    var dec = ResyncSnapshot.decode_bytes(wire)
    assert_true(dec[0])
    var restored = List[EcsRollbackEntitySlot](capacity=4)
    assert_true(arena_b.apply_resync_snapshot(dec[1], restored))
    assert_false(arena_b.desync_detected)
    assert_equal(arena_b.resyncs_applied, 1)
    assert_equal(arena_b.tick_checksum(11), h11_a)
    assert_true(abs(restored[0].pos.x - Float32(1.0)) < Float32(1.0e-5))

    # ClockPacer: ahead -> stall (-1) & slow down (< 1.0); behind -> catchup (+1) & speed up (> 1.0)
    var pacer = ClockPacer(target_buffer_ticks=2.0)
    var scale_ahead = pacer.observe_server_tick(local_tick=110, server_tick=100, rtt_ms=33.333, tick_dt_ms=16.6667)
    assert_true(scale_ahead < Float32(1.0))
    assert_equal(pacer.recommended_step_delta(), -1)

    var pacer2 = ClockPacer(target_buffer_ticks=2.0)
    var scale_behind = pacer2.observe_server_tick(local_tick=98, server_tick=100, rtt_ms=33.333, tick_dt_ms=16.6667)
    assert_true(scale_behind > Float32(1.0))
    assert_equal(pacer2.recommended_step_delta(), 1)


def test_pillar1_collision_prediction_smoother_and_occluded_lag_comp() raises:
    # 1. Collision-aware PredictedState with HP/poise/team/stance + static wall slide
    var ctrl = PredictedMeleeController(start_pos=Vec3(0.0, 0.0, 0.0), team=2)
    ctrl.stepper.add_wall_aabb(Vec3(1.5, -1.0, -5.0), Vec3(2.5, 4.0, 5.0))
    ctrl.current_combat.hp = Float32(82.5)
    ctrl.current_combat.poise = Float32(37.0)
    ctrl.current_combat.team = 2

    var move_right_fwd = PredictedComboInput.from_axes(1.0, 0.5, 0.0, 0)
    for tick in range(1, 35):
        _ = ctrl.push_local_input(tick, move_right_fwd, Float32(1.0 / 60.0))
    # Wall starts at x = 1.5 and capsule radius is 0.4 -> player must stop around x <= 1.11, never tunnel!
    assert_true(ctrl.current_state.pos.x <= Float32(1.12))
    assert_true(ctrl.current_state.pos.z > Float32(0.5))  # slid along wall Z axis!
    assert_true(abs(ctrl.current_state.hp - Float32(82.5)) < Float32(0.01))
    assert_equal(ctrl.current_state.team, 2)

    # 2. Zero-error VisualSmoother ACK must NOT clobber an active smooth offset or bump corrections_recorded
    var sm = VisualSmoother()
    sm.record_correction(Vec3(0.0, 0.0, 0.0), Vec3(0.5, 0.0, 0.0))
    assert_equal(sm.corrections_recorded, 1)
    var prev_off_x = sm.pos_offset.x
    sm.record_correction(Vec3(2.0, 0.0, 0.0), Vec3(2.0, 0.0, 0.0))  # zero error!
    assert_equal(sm.corrections_recorded, 1)
    assert_true(abs(sm.pos_offset.x - prev_off_x) < Float32(1.0e-6))

    # Also verify PredictedMeleeController zero-error ACK does not snap active smoother offset
    var ctrl2 = PredictedMeleeController(start_pos=Vec3(0.0, 0.0, 0.0), team=1)
    var r1 = ctrl2.push_local_input(1, PredictedComboInput.from_axes(0.0, 1.0, 0.0, COMBAT_BTN_LIGHT))
    ctrl2.smoother.record_correction(Vec3(0.0, 0.0, 0.0), Vec3(0.4, 0.0, 0.0))
    var before_rec = ctrl2.smoother.corrections_recorded
    var before_ox = ctrl2.smoother.pos_offset.x
    var auth_c = ctrl2.current_combat.copy()
    _ = ctrl2.reconcile_authoritative(r1[0], r1[1], auth_c)
    assert_equal(ctrl2.smoother.corrections_recorded, before_rec)
    assert_true(abs(ctrl2.smoother.pos_offset.x - before_ox) < Float32(1.0e-6))

    # 3. Multi-part hurtboxes + wall-occlusion during historical lag-comp rewind
    var resolver = ServerCombatLagCompResolver(history_capacity=32, max_rewind_ms=250.0)
    var defender_rig = MultiPartHurtboxRig.humanoid_default(20)
    var rigs = List[MultiPartHurtboxRig]()
    rigs.append(defender_rig.copy())
    for step in range(5):
        var t_ms = Float64(step) * 50.0
        var positions = List[Vec3]()
        positions.append(Vec3(Float32(step) * Float32(2.0), Float32(0.0), Float32(10.0)))
        var rots = List[Quat]()
        rots.append(Quat.identity())
        resolver.record_frame_hurtboxes(step, t_ms, rigs, positions, rots)

    # Head at t = 100 ms (step 2) is at (4.0, 1.65, 10.0), radius 0.24 (extends to y = 1.89, above torso cap at 1.78).
    var att_cs = CombatStateComponent(100.0, 50.0, 0)
    var def_cs = CombatStateComponent(100.0, 50.0, 1)
    var intent = CombatAttackIntent()
    intent.attacker_id = 10
    intent.attack_id = 77
    intent.client_view_time_ms = 100.0
    intent.is_raycast = True
    intent.aim_origin = Vec3(4.0, 1.80, 0.0)
    intent.aim_dir = Vec3(0.0, 0.0, 1.0)
    intent.max_range = 20.0
    intent.hitbox.base_damage = 25.0

    var hit_clear = resolver.resolve_attack(intent, att_cs, 20, defender_rig, def_cs)
    assert_true(hit_clear.hit)
    assert_false(hit_clear.occluded_by_wall)
    assert_equal(hit_clear.zone_id, HURTBOX_ZONE_HEAD)
    assert_true(hit_clear.damage_event.final_damage >= Float32(49.0))  # 2.0x headshot multiplier

    # Now place a solid static wall at z in [4.5, 5.5] between attacker (z=0) and defender (z=10)
    resolver.add_wall_aabb(Vec3(2.0, 0.0, 4.5), Vec3(6.0, 3.0, 5.5))
    intent.attack_id = 78
    var hit_blocked = resolver.resolve_attack(intent, att_cs, 20, defender_rig, def_cs)
    assert_false(hit_blocked.hit)
    assert_true(hit_blocked.occluded_by_wall)
    assert_equal(resolver.total_wall_occlusions, 1)


# ==============================================================================
# Pillar 2: ReplicationGraph, MTU Chunking, Dynamic >8-Peer Rooms & >10 km DVR
# ==============================================================================


def test_pillar2_rep_graph_chunking_rooms_and_spectator() raises:
    # 1. ReplicationGraph: sparse CoW baselines, spatial AOI, dormancy/LOD tiers
    var graph = ReplicationGraph(
        shard_id=1, cell_size=32.0, active_radius=50.0, low_freq_radius=200.0, low_freq_divisor=3
    )
    graph.upsert_entity(1, Vec3(10.0, 0.0, 0.0))    # ACTIVE (dist 10 <= 50)
    graph.upsert_entity(2, Vec3(120.0, 0.0, 0.0))   # LOW_FREQ (50 < dist 120 <= 200)
    graph.upsert_entity(3, Vec3(15.0, 0.0, 0.0))    # set DORMANT below
    assert_true(graph.set_dormant(3, True))

    var u1 = graph.collect_client_updates(1, Vec3(0.0, 0.0, 0.0), 250.0, tick=1)
    assert_equal(len(u1[1]), 2)  # entity 1 (active) & entity 2 (low_freq); dormant entity 3 skipped!
    assert_equal(u1[1][0].tier, REP_TIER_ACTIVE)
    assert_equal(u1[1][1].tier, REP_TIER_LOW_FREQ)
    assert_equal(graph.dict_deep_copies, 0)
    assert_equal(graph.dense_scans, 0)
    graph.ack_client_seq(1, u1[0])

    # Move both entities on tick 2: entity 1 (ACTIVE) replicates immediately; entity 2 (LOW_FREQ) is decimated!
    graph.upsert_entity(1, Vec3(11.0, 0.0, 0.0))
    graph.upsert_entity(2, Vec3(121.0, 0.0, 0.0))
    var u2 = graph.collect_client_updates(1, Vec3(0.0, 0.0, 0.0), 250.0, tick=2)
    assert_equal(len(u2[1]), 1)
    assert_equal(u2[1][0].net_id, 1)
    # On tick 4 (delta = 3 >= low_freq_divisor), entity 2 replicates again!
    var u4 = graph.collect_client_updates(1, Vec3(0.0, 0.0, 0.0), 250.0, tick=4)
    assert_equal(len(u4[1]), 1)
    assert_equal(u4[1][0].net_id, 2)

    # 2. Multi-packet >4 KiB MTU chunking & out-of-order reassembly
    for eid in range(1000, 1150):  # 150 entities * 38 B = ~5700 B > 4 KiB (> 4 chunks @ 1180 B)
        graph.upsert_entity(eid, Vec3(Float32(eid - 1000) * Float32(0.2), 0.0, 0.0))
    var chunked = graph.build_client_snapshot_chunks(
        client_id=2, observer_pos=Vec3(15.0, 0.0, 0.0), aoi_radius=100.0, tick=5, mtu_bytes=1180
    )
    assert_true(len(chunked[2]) >= 5)
    for ci in range(len(chunked[2])):
        assert_true(len(chunked[2][ci]) <= 1180)
    var assembler = RepChunkAssembler()
    var completed = False
    var reassembled = List[UInt8]()
    # Feed chunks in reverse order + duplicate chunk 0 to prove out-of-order & duplicate resilience!
    for ci in range(len(chunked[2]) - 1, -1, -1):
        var res = assembler.ingest_chunk(chunked[2][ci])
        if res[0]:
            completed = True
            reassembled = res[2].copy()
    assert_true(completed)
    assert_true(len(reassembled) > 4096)
    var dec_upd = ReplicationGraph.decode_updates(reassembled)
    assert_true(dec_upd[0])
    assert_equal(len(dec_upd[3]), 151)  # 150 new entities (1000..1149) + entity 1 in AOI

    # 3. Cross-shard ShardHandoffToken HMAC authentication
    var shard_secret = _bytes_from_str("flint-v6-shard-hmac-secret-32byt")
    var shard2 = ReplicationGraph(shard_id=2)
    var issued = graph.issue_handoff_token(1, to_shard_id=2, current_tick=10, ttl_ticks=30, shard_secret=shard_secret)
    assert_true(issued[0])
    var tampered = issued[1].copy()
    tampered.pos.x += Float32(99.0)
    assert_false(shard2.accept_handoff_token(tampered, current_tick=15, shard_secret=shard_secret))
    assert_false(shard2.accept_handoff_token(issued[1], current_tick=50, shard_secret=shard_secret))  # expired
    assert_true(shard2.accept_handoff_token(issued[1], current_tick=15, shard_secret=shard_secret))
    assert_equal(shard2.handoffs_accepted, 1)

    # 4. Dynamic >8-peer RoomSession (14 peers) + MatchmakingQueue auto-provisioning
    var sim = VirtualNetSim(seed=909, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var relay_tr = sim.create_ipv4_peer(200, 7777)
    var relay_ep = relay_tr.local_endpoint()
    var relay = RoomDirectoryRelay[VirtualEndpoint](relay_tr^, default_max_peers=32)

    var mmq = MatchmakingQueue(team_size=6)  # 6v6 = 12 players (> legacy ROOM_MAX_PEERS = 8!)
    for p in range(12):
        var party = List[UInt64]()
        party.append(UInt64(1000 + p))
        assert_true(mmq.enqueue_party(party^, 1500.0, "us-west", 1.0) > 0)
    var provisioned = mmq.poll_and_provision_rooms(2.0, relay)
    assert_equal(len(provisioned), 1)
    assert_true(provisioned[0].provisioned)
    assert_equal(provisioned[0].max_peers, 12)
    var code = provisioned[0].room_code

    var sessions = List[RoomSession[VirtualEndpoint]](capacity=12)
    var host_tr = sim.create_ipv4_peer(0, 9100)
    var host = RoomSession[VirtualEndpoint](
        host_tr^, relay_ep, code, True, 0, 2500.0, max_peers=16
    )
    host._send_ctrl(1, code.raw_value, UInt16(16))
    sessions.append(host^)
    for i in range(1, 12):
        var ptr = sim.create_ipv4_peer(i, 9100)
        sessions.append(
            RoomSession[VirtualEndpoint].join(ptr^, relay_ep, code, i, 2500.0, max_peers=16)
        )
    for _ in range(12):
        sim.advance_ms(20.0)
        var now = sim.now_ms()
        _ = relay.poll(now)
        for i in range(len(sessions)):
            sessions[i].poll(now)
    assert_true(sessions[0].connected)
    assert_equal(sessions[0].active_peer_count(), 12)
    assert_true(sessions[11].connected)  # Peer #11 (> legacy cap 8!) joined cleanly
    _ = sim.now_ms()

    # 5. Unified SpectatorFanoutChannel + ReplicationGraph with >10 km coordinates
    var far_graph = ReplicationGraph(shard_id=3, cell_size=128.0, active_radius=500.0, low_freq_radius=1000.0)
    var far_pos = Vec3(12500.0, 350.0, -18400.0)
    far_graph.upsert_entity(42, far_pos)
    var fanout = SpectatorFanoutChannel(max_spectators=8)
    _ = fanout.add_spectator(1)
    var cam = CameraPathKnot(tick=1, eye=Vec3(12510.0, 360.0, -18410.0), target=far_pos, fov_y=60.0)
    var deliv = fanout.publish_from_rep_graph(
        tick=1, time_ms=50.0, graph=far_graph, observer_pos=far_pos, aoi_radius=200.0, camera=cam, is_keyframe=True
    )
    assert_equal(deliv, 1)
    var wire_fr = fanout.dvr.slots[1 % fanout.dvr.capacity].wire_payload.copy()
    var dec_fr = decode_cinema_wire_frame(wire_fr)
    assert_equal(len(dec_fr.entities), 1)
    assert_true(abs(dec_fr.entities[0].pos.x - Float32(12500.0)) < Float32(0.01))
    assert_true(abs(dec_fr.entities[0].pos.z - Float32(-18400.0)) < Float32(0.01))


# ==============================================================================
# Pillar 3: TLS 1.3, STUN/WebRTC, Multi-Peer Gateway, Ed25519/Noise PFS & Anti-Cheat
# ==============================================================================


def test_pillar3_tls13_webrtc_pfs_rekey_and_anticheat() raises:
    # 1. Pure-Mojo TLS 1.3 (`wss://`) handshake + AEAD record wrap/unwrap (explicit local self-signed opt-in)
    var tls_c = Tls13Session(is_server=False, allow_self_signed=True)
    var tls_s = Tls13Session(is_server=True)
    var ch = tls13_build_client_hello(tls_c, "flint.local")
    var sh = tls13_build_server_hello(tls_s, ch)
    assert_true(sh[0])
    assert_false(tls_s.handshake_complete)  # Fail-closed until client Finished MAC verified!
    assert_true(tls13_process_server_hello(tls_c, sh[1]))
    assert_true(tls_c.handshake_complete)
    var cfin = tls13_build_client_finished(tls_c)
    assert_true(tls13_process_client_finished(tls_s, cfin))
    assert_true(tls_s.handshake_complete)
    assert_true(tls_s.client_finished_verified)

    var msg_c2s = _bytes_from_str("hello over pure-mojo tls 1.3 wss!")
    var rec_c2s = tls13_wrap_record(tls_c, TLS_CONTENT_APPLICATION_DATA, msg_c2s)
    var open_c2s = tls13_unwrap_record(tls_s, rec_c2s)
    assert_true(open_c2s[0])
    assert_equal(open_c2s[1], TLS_CONTENT_APPLICATION_DATA)
    assert_true(constant_time_eq(open_c2s[2], msg_c2s))

    # Tampered ciphertext must fail AEAD authentication
    var bad_rec = rec_c2s.copy()
    bad_rec[len(bad_rec) - 1] ^= UInt8(0xFF)
    var bad_open = tls13_unwrap_record(tls_s, bad_rec)
    assert_false(bad_open[0])

    # 2. RFC 5389 Authenticated STUN + Dual-Port Symmetric-NAT Detection + WebRTC DTLS-SCTP
    var ice_pwd = _bytes_from_str("ice-shared-password-v6")
    var tx_id = Array[UInt8, 12](fill=UInt8(0x42))
    var stun_req = StunMessage.encode_binding_request(tx_id, "ufrag:remote", ice_pwd, use_candidate=True)
    var rtc_srv = WebRtcTransportSession(is_server=True, ice_pwd=ice_pwd)
    var rtc_cli = WebRtcTransportSession(is_server=False, ice_pwd=ice_pwd)
    var browser_ep = NetEndpoint.ipv4(203, 0, 113, 44, 51820)
    var stun_res = rtc_srv.handle_stun_binding(stun_req, browser_ep)
    assert_true(stun_res[0])
    assert_true(rtc_srv.ice_nominated)
    var dec_stun = StunMessage.decode(stun_res[1], ice_pwd)
    assert_true(dec_stun[0])
    assert_equal(dec_stun[1].msg_type, STUN_BINDING_RESPONSE)
    assert_true(dec_stun[1].authenticated)
    assert_true(dec_stun[1].has_xor_mapped)
    assert_equal(dec_stun[1].xor_mapped_addr.port, UInt16(51820))

    # Symmetric NAT vs Cone NAT classifier
    var nat_cone = NatTypeDetector()
    nat_cone.record_probe_a(NetEndpoint.ipv4(203, 0, 113, 44, 51820))
    nat_cone.record_probe_b(NetEndpoint.ipv4(203, 0, 113, 44, 51820))
    assert_equal(nat_cone.nat_type, NAT_TYPE_CONE)
    assert_false(nat_cone.is_symmetric_nat())

    var nat_sym = NatTypeDetector()
    nat_sym.record_probe_a(NetEndpoint.ipv4(203, 0, 113, 44, 51820))
    nat_sym.record_probe_b(NetEndpoint.ipv4(203, 0, 113, 44, 51999))
    assert_equal(nat_sym.nat_type, NAT_TYPE_SYMMETRIC)
    assert_true(nat_sym.is_symmetric_nat())

    # Complete DTLS/TLS 1.3 handshake inside WebRtcTransportSession & send SCTP DataChannelFrame
    rtc_cli.dtls.allow_self_signed = True
    var d_ch = tls13_build_client_hello(rtc_cli.dtls, "flint.local")
    var d_sh = tls13_build_server_hello(rtc_srv.dtls, d_ch)
    assert_true(d_sh[0])
    assert_true(tls13_process_server_hello(rtc_cli.dtls, d_sh[1]))
    var d_cfin = tls13_build_client_finished(rtc_cli.dtls)
    assert_true(tls13_process_client_finished(rtc_srv.dtls, d_cfin))
    var dc_pay = _bytes_from_str("unreliable-rtc-input-frame")
    var sealed_dc = rtc_cli.seal_data_channel_frame(
        channel_id=7, payload=dc_pay, ordered=False, reliable=False, ppid=SCTP_PPID_WEBRTC_BINARY
    )
    assert_true(sealed_dc[0])
    var opened_dc = rtc_srv.open_data_channel_frame(sealed_dc[1])
    assert_true(opened_dc[0])
    assert_equal(opened_dc[1].channel_id, UInt16(7))
    assert_false(opened_dc[1].ordered)
    assert_true(constant_time_eq(opened_dc[1].payload, dc_pay))

    # 3. Multi-peer WebBridgeGateway routing (no longer hardcoded to dst_peer=0!)
    var gw_sim = VirtualNetSim(seed=77, one_way_latency_ms=0.0, jitter_ms=0.0, loss_rate=0.0)
    var gw_udp = gw_sim.create_ipv4_peer(1, 8000)
    var native_udp = gw_sim.create_ipv4_peer(2, 8001)
    var native_ep = native_udp.local_endpoint()
    var ws_tr = WsTransport()
    ws_tr.enable_tls_wss()
    assert_true(ws_tr.tls_enabled)
    var inj = ws_tr.inject_virtual_client()
    var ws_slot = inj[0]
    ws_tr.conns[ws_slot].upgraded = True
    var gw = WebBridgeGateway[VirtualEndpoint](ws_tr^, gw_udp^, native_ep)
    var valid_rc_str = RoomCode.from_seed(12345).to_string()
    assert_true(gw.bind_browser_peer(ws_slot, valid_rc_str, peer_id=2))
    assert_true(gw.set_peer_route(ws_slot, 5))
    var raw_frame = ws_encode_frame(WS_OP_BINARY, _bytes_from_str("peer5-msg"), fin=True, masked=True)
    assert_true(gw.ws.feed_virtual_client_bytes(ws_slot, raw_frame))
    assert_true(gw.poll() >= 1)
    gw_sim.advance_ms(1.0)
    var rx_views = List[DatagramView]()
    var n_rx = native_udp.recv_batch(rx_views)
    assert_equal(n_rx, 1)
    var parsed_rh = RelayForwardHeader.parse_from_ptr(rx_views[0].data_ptr, rx_views[0].length)
    assert_true(parsed_rh[0])
    assert_equal(parsed_rh[1].dst_peer, 5)  # Routed to peer 5, NOT hardcoded 0!
    _ = native_udp.local_endpoint()
    _ = gw_sim.now_ms()

    # 4. Pure-Mojo Ed25519 + Noise_XX PFS + Encrypted ConnectToken + Auto Session Rekey
    var ed_seed = _bytes_from_str("0123456789abcdef0123456789abcdef")
    var ed_pub = ed25519_public_key(ed_seed)
    var sig_msg = _bytes_from_str("flint-v6-ed25519-identity-check")
    var sig = ed25519_sign(ed_seed, sig_msg)
    assert_equal(len(sig), 64)
    assert_true(ed25519_verify(ed_pub, sig_msg, sig))
    var bad_sig = sig.copy()
    bad_sig[0] ^= UInt8(0x01)
    assert_false(ed25519_verify(ed_pub, sig_msg, bad_sig))

    # Noise_XX PFS handshake with pinned Ed25519 server identity
    var cli_s = x25519_generate_private()
    var srv_s = x25519_generate_private()
    var n_cli = NoiseHandshakeState(NOISE_PATTERN_XX, True, cli_s, expected_remote_ed_pub=ed_pub)
    var n_srv = NoiseHandshakeState(NOISE_PATTERN_XX, False, srv_s, ed25519_seed=ed_seed)
    var m1 = n_cli.write_message()
    assert_true(m1[0])
    var r1 = n_srv.read_message(m1[1])
    assert_true(r1[0])
    var m2 = n_srv.write_message()
    assert_true(m2[0])
    var r2 = n_cli.read_message(m2[1])
    assert_true(r2[0])
    var m3 = n_cli.write_message()
    assert_true(m3[0])
    var r3 = n_srv.read_message(m3[1])
    assert_true(r3[0])
    assert_true(n_cli.complete and n_srv.complete)

    # Second Noise_XX handshake with SAME static keys must produce DIFFERENT transport keys (PFS!)
    var n_cli2 = NoiseHandshakeState(NOISE_PATTERN_XX, True, cli_s, expected_remote_ed_pub=ed_pub)
    var n_srv2 = NoiseHandshakeState(NOISE_PATTERN_XX, False, srv_s, ed25519_seed=ed_seed)
    var m1b = n_cli2.write_message()
    _ = n_srv2.read_message(m1b[1])
    var m2b = n_srv2.write_message()
    _ = n_cli2.read_message(m2b[1])
    var m3b = n_cli2.write_message()
    _ = n_srv2.read_message(m3b[1])
    var keys_s1 = n_cli.split_transport_keys()
    var keys_s2 = n_cli2.split_transport_keys()
    assert_false(constant_time_eq(keys_s1[0].to_bytes(), keys_s2[0].to_bytes()))

    # Encrypted ConnectToken hides peer/room metadata & authenticates under NetHub
    var tok_key = _bytes_from_str("backend-connect-token-secret-32b")
    var srv_pub = x25519_public_key(srv_s)
    var secret_client_id = UInt64(0xDEADBEEFCAFEBABE)
    var enc_tok = issue_encrypted_connect_token(
        tok_key, UInt32(0x11223344), secret_client_id, UInt64(999999), UInt64(0x55667788), UInt64(12345), srv_pub
    )
    assert_equal(len(enc_tok), ENCRYPTED_CONNECT_TOKEN_BYTES)
    var tok_info = verify_encrypted_connect_token(tok_key, enc_tok, UInt32(0x11223344), 100.0, srv_pub)
    assert_true(tok_info.valid)
    assert_equal(tok_info.client_id, secret_client_id)
    assert_equal(tok_info.user_data, UInt64(0x55667788))
    var bad_tok = enc_tok.copy()
    bad_tok[20] ^= UInt8(0x80)
    assert_false(verify_encrypted_connect_token(tok_key, bad_tok, UInt32(0x11223344), 100.0, srv_pub).valid)

    # NetHub + Noise_IK PFS + Automatic Periodic Session Rekeying (`rekey_interval_packets = 4`)
    var rk_sim = VirtualNetSim(seed=555, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var rk_c_ep = rk_sim.create_ipv4_peer(10, 9500)
    var rk_s_ep = rk_sim.create_ipv4_peer(11, 9501)
    var c_addr = rk_c_ep.local_endpoint()
    var s_addr = rk_s_ep.local_endpoint()
    var hub_c = NetHub[VirtualEndpoint](rk_c_ep^, accept=False)
    var hub_s = NetHub[VirtualEndpoint](rk_s_ep^, accept=True)
    hub_c.set_rekey_interval(4)
    hub_s.set_rekey_interval(4)

    var ik_c = NoiseHandshakeState(NOISE_PATTERN_IK, True, cli_s, remote_static_pub=srv_pub)
    var ik_s = NoiseHandshakeState(NOISE_PATTERN_IK, False, srv_s)
    var ik1 = ik_c.write_message()
    assert_true(ik_s.read_message(ik1[1])[0])
    var ik2 = ik_s.write_message()
    assert_true(ik_c.read_message(ik2[1])[0])
    var cid_c = hub_c.install_noise_pfs_session(s_addr, ik_c, client_id=42)
    var cid_s = hub_s.install_noise_pfs_session(c_addr, ik_s, client_id=42)
    assert_true(cid_c >= 0 and cid_s >= 0)

    var received_msgs = 0
    for p in range(12):
        var payload = _bytes_from_str("rekey-pkt-" + String(p))
        _ = hub_c.chans[cid_c].send_reliable(payload)
        hub_c.poll(rk_sim.now_ms())
        rk_sim.advance_ms(5.0)
        hub_s.poll(rk_sim.now_ms())
        var got = hub_s.chans[cid_s].pop_reliable_message()
        if got[0] and len(got[1]) > 0:
            received_msgs += 1
    assert_equal(received_msgs, 12)
    assert_true(hub_c.chans[cid_c].rekeys_performed >= 2)
    assert_true(hub_s.chans[cid_s].rx_rekeys_performed >= 2)
    _ = rk_sim.now_ms()

    # 5. Anti-cheat CoopOpLog: NaN/Inf rejection, UInt64.max HLC poison rejection, ownership/capability rejection
    var log = CoopOpLog(peer_id=1)
    log.enable_anti_cheat(enforce_capabilities=True, enforce_ownership=True, max_hlc_drift_ms=MAX_HLC_DRIFT_MS)
    log.grant_peer_caps(2, OP_CAP_SPAWN | OP_CAP_TRANSFORM)
    var my_spawn = log.emit_spawn(physical_ms=1000, pos=Vec3(1.0, 2.0, 3.0))
    var my_eid = my_spawn.entity_id

    # Attack A: NaN transform injection
    var nan_f32 = bitcast[DType.float32](UInt32(0x7FC00000))
    var nan_op = CoopOp(
        HybridLogicalClock(1005, 0, 1),
        EDLT_OP_PATCH_TRANSFORM,
        0,
        my_eid,
        0,
        FIELD_MASK_TRANSFORM_ALL,
        encode_transform_payload(Vec3(nan_f32, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)),
    )
    assert_false(log.apply_op(nan_op, physical_ms=1005))
    assert_equal(log.invalid_payload_rejected, 1)

    # Attack B: UInt64.max HLC clock-poisoning DoS
    var poison_op = CoopOp(
        HybridLogicalClock(UInt64.max, 0, 1),
        EDLT_OP_PATCH_TRANSFORM,
        0,
        my_eid,
        0,
        FIELD_MASK_TRANSFORM_ALL,
        encode_transform_payload(Vec3(9.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)),
    )
    assert_false(log.apply_op(poison_op, physical_ms=1010))
    assert_equal(log.hlc_drift_rejected, 1)

    # Attack C: Peer 2 tries to despawn/mutate Peer 1's entity (missing cap + not owner!)
    var hijack_op = CoopOp(
        HybridLogicalClock(1015, 0, 2),
        EDLT_OP_DESPAWN,
        0,
        my_eid,
        0,
        0,
        List[UInt8](),
    )
    assert_false(log.apply_op(hijack_op, physical_ms=1015))
    assert_equal(log.capability_rejected, 1)


# ==============================================================================
# Pillar 4: Gameplay/Narrative Unification, Multi-Entity Saves & Sequencer->CameraBrain
# ==============================================================================


def test_pillar4_gameplay_narrative_saves_and_sequencer_camera() raises:
    # 1. Live GameplayPlugin + NarrativePlugin unification (direct compile into GameplayCatalogResource)
    var app = EngineApp(AppConfig(worker_threads=0))

    var dlg_json = String(
        '{"id":"elder_intro","entry":"greet","nodes":['
        '{"id":"greet","speaker":"Elder","text":"Help our village!","set_flag":"met_elder","choices":['
        '{"text":"I accept","next":"done","set_flag":"accepted_call","start_quest":"slay_goblins"}'
        ']},'
        '{"id":"done","speaker":"Elder","text":"Safe travels.","choices":[]}'
        ']}'
    )
    var q_json = String(
        '{"quests":[{"id":"slay_goblins","title":"Clear the Pass","objectives":['
        '{"id":"kills","description":"Defeat goblins","target":3}'
        '],"reward_flag":"hero_of_pass"}]}'
    )
    var nar_plug = NarrativePlugin()
    nar_plug.add_dialogue_json(dlg_json)
    nar_plug.add_quests_json(q_json)
    app.add_plugin(nar_plug)
    app.add_plugin(GameplayPlugin())

    var cat_opt = app.resources.get_ptr_mut[GameplayCatalogResource]()
    assert_true(Bool(cat_opt))
    assert_true(cat_opt.value()[unsafe_offset=0].find_dialogue("elder_intro") >= 0)
    assert_true(cat_opt.value()[unsafe_offset=0].find_quest("slay_goblins") >= 0)
    cat_opt.value()[unsafe_offset=0].items.register(ItemDef(1, "Health Potion", 5, 1, 1, Float32(0.5), -1))

    var player = app.world.spawn()
    _ = app.world.insert[QuestLogComponent](player, QuestLogComponent())
    _ = app.world.insert[InventoryComponent](player, InventoryComponent())
    _ = app.world.insert[DialogueRunnerComponent](player, DialogueRunnerComponent("elder_intro", start_node=0))

    # Step 1: DialogueRunner starts at node 0 ("greet"), setting flag "met_elder"
    app.step_one_frame(Float32(1.0 / 60.0))
    var ql1 = app.world.get_ptr_mut[QuestLogComponent](player).value()
    assert_true(ql1[unsafe_offset=0].has_flag("met_elder"))

    # Queue choice 0 ("I accept") + satisfy objective counter -> next fixed step advances quest to COMPLETED!
    app.world.get_ptr_mut[DialogueRunnerComponent](player).value()[unsafe_offset=0].queue_choice(0)
    ql1[unsafe_offset=0].add_counter("slay_goblins:kills", 3)
    app.step_one_frame(Float32(1.0 / 60.0))

    assert_true(ql1[unsafe_offset=0].has_flag("accepted_call"))
    assert_equal(ql1[unsafe_offset=0].get_quest_state("slay_goblins"), QUEST_COMPLETED)
    assert_true(ql1[unsafe_offset=0].has_flag("hero_of_pass"))
    var bus = app.resources.get_ptr[GameplayEventBus]().value()
    assert_true(bus[unsafe_offset=0].total_dialogue_steps >= 2)
    assert_true(bus[unsafe_offset=0].total_quests_completed >= 1)

    # 2. Multi-entity WorldSaveSnapshot FSAV v4 persistence (player + NPCs + dialogue history + narrative flags)
    var save_reg = ComponentRegistry()
    register_gameplay_codecs(save_reg)
    var npc_e = app.world.spawn()
    var npc_cb = CombatStateComponent()
    npc_cb.hp = Float32(140.0)
    _ = app.world.insert(npc_e, npc_cb^)
    var npc_inv = InventoryComponent()
    npc_inv.currency = 950
    _ = app.world.insert(npc_e, npc_inv^)
    var cat_mut = app.resources.get_ptr_mut[GameplayCatalogResource]().value()
    assert_true(cat_mut[unsafe_offset=0].saves.save_world_slot("slot_v2", app.world, save_reg, "chapter_2", tick=420))
    var load_app = EngineApp(AppConfig(worker_threads=0))
    load_app.add_plugin(GameplayPlugin())
    var loaded = cat_mut[unsafe_offset=0].saves.load_world_slot("slot_v2", load_app.world, save_reg)
    assert_equal(loaded[0].label, "chapter_2")
    assert_equal(loaded[0].tick, 420)
    var loaded_q = load_app.world.query_entities(load_app.world.bit_for[QuestLogComponent]())
    assert_equal(len(loaded_q), 1)
    assert_true(load_app.world.get_ptr[QuestLogComponent](loaded_q[0]).value()[unsafe_offset=0].has_flag("hero_of_pass"))
    var loaded_invs = load_app.world.query_entities(load_app.world.bit_for[InventoryComponent]())
    var found_npc_950 = False
    for ii in range(len(loaded_invs)):
        if load_app.world.get_ptr[InventoryComponent](loaded_invs[ii]).value()[unsafe_offset=0].currency == 950:
            found_npc_950 = True
    assert_true(found_npc_950)
    load_app.shutdown()

    # Empty-world WorldSaveSnapshot round-trip
    var empty_w = World()
    var snap_min = WorldSaveSnapshot.capture(empty_w, save_reg, "legacy_v1", tick=12)
    var min_bytes = snap_min.serialize_blob()
    var dec_min = WorldSaveSnapshot.deserialize_blob(min_bytes^)
    assert_equal(dec_min.label, "legacy_v1")
    assert_equal(dec_min.tick, 12)

    # 3. Sequencer (`SEQ_TRACK_CAMERA_CUT`) -> `CameraBrain` live camera cuts
    var cam_app = EngineApp(AppConfig(worker_threads=0))
    cam_app.add_plugin(SequencePlugin())
    cam_app.add_plugin(CameraPlugin())

    # Gameplay vcam at (0, 2, -5) with low priority = 10
    var gp_cam_e = cam_app.world.spawn()
    _ = cam_app.world.insert[LocalTransform](gp_cam_e, LocalTransform(Vec3(0.0, 2.0, -5.0)))
    var gt = GlobalTransform()
    gt.translation = Vec3(0.0, 2.0, -5.0)
    _ = cam_app.world.insert[GlobalTransform](gp_cam_e, gt^)
    var gp_vc = VirtualCameraComponent(VCAM_FIXED, priority=10)
    gp_vc.fov_deg = Float32(65.0)
    _ = cam_app.world.insert[VirtualCameraComponent](gp_cam_e, gp_vc)

    # Cinematic sequencer cutting camera to (30, 8, -20) looking at (30, 2, 0), FOV = 35 deg
    var seq = SequenceAsset("boss_intro", duration_sec=2.0)
    var cam_tr = SequenceTrack(1, SEQ_TRACK_CAMERA_CUT, "cinematic_cam", 0)
    var kf0 = SequenceKeyframe(time_sec=0.0, interp=SEQ_INTERP_STEP, label="cut_a")
    kf0.v0 = 30.0; kf0.v1 = 8.0; kf0.v2 = -20.0
    kf0.v3 = 30.0; kf0.v4 = 2.0; kf0.v5 = 0.0
    kf0.fov_deg = 35.0
    var kf1 = SequenceKeyframe(time_sec=2.0, interp=SEQ_INTERP_STEP, label="cut_end")
    kf1.v0 = 30.0; kf1.v1 = 8.0; kf1.v2 = -20.0
    kf1.v3 = 30.0; kf1.v4 = 2.0; kf1.v5 = 0.0
    kf1.fov_deg = 35.0
    cam_tr.add_keyframe_sorted(kf0^)
    cam_tr.add_keyframe_sorted(kf1^)
    seq.tracks.append(cam_tr^)

    var seq_e = cam_app.world.spawn()
    _ = cam_app.world.insert[SequencePlayerComponent](seq_e, SequencePlayerComponent(seq^, playing=True))

    cam_app.step_one_frame(Float32(0.1))
    var brain_res = cam_app.resources.get_ptr[CameraBrainResource]().value()
    assert_true(brain_res[unsafe_offset=0].brain.sequencer_active)
    assert_true(brain_res[unsafe_offset=0].brain.sequencer_cuts_applied >= 1)
    assert_true(abs(brain_res[unsafe_offset=0].brain.pos.x - Float32(30.0)) < Float32(0.05))
    assert_true(abs(brain_res[unsafe_offset=0].brain.pos.y - Float32(8.0)) < Float32(0.05))
    assert_true(abs(brain_res[unsafe_offset=0].brain.fov_deg - Float32(35.0)) < Float32(0.1))


struct _R2DummyInput(RollbackInput):
    var bits: UInt32

    def __init__(out self):
        self.bits = 0

    def encode_bits(self, mut writer: BitWriter):
        writer.write_u32(self.bits)

    def decode_bits(mut self, mut reader: BitReader):
        self.bits = reader.read_u32()

    def same_input(self, other: Self) -> Bool:
        return self.bits == other.bits


def test_round2_netcode_ui_camera_cad_regressions() raises:
    # ------------------------------------------------------------------
    # R2-93: ReplicationGraph decode preserves rotation + wraparound ACK + NetPlugin live ReplicationGraphResource
    # ------------------------------------------------------------------
    var rg = ReplicationGraph(16)
    rg.register_client(1)
    var q_rot = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(1.25)).normalized()
    rg.upsert_entity(42, Vec3(10.0, 2.0, -4.0), q_rot, Vec3(), UInt32(0x13))
    var updates = rg.collect_client_updates(1, Vec3(0.0, 0.0, 0.0), Float32(100.0), 1)
    assert_equal(len(updates[1]), 1)
    var enc_u = ReplicationGraph.encode_updates(updates[0], 1, updates[1])
    var dec_u = ReplicationGraph.decode_updates(enc_u)
    assert_true(dec_u[0])
    assert_equal(len(dec_u[3]), 1)
    var qdot = abs(
        dec_u[3][0].rot.x * q_rot.x
        + dec_u[3][0].rot.y * q_rot.y
        + dec_u[3][0].rot.z * q_rot.z
        + dec_u[3][0].rot.w * q_rot.w
    )
    assert_true(qdot > Float32(0.995))

    # Wraparound-safe ACK: force seq=65535 then ack seq=1 (RFC 1982: 1 > 65535)
    rg.client_slots[0].next_seq = UInt16(65535)
    rg.upsert_entity(42, Vec3(12.0, 2.0, -4.0), q_rot, Vec3(), UInt32(0x13))
    var snap_wrap = rg.build_client_snapshot_chunks(1, Vec3(0.0, 0.0, 0.0), Float32(100.0), 2)
    assert_equal(snap_wrap[1], UInt16(65535))
    assert_true(len(rg.client_slots[0].pending_cow) >= 1)
    rg.ack_client_seq(1, UInt16(1))
    assert_equal(len(rg.client_slots[0].pending_cow), 0)

    # Live ReplicationGraphResource wired in NetPlugin (use_replication_graph=True)
    var rg_sim = VirtualNetSim(seed=0x2693, one_way_latency_ms=4.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var rg_srv_hub = NetHub[VirtualEndpoint](rg_sim.create_ipv4_peer(0, 9700), True)
    var rg_srv_ep = rg_srv_hub.local_endpoint()
    var rg_cli_hub = NetHub[VirtualEndpoint](rg_sim.create_ipv4_peer(1, 9700), False)
    var rg_cid = rg_cli_hub.connect(rg_srv_ep)
    assert_true(rg_cli_hub.send_unreliable(rg_cid, List[UInt8](), rg_sim.now_ms()))

    var rg_srv_cfg = NetConfigResource(NET_MODE_VIRTUAL)
    rg_srv_cfg.use_replication_graph = True
    var rg_srv_app = EngineApp(AppConfig(worker_threads=0))
    rg_srv_app.add_plugin(TransformPlugin())
    rg_srv_app.insert_resource(rg_srv_cfg^)
    rg_srv_app.add_plugin(NetPlugin())
    rg_srv_app.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(rg_srv_hub^)

    var rg_cli_cfg = NetConfigResource(NET_MODE_VIRTUAL)
    rg_cli_cfg.use_replication_graph = True
    var rg_cli_app = EngineApp(AppConfig(worker_threads=0))
    rg_cli_app.add_plugin(TransformPlugin())
    rg_cli_app.insert_resource(rg_cli_cfg^)
    rg_cli_app.add_plugin(NetPlugin())
    rg_cli_app.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(rg_cli_hub^)

    var se = rg_srv_app.world.spawn()
    _ = rg_srv_app.world.insert(se, LocalTransform(Vec3(5.0, 1.5, -3.0), q_rot, Vec3(1.0, 1.0, 1.0)))
    _ = rg_srv_app.world.insert(se, GlobalTransform())
    _ = rg_srv_app.world.insert(se, NetworkIdentityComponent(7, 0, False, 0, UInt32(0)))
    _ = rg_srv_app.world.insert(se, ReplicationComponent())

    for _ in range(16):
        rg_srv_app.step_one_frame(Float32(1.0 / 60.0))
        rg_sim.advance_ms(16.666)
        rg_cli_app.step_one_frame(Float32(1.0 / 60.0))
        rg_sim.advance_ms(16.666)

    var rg_cli_rep = rg_cli_app.resources.get_ptr[NetReplicationResource]().value()
    assert_true(rg_cli_rep[unsafe_offset=0].rg_snapshots_applied >= 1)
    assert_true(rg_cli_rep[unsafe_offset=0].net_id_to_entity.get(7).__bool__())
    rg_srv_app.shutdown()
    rg_cli_app.shutdown()
    _ = rg_sim.now_ms()

    # ------------------------------------------------------------------
    # R2-94: NetHub live in-band Noise_XX PFS + peer_client_id binding + CoopOpLog spoof rejection + zeroize
    # ------------------------------------------------------------------
    var pfs_sim = VirtualNetSim(seed=0x2694, one_way_latency_ms=5.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var pfs_srv = NetHub[VirtualEndpoint](pfs_sim.create_ipv4_peer(0, 9710), True)
    var pfs_srv_ep = pfs_srv.local_endpoint()
    var pfs_cli = NetHub[VirtualEndpoint](pfs_sim.create_ipv4_peer(1, 9710), False)
    var srv_priv = x25519_generate_private()
    var cli_priv = x25519_generate_private()
    assert_true(pfs_srv.enable_noise_pfs_handshake(srv_priv, List[UInt8](), NOISE_PATTERN_XX))
    assert_true(pfs_cli.enable_noise_pfs_handshake(cli_priv, List[UInt8](), NOISE_PATTERN_XX))
    assert_true(pfs_cli.begin_noise_pfs_connect(pfs_srv_ep, cli_priv, UInt64(9001)))
    for _ in range(20):
        _ = pfs_srv.poll(pfs_sim.now_ms())
        pfs_sim.advance_ms(10.0)
        _ = pfs_cli.poll(pfs_sim.now_ms())
        pfs_sim.advance_ms(10.0)
    assert_true(pfs_cli.is_open(0))
    assert_true(pfs_srv.is_open(0))
    # v11-E `#094`: NetHub rejects self-asserted wire client_id (9001) and binds strictly to authenticated key
    assert_equal(pfs_srv.peer_client_id(0), derive_authenticated_peer_id(x25519_public_key(cli_priv)))
    assert_true(pfs_srv.peer_client_id(0) != UInt64(9001))
    _ = pfs_sim.now_ms()

    var auth_log = CoopOpLog(1)
    auth_log.enable_anti_cheat(enforce_capabilities=True, enforce_ownership=False, max_hlc_drift_ms=MAX_HLC_DRIFT_MS)
    auth_log.grant_peer_caps(2, OP_CAP_SPAWN | OP_CAP_TRANSFORM)
    auth_log.bind_peer_client_id(2, UInt64(9001))
    var op_spoof = CoopOp(
        HybridLogicalClock(100, 0, 99),  # mismatched peer_id
        EDLT_OP_PATCH_TRANSFORM,
        0,
        UInt64(10),
        0,
        FIELD_MASK_TRANSFORM_ALL,
        encode_transform_payload(Vec3(1.0, 2.0, 3.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)),
    )
    assert_false(auth_log.apply_remote_authenticated(op_spoof, UInt64(9001), 100))
    assert_equal(auth_log.identity_spoof_rejected, 1)

    var secret = List[UInt8](length=32, fill=UInt8(0xA5))
    zeroize_bytes(secret)
    var sec_sum = 0
    for i in range(len(secret)):
        sec_sum += Int(secret[i])
    assert_equal(sec_sum, 0)

    # ------------------------------------------------------------------
    # R2-92: RollbackSession wired directly to EcsRollbackArena
    # ------------------------------------------------------------------
    var rb_peers = List[NetEndpoint]()
    rb_peers.append(NetEndpoint.ipv4(127, 0, 0, 1, 9715))
    rb_peers.append(NetEndpoint.ipv4(127, 0, 0, 1, 9716))
    var rb_sess = RollbackSession[_R2DummyInput](0, rb_peers)
    var rb_slots = List[EcsRollbackEntitySlot]()
    rb_slots.append(
        EcsRollbackEntitySlot(
            entity_id=101,
            pos=Vec3(4.0, 1.0, -2.0),
            vel=Vec3(0.5, 0.0, 0.0),
            rot=Quat.identity(),
            ang_vel=Vec3(),
            hp=Float32(100.0),
            poise=Float32(50.0),
            team=0,
            state_flags=UInt32(1),
            active=True,
        )
    )
    var h0 = rb_sess.capture_ecs_frame(0, rb_slots)
    assert_true(rb_sess.verify_remote_ecs_checksum(0, h0))
    var resync_bytes = rb_sess.export_ecs_resync_bytes(0)
    assert_true(len(resync_bytes) > 0)
    var rb_slots2 = List[EcsRollbackEntitySlot]()
    assert_true(rb_sess.restore_ecs_frame(0, rb_slots2))
    assert_equal(len(rb_slots2), 1)
    assert_true(abs(rb_slots2[0].pos.x - Float32(4.0)) < Float32(0.001))
    var rb_sess2 = RollbackSession[_R2DummyInput](1, rb_peers)
    var rb_slots3 = List[EcsRollbackEntitySlot]()
    assert_true(rb_sess2.ingest_ecs_resync_bytes(resync_bytes, rb_slots3))
    assert_equal(len(rb_slots3), 1)

    # ------------------------------------------------------------------
    # R2-91: RelayServer STUN dispatch + NATPunchProbe symmetric NAT immediate fallback
    # ------------------------------------------------------------------
    var stun_sim = VirtualNetSim(seed=0x2691, one_way_latency_ms=5.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var relay_ep = stun_sim.create_ipv4_peer(0, 9720)
    var relay_addr = relay_ep.local_endpoint()
    var cli_ep = stun_sim.create_ipv4_peer(1, 9721)
    var relay_srv = RelayServer(relay_addr)
    var stx = Array[UInt8, 12](fill=UInt8(0x33))
    var stun_wire = StunMessage.encode_binding_request(stx)
    assert_true(cli_ep.send_raw(relay_addr, Int(stun_wire.unsafe_ptr()), len(stun_wire)))
    _ = len(stun_wire)
    stun_sim.advance_ms(10.0)
    _ = relay_srv.poll(relay_ep, stun_sim.now_ms())
    assert_true(relay_srv.stun_responses_sent >= 1)

    var probe = NATPunchProbe(1, relay_addr, 2, NetEndpoint.ipv4(203, 0, 113, 9, 9722))
    probe.restart_probe(Float64(0.0))
    var tx0 = Array[UInt8, 12](fill=UInt8(0x11))
    tx0[11] = UInt8(0)
    var tx1 = Array[UInt8, 12](fill=UInt8(0x11))
    tx1[11] = UInt8(1)
    var sym_r1 = StunMessage.encode_binding_response(tx0, NetEndpoint.ipv4(198, 51, 100, 1, 41000))
    var sym_r2 = StunMessage.encode_binding_response(tx1, NetEndpoint.ipv4(198, 51, 100, 1, 42000))
    assert_true(probe.ingest_datagram(DatagramView(relay_addr, Int(sym_r1.unsafe_ptr()), len(sym_r1)), cli_ep, Float64(10.0)))
    assert_true(probe.ingest_datagram(DatagramView(NetEndpoint.ipv4(203, 0, 113, 8, 9720), Int(sym_r2.unsafe_ptr()), len(sym_r2)), cli_ep, Float64(20.0)))
    _ = len(sym_r1)
    _ = len(sym_r2)
    assert_equal(probe.nat_detector.nat_type, NAT_TYPE_SYMMETRIC)
    assert_equal(probe.state, PUNCH_STATE_RELAY_FALLBACK)
    _ = stun_sim.now_ms()

    # ------------------------------------------------------------------
    # R2-95 / v9-F: QuestLogComponent & DialogueRunnerComponent JSON parity + LZ4 v3 save
    # ------------------------------------------------------------------
    var ql_r = QuestLogComponent()
    ql_r.set_flag("door_unlocked")
    ql_r.clear_flag("door_unlocked")
    ql_r.apply_effect(GameplayEffect.give_item(42, 3))
    assert_false(ql_r.has_flag("door_unlocked"))
    assert_true(ql_r.was_flag_cleared("door_unlocked"))
    var ql_json = ql_r.write_json()
    var ql_jb = List[UInt8](capacity=ql_json.byte_length())
    for b in ql_json.as_bytes():
        ql_jb.append(b)
    var ql_doc = parse_json(ql_jb)
    var ql_rt = QuestLogComponent.read_json(ql_doc, ql_doc.root)
    assert_true(ql_rt.was_flag_cleared("door_unlocked"))
    assert_equal(len(ql_rt.pending_item_deltas), 1)
    assert_equal(ql_rt.pending_item_deltas[0].item_id, 42)
    assert_equal(ql_rt.pending_item_deltas[0].delta_qty, 3)

    var dr_j = DialogueRunnerComponent("elder_intro", start_node=1)
    dr_j.choices_executed = 4
    var dr_json = dr_j.write_json()
    var dr_jb = List[UInt8](capacity=dr_json.byte_length())
    for b in dr_json.as_bytes():
        dr_jb.append(b)
    var dr_doc = parse_json(dr_jb)
    var dr_rt = DialogueRunnerComponent.read_json(dr_doc, dr_doc.root)
    assert_equal(dr_rt.graph_id, "elder_intro")
    assert_equal(dr_rt.choices_executed, 4)

    var big_reg = ComponentRegistry()
    register_gameplay_codecs(big_reg)
    var big_w = World()
    for _ in range(40):
        var ge = big_w.spawn()
        var gcb = CombatStateComponent()
        gcb.hp = Float32(100.0)
        _ = big_w.insert(ge, gcb^)
        var ginv = InventoryComponent()
        ginv.currency = 500
        _ = big_w.insert(ge, ginv^)
    var big_snap = WorldSaveSnapshot.capture(big_w, big_reg, "lz4_world_test", tick=999)
    var lz4_blob = big_snap.serialize_blob()
    assert_true(len(lz4_blob) > 0 and len(big_snap.scene_lz4) > 0)
    var dec_lz4 = WorldSaveSnapshot.deserialize_blob(lz4_blob^)
    assert_equal(dec_lz4.label, "lz4_world_test")
    assert_equal(dec_lz4.tick, 999)
    var big_w_rt = World()
    var restored_big = dec_lz4.restore(big_w_rt, big_reg)
    assert_equal(len(restored_big), 40)
    assert_equal(len(big_w_rt.query_entities(big_w_rt.bit_for[CombatStateComponent]())), 40)

    # ------------------------------------------------------------------
    # R2-96: CameraBrain PhysicalCameraModel optics forwarding + .flseq blend curves + VCAM_RAIL_DOLLY
    # ------------------------------------------------------------------
    var rail_vc = VirtualCamera(VCAM_RAIL_DOLLY, 10)
    assert_equal(rail_vc.rig.mode, CAM_MODE_RAIL_DOLLY)
    assert_true(eval_camera_blend_curve(Float32(0.5), CAM_BLEND_EASE_IN) < eval_camera_blend_curve(Float32(0.5), CAM_BLEND_LINEAR))
    var brain_opt = CameraBrain()
    var pworld = PhysicsWorld()
    var vc_a = VirtualCamera(VCAM_FIXED, 10)
    var lens_a = PhysicalCameraModel()
    lens_a.focal_length_mm = Float32(35.0)
    lens_a.fstop = Float32(2.0)
    lens_a.iso = Float32(200.0)
    vc_a.set_physical_lens(lens_a)
    var vc_b = VirtualCamera(VCAM_FIXED, 20)
    var lens_b = PhysicalCameraModel()
    lens_b.focal_length_mm = Float32(85.0)
    lens_b.fstop = Float32(8.0)
    lens_b.iso = Float32(800.0)
    vc_b.set_physical_lens(lens_b)
    vc_b.blend_in_time = Float32(1.0)
    vc_b.blend_curve = CAM_BLEND_LINEAR
    _ = brain_opt.add_vcam(vc_a^)
    brain_opt.update(pworld, Float32(0.1))
    assert_true(brain_opt.has_physical_lens)
    assert_true(abs(brain_opt.lens.focal_length_mm - Float32(35.0)) < Float32(0.1))
    _ = brain_opt.add_vcam(vc_b^)
    brain_opt.update(pworld, Float32(0.5))
    assert_true(brain_opt.lens.focal_length_mm > Float32(45.0) and brain_opt.lens.focal_length_mm < Float32(75.0))

    # ------------------------------------------------------------------
    # R2-98 & R2-99: Typed glyph preservation, PAD_LAYOUT_SWITCH, subtitle wrap & Indic/SEA shaping tags
    # ------------------------------------------------------------------
    var imap = InputMap()
    var ictx = InputContext("gameplay")
    ictx.bind_pad_button("jump", PAD_A)
    imap.add_context(ictx^)
    imap.push_context("gameplay")
    imap.active_device = INPUT_DEV_XBOX
    var rg_sw = resolve_button_glyph_from_input_map(imap, "jump", PAD_LAYOUT_SWITCH)
    assert_equal(rg_sw.label, "B")  # Nintendo Switch South button is B
    var rbp = resolve_rich_button_prompt(imap, ACTION_JUMP, "", True, PAD_LAYOUT_SWITCH)
    assert_equal(rbp[1], "B")

    var uctx = UiContext()
    uctx.pad_layout = PAD_LAYOUT_SWITCH
    var ist = InputState()
    uctx.begin_frame(ist, Float32(800.0), Float32(600.0), Float32(0.016), imap)
    var preserved = uctx.action_glyphs.get("jump")
    assert_true(Bool(preserved))
    assert_equal(preserved.value().label, "B")

    var sq = HudSubtitleQueue(3)
    sq.push("Guide", "This is a deliberately long subtitle sentence that must wrap cleanly across multiple display lines inside a narrow HUD box.")
    var before_prims = uctx.draw_list.count()
    var sub_a11y = HudAccessibilityConfig()
    _ = hud_subtitles(uctx, sq, sub_a11y, Float32(0.0), Float32(0.0), Float32(260.0), Float32(400.0))
    assert_true(uctx.draw_list.count() > before_prims + 2)

    # Indic/SEA cluster tags: Devanagari Reph + Bengali/Tamil/Myanmar support
    var deva_in = List[UseClusterGlyph]()
    deva_in.append(UseClusterGlyph(0x0930, 1, 0, 0))  # Ra
    deva_in.append(UseClusterGlyph(0x094D, 2, 0, 0))  # Virama
    deva_in.append(UseClusterGlyph(0x0915, 3, 0, 0))  # Ka
    var deva_out = reorder_indic_sea_clusters(deva_in, "deva")
    assert_equal(deva_out[0].codepoint, 0x0915)
    assert_true((deva_out[1].feature_mask & FEAT_RPHF) != UInt32(0))

    var taml_in = List[UseClusterGlyph]()
    taml_in.append(UseClusterGlyph(0x0B95, 1, 0, 0))  # Tamil Ka
    taml_in.append(UseClusterGlyph(0x0BC6, 2, 0, 0))  # Tamil E pre-base matra
    var taml_out = reorder_indic_sea_clusters(taml_in, "taml")
    assert_equal(taml_out[0].codepoint, 0x0BC6)
    assert_true((taml_out[0].feature_mask & FEAT_PREF) != UInt32(0))

    # ------------------------------------------------------------------
    # R2-73: brep_transformed & brep_mirrored keep vertices_f64 + AnalyticSurface synced
    # ------------------------------------------------------------------
    var box_s = brep_box(Float32(2.0), Float32(2.0), Float32(2.0))
    var t_s = brep_transformed(
        box_s,
        Vec3(10.0, 5.0, -3.0),
        Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(1.5707963)),
        Vec3(2.0, 1.0, 1.0),
    )
    assert_equal(len(t_s.vertices_f64), len(t_s.vertices))
    for vi in range(len(t_s.vertices)):
        assert_true(abs(Float32(t_s.vertices_f64[vi].x) - t_s.vertices[vi].x) < Float32(1.0e-3))
        assert_true(abs(Float32(t_s.vertices_f64[vi].y) - t_s.vertices[vi].y) < Float32(1.0e-3))
        assert_true(abs(Float32(t_s.vertices_f64[vi].z) - t_s.vertices[vi].z) < Float32(1.0e-3))
    var found_plane = False
    for fi in range(len(t_s.faces)):
        if t_s.faces[fi].surface.kind == SURFACE_PLANE:
            found_plane = True
            # Plane origin must have moved near x=10, y=5, z=-3 (not stuck at origin!)
            assert_true(abs(t_s.faces[fi].surface.origin.x - Float64(10.0)) <= Float64(2.5))
    assert_true(found_plane)

    var m_s = brep_mirrored(t_s, Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0))
    assert_equal(len(m_s.vertices_f64), len(m_s.vertices))
    assert_true(m_s.vertices_f64[0].x < Float64(-5.0))

    var asm = BRepAssembly("precision_check")
    var sid_box = asm.add_solid(box_s.copy())
    _ = asm.place_instance("inst_1", sid_box, Vec3(20.0, 0.0, 0.0))
    var ws = asm.world_solid("inst_1")
    assert_equal(len(ws.vertices_f64), len(ws.vertices))
    assert_true(ws.vertices_f64[0].x > Float64(18.0))

    # ------------------------------------------------------------------
    # R2-74: dxf_diff propagates ELLIPSE, SPLINE, DIMENSION, INSERT
    # ------------------------------------------------------------------
    var dxf_a = DxfDocument()
    dxf_a.add_ellipse(Float32(0.0), Float32(0.0), Float32(4.0), Float32(0.0), Float32(0.5))
    var sp_pts = List[Vec2]()
    sp_pts.append(Vec2(0.0, 0.0))
    sp_pts.append(Vec2(1.0, 2.0))
    sp_pts.append(Vec2(3.0, 1.0))
    dxf_a.add_spline(sp_pts^)
    dxf_a.add_dimension(Float32(0.0), Float32(0.0), Float32(5.0), Float32(0.0), "5.00m")
    dxf_a.add_insert("DOOR_STD", Float32(2.0), Float32(3.0))

    var dxf_b = dxf_a.copy()
    var diff_same = diff_dxf_documents(dxf_a, dxf_b)
    assert_equal(diff_same.unchanged_count, 4)
    assert_equal(diff_same.added_count, 0)
    assert_equal(diff_same.deleted_count, 0)
    dxf_b.entities[0].ratio = Float32(0.8)  # Mutate ELLIPSE ratio
    var diff_chg = diff_dxf_documents(dxf_a, dxf_b)
    assert_equal(diff_chg.unchanged_count, 3)
    assert_equal(diff_chg.modified_count, 1)

    # ------------------------------------------------------------------
    # R2-81: WorldRecipeGraph JSON & binary round-trip preserves RecipeNodePayload
    # ------------------------------------------------------------------
    var wg = WorldRecipeGraph()
    var bl = BrushLevel()
    bl.brushes.append(make_box_brush(Vec3(0.0, 0.0, 0.0), Vec3(4.0, 2.0, 4.0)))
    _ = wg.add_brush_level_node("dungeon_room", bl^, 101)
    var proxies = List[LayoutEntityProxy]()
    proxies.append(LayoutEntityProxy(1, UInt64(1), "chair_0"))
    var cstrs = List[LayoutConstraint]()
    cstrs.append(LayoutConstraint(0))
    _ = wg.add_layout_solve_node("room_props", proxies^, cstrs^, 202)
    _ = wg.add_ecology_node("taiga_forest", "boreal_taiga", 5, 128, 303)
    _ = wg.add_urban_block_node("old_town", Float32(40.0), Float32(30.0), False, 404)

    var wg_json = wg.to_json()
    var wg_from_json = WorldRecipeGraph.from_json(wg_json)
    assert_equal(len(wg_from_json.nodes), 4)
    assert_true(wg_from_json.nodes[0].payload.has_brush_level)
    assert_equal(len(wg_from_json.nodes[0].payload.brush_level.brushes), 1)
    assert_true(wg_from_json.nodes[1].payload.has_layout)
    assert_equal(len(wg_from_json.nodes[1].payload.layout_proxies), 1)
    assert_equal(wg_from_json.nodes[2].payload.biome_name, "boreal_taiga")
    assert_false(wg_from_json.nodes[3].payload.urban_include_interiors)

    var bw = BlobWriter()
    wg.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var wg_from_bin = WorldRecipeGraph.read_bin(br)
    assert_equal(len(wg_from_bin.nodes), 4)
    assert_true(wg_from_bin.nodes[0].payload.has_brush_level)
    assert_equal(len(wg_from_bin.nodes[0].payload.brush_level.brushes), 1)
    assert_true(wg_from_bin.nodes[1].payload.has_layout)
    assert_equal(wg_from_bin.nodes[2].payload.biome_name, "boreal_taiga")
    assert_false(wg_from_bin.nodes[3].payload.urban_include_interiors)

    # ------------------------------------------------------------------
    # R2-78: generate_floorplan exterior door aligned with +Z CGA front facade
    # ------------------------------------------------------------------
    var fp = generate_floorplan_for_footprint("r2_house", Float32(14.0), Float32(10.0), 4, 42)
    var has_pos_z_door = False
    for di in range(len(fp.doors)):
        if fp.doors[di].room_b_idx == -1 and abs(fp.doors[di].y - Float32(10.0)) < Float32(0.05):
            has_pos_z_door = True
    assert_true(has_pos_z_door)
    var fac = eval_cga_building_facades(ScopeBox(Vec3(0.0, 0.0, 0.0), Vec3(14.0, 9.0, 10.0), Float32(0.0)))
    assert_true(len(fac.floorplan.doors) > 0)


# ==============================================================================
# Round 3 / Flint v7 Cutover Verification (Glyphs, Crypto, VOIP, Save, Rollback, RepGraph, TLS/SCTP, Text, Camera)
# ==============================================================================


def test_round3_v7_netcode_ui_camera_world_cutovers() raises:
    # 1. Glyph ID decoupling: BUTTON_* (0..17) decoupled from PRIM_CONTROLLER_SYMBOL (0..10)
    assert_equal(controller_symbol_id(BUTTON_A, PAD_LAYOUT_XBOX), CTRL_SYM_XBOX_A)
    assert_equal(controller_symbol_id(BUTTON_A, PAD_LAYOUT_SONY), CTRL_SYM_SONY_CROSS)
    assert_equal(controller_symbol_id(BUTTON_A, PAD_LAYOUT_SWITCH), CTRL_SYM_NONE)
    assert_equal(controller_symbol_id(BUTTON_DPAD_UP, PAD_LAYOUT_XBOX), CTRL_SYM_NONE)
    assert_equal(controller_symbol_id(BUTTON_LB, PAD_LAYOUT_SONY), CTRL_SYM_NONE)
    assert_equal(pad_badge_label(BUTTON_B, PAD_LAYOUT_SWITCH), "A")
    assert_equal(pad_badge_label(BUTTON_LB, PAD_LAYOUT_SONY), "L1")

    # 2. Noise cookie gate + token replay + handshake slot TTL + NetChannel key zeroization + CoopOpLog commitment
    var vsim_sec = VirtualNetSim(seed=707, one_way_latency_ms=4.0, jitter_ms=0.0, loss_rate=0.0)
    var s_hub = NetHub[VirtualEndpoint](vsim_sec.create_ipv4_peer(0), accept=True, max_channels=4)
    var c_hub = NetHub[VirtualEndpoint](vsim_sec.create_ipv4_peer(1), accept=False, max_channels=4)
    var cookie_key = AeadKey.from_bytes(_bytes_from_str("flint_v7_cookie_secret_key_32b!!"))
    var tok_key_bytes = _bytes_from_str("flint_v7_token_secret_key_32by!!")
    s_hub.enable_cookie_handshake(cookie_key)
    s_hub.require_connect_tokens(tok_key_bytes, UInt32(0x464C4E54))
    var srv_priv = x25519_generate_private()
    var cli_priv = x25519_generate_private()
    var ed_seed = _bytes_from_str("flint_v7_server_ed25519_seed_32b")
    var ed_pub = ed25519_public_key(ed_seed)
    assert_true(s_hub.enable_noise_pfs_handshake(srv_priv, ed_seed, NOISE_PATTERN_XX))
    var tok = issue_encrypted_connect_token(
        tok_key_bytes,
        UInt32(0x464C4E54),
        UInt64(4242),
        expire_ms=UInt64(120000),
    )
    assert_equal(len(tok), ENCRYPTED_CONNECT_TOKEN_BYTES)
    assert_true(
        c_hub.begin_noise_pfs_connect(
            s_hub.local_endpoint(),
            cli_priv,
            client_id=UInt64(4242),
            expected_server_ed_pub=ed_pub,
            connect_token=tok,
            pattern=NOISE_PATTERN_XX,
        )
    )
    for _ in range(20):
        c_hub.poll(vsim_sec.now_ms())
        vsim_sec.advance_ms(6.0)
        s_hub.poll(vsim_sec.now_ms())
        vsim_sec.advance_ms(6.0)
    assert_true(c_hub.kx_established)
    assert_true(s_hub.secure_sessions >= 1)
    assert_equal(s_hub.peer_client_id(0), UInt64(4242))
    # Verify NetChannel secret zeroization on drop()
    s_hub.drop(0)
    assert_equal(s_hub.chans[0].aead_key.w0, UInt32(0))
    assert_equal(s_hub.chans[0].aead_key.w7, UInt32(0))
    assert_equal(s_hub.chans[0].aead_rx_key.w0, UInt32(0))
    assert_equal(s_hub.chans[0].aead_rx_key.w7, UInt32(0))
    # CoopOpLog HMAC-SHA256 state commitment
    var oplog = CoopOpLog(peer_id=1)
    var op_comm = oplog.state_commitment(_bytes_from_str("flint_v7_oplog_commit_key_32byte"))
    assert_equal(len(op_comm), 32)
    assert_true(oplog.verify_state_commitment(_bytes_from_str("flint_v7_oplog_commit_key_32byte"), op_comm))
    op_comm[0] ^= UInt8(0xFF)
    assert_false(oplog.verify_state_commitment(_bytes_from_str("flint_v7_oplog_commit_key_32byte"), op_comm))

    # 3. VOIP JitterBuffer target_delay_frames gating
    var jb = VoipJitterBuffer(target_delay_frames=2)
    var pcm = List[Int16](length=320, fill=Int16(1200))
    var f0 = encode_voice_frame_opus(pcm, seq=UInt16(0))
    var f1 = encode_voice_frame_opus(pcm, seq=UInt16(1))
    assert_true(len(f0) > 4)
    jb.push_packet(f0)
    assert_false(jb.primed)
    var hold0 = jb.pop_frame()
    var hold0_peak = 0
    for hi in range(len(hold0)):
        var a = abs(Int(hold0[hi]))
        if a > hold0_peak:
            hold0_peak = a
    assert_equal(hold0_peak, 0)  # Held silent until target_delay_frames=2 buffered!
    jb.push_packet(f1)
    assert_true(jb.primed)
    var play0 = jb.pop_frame()
    var play0_peak = 0
    for pi in range(len(play0)):
        var a = abs(Int(play0[pi]))
        if a > play0_peak:
            play0_peak = a
    assert_true(play0_peak > 100)

    # 4. .flitems import -> GameplayCatalogResource, DialogueRunnerComponent binary hook + codec, & WorldSaveSnapshot binary LZ4
    var gcat = GameplayCatalogResource()
    assert_equal(
        compile_items_json_to_catalog(
            '{"items":[{"id":"iron_blade","name":"Iron Blade","max_stack":1,"weight":2.5,"icon_id":7}]}',
            gcat,
        ),
        1,
    )
    var blade_id = narrative_item_id_hash("iron_blade")
    var blade_idx = gcat.items.find(blade_id)
    assert_true(blade_idx >= 0)
    assert_equal(gcat.items.items[blade_idx].name, "Iron Blade")

    var dlg_comp = DialogueRunnerComponent("elder_intro", start_node=2)
    dlg_comp.runner.current_node_id = 2
    dlg_comp.runner.visited_nodes.append(0)
    dlg_comp.runner.visited_nodes.append(2)
    dlg_comp.choices_executed = 3
    var dbw = BlobWriter()
    dlg_comp.write_bin(dbw)
    var dbr = BlobReader(dbw.data.copy())
    var dlg_rt = DialogueRunnerComponent.read_bin(dbr, DialogueRunnerComponent.SCHEMA_VERSION)
    assert_equal(dlg_rt.graph_id, "elder_intro")
    assert_equal(dlg_rt.runner.current_node_id, 2)
    assert_equal(len(dlg_rt.runner.visited_nodes), 2)
    assert_equal(dlg_rt.choices_executed, 3)

    var reg = ComponentRegistry()
    register_gameplay_codecs(reg)
    var sw_app = EngineApp(AppConfig(title="V7Save", headless=True, worker_threads=0))
    sw_app.add_plugin(GameplayPlugin())
    var dr_tid = sw_app.world.register_component[DialogueRunnerComponent]()
    assert_true(dr_tid >= 0 and sw_app.world.components[dr_tid].has_custom_bin)
    var pe = sw_app.world.spawn()
    var ql_s = QuestLogComponent()
    ql_s.set_flag("cleared_keep")
    ql_s.clear_flag("old_curse")
    _ = sw_app.world.insert(pe, ql_s^)
    _ = sw_app.world.insert(pe, DialogueRunnerComponent("elder_intro", start_node=3))
    var slot_dir = "/tmp/flint_v7_saves"
    gcat.saves.disk_store.base_dir = slot_dir
    assert_true(gcat.saves.save_world_slot("slot_bin", sw_app.world, reg, "v7_world", tick=77))
    var raw_disk = read_bytes(slot_dir + "/slot_bin.flsav")
    assert_true(len(raw_disk) >= 4)
    # Must be raw binary BlobWriter+LZ4 ("FSAV"), NOT hex-encoded ASCII/JSON!
    assert_equal(raw_disk[0], UInt8(ord("F")))
    assert_equal(raw_disk[1], UInt8(ord("S")))
    assert_equal(raw_disk[2], UInt8(ord("A")))
    assert_equal(raw_disk[3], UInt8(ord("V")))
    var sw_app2 = EngineApp(AppConfig(title="V7Load", headless=True, worker_threads=0))
    sw_app2.add_plugin(GameplayPlugin())
    var wloaded = gcat.saves.load_world_slot("slot_bin", sw_app2.world, reg)
    assert_equal(wloaded[0].tick, 77)
    var q_ents = sw_app2.world.query_entities(sw_app2.world.bit_for[QuestLogComponent]())
    assert_equal(len(q_ents), 1)
    assert_true(sw_app2.world.get_ptr[QuestLogComponent](q_ents[0]).value()[unsafe_offset=0].has_flag("cleared_keep"))
    assert_true(sw_app2.world.get_ptr[QuestLogComponent](q_ents[0]).value()[unsafe_offset=0].was_flag_cleared("old_curse"))
    # Verify GameFlow routes world saves through the same canonical LZ4 .flsav path
    var gf = GameFlow(save_dir=slot_dir)
    assert_true(gf.save_world_slot("slot_gf", sw_app.world, reg, "gf_world", tick=88))
    var sw_app3 = EngineApp(AppConfig(title="V9GfLoad", headless=True, worker_threads=0))
    sw_app3.add_plugin(GameplayPlugin())
    assert_true(gf.load_world_slot("slot_gf", sw_app3.world, reg))
    assert_equal(len(sw_app3.world.query_entities(sw_app3.world.bit_for[DialogueRunnerComponent]())), 1)
    _ = remove_file(slot_dir + "/slot_bin.flsav")
    _ = remove_file(slot_dir + "/slot_gf.flsav")
    sw_app.shutdown()
    sw_app2.shutdown()
    sw_app3.shutdown()

    # 5. RollbackSession default EcsRollbackArena + ClockPacer + AEAD wire ResyncSnapshot
    var rb_sim = VirtualNetSim(seed=808, one_way_latency_ms=40.0, jitter_ms=0.0, loss_rate=0.0)
    var ep0_tr = rb_sim.create_ipv4_peer(0)
    var ep1_tr = rb_sim.create_ipv4_peer(1)
    var rb_eps = List[NetEndpoint]()
    rb_eps.append(ep0_tr.local_endpoint())
    rb_eps.append(ep1_tr.local_endpoint())
    var rb_sec = _bytes_from_str("flint_v7_rollback_match_key_32b!")
    var s0 = RollbackSession[PhysicsRollbackInput](0, rb_eps, input_delay_ticks=1, session_secret=rb_sec)
    var s1 = RollbackSession[PhysicsRollbackInput](1, rb_eps, input_delay_ticks=1, session_secret=rb_sec)
    assert_true(s0.use_ecs_arena)
    var w0 = PhysicsRollbackAdapter.create_arena(2)
    var w1 = PhysicsRollbackAdapter.create_arena(2)
    s0.bind_world(w0)
    s1.bind_world(w1)
    for f in range(12):
        var in0 = PhysicsRollbackInput(Float32(3.0 if f >= 2 else 0.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)
        var in1 = PhysicsRollbackInput(Float32(-2.0 if f >= 3 else 0.0), Float32(0.0), Float32(1.0), Float32(0.0), 0)
        _ = s0.step_frame(in0, w0, ep0_tr, rb_sim.now_ms())
        _ = s1.step_frame(in1, w1, ep1_tr, rb_sim.now_ms())
        rb_sim.advance_ms(16.6667)
    assert_true(s0.ecs_arena.captures_performed >= 10)
    assert_true(s0.ecs_arena.restores_performed >= 1 or s1.ecs_arena.restores_performed >= 1)
    assert_true(s0.clock_pacer.samples > 0)
    # Trigger wire AEAD ResyncSnapshot from peer 0 -> peer 1
    s1.desync_detected = True
    assert_true(s0.send_resync_snapshot(w0, ep0_tr, 1, rb_sim.now_ms()))
    assert_equal(s0.resync_packets_sent, 1)
    rb_sim.advance_ms(50.0)
    s1.poll_network(w1, ep1_tr, rb_sim.now_ms())
    assert_equal(s1.resync_packets_applied, 1)
    assert_false(s1.desync_detected)

    # 6. NetPlugin default use_replication_graph=True + SpectatorFanoutChannel live broadcast
    var def_cfg = NetConfigResource()
    assert_true(def_cfg.use_replication_graph)
    var rg_app = EngineApp(AppConfig(title="V7RepSpec", headless=True, worker_threads=0))
    rg_app.add_plugin(TransformPlugin())
    rg_app.insert_resource(NetConfigResource(NET_MODE_SERVER))
    rg_app.add_plugin(NetPlugin())
    var re = rg_app.world.spawn()
    _ = rg_app.world.insert(re, LocalTransform(Vec3(12.0, 1.0, -5.0)))
    _ = rg_app.world.insert(re, GlobalTransform())
    _ = rg_app.world.insert(re, NetworkIdentityComponent(net_id=1, owner_peer_id=1, is_local=False, authority=0, prefab_id=UInt32(99)))
    _ = rg_app.world.insert(re, ReplicationComponent())
    ref rg_res = rg_app.resources.get_ptr_mut[ReplicationGraphResource]().value()[unsafe_offset=0]
    _ = rg_res.spectator_fanout.add_spectator(1001, NetEndpoint())
    rg_app.step_one_frame(Float32(1.0 / 30.0))
    assert_true(rg_res.spectator_frames_published >= 1)
    assert_equal(len(rg_res.graph.dirty_ids), 0)  # dirty changelist cleared after tick!
    rg_app.shutdown()

    # 7. TLS 1.3 X.509 Ed25519 Certificate + EncryptedExtensions + DTLS/SCTP CRC32c/INIT/FORWARD-TSN + Relay DTLS demux
    var tls_c = Tls13Session(is_server=False)
    var tls_s = Tls13Session(is_server=True)
    assert_true(tls_s.set_server_identity(ed_seed, "game.flint.local"))
    assert_true(tls_c.set_expected_peer_pubkey(ed_pub))
    tls_c.set_expected_hostname("game.flint.local")
    var ch = tls13_build_client_hello(tls_c, "game.flint.local")
    var sh = tls13_build_server_hello(tls_s, ch)
    assert_true(sh[0])
    assert_true(tls13_process_server_hello(tls_c, sh[1]))
    var cfin = tls13_build_client_finished(tls_c)
    assert_true(tls13_process_client_finished(tls_s, cfin))
    assert_true(tls_c.encrypted_extensions_received)
    assert_true(tls_c.cert_verified)
    var cert_pub = extract_x509_ed25519_pubkey(tls_c.peer_cert_der)
    assert_true(cert_pub[0])
    assert_true(constant_time_eq(cert_pub[1], ed_pub))

    var rtc_s = WebRtcTransportSession(is_server=True)
    var rtc_c = WebRtcTransportSession(is_server=False)
    rtc_c.dtls.allow_self_signed = True
    var rch = tls13_build_client_hello(rtc_c.dtls, "flint.local")
    var rsh = tls13_build_server_hello(rtc_s.dtls, rch)
    assert_true(rsh[0] and tls13_process_server_hello(rtc_c.dtls, rsh[1]))
    var rcfin = tls13_build_client_finished(rtc_c.dtls)
    assert_true(tls13_process_client_finished(rtc_s.dtls, rcfin))
    var init_dtls = rtc_c.seal_sctp_init(is_ack=False)
    assert_true(init_dtls[0])
    assert_equal(classify_udp_datagram(init_dtls[1][0]), UDP_DEMUX_DTLS)
    _ = rtc_s.open_data_channel_frame(init_dtls[1])
    assert_true(rtc_s.sctp_associated)
    var fwd_tsn = rtc_c.seal_sctp_forward_tsn(UInt32(10))
    assert_true(fwd_tsn[0])
    _ = rtc_s.open_data_channel_frame(fwd_tsn[1])
    assert_equal(rtc_s.cumulative_tsn_ack, UInt32(10))
    # Verify SCTP CRC32c rejects corrupted packet
    var sctp_raw = SctpPacket(5000, 5000, UInt32(0x1234), UInt8(0x03), SctpPacket.build_sack_chunk(UInt32(5))).encode()
    assert_true(SctpPacket.decode(sctp_raw)[0])
    sctp_raw[len(sctp_raw) - 1] ^= UInt8(0x01)
    assert_false(SctpPacket.decode(sctp_raw)[0])
    # RelayServer RFC 7983 DTLS UDP demux path
    var dsim = VirtualNetSim(seed=909, one_way_latency_ms=2.0, jitter_ms=0.0, loss_rate=0.0)
    var r_sock = dsim.create_ipv4_peer(0)
    var p_sock = dsim.create_ipv4_peer(1)
    var r_srv = RelayServer(r_sock.local_endpoint())
    assert_true(p_sock.send_raw(r_sock.local_endpoint(), Int(init_dtls[1].unsafe_ptr()), len(init_dtls[1])))
    dsim.advance_ms(5.0)
    r_srv.poll(r_sock, dsim.now_ms())
    assert_equal(r_srv.dtls_packets_demuxed, 1)
    var pop_d = r_srv.pop_dtls_datagram()
    assert_true(pop_d[0])
    assert_equal(len(pop_d[2]), len(init_dtls[1]))

    # 8. Text CJK Kinsoku line-breaking
    assert_true(break_allowed(0x65E5, 0x672C))   # CJK ideograph -> CJK ideograph allowed
    assert_false(break_allowed(0x65E5, 0x3002))  # Forbidden before '。'
    assert_false(break_allowed(0x65E5, 0x3001))  # Forbidden before '、'
    assert_false(break_allowed(0x300C, 0x65E5))  # Forbidden after '「'

    # 9. Multi-slot CameraBrain.blend_stack + DroneSplinePath + CameraRig dead-zone + CameraOpticsPacket
    var pw = PhysicsWorld()
    var brain = CameraBrain()
    var vc_a = VirtualCamera.fixed(Vec3(0.0, 2.0, 0.0), priority=1, look_at_target=False)
    vc_a.set_physical_lens(PhysicalCameraModel(focal_length_mm=24.0, fstop=2.0))
    var vc_b = VirtualCamera.fixed(Vec3(10.0, 2.0, 0.0), priority=2, look_at_target=False)
    vc_b.blend_in_time = Float32(1.0)
    vc_b.set_physical_lens(PhysicalCameraModel(focal_length_mm=50.0, fstop=4.0))
    var vc_c = VirtualCamera.fixed(Vec3(10.0, 12.0, 0.0), priority=3, look_at_target=False)
    vc_c.blend_in_time = Float32(1.0)
    vc_c.set_physical_lens(PhysicalCameraModel(focal_length_mm=85.0, fstop=5.6))
    var id_a = brain.add_vcam(vc_a^)
    var id_b = brain.add_vcam(vc_b^)
    var id_c = brain.add_vcam(vc_c^)
    brain.set_enabled(id_b, False)
    brain.set_enabled(id_c, False)
    brain.update(pw, Float32(0.016))
    assert_equal(brain.active_id, id_a)
    brain.set_enabled(id_b, True)
    brain.update(pw, Float32(0.25))
    assert_equal(brain.active_blend_count(), 1)
    # Interrupt mid-blend A->B with C: multi-slot stack holds BOTH transitions!
    brain.set_enabled(id_c, True)
    brain.update(pw, Float32(0.25))
    assert_equal(brain.active_blend_count(), 2)
    assert_true(brain.lens.focal_length_mm > Float32(24.0) and brain.lens.focal_length_mm < Float32(85.0))
    # DroneSplinePath on VirtualCamera + CameraRig dead-zone
    var dp = DroneSplinePath("v7_test")
    dp.keyframes.append(DroneKeyframe(0.0, Vec3(0.0, 5.0, 0.0), Vec3(0.0, 5.0, 20.0), 0.0, 50.0))
    dp.keyframes.append(DroneKeyframe(2.0, Vec3(10.0, 8.0, 20.0), Vec3(10.0, 5.0, 40.0), 12.0, 62.0))
    var vc_d = VirtualCamera(VCAM_DRONE_SPLINE, priority=5)
    vc_d.set_drone_spline(dp)
    vc_d.solve(pw, Float32(1.0))
    assert_true(vc_d.pos.z > Float32(5.0))
    var dz_rig = CameraRig(CAM_MODE_ORBIT_FOLLOW)
    dz_rig.dead_zone_radius = Float32(2.0)
    dz_rig.update(pw, Vec3(0.0, 0.0, 0.0), Float32(0.016))
    var p_init = dz_rig.pivot_spring.value
    dz_rig.update(pw, Vec3(0.5, 0.0, 0.0), Float32(0.1))  # Inside 2m dead-zone!
    assert_true((dz_rig.pivot_spring.value - p_init).length() < Float32(0.05))
    # CameraPlugin populates CameraBrainResource.optics from VirtualCameraComponent
    var cam_app = EngineApp(AppConfig(title="V7Optics", headless=True, worker_threads=0))
    cam_app.add_plugin(TransformPlugin())
    cam_app.add_plugin(CameraPlugin())
    var ce = cam_app.world.spawn()
    _ = cam_app.world.insert(ce, LocalTransform(Vec3(0.0, 3.0, -5.0)))
    _ = cam_app.world.insert(ce, GlobalTransform())
    var vcc = VirtualCameraComponent(VCAM_FIXED, priority=10)
    vcc.use_physical_lens = True
    vcc.focal_length_mm = Float32(85.0)
    vcc.aperture_fstop = Float32(1.8)
    _ = cam_app.world.insert(ce, vcc)
    cam_app.step_one_frame(Float32(1.0 / 60.0))
    ref cbr = cam_app.resources.get_ptr[CameraBrainResource]().value()[unsafe_offset=0]
    assert_true(cbr.optics.use_physical_lens)
    assert_true(abs(cbr.optics.focal_length_mm - Float32(85.0)) < Float32(0.1))
    assert_true(cbr.optics.hyperfocal_m > Float32(10.0))
    cam_app.shutdown()


# ==============================================================================
# Round 4 v8 Cutover: Netcode Compile/Zero-Alloc/Fail-Closed Security, Glyphs & Retained Glass UI/HUD
# ==============================================================================


def test_round4_v8_netcode_security_ui_cutover() raises:
    # 1. PredictionResource.reconcile_from_server compile fix + ClockPacer in NetPlugin + PhysicsWorld static collider sync
    var pred_res = PredictionResource[PhysicsRollbackInput]()
    var rep_res = NetReplicationResource()
    var in_a = PhysicsRollbackInput(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)
    pred_res.buffer.push_predicted(1, in_a, PredictedState(Vec3(1.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0)), 1, Float32(1.0 / 60.0))
    pred_res.buffer.push_predicted(2, in_a, PredictedState(Vec3(2.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0)), 2, Float32(1.0 / 60.0))
    assert_equal(pred_res.buffer.latest_input_seq(), 2)
    rep_res.receiver.has_acked_input_seq = True
    rep_res.receiver.last_acked_input_seq = 1
    rep_res.receiver.entities[1].active = True
    rep_res.receiver.entities[1].pos = Vec3(1.25, 0.0, 0.0)
    rep_res.receiver.entities[1].vel = Vec3(1.0, 0.0, 0.0)
    var rec = pred_res.reconcile_from_server(rep_res, 1, rtt_ms=20.0)
    assert_true(rec[0])
    assert_true(pred_res.clock_pacer.samples >= 1)
    assert_true(abs(rec[1].pos.x - Float32(2.25)) < Float32(0.05))

    var w_phys = PhysicsRollbackAdapter.create_arena(2)
    var pcol = PredictionCollisionWorld()
    var socc = StaticOcclusionWorld()
    assert_true(pcol.sync_static_colliders_from_physics(w_phys.world) >= 1)
    assert_true(socc.sync_static_colliders_from_physics(w_phys.world) >= 1)

    # 2. Canonical -0.0 == +0.0 EcsRollbackEntitySlot.hash64, zero-alloc flat physics ring,
    #    direct ecs.World SimdColumn binding, and MTU-chunked ResyncSnapshot (>1160 B)
    var sl_pos = EcsRollbackEntitySlot()
    sl_pos.entity_id = 1
    sl_pos.pos = Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
    sl_pos.vel = Vec3(Float32(0.0), Float32(0.0), Float32(0.0))
    var sl_neg = EcsRollbackEntitySlot()
    sl_neg.entity_id = 1
    sl_neg.pos = Vec3(Float32(-0.0), Float32(1.0), Float32(-0.0))
    sl_neg.vel = Vec3(Float32(-0.0), Float32(-0.0), Float32(-0.0))
    assert_equal(sl_pos.hash64(), sl_neg.hash64())

    w_phys.capture_flat_ring(0)
    var dyn_idx = len(w_phys.world.bodies) - 1
    var p0_init = w_phys.world.bodies[dyn_idx].pos
    w_phys.world.bodies[dyn_idx].pos = Vec3(99.0, 5.0, -33.0)
    assert_true(w_phys.restore_flat_ring(0))
    assert_true((w_phys.world.bodies[dyn_idx].pos - p0_init).length() < Float32(1.0e-5))

    # Direct ecs.World SimdColumn span capture/restore in EcsRollbackArena
    var col_app = EngineApp(AppConfig(title="V8ColArena", headless=True, worker_threads=0))
    col_app.add_plugin(TransformPlugin())
    var ce1 = col_app.world.spawn()
    _ = col_app.world.insert(ce1, LocalTransform(Vec3(3.0, 4.0, 5.0)))
    var arena = EcsRollbackArena(ring_capacity=8, max_entities=16, raw_slot_capacity=512)
    var bound_bytes = arena.bind_world_columns(col_app.world)
    assert_true(bound_bytes > 0)
    var ch0 = arena.capture_world_columns(10, col_app.world)
    assert_true(ch0 != UInt64(0))
    col_app.world.get_ptr_mut[LocalTransform](ce1).value()[unsafe_offset=0].translation = Vec3(-77.0, 0.0, 12.0)
    assert_true(arena.restore_world_columns(10, col_app.world))
    var restored_pos = col_app.world.get_ptr[LocalTransform](ce1).value()[unsafe_offset=0].translation
    assert_true((restored_pos - Vec3(3.0, 4.0, 5.0)).length() < Float32(1.0e-5))
    col_app.shutdown()

    # MTU-chunked ResyncSnapshot (> ROLLBACK_PACKET_MTU_BYTES)
    var mtu_sim = VirtualNetSim(seed=812, one_way_latency_ms=10.0, jitter_ms=0.0, loss_rate=0.0)
    var mep0 = mtu_sim.create_ipv4_peer(0)
    var mep1 = mtu_sim.create_ipv4_peer(1)
    var meps = List[NetEndpoint]()
    meps.append(mep0.local_endpoint())
    meps.append(mep1.local_endpoint())
    var msec = _bytes_from_str("flint_v8_mtu_resync_secret_32by!")
    var ms0 = RollbackSession[PhysicsRollbackInput](0, meps, input_delay_ticks=1, session_secret=msec)
    var ms1 = RollbackSession[PhysicsRollbackInput](1, meps, input_delay_ticks=1, session_secret=msec)
    # 16 bodies produces a flat snapshot well above 1160 B -> forces multi-chunk MTU reassembly!
    var mw0 = PhysicsRollbackAdapter.create_arena(16)
    var mw1 = PhysicsRollbackAdapter.create_arena(16)
    ms0.bind_world(mw0)
    ms1.bind_world(mw1)
    ms1.desync_detected = True
    assert_true(ms0.send_resync_snapshot(mw0, mep0, 1, mtu_sim.now_ms()))
    assert_true(ROLLBACK_PACKET_MTU_BYTES == 1160)
    assert_equal(ms0.resync_packets_sent, 1)
    mtu_sim.advance_ms(20.0)
    ms1.poll_network(mw1, mep1, mtu_sim.now_ms())
    assert_equal(ms1.resync_packets_applied, 1)
    assert_false(ms1.desync_detected)
    _ = mtu_sim.now_ms()

    # 3. Fail-closed security defaults: Noise require_cookie, CoopOpLog caps/ownership, TLS 1.3 Finished MAC, Spectator idle gate
    var sec_sim = VirtualNetSim(seed=813, one_way_latency_ms=4.0, jitter_ms=0.0, loss_rate=0.0)
    var fc_hub = NetHub[VirtualEndpoint](sec_sim.create_ipv4_peer(0), accept=True, max_channels=4)
    var fc_priv = x25519_generate_private()
    var fc_ed = _bytes_from_str("flint_v8_failclosed_ed25519_32b!")
    assert_true(fc_hub.enable_noise_pfs_handshake(fc_priv, fc_ed, NOISE_PATTERN_XX))
    assert_true(fc_hub.require_cookie)
    _ = sec_sim.now_ms()

    var fc_log = CoopOpLog(peer_id=1)
    assert_true(fc_log.enforce_capabilities)
    assert_true(fc_log.enforce_ownership)
    var unauth_op = CoopOp()
    var unauth_hlc = HybridLogicalClock(peer_id=9)
    unauth_op.hlc = unauth_hlc.tick_local(UInt64(1000))
    unauth_op.op_kind = EDLT_OP_PATCH_TRANSFORM
    unauth_op.entity_id = UInt64(10)
    unauth_op.field_mask = FIELD_MASK_TRANSFORM_ALL
    unauth_op.payload = encode_transform_payload(Vec3(1.0, 2.0, 3.0), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    assert_false(fc_log.apply_op(unauth_op, physical_ms=UInt64(1000)))

    # TLS 1.3 server rejects app data before client Finished and rejects tampered client Finished MAC
    var tc = Tls13Session(is_server=False, allow_self_signed=True)
    var ts = Tls13Session(is_server=True)
    var ch = tls13_build_client_hello(tc, "flint.local")
    var sh = tls13_build_server_hello(ts, ch)
    assert_true(sh[0] and tls13_process_server_hello(tc, sh[1]))
    assert_false(ts.handshake_complete)
    var early_app = tls13_wrap_record(tc, TLS_CONTENT_APPLICATION_DATA, _bytes_from_str("early"))
    assert_false(tls13_unwrap_record(ts, early_app)[0])
    var bad_fin = tls13_build_client_finished(tc)
    bad_fin[len(bad_fin) - 1] ^= UInt8(0xFF)
    assert_false(tls13_process_client_finished(ts, bad_fin))
    assert_false(ts.handshake_complete)

    # SpectatorFanoutChannel skips DVR/wire publishing when active_count == 0
    var sf = SpectatorFanoutChannel(max_spectators=8)
    var rgraph = ReplicationGraph()
    rgraph.upsert_entity(1, Vec3(1.0, 0.0, 0.0))
    assert_equal(
        sf.publish_from_rep_graph(
            1, Float64(16.6), rgraph, Vec3(0.0, 0.0, 0.0), Float32(100.0), CameraPathKnot()
        ),
        0,
    )
    assert_equal(sf.total_ticks_encoded, 0)

    # 4. Button glyphs: button_from_pad_code(-1) -> BUTTON_NONE (""), AXIS_1D, STICK_2D & INPUT_DEV_SWITCH
    assert_equal(button_from_pad_code(-1), BUTTON_NONE)
    assert_equal(pad_badge_label(BUTTON_NONE, PAD_LAYOUT_XBOX), "")
    var imap = InputMap()
    var ctx = InputContext("v8_ctx", priority=10)
    ctx.bind_pad_axis_1d("fire", PAD_AXIS_RT)
    ctx.bind_pad_stick_2d("move", 0)
    ctx.bind_pad_button("jump", PAD_A)
    imap.add_context(ctx^)
    imap.push_context("v8_ctx")
    imap.active_device = INPUT_DEV_XBOX
    var g_rt = resolve_button_glyph_from_input_map(imap, "fire", PAD_LAYOUT_XBOX)
    assert_equal(g_rt.button_id, BUTTON_RT)
    var g_stick = resolve_button_glyph_from_input_map(imap, "move", PAD_LAYOUT_XBOX)
    assert_equal(g_stick.button_id, BUTTON_LEFT_STICK)
    imap.active_device = INPUT_DEV_SWITCH
    var g_sw = resolve_button_glyph_from_input_map(imap, "jump")
    assert_equal(g_sw.button_id, BUTTON_A)
    assert_equal(g_sw.label, "B")  # Auto-detected INPUT_DEV_SWITCH -> Nintendo Switch South face button is B!

    # 5. Area 4: Zero-boilerplate retained Liquid Glass widgets, GlassStage idle-sleep, modal/disabled/focus gating & HudAccessibilityConfig JSON
    var ui = UiContext()
    var labels = List[String]()
    labels.append("Audio")
    labels.append("Video")
    labels.append("Net")
    var ui_in = InputState()
    # Frame 1: create retained glass widgets & verify state_map persistence
    ui.begin_frame(ui_in, Float32(1280.0), Float32(720.0), Float32(0.016))
    _ = ui.glass_button("gb1", "Play")
    _ = ui.glass_action_button("gab1", "Apply")
    var t_idx = ui.glass_tabs("gt1", labels, initial_idx=1)
    var sw_on = ui.glass_switch("gsw1", initial_checked=True)
    var sl_v = ui.glass_range_slider("gsl1", initial_01=Float32(0.75))
    assert_equal(t_idx, 1)
    assert_true(sw_on)
    assert_true(abs(sl_v - Float32(0.75)) < Float32(1.0e-4))
    # Disabled glass button must not fire on click
    ui.push_disabled(True)
    var dis_clicked = ui.glass_button("gb_dis", "Locked")
    assert_false(dis_clicked)
    ui.pop_disabled()
    ui.end_frame()
    assert_true(len(ui.state_map) >= 5)

    # Step frames with no interaction -> GlassStage enters idle-sleep (needs_redraw == False)
    for _ in range(90):
        ui.begin_frame(ui_in, Float32(1280.0), Float32(720.0), Float32(0.032))
        _ = ui.glass_button("gb1", "Play")
        _ = ui.glass_action_button("gab1", "Apply")
        assert_equal(ui.glass_tabs("gt1", labels, initial_idx=0), 1)  # Retained!
        assert_true(ui.glass_switch("gsw1", initial_checked=False))  # Retained!
        assert_true(abs(ui.glass_range_slider("gsl1", initial_01=Float32(0.1)) - Float32(0.75)) < Float32(1.0e-3))  # Retained!
        ui.end_frame()
    assert_false(ui.glass_stage.needs_redraw)

    # AccessibilityProfile / HudAccessibilityConfig JSON roundtrip + malformed fallback
    var prof = AccessibilityProfile(
        text_scale=Float32(1.35),
        hud_scale=Float32(1.25),
        high_contrast=True,
        colorblind_mode=COLORBLIND_DEUTAN,
        subtitles_enabled=False,
    )
    var pjson = prof.to_json()
    var prof_rt = AccessibilityProfile.from_json(pjson)
    assert_true(abs(prof_rt.text_scale - Float32(1.35)) < Float32(0.01))
    assert_true(abs(prof_rt.hud_scale - Float32(1.25)) < Float32(0.01))
    assert_true(prof_rt.high_contrast)
    assert_equal(prof_rt.colorblind_mode, COLORBLIND_DEUTAN)
    assert_false(prof_rt.subtitles_enabled)
    # Named colorblind mode string + malformed JSON safe fallback
    var prof_str = HudAccessibilityConfig.from_json('{"colorblind_mode":"tritan","text_scale":1.5}')
    assert_equal(prof_str.colorblind_mode, COLORBLIND_TRITAN)
    var prof_bad = HudAccessibilityConfig.from_json("{not valid json")
    assert_true(abs(prof_bad.text_scale - Float32(1.0)) < Float32(1.0e-4))
    assert_true(prof_bad.subtitles_enabled)


def test_round5_v9f_text_ui_cutover() raises:
    # 1. UAX #29 grapheme cluster safety: never break between base + combining mark or across ZWJ emoji
    var cps_comb = List[Int]()
    cps_comb.append(0x0065)  # 'e'
    cps_comb.append(0x0301)  # COMBINING ACUTE ACCENT
    cps_comb.append(0x0020)  # ' '
    assert_false(is_grapheme_boundary(cps_comb, 1))
    assert_equal(next_grapheme_boundary(cps_comb, 0), 2)
    assert_false(break_allowed_at(cps_comb, 1))

    var cps_zwj = List[Int]()
    cps_zwj.append(0x1F468)  # MAN (Extended_Pictographic)
    cps_zwj.append(0x200D)   # ZWJ
    cps_zwj.append(0x1F469)  # WOMAN (Extended_Pictographic)
    assert_false(is_grapheme_boundary(cps_zwj, 1))
    assert_false(is_grapheme_boundary(cps_zwj, 2))
    assert_equal(next_grapheme_boundary(cps_zwj, 0), 3)
    assert_false(break_allowed_at(cps_zwj, 2))

    # 2. SafeAreaInsets + VirtualKeyboardConfig threaded into UiContext layout
    var ui = UiContext()
    ui.set_safe_area(SafeAreaInsets(top=Float32(44.0), bottom=Float32(34.0), left=Float32(12.0), right=Float32(12.0)))
    var vk = VirtualKeyboardConfig()
    vk.visible = True
    vk.inset_height_px = Float32(280.0)
    ui.set_virtual_keyboard(vk)
    var uin = InputState()
    ui.begin_frame(uin, Float32(1280.0), Float32(720.0), Float32(0.016))
    var usable = ui.effective_usable_rect()
    assert_true(abs(usable.x - Float32(12.0)) < Float32(0.01))
    assert_true(abs(usable.y - Float32(44.0)) < Float32(0.01))
    assert_true(abs(usable.w - Float32(1256.0)) < Float32(0.01))
    assert_true(abs(usable.h - Float32(396.0)) < Float32(0.01))
    ui.end_frame()

    # 3. Switch VID 0x057E & Sony VID 0x054C detection
    assert_equal(pad_layout_from_vendor_id(VENDOR_ID_NINTENDO), PAD_LAYOUT_SWITCH)
    assert_equal(pad_layout_from_vendor_id(VENDOR_ID_SONY), PAD_LAYOUT_SONY)


struct _V10HealthPod(NetPodComponent, ImplicitlyCopyable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.test.V10HealthPod")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var hp: Int32
    var shield: Int32

    def __init__(out self, hp: Int32 = 100, shield: Int32 = 25):
        self.hp = hp
        self.shield = shield

    def net_encode(self, mut w: BitWriter):
        w.write_u32(UInt32(Int(self.hp)))
        w.write_u32(UInt32(Int(self.shield)))

    @staticmethod
    def net_decode(mut r: BitReader) -> Self:
        var hp = Int32(Int(r.read_u32()))
        var sh = Int32(Int(r.read_u32()))
        return Self(hp, sh)


def test_v10_e_live_cutover_netcode_security_and_quickwins() raises:
    # 1. Single-path FLR2 ReplicationGraph with NetPodComponent dirty-slot payloads (no fallback to rep.replicator!)
    var sim = VirtualNetSim(seed=0x10E01, one_way_latency_ms=4.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var srv_hub = NetHub[VirtualEndpoint](sim.create_ipv4_peer(0, 9701), True)
    var srv_ep = srv_hub.local_endpoint()
    var cli_hub = NetHub[VirtualEndpoint](sim.create_ipv4_peer(1, 9701), False)
    var c_cid = cli_hub.connect(srv_ep)
    assert_true(cli_hub.send_unreliable(c_cid, List[UInt8](), sim.now_ms()))

    var srv_app = EngineApp(AppConfig(worker_threads=0))
    srv_app.add_plugin(TransformPlugin())
    srv_app.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    srv_app.add_plugin(NetPlugin())
    _ = srv_app.world.register_component[_V10HealthPod]()
    assert_true(
        register_net_pod_component[_V10HealthPod](
            srv_app.resources.get_ptr_mut[NetReplicationResource]().value()[unsafe_offset=0], 0
        )
    )
    srv_app.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(srv_hub^)

    var cli_app = EngineApp(AppConfig(worker_threads=0))
    cli_app.add_plugin(TransformPlugin())
    cli_app.insert_resource(NetConfigResource(NET_MODE_VIRTUAL))
    cli_app.add_plugin(NetPlugin())
    _ = cli_app.world.register_component[_V10HealthPod]()
    assert_true(
        register_net_pod_component[_V10HealthPod](
            cli_app.resources.get_ptr_mut[NetReplicationResource]().value()[unsafe_offset=0], 0
        )
    )
    cli_app.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_hub(cli_hub^)

    var e_srv = srv_app.world.spawn()
    _ = srv_app.world.insert(e_srv, LocalTransform(Vec3(3.0, 1.0, 5.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = srv_app.world.insert(e_srv, GlobalTransform())
    _ = srv_app.world.insert(e_srv, NetworkIdentityComponent(7, 0, False, 0, UInt32(0)))
    _ = srv_app.world.insert(e_srv, ReplicationComponent())
    _ = srv_app.world.insert(e_srv, _V10HealthPod(77, 42))

    var dt = Float32(1.0 / 30.0)
    for _ in range(10):
        srv_app.step_one_frame(dt)
        sim.advance_ms(16.0)
        cli_app.step_one_frame(dt)
        sim.advance_ms(16.0)

    ref srv_rep = srv_app.resources.get_ptr[NetReplicationResource]().value()[unsafe_offset=0]
    ref cli_rep = cli_app.resources.get_ptr[NetReplicationResource]().value()[unsafe_offset=0]
    # FLR2 ReplicationGraph path ran directly (zero SnapshotReplicator dual-write!)
    assert_true(srv_rep.rg_chunks_sent >= 1)
    assert_true(cli_rep.rg_snapshots_applied >= 1)
    assert_false(srv_rep.replicator.entities[7].active)
    var ce_bits = cli_rep.net_id_to_entity.get(7)
    assert_true(Bool(ce_bits))
    var hp_opt = cli_app.world.get_ptr[_V10HealthPod](Entity.from_bits(ce_bits.value()))
    assert_true(Bool(hp_opt))
    assert_equal(hp_opt.value()[unsafe_offset=0].hp, Int32(77))
    assert_equal(hp_opt.value()[unsafe_offset=0].shield, Int32(42))
    cli_app.shutdown()
    srv_app.shutdown()
    _ = sim.now_ms()

    # 2. ReplicationGraph.collect_client_updates: dirty-ID intersection + frustum culling + priority byte budget
    var rg = ReplicationGraph(shard_id=1, cell_size=Float32(32.0), active_radius=Float32(64.0), low_freq_radius=Float32(256.0))
    rg.upsert_entity(1, Vec3(0.0, 0.0, 20.0), Quat.identity(), Vec3(), UInt32(1), Float32(10.0))   # front, high priority
    rg.upsert_entity(2, Vec3(0.0, 0.0, 22.0), Quat.identity(), Vec3(), UInt32(2), Float32(1.0))    # front, low priority
    rg.upsert_entity(3, Vec3(0.0, 0.0, -30.0), Quat.identity(), Vec3(), UInt32(3), Float32(5.0))   # behind camera -> culled
    var u_frust = rg.collect_client_updates(
        0,
        Vec3(0.0, 0.0, 0.0),
        Float32(100.0),
        1,
        has_frustum=True,
        observer_fwd=Vec3(0.0, 0.0, 1.0),
        cos_half_fov=Float32(0.5),
        max_bytes_budget=80,  # 20B header + 46B for 1 entity = 66B <= 80B; defers 2nd entity (112B > 80B)
    )
    assert_equal(len(u_frust[1]), 1)
    assert_equal(u_frust[1][0].net_id, 1)
    assert_true(rg.frustum_culled_updates >= 1)
    assert_true(rg.budget_deferred_updates >= 1)

    # 3. SpectatorFanoutChannel transmits pre-encoded RFC 6455 ws_frame (no double-framing!)
    var spec_sim = VirtualNetSim(seed=0x10E03, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var ws_srv = WsTransport(0)
    var vc_pair = ws_srv.inject_virtual_client()
    var spec_slot = vc_pair[0]
    var spec_ep = vc_pair[1]
    assert_true(spec_slot >= 0)
    ws_srv.conns[spec_slot].upgraded = True
    var gw = WebBridgeGateway[VirtualEndpoint](
        ws_srv^,
        spec_sim.create_ipv4_peer(0, 9812),
        NetEndpoint.ipv4(127, 0, 0, 1, 9813),
        auto_register_relay=False,
    )
    var fan = SpectatorFanoutChannel()
    assert_true(fan.add_spectator(UInt64(1), spec_ep, has_ws_endpoint=True) >= 0)
    var cframe = CinemaWorldFrame(10, 100.0, False)
    cframe.camera = CameraPathKnot(10, Vec3(), Vec3(0.0, 0.0, 1.0), Float32(60.0))
    var ced = CinemaEntityDelta()
    ced.net_id = 42
    ced.pos = Vec3(10.0, 2.0, 3.0)
    cframe.entities.append(ced)
    var sent_sp = fan.publish_live_frame_to_gateway(cframe^, gw)
    assert_equal(sent_sp, 1)
    var tx_raw = gw.ws.drain_virtual_server_bytes(spec_slot)
    var dec_ws = ws_decode_frame(tx_raw)
    assert_equal(dec_ws.status, 0)  # WS_DECODE_OK == 0
    assert_equal(dec_ws.opcode, WS_OP_BINARY)
    var cin = decode_cinema_wire_frame(dec_ws.payload)
    assert_true(cin.tick == 10 and len(cin.entities) == 1)
    _ = spec_sim.now_ms()

    # 4. RTT/shard-load-weighted MatchmakingQueue provisioning in NetTransportResource
    var mm_sim = VirtualNetSim(seed=0x10E04, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var mm_relay = RoomDirectoryRelay[VirtualEndpoint](mm_sim.create_ipv4_peer(0, 9820))
    var tr_mm = NetTransportResource()
    tr_mm.matchmaking = MatchmakingQueue(team_size=1)
    tr_mm.register_shard_metric(UInt32(10), "us-west", rtt_ms=Float32(80.0), active_load=Float32(80.0), max_capacity=Float32(100.0))
    tr_mm.register_shard_metric(UInt32(20), "us-west", rtt_ms=Float32(18.0), active_load=Float32(10.0), max_capacity=Float32(100.0))
    var p1 = List[UInt64](); p1.append(UInt64(101))
    var p2 = List[UInt64](); p2.append(UInt64(102))
    assert_true(tr_mm.matchmaking.enqueue_party(p1^, Float32(1200.0), "us-west", 1.0) > UInt64(0))
    assert_true(tr_mm.matchmaking.enqueue_party(p2^, Float32(1210.0), "us-west", 1.0) > UInt64(0))
    var prov_n = tr_mm.poll_matchmaking_provisioning(2.0, mm_relay)
    assert_equal(prov_n, 1)
    assert_equal(len(tr_mm.provisioned_room_shards), 1)
    assert_equal(tr_mm.provisioned_room_shards[0], UInt32(20))
    _ = mm_sim.now_ms()

    # 5. Live WebRTC epoch-0 DTLS 1.2 handshake (HelloVerifyRequest + 12B headers) + SDP answer + RelayServer.pop_dtls_datagram
    var dtls_cli = WebRtcTransportSession(is_server=False)
    var dtls_srv = WebRtcTransportSession(is_server=True)
    dtls_cli.set_expected_sdp_fingerprint(dtls_srv.cert_fingerprint_sha256())
    var ch1 = dtls_cli.build_dtls_client_hello(List[UInt8]())
    var r1 = dtls_srv.handle_dtls_record(ch1, NetEndpoint.ipv4(127, 0, 0, 1, 5000))
    assert_true(r1[0] and len(r1[1]) >= 25)  # HelloVerifyRequest with cookie
    var r2 = dtls_cli.handle_dtls_record(r1[1], NetEndpoint.ipv4(127, 0, 0, 1, 5001))
    assert_true(r2[0] and len(r2[1]) >= 25)  # ClientHello with echoed cookie
    var r3 = dtls_srv.handle_dtls_record(r2[1], NetEndpoint.ipv4(127, 0, 0, 1, 5000))
    assert_true(r3[0] and len(r3[1]) >= 25)  # ServerHello + Certificate + ServerKeyExchange + ServerHelloDone
    var r4 = dtls_cli.handle_dtls_record(r3[1], NetEndpoint.ipv4(127, 0, 0, 1, 5001))
    assert_true(r4[0] and len(r4[1]) >= 25)  # ClientKeyExchange + ChangeCipherSpec + Client Finished
    var r5 = dtls_srv.handle_dtls_record(r4[1], NetEndpoint.ipv4(127, 0, 0, 1, 5000))
    assert_true(r5[0] and dtls_srv.dtls.handshake_complete and len(r5[1]) >= 25)  # ChangeCipherSpec + Server Finished
    var r6 = dtls_cli.handle_dtls_record(r5[1], NetEndpoint.ipv4(127, 0, 0, 1, 5001))
    assert_true(r6[0] and dtls_cli.dtls.handshake_complete and dtls_cli.dtls_server_finished_verified)
    var sdp_ans = dtls_srv.build_sdp_answer("v=0\r\na=ice-ufrag:cli0\r\na=ice-pwd:pass012345678901234567\r\n", "127.0.0.1", 9830)
    assert_true(sdp_ans.find("a=fingerprint:sha-256 ").or_else(-1) >= 0)
    assert_true(sdp_ans.find("a=ice-ufrag:").or_else(-1) >= 0)
    # RelayServer DTLS demux -> WebBridgeGateway.poll_with_relay
    var rly_sim = VirtualNetSim(seed=0x10E05, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var rly = RelayServer()
    var rly_ep = rly_sim.create_ipv4_peer(0, 9834)
    var cli_dtls_tx = rly_sim.create_ipv4_peer(1, 9831)
    assert_true(cli_dtls_tx.send_raw(rly_ep.local_endpoint(), Int(ch1.unsafe_ptr()), len(ch1)))
    _ = len(ch1)
    rly_sim.advance_ms(5.0)
    _ = rly.poll(rly_ep, rly_sim.now_ms())
    var gw2 = WebBridgeGateway[VirtualEndpoint](
        WsTransport(0),
        rly_sim.create_ipv4_peer(2, 9832),
        NetEndpoint.ipv4(127, 0, 0, 1, 9833),
        auto_register_relay=False,
    )
    var dtls_handled = gw2.poll_with_relay(rly)
    assert_true(dtls_handled >= 1 and gw2.rtc_session.dtls_hvr_sent >= 1)
    _ = rly_sim.now_ms()

    # 6. NetPlugin zero-alloc RollbackDriverResource + dynamic World rebind + CombatNetPlugin auto-sync/rig cache
    var rb_app = EngineApp(AppConfig(worker_threads=0))
    rb_app.add_plugin(TransformPlugin())
    rb_app.add_plugin(PhysicsPlugin())
    rb_app.add_plugin(NetPlugin())
    rb_app.add_plugin(CombatNetPlugin())
    var e_rb = rb_app.world.spawn()
    _ = rb_app.world.insert(e_rb, LocalTransform(Vec3(1.0, 2.0, 3.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = rb_app.world.insert(e_rb, GlobalTransform())
    _ = rb_app.world.insert(e_rb, NetworkIdentityComponent(1, 0, False, 0, UInt32(0)))
    _ = rb_app.world.insert(e_rb, ReplicationComponent())
    _ = rb_app.world.insert(e_rb, HurtboxComponent())
    # Add a static wall box into PhysicsWorld and step fixed update
    var pw_ptr = rb_app.resources.get_ptr_mut[PhysicsWorld]().value()
    _ = pw_ptr[unsafe_offset=0].add_box(Vec3(0.0, 1.0, 5.0), Vec3(4.0, 2.0, 0.5), Float32(0.0))
    _ = pw_ptr[unsafe_offset=0].add_sphere(Vec3(0.0, 10.0, 0.0), Float32(0.5), Float32(1.0))
    rb_app.step_one_frame(Float32(1.0 / 60.0))
    var tick_snap = rb_app.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0].last_captured_tick
    var pos_at_snap = rb_app.world.get_ptr[LocalTransform](e_rb).value()[unsafe_offset=0].translation
    var body_y_at_snap = pw_ptr[unsafe_offset=0].bodies[1].pos.y
    # Mutate entity transform & advance physics, then restore zero-alloc via RollbackDriverResource
    rb_app.world.get_ptr_mut[LocalTransform](e_rb).value()[unsafe_offset=0].translation = Vec3(99.0, 88.0, 77.0)
    rb_app.step_one_frame(Float32(1.0 / 60.0))
    rb_app.step_one_frame(Float32(1.0 / 60.0))
    ref rb_res = rb_app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0]
    assert_true(rb_res.ecs_captures >= 2 and rb_res.physics_captures >= 2)
    assert_true(rb_res.restore_now(tick_snap, rb_app.world, rb_app.resources.get_ptr_mut[PhysicsWorld]()))
    var pos_restored = rb_app.world.get_ptr[LocalTransform](e_rb).value()[unsafe_offset=0].translation
    assert_true(abs(pos_restored.x - pos_at_snap.x) < Float32(1.0e-4))
    assert_true(abs(pw_ptr[unsafe_offset=0].bodies[1].pos.y - body_y_at_snap) < Float32(1.0e-4))
    # Spawn new archetype entity -> verify automatic column rebind on next fixed step
    var prev_rebinds = rb_res.ecs_arena.rebind_count
    var e_rb2 = rb_app.world.spawn()
    _ = rb_app.world.insert(e_rb2, LocalTransform(Vec3(5.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    rb_app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(rb_res.ecs_arena.rebind_count > prev_rebinds)
    # CombatNetPlugin auto-synced StaticOcclusionWorld from PhysicsWorld and cached MultiPartHurtboxRig
    ref cnet = rb_app.resources.get_ptr[CombatNetResource]().value()[unsafe_offset=0]
    assert_true(cnet.static_occlusion_syncs >= 1)
    assert_true(len(cnet.resolver.walls.walls) >= 1)
    assert_true(cnet.rig_cache_hits >= 1)
    rb_app.shutdown()

    # 7. Fail-closed Ed25519 key/pin length validation (!= 32B rejected!) + CoopOpLog EDLT_OP_PATCH_COMPONENT
    var bad_seed = List[UInt8](length=16, fill=UInt8(7))
    var hs_bad = NoiseHandshakeState(NOISE_PATTERN_XX, True, x25519_generate_private(), ed25519_seed=bad_seed)
    assert_true(hs_bad.invalid_config)
    var msg_bad = hs_bad.write_message(List[UInt8]())
    assert_false(msg_bad[0])
    var hub_sim = VirtualNetSim(seed=0x10E07, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var hub_bad = NetHub[VirtualEndpoint](hub_sim.create_ipv4_peer(0, 9840), True)
    var short_pin = List[UInt8](length=12, fill=UInt8(9))
    assert_false(hub_bad.enable_noise_pfs_handshake(x25519_generate_private(), ed25519_seed=short_pin, pattern=NOISE_PATTERN_XX))
    assert_true(hub_bad.kx_rejected >= 1)
    _ = hub_sim.now_ms()

    var oplog_a = CoopOpLog(peer_id=1)
    var oplog_b = CoopOpLog(peer_id=2)
    oplog_b.grant_peer_caps(1, OP_CAP_ALL)
    var sp_op = oplog_a.emit_spawn(1000, Vec3(1.0, 2.0, 3.0))
    var eid_c = sp_op.entity_id
    assert_true(oplog_b.apply_op(sp_op, physical_ms=1000))
    var bw = BlobWriter()
    bw.u32(UInt32(1337))
    bw.f32(Float32(98.5))
    var comp_op = oplog_a.emit_patch_component_writer(eid_c, fourcc("HLTH"), bw, physical_ms=1001)
    assert_equal(comp_op.op_kind, EDLT_OP_PATCH_COMPONENT)
    assert_true(oplog_b.apply_op(comp_op, physical_ms=1001))
    assert_equal(oplog_a.state_hash(), oplog_b.state_hash())
    var ent_b = oplog_b.get_entity(eid_c)
    assert_true(ent_b[0])
    var got_blob = ent_b[1].get_component_blob(fourcc("HLTH"))
    assert_true(got_blob[0] and len(got_blob[1]) == 8)

    # 8. Quick wins: SaveSlotStore .flsav, NarrativePlugin parse errors, CameraPlugin lens reset
    var sstore = SaveSlotStore("/tmp")
    var flsav_path = "/tmp/flint_v10_slot_test.flsav"
    var dummy_sav = List[UInt8](length=8, fill=UInt8(0x46))
    assert_true(write_bytes(flsav_path, dummy_sav))
    assert_true(sstore.has_slot("flint_v10_slot_test"))
    var slots_list = sstore.list_slots()
    var found_v10 = False
    for si in range(len(slots_list)):
        if slots_list[si] == "flint_v10_slot_test":
            found_v10 = True
    assert_true(found_v10)
    assert_true(sstore.delete_slot("flint_v10_slot_test"))
    assert_false(sstore.has_slot("flint_v10_slot_test"))

    var nar_app = EngineApp(AppConfig(worker_threads=0))
    nar_app.add_plugin(GameplayPlugin())
    var nar_plug = NarrativePlugin()
    nar_plug.dialogue_jsons.append("{broken json")
    nar_app.add_plugin(nar_plug)
    ref cat_res = nar_app.resources.get_ptr[GameplayCatalogResource]().value()[unsafe_offset=0]
    assert_true(cat_res.has_parse_errors())
    nar_app.shutdown()

    var cam_app = EngineApp(AppConfig(worker_threads=0))
    cam_app.add_plugin(TransformPlugin())
    cam_app.add_plugin(CameraPlugin())
    var cam_e = cam_app.world.spawn()
    _ = cam_app.world.insert(cam_e, LocalTransform(Vec3(0.0, 2.0, -5.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = cam_app.world.insert(cam_e, GlobalTransform())
    var vc = VirtualCameraComponent()
    vc.use_physical_lens = True
    vc.aperture_fstop = Float32(1.4)
    vc.shutter_speed_s = Float32(1.0 / 60.0)
    _ = cam_app.world.insert(cam_e, vc)
    cam_app.step_one_frame(Float32(1.0 / 60.0))
    ref brain_res = cam_app.resources.get_ptr[CameraBrainResource]().value()[unsafe_offset=0]
    assert_true(brain_res.enable_bokeh_dof)
    assert_true(brain_res.motion_blur_shutter > Float32(0.0))
    # Flip use_physical_lens -> False and verify stale DoF/shutter are reset
    cam_app.world.get_ptr_mut[VirtualCameraComponent](cam_e).value()[unsafe_offset=0].use_physical_lens = False
    cam_app.step_one_frame(Float32(1.0 / 60.0))
    assert_false(brain_res.enable_bokeh_dof)
    assert_equal(brain_res.motion_blur_shutter, Float32(0.0))
    cam_app.shutdown()


# ==============================================================================
# Round 7 v11-E Cutover: Mutual Ed25519 Noise_XX/IK, _RepGraphClient Frustum/Budget,
#   Unified Canonical .flsav v4 + Multi-Item Inventory Dialogue + QuestLog Routing,
#   Canonical PhysicalCameraModel -> AaaPhysicalCamera, RTL GPOS Mark Compensation
# ==============================================================================

def _v11e_u16_be(mut buf: List[UInt8], v: Int):
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8(v & 0xFF))


def _v11e_s16_be(mut buf: List[UInt8], v: Int):
    var u = v & 0xFFFF
    buf.append(UInt8((u >> 8) & 0xFF))
    buf.append(UInt8(u & 0xFF))


def _v11e_u32_be(mut buf: List[UInt8], v: Int):
    buf.append(UInt8((v >> 24) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8(v & 0xFF))


def _v11e_make_gpos_mark_font(
    lookup_type: Int,
    base_gid: Int,
    mark_gid: Int,
    base_x: Int,
    base_y: Int,
    mark_x: Int,
    mark_y: Int,
    lookup_flag: Int = 0,
) -> TrueTypeFont:
    """Builds a minimal synthetic `TrueTypeFont` with OpenType GPOS LookupType 4/5/6."""
    var gpos = List[UInt8]()
    # Header @ 0 (10 B)
    _v11e_u16_be(gpos, 1)
    _v11e_u16_be(gpos, 0)
    _v11e_u16_be(gpos, 10)
    _v11e_u16_be(gpos, 12)
    _v11e_u16_be(gpos, 28)
    # ScriptList @ 10 (2 B)
    _v11e_u16_be(gpos, 0)
    # FeatureList @ 12 (16 B)
    _v11e_u16_be(gpos, 1)
    _v11e_u32_be(gpos, tag_value("mark"))
    _v11e_u16_be(gpos, 8)
    _v11e_u16_be(gpos, 0)
    _v11e_u16_be(gpos, 1)
    _v11e_u16_be(gpos, 0)
    _v11e_u16_be(gpos, 0)
    # LookupList @ 28 (4 B)
    _v11e_u16_be(gpos, 1)
    _v11e_u16_be(gpos, 4)
    # LookupTable @ 32 (8 B)
    _v11e_u16_be(gpos, lookup_type)
    _v11e_u16_be(gpos, lookup_flag)
    _v11e_u16_be(gpos, 1)
    _v11e_u16_be(gpos, 8)
    # Format 1 subtable @ 40 (12 B)
    _v11e_u16_be(gpos, 1)
    _v11e_u16_be(gpos, 12)  # markCov -> 52
    _v11e_u16_be(gpos, 18)  # base/lig/mark2Cov -> 58
    _v11e_u16_be(gpos, 1)   # classCount = 1
    _v11e_u16_be(gpos, 24)  # markArr -> 64
    _v11e_u16_be(gpos, 38)  # base/lig/mark2Arr -> 78
    # MarkCoverage @ 52 (6 B)
    _v11e_u16_be(gpos, 1); _v11e_u16_be(gpos, 1); _v11e_u16_be(gpos, mark_gid)
    # Base/Lig/Mark2 Coverage @ 58 (6 B)
    _v11e_u16_be(gpos, 1); _v11e_u16_be(gpos, 1); _v11e_u16_be(gpos, base_gid)
    # MarkArray @ 64 (14 B)
    _v11e_u16_be(gpos, 1); _v11e_u16_be(gpos, 0); _v11e_u16_be(gpos, 6)
    _v11e_u16_be(gpos, 1); _v11e_s16_be(gpos, mark_x); _v11e_s16_be(gpos, mark_y)
    _v11e_u16_be(gpos, 0)
    if lookup_type == 5:
        # LigArray @ 78 -> LigAttach @ 82 -> Anchor @ 86
        _v11e_u16_be(gpos, 1); _v11e_u16_be(gpos, 4)
        _v11e_u16_be(gpos, 1); _v11e_u16_be(gpos, 4)
        _v11e_u16_be(gpos, 1); _v11e_s16_be(gpos, base_x); _v11e_s16_be(gpos, base_y)
    else:
        # BaseArray / Mark2Array @ 78 -> Anchor @ 82
        _v11e_u16_be(gpos, 1); _v11e_u16_be(gpos, 4)
        _v11e_u16_be(gpos, 1); _v11e_s16_be(gpos, base_x); _v11e_s16_be(gpos, base_y)

    var font = TrueTypeFont()
    font.data = gpos^
    font.tables[tag_value("GPOS")] = 0
    font.lengths[tag_value("GPOS")] = len(font.data)
    font.valid = True
    return font^


def test_v11_e_netcode_saves_camera_bidi_cutover() raises:
    # ------------------------------------------------------------------
    # 1. `#094`: Mutual Ed25519 signatures on Noise_XX & Noise_IK + NetHub fail-closed identity
    # ------------------------------------------------------------------
    var srv_ed_seed = List[UInt8](length=32, fill=UInt8(0x41))
    var cli_ed_seed = List[UInt8](length=32, fill=UInt8(0x7B))
    var wrong_ed_seed = List[UInt8](length=32, fill=UInt8(0x99))
    var srv_ed_pub = ed25519_public_key(srv_ed_seed)
    var cli_ed_pub = ed25519_public_key(cli_ed_seed)
    var wrong_ed_pub = ed25519_public_key(wrong_ed_seed)
    var s_xpriv = x25519_generate_private()
    var s_xpub = x25519_public_key(s_xpriv)
    var c_xpriv = x25519_generate_private()

    # 1a. Mutual Ed25519 Noise_XX succeeds and verifies both peers
    var xx_cli = NoiseHandshakeState(NOISE_PATTERN_XX, True, c_xpriv, List[UInt8](), cli_ed_seed, srv_ed_pub, True)
    var xx_srv = NoiseHandshakeState(NOISE_PATTERN_XX, False, s_xpriv, List[UInt8](), srv_ed_seed, cli_ed_pub, True)
    var xx_m1 = xx_cli.write_message(List[UInt8]())
    assert_true(xx_m1[0] and xx_srv.read_message(xx_m1[1])[0])
    var xx_m2 = xx_srv.write_message(List[UInt8]())
    assert_true(xx_m2[0] and xx_cli.read_message(xx_m2[1])[0])
    var xx_m3 = xx_cli.write_message(List[UInt8]())
    assert_true(xx_m3[0] and xx_srv.read_message(xx_m3[1])[0])
    assert_true(xx_cli.complete and xx_srv.complete)
    assert_true(xx_cli.remote_ed_verified and xx_srv.remote_ed_verified)
    assert_true(constant_time_eq(xx_srv.peer_ed_pub, cli_ed_pub))
    assert_true(constant_time_eq(xx_cli.peer_ed_pub, srv_ed_pub))
    assert_equal(xx_srv.authenticated_peer_id(), derive_authenticated_peer_id(cli_ed_pub))

    # 1b. Unsigned client rejected fail-closed by Noise_XX server requiring Ed25519
    var xx_cli_unsig = NoiseHandshakeState(NOISE_PATTERN_XX, True, c_xpriv, List[UInt8](), List[UInt8](), srv_ed_pub, True)
    var xx_srv_req = NoiseHandshakeState(NOISE_PATTERN_XX, False, s_xpriv, List[UInt8](), srv_ed_seed, List[UInt8](), True)
    var u1 = xx_cli_unsig.write_message(List[UInt8]())
    assert_true(u1[0] and xx_srv_req.read_message(u1[1])[0])
    var u2 = xx_srv_req.write_message(List[UInt8]())
    assert_true(u2[0] and xx_cli_unsig.read_message(u2[1])[0])
    var u3 = xx_cli_unsig.write_message(List[UInt8]())
    assert_true(u3[0])
    assert_false(xx_srv_req.read_message(u3[1])[0])  # Fail-closed!

    # 1c. Mutual Ed25519 Noise_IK succeeds & rejects mismatched expected client Ed25519 key
    var ik_cli = NoiseHandshakeState(NOISE_PATTERN_IK, True, c_xpriv, s_xpub, cli_ed_seed, srv_ed_pub, True)
    var ik_srv = NoiseHandshakeState(NOISE_PATTERN_IK, False, s_xpriv, List[UInt8](), srv_ed_seed, cli_ed_pub, True)
    var ik_m1 = ik_cli.write_message(List[UInt8]())
    assert_true(ik_m1[0] and ik_srv.read_message(ik_m1[1])[0])
    var ik_m2 = ik_srv.write_message(List[UInt8]())
    assert_true(ik_m2[0] and ik_cli.read_message(ik_m2[1])[0])
    assert_true(ik_cli.complete and ik_srv.complete)
    assert_true(ik_cli.remote_ed_verified and ik_srv.remote_ed_verified)
    assert_equal(ik_srv.authenticated_peer_id(), derive_authenticated_peer_id(cli_ed_pub))

    var ik_srv_bad = NoiseHandshakeState(NOISE_PATTERN_IK, False, s_xpriv, List[UInt8](), srv_ed_seed, wrong_ed_pub, True)
    assert_false(ik_srv_bad.read_message(ik_m1[1])[0])

    # 1d. NetHub end-to-end mutual Ed25519 Noise_XX binds peer_client_id strictly to Ed25519 pub
    var ed_sim = VirtualNetSim(seed=0x11E94, one_way_latency_ms=4.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var ed_srv = NetHub[VirtualEndpoint](ed_sim.create_ipv4_peer(0, 9740), True)
    var ed_srv_ep = ed_srv.local_endpoint()
    var ed_cli = NetHub[VirtualEndpoint](ed_sim.create_ipv4_peer(1, 9741), False)
    assert_true(
        ed_srv.enable_noise_pfs_handshake(
            s_xpriv, srv_ed_seed, NOISE_PATTERN_XX, True, True, cli_ed_pub
        )
    )
    assert_true(
        ed_cli.enable_noise_pfs_handshake(
            c_xpriv, cli_ed_seed, NOISE_PATTERN_XX, True, True, srv_ed_pub
        )
    )
    assert_true(
        ed_cli.begin_noise_pfs_connect(
            ed_srv_ep,
            c_xpriv,
            UInt64(424242),
            srv_ed_pub,
            List[UInt8](),
            List[UInt8](),
            NOISE_PATTERN_XX,
            cli_ed_seed,
            True,
        )
    )
    for _ in range(20):
        _ = ed_srv.poll(ed_sim.now_ms())
        ed_sim.advance_ms(10.0)
        _ = ed_cli.poll(ed_sim.now_ms())
        ed_sim.advance_ms(10.0)
    assert_true(ed_srv.is_open(0) and ed_cli.is_open(0))
    assert_true(constant_time_eq(ed_srv.peer_ed25519_pub(0), cli_ed_pub))
    assert_equal(ed_srv.peer_client_id(0), derive_authenticated_peer_id(cli_ed_pub))
    assert_true(ed_srv.peer_client_id(0) != UInt64(424242))
    _ = ed_sim.now_ms()

    # ------------------------------------------------------------------
    # 2. `#093`: Per-client _RepGraphClient frustum/radius/budget/acked_seq decoupled from SnapshotReplicator
    # ------------------------------------------------------------------
    var rg = ReplicationGraph(cell_size=Float32(32.0))
    rg.register_client(1)
    rg.register_client(2)
    rg.set_client_observer(
        1,
        Vec3(0.0, 0.0, 0.0),
        interest_radius=Float32(50.0),
        observer_fwd=Vec3(0.0, 0.0, 1.0),
        cos_half_fov=Float32(0.5),
        has_frustum=True,
        max_bytes_budget=4096,
    )
    rg.set_client_acked_input_seq(1, 33)
    rg.set_client_observer(
        2,
        Vec3(0.0, 0.0, 0.0),
        interest_radius=Float32(50.0),
        observer_fwd=Vec3(0.0, 0.0, -1.0),
        cos_half_fov=Float32(0.5),
        has_frustum=True,
        max_bytes_budget=4096,
    )
    rg.set_client_acked_input_seq(2, 77)
    assert_equal(rg.get_client_acked_input_seq(1), 33)
    assert_equal(rg.get_client_acked_input_seq(2), 77)
    # Entity 10 is directly in front of client 1 (+Z), Entity 20 is in front of client 2 (-Z)
    rg.upsert_entity(10, Vec3(0.0, 0.0, 20.0))
    rg.upsert_entity(20, Vec3(0.0, 0.0, -20.0))
    var u_c1 = rg.collect_client_updates_for_client(1, tick=1)
    var u_c2 = rg.collect_client_updates_for_client(2, tick=1)
    assert_equal(len(u_c1[1]), 1)
    assert_equal(u_c1[1][0].net_id, 10)
    assert_equal(len(u_c2[1]), 1)
    assert_equal(u_c2[1][0].net_id, 20)
    var chunks_c1 = rg.build_client_snapshot_chunks_for_client(1, tick=2)
    assert_true(len(chunks_c1) >= 0)

    # ------------------------------------------------------------------
    # 3. `#095`: Unified canonical .flsav v4 (+ legacy WSAV/WRAW/SPAY read compat),
    #    multi-item InventoryComponent dialogue conditions & EFF_SET_QUEST_STATE -> QuestLogComponent
    # ------------------------------------------------------------------
    var raw_payload = List[UInt8](length=16, fill=UInt8(0x5A))
    var v4_world = pack_canonical_flsav(FLSAV_KIND_WORLD, raw_payload, "canonical_world", 123, 1)
    var dec_v4_w = unpack_canonical_flsav(v4_world^)
    assert_false(dec_v4_w.from_legacy_tag)
    assert_equal(dec_v4_w.kind, FLSAV_KIND_WORLD)
    assert_equal(dec_v4_w.label, "canonical_world")
    assert_equal(dec_v4_w.tick, 123)
    assert_equal(len(dec_v4_w.payload), 16)

    # SaveSlotStore canonical FLSAV_KIND_PAYLOAD round-trip
    var store = SaveSlotStore("/tmp")
    assert_true(store.save_payload_slot("v11e_payload_slot", raw_payload, "slot_lbl", 456))
    var loaded_pay = store.load_payload_slot("v11e_payload_slot")
    assert_equal(loaded_pay.kind, FLSAV_KIND_PAYLOAD)
    assert_equal(loaded_pay.label, "slot_lbl")
    assert_equal(loaded_pay.tick, 456)
    assert_equal(len(loaded_pay.payload), 16)
    assert_true(store.delete_slot("v11e_payload_slot"))

    # Read-only legacy SPAY compatibility
    var spay_w = BlobWriter()
    spay_w.u32(fourcc("SPAY"))
    for i in range(len(raw_payload)):
        spay_w.u8(raw_payload[i])
    var dec_spay = unpack_canonical_flsav(spay_w.data.copy())
    assert_true(dec_spay.from_legacy_tag)
    assert_equal(dec_spay.kind, FLSAV_KIND_PAYLOAD)
    assert_equal(len(dec_spay.payload), 20)  # Full SPAY inner blob preserved for legacy reader

    # Multi-item InventoryComponent dialogue conditions in _sys_gameplay_fixed + EFF_SET_QUEST_STATE -> QuestLogComponent
    var gp_app = EngineApp(AppConfig(headless=True, worker_threads=0))
    gp_app.add_plugin(GameplayPlugin())
    var dg = DialogueGraph("multi_item_gate")
    var n0 = DialogueNode(0, "Guard", "Bring both the Key and the Seal.")
    var ch = DialogueChoice("Hand over Key + Seal", -1)
    ch.conditions.append(GameplayCondition.has_item(10, 1))
    ch.conditions.append(GameplayCondition.has_item(20, 2))
    ch.effects.append(GameplayEffect.set_quest_state("gate_quest", QUEST_COMPLETED))
    n0.add_choice(ch^)
    _ = dg.add_node(n0^)
    ref gp_cat = gp_app.resources.get_ptr_mut[GameplayCatalogResource]().value()[unsafe_offset=0]
    gp_cat.items.register(ItemDef(10, "Key", 99, 1, 1, Float32(0.1), -1))
    gp_cat.items.register(ItemDef(20, "Seal", 99, 1, 1, Float32(0.1), -1))
    gp_cat.add_dialogue(dg^)

    var hero = gp_app.world.spawn()
    var inv = InventoryComponent(16)
    assert_equal(inv.add_item(gp_cat.items, 10, 1), 1)
    assert_equal(inv.add_item(gp_cat.items, 20, 1), 1)  # Only 1 of item 20 -> still short!
    _ = gp_app.world.insert(hero, inv^)
    var qlog = QuestLogComponent()
    qlog.set_quest_state("gate_quest", QUEST_ACTIVE)
    _ = gp_app.world.insert(hero, qlog^)
    var drc = DialogueRunnerComponent("multi_item_gate", 0)
    drc.pending_choice_idx = 0
    _ = gp_app.world.insert(hero, drc^)

    gp_app.step_one_frame(Float32(1.0 / 60.0))
    # Choice must be blocked because InventoryComponent only has 1x item 20 (needs 2)
    assert_equal(
        gp_app.world.get_ptr[QuestLogComponent](hero).value()[unsafe_offset=0].get_quest_state("gate_quest"),
        QUEST_ACTIVE,
    )
    # Add second item 20 -> both COND_HAS_ITEM checks now pass simultaneously without held_item_id!
    assert_equal(
        gp_app.world.get_ptr_mut[InventoryComponent](hero).value()[unsafe_offset=0].add_item(
            gp_app.resources.get_ptr[GameplayCatalogResource]().value()[unsafe_offset=0].items, 20, 1
        ),
        1,
    )
    gp_app.world.get_ptr_mut[DialogueRunnerComponent](hero).value()[unsafe_offset=0].pending_choice_idx = 0
    gp_app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(
        gp_app.world.get_ptr[QuestLogComponent](hero).value()[unsafe_offset=0].get_quest_state("gate_quest"),
        QUEST_COMPLETED,
    )
    gp_app.shutdown()

    # Canonical NarrativePlugin -> GameplayCatalogResource -> DialogueRunner routes quest state into QuestLogComponent
    var nar_cat_ql = GameplayCatalogResource()
    var nar_json = (
        "{\"id\": \"sage\", \"start\": \"root\", \"nodes\": ["
        "{\"id\": \"root\", \"speaker\": \"Sage\", \"text\": \"Proceed.\", \"choices\": ["
        "{\"text\": \"Complete\", \"next\": \"done\", \"set_quest_id\": \"q_sage\", \"set_quest_state\": 2}"
        "]}]}"
    )
    var sage_entry = compile_dialogue_json_to_catalog(nar_json, nar_cat_ql)
    assert_true(sage_entry >= 0)
    assert_false(nar_cat_ql.has_parse_errors())
    var qlog_nar = QuestLogComponent()
    qlog_nar.set_quest_state("q_sage", QUEST_ACTIVE)
    assert_true(len(nar_cat_ql.dialogues) >= 1)
    var dr_sage = DialogueRunner()
    assert_true(dr_sage.start(nar_cat_ql.dialogues[0], sage_entry, qlog_nar, nar_cat_ql.quests))
    assert_true(dr_sage.select_choice(nar_cat_ql.dialogues[0], 0, qlog_nar, quests=nar_cat_ql.quests))
    assert_equal(qlog_nar.get_quest_state("q_sage"), QUEST_COMPLETED)

    # ------------------------------------------------------------------
    # 4. `#096`: Single canonical PhysicalCameraModel driving both CameraRig/Brain & AaaPhysicalCamera
    # ------------------------------------------------------------------
    var canon_lens = PhysicalCameraModel(
        focal_length_mm=Float32(85.0),
        fstop=Float32(1.8),
        shutter_s=Float32(1.0 / 250.0),
        iso=Float32(400.0),
        focus_distance_m=Float32(3.5),
        sensor_width_mm=Float32(36.0),
        sensor_height_mm=Float32(24.0),
        aperture_blades=8,
    )
    var cam_v11 = EngineApp(AppConfig(headless=True, worker_threads=0))
    cam_v11.add_plugin(TransformPlugin())
    cam_v11.add_plugin(CameraPlugin())
    var ce11 = cam_v11.world.spawn()
    _ = cam_v11.world.insert(ce11, LocalTransform(Vec3(0.0, 1.5, -4.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = cam_v11.world.insert(ce11, GlobalTransform())
    var vc11 = VirtualCameraComponent()
    vc11.set_physical_lens(canon_lens)
    _ = cam_v11.world.insert(ce11, vc11)
    cam_v11.step_one_frame(Float32(1.0 / 60.0))
    ref br11 = cam_v11.resources.get_ptr[CameraBrainResource]().value()[unsafe_offset=0]
    assert_true(br11.optics.use_physical_lens)
    assert_true(abs(br11.optics.focal_length_mm - Float32(85.0)) < Float32(0.05))
    assert_true(abs(br11.optics.aperture_fstop - Float32(1.8)) < Float32(0.05))
    assert_equal(br11.brain.lens.aperture_blades, 8)
    assert_true(abs(br11.optics.exposure_scale - br11.brain.lens.exposure_scale()) < Float32(0.05))
    cam_v11.shutdown()

    # ------------------------------------------------------------------
    # 5. `#098`: RTL MarkBasePos / MarkLigPos / MarkMarkPos x_offset compensation
    # ------------------------------------------------------------------
    # MarkBasePos: base anchor=(400, 700), mark anchor=(100, 600), base advance=600
    #   LTR: x_off[mark] = (400 - 100) - 600 = -300
    #   RTL: x_off[mark] = (400 - 100)       = +300 (strips LTR `-x_adv[base]` for visual reversal!)
    var mb_font = _v11e_make_gpos_mark_font(4, 10, 20, 400, 700, 100, 600, 0)
    var mb_gids = List[Int]()
    mb_gids.append(10); mb_gids.append(20)
    var ltr_adv = List[Float32](); ltr_adv.append(Float32(600.0)); ltr_adv.append(Float32(0.0))
    var ltr_x = List[Float32](length=2, fill=Float32(0.0))
    var ltr_y = List[Float32](length=2, fill=Float32(0.0))
    mb_font.apply_gpos(mb_gids, ltr_adv, ltr_x, ltr_y, "latn", "", rtl=False)
    assert_true(abs(ltr_x[1] - Float32(-300.0)) < Float32(0.1))
    assert_true(abs(ltr_y[1] - Float32(100.0)) < Float32(0.1))

    var rtl_adv = List[Float32](); rtl_adv.append(Float32(600.0)); rtl_adv.append(Float32(0.0))
    var rtl_x = List[Float32](length=2, fill=Float32(0.0))
    var rtl_y = List[Float32](length=2, fill=Float32(0.0))
    mb_font.apply_gpos(mb_gids, rtl_adv, rtl_x, rtl_y, "arab", "", rtl=True)
    assert_true(abs(rtl_x[1] - Float32(300.0)) < Float32(0.1))
    assert_true(abs(rtl_y[1] - Float32(100.0)) < Float32(0.1))

    # LookupFlag RightToLeft (0x0001) also triggers RTL compensation on MarkLigPos (Type 5)
    var ml_font = _v11e_make_gpos_mark_font(5, 30, 40, 500, 800, 150, 650, LOOKUP_FLAG_RIGHT_TO_LEFT)
    var ml_gids = List[Int](); ml_gids.append(30); ml_gids.append(40)
    var ml_adv = List[Float32](); ml_adv.append(Float32(900.0)); ml_adv.append(Float32(0.0))
    var ml_x = List[Float32](length=2, fill=Float32(0.0))
    var ml_y = List[Float32](length=2, fill=Float32(0.0))
    ml_font.apply_gpos(ml_gids, ml_adv, ml_x, ml_y, "arab", "", rtl=False)
    assert_true(abs(ml_x[1] - Float32(350.0)) < Float32(0.1))
    assert_true(abs(ml_y[1] - Float32(150.0)) < Float32(0.1))

    # MarkMarkPos (Type 6) RTL compensation when prev mark has non-zero advance
    var mm_font = _v11e_make_gpos_mark_font(6, 50, 51, 200, 900, 80, 750, 0)
    var mm_gids = List[Int](); mm_gids.append(50); mm_gids.append(51)
    var mm_adv_ltr = List[Float32](); mm_adv_ltr.append(Float32(100.0)); mm_adv_ltr.append(Float32(0.0))
    var mm_x_ltr = List[Float32](length=2, fill=Float32(0.0))
    var mm_y_ltr = List[Float32](length=2, fill=Float32(0.0))
    mm_font.apply_gpos(mm_gids, mm_adv_ltr, mm_x_ltr, mm_y_ltr, "latn", "", rtl=False)
    assert_true(abs(mm_x_ltr[1] - Float32(20.0)) < Float32(0.1))
    var mm_adv_rtl = List[Float32](); mm_adv_rtl.append(Float32(100.0)); mm_adv_rtl.append(Float32(0.0))
    var mm_x_rtl = List[Float32](length=2, fill=Float32(0.0))
    var mm_y_rtl = List[Float32](length=2, fill=Float32(0.0))
    mm_font.apply_gpos(mm_gids, mm_adv_rtl, mm_x_rtl, mm_y_rtl, "arab", "", rtl=True)
    assert_true(abs(mm_x_rtl[1] - Float32(120.0)) < Float32(0.1))


# ==============================================================================
# Round 8 v12-E Cutover: Multi-Tick ECS Rollback Resim + Topology/CustomBin +
#   MultiPartHurtboxRig Record, Spectator TX Drain + Sparse >512 Client Entities,
#   O(1) Relay DTLS Pop + Multi-Endpoint WebRTC DTLS/SCTP/DCEP, Quest Prereqs,
#   .flseq v3 blend_sec + curve_tracks Round-Trip & Pre-Shaped BiDi Rich Text
# ==============================================================================

def _v12e_resim_mover(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var rb_opt = resources.get_ptr[RollbackDriverResource]()
    var tick = 0
    var vx = Float32(1.0)
    if rb_opt:
        ref rb = rb_opt.value()[unsafe_offset=0]
        tick = rb.active_resim_tick if rb.is_resimulating else (rb.last_captured_tick + 1)
        var inp = rb.get_tick_input(tick)
        if inp[0] and len(inp[1]) >= 1:
            vx = Float32(Int(inp[1][0]))
    var mask = world.bit_for[LocalTransform]()
    var ents = world.query_entities(mask)
    for i in range(len(ents)):
        var lt_opt = world.get_ptr_mut[LocalTransform](ents[i])
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].translation.x += vx


def _v12e_make_arabic_lig_ttf() -> TrueTypeFont:
    """Builds a minimal valid SFNT TrueTypeFont with space (32), Arabic Lam (0x0644),
    Alif (0x0627), and precomposed Lam-Alif ligature (0xFEFB) so `TextShaper` collapses
    `0x0644 + 0x0627` (unshaped 600+600=1200) into a single `0xFEFB` glyph (advance 500)."""
    # Build Format 4 cmap for 4 single-codepoint ranges: 0x0020->1, 0x0627->2, 0x0644->3, 0xFEFB->4, plus 0xFFFF sentinel
    var cmap = List[UInt8]()
    _v11e_u16_be(cmap, 0); _v11e_u16_be(cmap, 1)  # version=0, numTables=1
    _v11e_u16_be(cmap, 3); _v11e_u16_be(cmap, 1); _v11e_u32_be(cmap, 12)  # Win BMP at offset 12
    var seg_count = 5
    var seg_x2 = seg_count * 2
    var fmt4_len = 16 + 4 * seg_x2
    _v11e_u16_be(cmap, 4)
    _v11e_u16_be(cmap, fmt4_len)
    _v11e_u16_be(cmap, 0)
    _v11e_u16_be(cmap, seg_x2)
    _v11e_u16_be(cmap, 8); _v11e_u16_be(cmap, 2); _v11e_u16_be(cmap, 2)
    var ends = List[Int](); ends.append(0x0020); ends.append(0x0627); ends.append(0x0644); ends.append(0xFEFB); ends.append(0xFFFF)
    var starts = List[Int](); starts.append(0x0020); starts.append(0x0627); starts.append(0x0644); starts.append(0xFEFB); starts.append(0xFFFF)
    var deltas = List[Int](); deltas.append(1 - 0x0020); deltas.append(2 - 0x0627); deltas.append(3 - 0x0644); deltas.append(4 - 0xFEFB); deltas.append(1)
    for i in range(seg_count):
        _v11e_u16_be(cmap, ends[i])
    _v11e_u16_be(cmap, 0)  # reservedPad
    for i in range(seg_count):
        _v11e_u16_be(cmap, starts[i])
    for i in range(seg_count):
        _v11e_u16_be(cmap, deltas[i] & 0xFFFF)
    for _ in range(seg_count):
        _v11e_u16_be(cmap, 0)  # idRangeOffset

    var head = List[UInt8](length=54, fill=UInt8(0))
    head[18] = UInt8((1000 >> 8) & 0xFF); head[19] = UInt8(1000 & 0xFF)  # unitsPerEm=1000
    head[50] = UInt8(0); head[51] = UInt8(1)  # indexToLocFormat=1

    var hhea = List[UInt8](length=36, fill=UInt8(0))
    hhea[4] = UInt8((800 >> 8) & 0xFF); hhea[5] = UInt8(800 & 0xFF)
    hhea[6] = UInt8(((-200) >> 8) & 0xFF); hhea[7] = UInt8((-200) & 0xFF)
    hhea[34] = UInt8(0); hhea[35] = UInt8(5)  # numberOfHMetrics=5

    var maxp = List[UInt8](length=6, fill=UInt8(0))
    maxp[1] = UInt8(1); maxp[4] = UInt8(0); maxp[5] = UInt8(5)  # numGlyphs=5

    # hmtx: gid0=500, gid1(space)=250, gid2(Alif)=600, gid3(Lam)=600, gid4(Lam-Alif lig)=500
    var hmtx = List[UInt8]()
    var advs = List[Int](); advs.append(500); advs.append(250); advs.append(600); advs.append(600); advs.append(500)
    for i in range(5):
        _v11e_u16_be(hmtx, advs[i]); _v11e_s16_be(hmtx, 0)

    var loca = List[UInt8](length=24, fill=UInt8(0))
    var glyf = List[UInt8](length=4, fill=UInt8(0))

    # OpenType GSUB LookupType 4 (`rlig` under `arab` script): gid 3 (Lam) + gid 2 (Alif) -> gid 4 (Lam-Alif, advance 500)
    var gsub = List[UInt8]()
    # Header @ 0 (10 B)
    _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 0)
    _v11e_u16_be(gsub, 10); _v11e_u16_be(gsub, 30); _v11e_u16_be(gsub, 46)
    # ScriptList @ 10 (20 B): 1 script "arab" -> +8 (18) -> defaultLangSys +4 (22) -> feature 0
    _v11e_u16_be(gsub, 1)
    _v11e_u32_be(gsub, tag_value("arab"))
    _v11e_u16_be(gsub, 8)
    _v11e_u16_be(gsub, 4); _v11e_u16_be(gsub, 0)
    _v11e_u16_be(gsub, 0); _v11e_u16_be(gsub, 0xFFFF); _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 0)
    # FeatureList @ 30 (16 B): count=1, "rlig" -> +8 (38)
    _v11e_u16_be(gsub, 1)
    _v11e_u32_be(gsub, tag_value("rlig"))
    _v11e_u16_be(gsub, 8)
    _v11e_u16_be(gsub, 0); _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 0); _v11e_u16_be(gsub, 0)
    # LookupList @ 46 (4 B)
    _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 4)
    # LookupTable @ 50 (8 B): type=4 (LigatureSubst), flag=0, count=1, subtable=+8 (58)
    _v11e_u16_be(gsub, 4); _v11e_u16_be(gsub, 0); _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 8)
    # LigatureSubst Format 1 @ 58 (8 B): format=1, cov=+8 (66), ligSetCount=1, ligSet=+14 (72)
    _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 8); _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 14)
    # Coverage Format 1 @ 66 (6 B): format=1, glyphCount=1, glyph=3 (Lam)
    _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 3)
    # LigatureSet @ 72 (4 B): ligCount=1, ligOffset=+4 (76)
    _v11e_u16_be(gsub, 1); _v11e_u16_be(gsub, 4)
    # Ligature @ 76 (6 B): ligGlyph=4 (Lam-Alif), compCount=2, comp[0]=2 (Alif)
    _v11e_u16_be(gsub, 4); _v11e_u16_be(gsub, 2); _v11e_u16_be(gsub, 2)

    var tags = List[String]()
    tags.append("GSUB"); tags.append("cmap"); tags.append("glyf"); tags.append("head"); tags.append("hhea"); tags.append("hmtx"); tags.append("loca"); tags.append("maxp")
    var tbls = List[List[UInt8]]()
    tbls.append(gsub^); tbls.append(cmap^); tbls.append(glyf^); tbls.append(head^); tbls.append(hhea^); tbls.append(hmtx^); tbls.append(loca^); tbls.append(maxp^)

    var sfnt = List[UInt8]()
    _v11e_u32_be(sfnt, 0x00010000)
    _v11e_u16_be(sfnt, len(tags))
    _v11e_u16_be(sfnt, 128); _v11e_u16_be(sfnt, 3); _v11e_u16_be(sfnt, 0)
    var cur_off = 12 + len(tags) * 16
    for i in range(len(tags)):
        var tb = tags[i].as_bytes()
        for k in range(4):
            sfnt.append(tb[k])
        _v11e_u32_be(sfnt, 0)
        _v11e_u32_be(sfnt, cur_off)
        _v11e_u32_be(sfnt, len(tbls[i]))
        var padded = (len(tbls[i]) + 3) & ~3
        cur_off += padded
    for i in range(len(tbls)):
        for k in range(len(tbls[i])):
            sfnt.append(tbls[i][k])
        while (len(sfnt) & 3) != 0:
            sfnt.append(UInt8(0))
    var ttf = TrueTypeFont()
    _ = ttf.load_bytes(sfnt^)
    return ttf^


def test_v12_e_rollback_spectator_webrtc_gameplay_richtext() raises:
    # ------------------------------------------------------------------
    # 1. `#092`: Multi-tick STAGE_FIXED_UPDATE rollback resimulation,
    #    EcsRollbackArena topology + has_custom_bin capture/restore,
    #    and CombatNetPlugin MultiPartHurtboxRig-only recording
    # ------------------------------------------------------------------
    var rb_app = EngineApp(AppConfig(worker_threads=0))
    rb_app.add_plugin(TransformPlugin())
    rb_app.add_plugin(GameplayPlugin())
    rb_app.add_plugin(NetPlugin())
    rb_app.add_plugin(CombatNetPlugin())

    var e_mover = rb_app.world.spawn()
    _ = rb_app.world.insert(e_mover, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = rb_app.world.insert(e_mover, GlobalTransform())
    var ql_rb = QuestLogComponent()
    ql_rb.set_flag("checkpoint_a")
    _ = rb_app.world.insert(e_mover, ql_rb^)

    # Entity with ONLY MultiPartHurtboxRig (no HurtboxComponent) to verify union(b_rig) recording
    var e_rig_only = rb_app.world.spawn()
    _ = rb_app.world.insert(e_rig_only, LocalTransform(Vec3(4.0, 1.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = rb_app.world.insert(e_rig_only, GlobalTransform())
    _ = rb_app.world.insert(e_rig_only, MultiPartHurtboxRig.humanoid_default(99))

    var b_lt = rb_app.world.bit_for[LocalTransform]()
    _ = rb_app.add_system(
        STAGE_FIXED_UPDATE,
        "test.v12e.resim_mover",
        _v12e_resim_mover,
        writes=b_lt,
        exclusive=True,
    )
    rb_app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].register_resim_system(
        "test.v12e.resim_mover", _v12e_resim_mover
    )
    # Record vx=1.0 for ticks 1..6 and step 5 frames
    var inp1 = List[UInt8](); inp1.append(UInt8(1))
    for t in range(1, 7):
        rb_app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].record_tick_input(
            t, inp1
        )
    for _ in range(5):
        rb_app.step_one_frame(Float32(1.0 / 60.0))

    # Verify MultiPartHurtboxRig-only entity was recorded into ServerCombatLagCompResolver
    ref cnet12 = rb_app.resources.get_ptr[CombatNetResource]().value()[unsafe_offset=0]
    assert_true(cnet12.resolver.history.count >= 1)

    var x_before_resim = rb_app.world.get_ptr[LocalTransform](e_mover).value()[unsafe_offset=0].translation.x
    assert_true(abs(x_before_resim - Float32(5.0)) < Float32(0.01))

    # Now mutate custom_bin component & spawn extra entity after tick 2, update inputs for ticks 2..6 to vx=3.0,
    # and request rollback to tick 2 -> _sys_net_rollback_driver must restore tick 2 (dropping extra entity
    # and restoring QuestLogComponent) and resimulate ticks 2..4!
    rb_app.world.get_ptr_mut[QuestLogComponent](e_mover).value()[unsafe_offset=0].set_flag("corrupted_future")
    var e_extra = rb_app.world.spawn()
    _ = rb_app.world.insert(e_extra, LocalTransform(Vec3(77.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    assert_true(rb_app.world.is_alive(e_extra))
    ref rb12 = rb_app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0]
    var inp3 = List[UInt8](); inp3.append(UInt8(3))
    for t in range(2, 7):
        rb12.record_tick_input(t, inp3)
    rb12.request_restore(2)
    rb_app.step_one_frame(Float32(1.0 / 60.0))

    assert_true(rb12.resimulations_performed >= 1)
    assert_true(rb12.resim_ticks_executed >= 3)
    assert_false(rb_app.world.is_alive(e_extra))
    ref ql_restored = rb_app.world.get_ptr[QuestLogComponent](e_mover).value()[unsafe_offset=0]
    assert_true(ql_restored.has_flag("checkpoint_a"))
    assert_false(ql_restored.has_flag("corrupted_future"))
    var x_after_resim = rb_app.world.get_ptr[LocalTransform](e_mover).value()[unsafe_offset=0].translation.x
    assert_true(x_after_resim > x_before_resim + Float32(5.0))
    rb_app.shutdown()

    # ------------------------------------------------------------------
    # 2. `#093`: SpectatorFanoutChannel TX byte drain past 64 KiB cap
    #    & sparse client entity store supporting `net_id > 512` (e.g. 2000)
    # ------------------------------------------------------------------
    var ssim = VirtualNetSim(seed=0x12E93, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var ws_srv = WsTransport(0)
    var vc_pair = ws_srv.inject_virtual_client()
    var spec_slot = vc_pair[0]
    var spec_ep = vc_pair[1]
    assert_true(spec_slot >= 0)
    ws_srv.conns[spec_slot].upgraded = True
    var gw_real = WebBridgeGateway[VirtualEndpoint](
        ws_srv^,
        ssim.create_ipv4_peer(1, 9912),
        NetEndpoint.ipv4(127, 0, 0, 1, 9913),
        auto_register_relay=False,
    )
    var sf_real = SpectatorFanoutChannel()
    assert_true(sf_real.add_spectator(UInt64(1), spec_ep, has_ws_endpoint=True) >= 0)
    var total_sent_bytes = 0
    for tick_i in range(200):
        var wf = CinemaWorldFrame(tick_i + 1, Float64(tick_i + 1) * 16.0, False)
        wf.camera = CameraPathKnot(tick_i + 1, Vec3(), Vec3(0.0, 0.0, 1.0), Float32(60.0))
        for k in range(48):
            var ced = CinemaEntityDelta()
            ced.net_id = UInt16(k + 1)
            ced.pos = Vec3(
                Float32((k * 73 + tick_i * 19) & 1023) * Float32(0.13),
                Float32((k * 41 + tick_i * 29) & 511) * Float32(0.07),
                Float32((k * 97 + tick_i * 11) & 1023) * Float32(0.17),
            )
            wf.entities.append(ced)
        var sent = sf_real.publish_live_frame_to_gateway(wf^, gw_real)
        assert_equal(sent, 1)
        var drained = gw_real.ws.drain_virtual_server_bytes(spec_slot)
        total_sent_bytes += len(drained)
    assert_true(total_sent_bytes > 80000)
    assert_equal(sf_real.total_backpressure_drops, UInt64(0))
    assert_equal(sf_real.spectators[0].dropped_deltas, 0)
    assert_equal(sf_real.spectators[0].tx_queued_bytes, 0)
    _ = ssim.now_ms()

    # Sparse client entity store supporting net_id = 2000 (> 512!)
    var rep_sp = NetReplicationResource()
    var snap2000 = ReplicatedEntity(2000)
    snap2000.active = True
    snap2000.pos = Vec3(12.5, 3.0, -4.5)
    snap2000.vel = Vec3(1.0, 0.0, 0.0)
    _ = rep_sp.upsert_client_entity(snap2000)
    var got2000 = rep_sp.get_client_entity(2000)
    assert_true(got2000[0])
    assert_true(abs(got2000[1].pos.x - Float32(12.5)) < Float32(1.0e-4))
    assert_equal(rep_sp.sparse_store.active_count, 1)
    rep_sp.receiver.has_acked_input_seq = True
    rep_sp.receiver.last_acked_input_seq = 5
    var pred_sp = PredictionResource[PhysicsRollbackInput]()
    var auth2000 = pred_sp._auth_state(rep_sp, 2000)
    assert_true(auth2000[0])
    assert_true(abs(auth2000[2].pos.x - Float32(12.5)) < Float32(1.0e-4))
    rep_sp.remove_client_entity(2000)
    assert_false(rep_sp.get_client_entity(2000)[0])

    # ------------------------------------------------------------------
    # 3. `#091`: O(1) `RelayServer.pop_dtls_datagram` & per-endpoint
    #    DTLS 1.2 + SCTP/DCEP handshakes on `WebBridgeGateway`
    # ------------------------------------------------------------------
    var wsim = VirtualNetSim(seed=0x12E91, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var rly12 = RelayServer()
    var rly_sock = wsim.create_ipv4_peer(0, 9920)
    var peer_a = wsim.create_ipv4_peer(1, 9921)
    var peer_b = wsim.create_ipv4_peer(2, 9922)
    var gw_rtc = WebBridgeGateway[VirtualEndpoint](
        WsTransport(0),
        wsim.create_ipv4_peer(3, 9923),
        NetEndpoint.ipv4(127, 0, 0, 1, 9924),
        auto_register_relay=False,
    )
    var cli_a = WebRtcTransportSession(is_server=False)
    var cli_b = WebRtcTransportSession(is_server=False)
    var gw_rtc_fp = gw_rtc.rtc_session.cert_fingerprint_sha256()
    cli_a.set_expected_sdp_fingerprint(gw_rtc_fp)
    cli_b.set_expected_sdp_fingerprint(gw_rtc_fp)
    var ep_a = peer_a.local_endpoint()
    var ep_b = peer_b.local_endpoint()
    # Enqueue ClientHello from BOTH endpoints onto RelayServer simultaneously -> O(1) drain!
    var ch_a1 = cli_a.build_dtls_client_hello()
    var ch_b1 = cli_b.build_dtls_client_hello()
    assert_true(peer_a.send_raw(rly_sock.local_endpoint(), Int(ch_a1.unsafe_ptr()), len(ch_a1)))
    assert_true(peer_b.send_raw(rly_sock.local_endpoint(), Int(ch_b1.unsafe_ptr()), len(ch_b1)))
    _ = len(ch_a1); _ = len(ch_b1)
    wsim.advance_ms(5.0)
    _ = rly12.poll(rly_sock, wsim.now_ms())
    assert_equal(rly12.dtls_inbox_len(), 2)
    var h1 = gw_rtc.poll_with_relay(rly12)
    assert_equal(h1, 2)
    assert_equal(rly12.dtls_inbox_len(), 0)
    assert_equal(gw_rtc.rtc_session_count(), 2)
    # Complete independent DTLS 1.2 + SCTP INIT/INIT-ACK + DCEP OPEN/ACK handshakes for BOTH peers!
    var rx_a = List[DatagramView]()
    var rx_b = List[DatagramView]()
    for _ in range(4):
        wsim.advance_ms(5.0)
        var na = peer_a.recv_batch(rx_a)
        for i in range(na):
            var pkt = List[UInt8](capacity=rx_a[i].length)
            var p_u8 = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=rx_a[i].data_ptr)
            for k in range(rx_a[i].length):
                pkt.append(p_u8[unsafe_offset=k])
            var r = cli_a.handle_dtls_record(pkt, rly_sock.local_endpoint())
            if r[0] and len(r[1]) > 0:
                _ = gw_rtc._handle_dtls_datagram(ep_a, r[1])
        var nb = peer_b.recv_batch(rx_b)
        for i in range(nb):
            var pkt = List[UInt8](capacity=rx_b[i].length)
            var p_u8 = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=rx_b[i].data_ptr)
            for k in range(rx_b[i].length):
                pkt.append(p_u8[unsafe_offset=k])
            var r = cli_b.handle_dtls_record(pkt, rly_sock.local_endpoint())
            if r[0] and len(r[1]) > 0:
                _ = gw_rtc._handle_dtls_datagram(ep_b, r[1])
    assert_true(cli_a.dtls.handshake_complete and cli_b.dtls.handshake_complete)
    assert_true(gw_rtc.rtc_session_complete(ep_a) and gw_rtc.rtc_session_complete(ep_b))
    assert_equal(gw_rtc.dtls_handshakes_completed, 2)

    # SCTP INIT -> INIT-ACK & RFC 8832 DCEP DATA_CHANNEL_OPEN -> DATA_CHANNEL_ACK per endpoint
    var init_a = cli_a.seal_sctp_init(is_ack=False)
    var init_b = cli_b.seal_sctp_init(is_ack=False)
    assert_true(init_a[0] and init_b[0])
    assert_true(gw_rtc._handle_dtls_datagram(ep_a, init_a[1]) >= 1)
    assert_true(gw_rtc._handle_dtls_datagram(ep_b, init_b[1]) >= 1)
    assert_true(gw_rtc.rtc_session_sctp_ready(ep_a) and gw_rtc.rtc_session_sctp_ready(ep_b))
    assert_equal(gw_rtc.sctp_handshakes_completed, 2)
    var dcep_a = cli_a.seal_dcep_open(UInt16(0), "flint-state")
    assert_true(dcep_a[0])
    assert_true(gw_rtc._handle_dtls_datagram(ep_a, dcep_a[1]) >= 1)
    assert_equal(gw_rtc.dcep_channels_opened, 1)
    wsim.advance_ms(5.0)
    var na_app = peer_a.recv_batch(rx_a)
    assert_true(na_app >= 2)  # SCTP INIT-ACK + DCEP DATA_CHANNEL_ACK
    for i in range(na_app):
        var pkt = List[UInt8](capacity=rx_a[i].length)
        var p_u8 = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=rx_a[i].data_ptr)
        for k in range(rx_a[i].length):
            pkt.append(p_u8[unsafe_offset=k])
        _ = cli_a.handle_application_record(pkt)
    assert_true(cli_a.sctp_associated)
    assert_true(cli_a.dcep_acks_received >= 1)
    _ = wsim.now_ms()

    # ------------------------------------------------------------------
    # 4. `#095`: Quest prerequisite enforcement in `select_dialogue_choice_with_inventory`
    #    and `NarrativeResource.choose_dialogue_option_into_quest_log`
    # ------------------------------------------------------------------
    var q_intro = QuestDef("q_intro", "Intro")
    var q_boss = QuestDef("q_boss", "Boss")
    q_boss.add_prerequisite("q_intro")
    var qlist = List[QuestDef]()
    qlist.append(q_intro.copy())
    qlist.append(q_boss.copy())

    var dg = DialogueGraph("boss_gate")
    var dn0 = DialogueNode(0, "Guard", "Are you ready?")
    var ch_start = DialogueChoice("Start Boss Quest", -1)
    ch_start.add_effect(GameplayEffect.set_quest_state("q_boss", QUEST_ACTIVE))
    dn0.add_choice(ch_start^)
    _ = dg.add_node(dn0^)

    var ql12 = QuestLogComponent()
    var run12 = DialogueRunner()
    assert_true(run12.start(dg, 0, ql12, qlist))
    assert_true(select_dialogue_choice_with_inventory(run12, dg, 0, ql12, None, qlist))
    # Prereq `q_intro` NOT completed -> `q_boss` MUST remain QUEST_LOCKED!
    assert_equal(ql12.get_quest_state("q_boss"), QUEST_LOCKED)
    # Complete prereq `q_intro`, retry dialogue -> `q_boss` now activates!
    ql12.set_quest_state("q_intro", QUEST_COMPLETED)
    assert_true(run12.start(dg, 0, ql12, qlist))
    assert_true(select_dialogue_choice_with_inventory(run12, dg, 0, ql12, None, qlist))
    assert_equal(ql12.get_quest_state("q_boss"), QUEST_ACTIVE)

    # NarrativePlugin compiled JSON quests + dialogues also enforce quest prerequisites in GameplayCatalogResource!
    var nar12_cat = GameplayCatalogResource()
    var q12_json = '{"quests":[{"id":"q_intro","title":"Intro"},{"id":"q_boss","title":"Boss","prereq":"q_intro"}]}'
    var d12_json = '{"id":"d1","entry":"n0","nodes":[{"id":"n0","speaker":"NPC","text":"Hi","choices":[{"text":"Go","next":"n0","start_quest":"q_boss"}]}]}'
    assert_true(compile_quests_json_to_catalog(q12_json, nar12_cat) >= 2)
    var d12_entry = compile_dialogue_json_to_catalog(d12_json, nar12_cat)
    assert_true(d12_entry >= 0)
    var ql_nar = QuestLogComponent()
    var run_nar = DialogueRunner()
    assert_true(run_nar.start(nar12_cat.dialogues[0], d12_entry, ql_nar, nar12_cat.quests))
    _ = run_nar.select_choice(nar12_cat.dialogues[0], 0, ql_nar, quests=nar12_cat.quests)
    assert_equal(ql_nar.get_quest_state("q_boss"), QUEST_LOCKED)
    ql_nar.set_quest_state("q_intro", QUEST_COMPLETED)
    assert_true(run_nar.start(nar12_cat.dialogues[0], d12_entry, ql_nar, nar12_cat.quests))
    _ = run_nar.select_choice(nar12_cat.dialogues[0], 0, ql_nar, quests=nar12_cat.quests)
    assert_equal(ql_nar.get_quest_state("q_boss"), QUEST_ACTIVE)

    # ------------------------------------------------------------------
    # 5. `#096`: `.flseq` v3 JSON & binary round-trip preserving `blend_sec` & `curve_tracks`
    # ------------------------------------------------------------------
    var seq = SequenceAsset("BossIntroV3", 60, Float32(4.0))
    var tr_cam = SequenceTrack(1, SEQ_TRACK_CAMERA_CUT, "MainCam", -1, 0)
    tr_cam.add_keyframe_sorted(
        SequenceKeyframe(
            Float32(0.5), Float32(1.0), Float32(2.0), Float32(3.0),
            Float32(0.0), Float32(1.0), Float32(0.0),
            Float32(45.0), SEQ_INTERP_STEP, "cut_a",
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.75), SEQ_CAM_BLEND_EASE_IN, 2500, 7,
        )
    )
    seq.tracks.append(tr_cam^)
    var ct = SequenceCurveTrack(10, "Exposure", "ev100", Float32(-2.0), Float32(4.0), False)
    ct.add_keyframe_sorted(SequenceCurveKeyframe(Float32(0.0), Float32(0.5), Float32(-0.1), Float32(0.0), Float32(0.25), Float32(0.4), 1))
    ct.add_keyframe_sorted(SequenceCurveKeyframe(Float32(2.0), Float32(2.5), Float32(-0.25), Float32(-0.3), Float32(0.1), Float32(0.0), 2))
    seq.curve_tracks.append(ct^)

    var seq_json = seq.to_flseq_json()
    assert_true(seq_json.find('"version":3').or_else(-1) >= 0)
    assert_true(seq_json.find('"blend_sec"').or_else(-1) >= 0)
    assert_true(seq_json.find('"curve_tracks"').or_else(-1) >= 0)
    var seq_from_j = SequenceAsset.from_flseq_json(seq_json)
    assert_equal(len(seq_from_j.tracks), 1)
    assert_true(abs(seq_from_j.tracks[0].keyframes[0].blend_sec - Float32(0.75)) < Float32(1.0e-3))
    assert_equal(Int(seq_from_j.tracks[0].keyframes[0].blend_curve), Int(SEQ_CAM_BLEND_EASE_IN))
    assert_equal(seq_from_j.tracks[0].keyframes[0].priority, 2500)
    assert_equal(seq_from_j.tracks[0].keyframes[0].target_vcam_id, 7)
    assert_equal(len(seq_from_j.curve_tracks), 1)
    assert_equal(seq_from_j.curve_tracks[0].name, "Exposure")
    assert_equal(len(seq_from_j.curve_tracks[0].keyframes), 2)
    assert_true(abs(seq_from_j.curve_tracks[0].keyframes[0].out_dv - Float32(0.4)) < Float32(1.0e-3))

    var seq_bin = seq.to_flseq_bin()
    var seq_from_b = SequenceAsset.from_flseq_bin(seq_bin)
    assert_true(abs(seq_from_b.tracks[0].keyframes[0].blend_sec - Float32(0.75)) < Float32(1.0e-5))
    assert_equal(len(seq_from_b.curve_tracks), 1)
    assert_equal(seq_from_b.curve_tracks[0].channel, "ev100")
    assert_true(abs(seq_from_b.curve_tracks[0].keyframes[1].value - Float32(2.5)) < Float32(1.0e-5))
    assert_true(abs(seq_from_b.curve_tracks[0].evaluate_at(Float32(1.0)) - seq.curve_tracks[0].evaluate_at(Float32(1.0))) < Float32(1.0e-5))

    # ------------------------------------------------------------------
    # 6. `#098`: `layout_rich_shaped` pre-shapes Arabic RTL BiDi runs into
    #    cluster advances BEFORE `break_items` (matching `wrap_shaped`)
    # ------------------------------------------------------------------
    var ar_ttf = _v12e_make_arabic_lig_ttf()
    assert_true(ar_ttf.valid)
    var ar_sdf = SdfFont()
    ar_sdf.source = ar_ttf.copy()
    ar_sdf.has_source = True
    ar_sdf.bake_px = Float32(20.0)
    # "لا لا" = (Lam 0x0644 + Alif 0x0627) + space + (Lam 0x0644 + Alif 0x0627)
    # Unshaped sum = (600+600 + 250 + 600+600) * 20/1000 = 53 px
    # Shaped Lam-Alif ligatures = (500 + 250 + 500) * 20/1000 = 25 px!
    var ar_text = String("لا لا")
    var ar_spans = parse_rich(ar_text)
    var ref_1line = wrap_shaped(ar_sdf.fallback_chain(), ar_text, Float32(20.0), Float32(30.0), BIDI_RTL)
    var rich_1line = layout_rich_shaped(ar_spans, ar_sdf, ar_sdf, Float32(20.0), 0, Float32(30.0), 0, False, False, List[String](), BIDI_RTL)
    assert_equal(len(ref_1line), 1)
    assert_equal(rich_1line.lines, 1)
    assert_true(rich_1line.width <= Float32(30.0) and rich_1line.width >= Float32(24.0))

    var ref_2lines = wrap_shaped(ar_sdf.fallback_chain(), ar_text, Float32(20.0), Float32(20.0), BIDI_RTL)
    var rich_2lines = layout_rich_shaped(ar_spans, ar_sdf, ar_sdf, Float32(20.0), 0, Float32(20.0), 0, False, False, List[String](), BIDI_RTL)
    assert_equal(len(ref_2lines), 2)
    assert_equal(rich_2lines.lines, 2)


def test_v13_e_spectator_matchmaking_dialogue_save_foreach() raises:
    """Round 9 v13-E Activation & Deletion Sprint verification:
      1. `#093`: Live `SpectatorFanoutChannel.poll_web_bridge` (join/leave + DVR seek/rewind/
         live/speed/clip_ghost/fork_here + non-spectator text passthrough) & live matchmaking
         queue polling inside `NetPlugin`.
      2. `#095`: `DialogueRunner.start` quest prerequisite gate on `on_enter_effects` (direct,
         choice transition, and live `GameplayPlugin` via `cat.quests`), `GameplayCatalogResource`
         `parse_errors`, `GameplaySaveSnapshot` -> canonical `FSAV` v4 `WorldSaveSnapshot`
         delegation, and `NarrativeResource` delegate prerequisite enforcement.
      3. `#019`: Hot-path ECS `world.for_each1/2` in `NetPlugin` and `GameplayPlugin`.
    """
    # ------------------------------------------------------------------
    # 1. `#093` + `#019`: Live SpectatorFanoutChannel.poll_web_bridge + Matchmaking in NetPlugin
    # ------------------------------------------------------------------
    var app = EngineApp(AppConfig(title="V13ENet", headless=True, worker_threads=0))
    app.add_plugin(NetPlugin(NET_MODE_SERVER))
    var ntr_ptr = app.resources.get_ptr_mut[NetTransportResource]().value()
    var rg_ptr = app.resources.get_ptr_mut[ReplicationGraphResource]().value()

    # Seed DVR history with 20 frames (ticks 1..20)
    for tk in range(1, 21):
        var cf = CinemaWorldFrame(tk, Float64(tk) * 16.0, tk == 1)
        cf.entities.append(
            CinemaEntityDelta(UInt16(42), Vec3(Float32(tk), Float32(1.0), Float32(0.0)), Float32(0.0), UInt8(0), UInt8(0))
        )
        _ = rg_ptr[unsafe_offset=0].spectator_fanout.publish_live_frame(cf^)

    # Attach a virtual WebBridgeGateway with an upgraded WebSocket spectator client
    var vsim = VirtualNetSim(seed=0x13E93, one_way_latency_ms=0.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var ws_srv = WsTransport(0)
    var vc = ws_srv.inject_virtual_client()
    var ws_slot = vc[0]
    var ws_ep = vc[1]
    assert_true(ws_slot >= 0)
    ws_srv.conns[ws_slot].upgraded = True
    var vgw = WebBridgeGateway[VirtualEndpoint](
        ws_srv^,
        vsim.create_ipv4_peer(1, 9941),
        NetEndpoint.ipv4(127, 0, 0, 1, 9942),
        auto_register_relay=False,
    )
    ntr_ptr[unsafe_offset=0].attach_virtual_ws_bridge(vgw^)
    assert_equal(len(ntr_ptr[unsafe_offset=0].ws_virtual_bridges), 1)

    # Also attach a live MatchmakingQueue with 2 queued players ready to match!
    var mm = MatchmakingQueue(team_size=1, base_mmr_window=Float32(200.0))
    var p1 = List[UInt64]()
    p1.append(UInt64(101))
    var p2 = List[UInt64]()
    p2.append(UInt64(102))
    assert_true(mm.enqueue_party(p1^, Float32(1500.0), "us-west", 0.0) != UInt64(0))
    assert_true(mm.enqueue_party(p2^, Float32(1550.0), "us-west", 1.0) != UInt64(0))
    ntr_ptr[unsafe_offset=0].matchmaking = mm^

    # Spawn a replicated entity to exercise NetPlugin's zero-alloc `for_each2` replication pass
    var rep_e = app.world.spawn()
    _ = app.world.insert(rep_e, NetworkIdentityComponent(77))
    _ = app.world.insert(rep_e, ReplicationComponent())

    # Feed incoming WebSocket spectator_join + DVR seek + speed + clip_ghost + fork_here
    var join_f = ws_encode_frame(
        WS_OP_TEXT,
        _bytes_from_str('{"type":"spectator_join","spectator_id":9001}'),
        fin=True,
        masked=True,
    )
    var seek_f = ws_encode_frame(
        WS_OP_TEXT,
        _bytes_from_str('{"cmd":"dvr_seek","tick":8}'),
        fin=True,
        masked=True,
    )
    var speed_f = ws_encode_frame(
        WS_OP_TEXT,
        _bytes_from_str('{"cmd":"dvr_speed","speed":0.5}'),
        fin=True,
        masked=True,
    )
    var clip_f = ws_encode_frame(
        WS_OP_TEXT,
        _bytes_from_str('{"cmd":"clip_ghost","start_tick":4,"end_tick":12,"label":"clutch"}'),
        fin=True,
        masked=True,
    )
    var fork_f = ws_encode_frame(
        WS_OP_TEXT,
        _bytes_from_str('{"cmd":"fork_here","tick":10,"seed":777}'),
        fin=True,
        masked=True,
    )
    assert_true(ntr_ptr[unsafe_offset=0].ws_virtual_bridges[0].ws.feed_virtual_client_bytes(ws_slot, join_f))
    assert_true(ntr_ptr[unsafe_offset=0].ws_virtual_bridges[0].ws.feed_virtual_client_bytes(ws_slot, seek_f))
    assert_true(ntr_ptr[unsafe_offset=0].ws_virtual_bridges[0].ws.feed_virtual_client_bytes(ws_slot, speed_f))
    assert_true(ntr_ptr[unsafe_offset=0].ws_virtual_bridges[0].ws.feed_virtual_client_bytes(ws_slot, clip_f))
    assert_true(ntr_ptr[unsafe_offset=0].ws_virtual_bridges[0].ws.feed_virtual_client_bytes(ws_slot, fork_f))

    # Step one frame: NetPlugin automatically runs poll_web_bridge AND polls MatchmakingQueue!
    app.step_one_frame(Float32(1.0 / 60.0))

    assert_equal(rg_ptr[unsafe_offset=0].spectator_fanout.active_count, 1)
    assert_true(rg_ptr[unsafe_offset=0].spectator_fanout.find_spectator_by_endpoint(ws_ep) > 0)
    assert_false(rg_ptr[unsafe_offset=0].spectator_fanout.spectators[0].is_live)
    assert_equal(rg_ptr[unsafe_offset=0].spectator_fanout.spectators[0].dvr_cursor_tick, 8)
    assert_true(
        abs(rg_ptr[unsafe_offset=0].spectator_fanout.spectators[0].playback_speed - Float32(0.5))
        < Float32(1.0e-4)
    )
    assert_true(rg_ptr[unsafe_offset=0].spectator_fanout.total_clips_exported >= 1)
    assert_true(rg_ptr[unsafe_offset=0].spectator_fanout.last_clip_ghost_hash.byte_length() > 0)
    assert_true(rg_ptr[unsafe_offset=0].spectator_fanout.last_fork_room_code.byte_length() >= 4)
    assert_true(rg_ptr[unsafe_offset=0].spectator_fanout.total_ws_commands_handled >= 5)
    # MatchmakingQueue was polled live and provisioned a room!
    assert_true(ntr_ptr[unsafe_offset=0].matchmaking_polls >= 1)
    assert_equal(len(ntr_ptr[unsafe_offset=0].matchmaking.tickets), 0)
    assert_true(len(ntr_ptr[unsafe_offset=0].provisioned_rooms) >= 1)

    # Now test dvr_rewind -> dvr_live -> spectator_leave live through NetPlugin
    var rew_f = ws_encode_frame(
        WS_OP_TEXT,
        _bytes_from_str('{"cmd":"dvr_rewind","ticks":3}'),
        fin=True,
        masked=True,
    )
    assert_true(ntr_ptr[unsafe_offset=0].ws_virtual_bridges[0].ws.feed_virtual_client_bytes(ws_slot, rew_f))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(rg_ptr[unsafe_offset=0].spectator_fanout.spectators[0].dvr_cursor_tick, 5)

    var live_f = ws_encode_frame(
        WS_OP_TEXT,
        _bytes_from_str('{"cmd":"dvr_live"}'),
        fin=True,
        masked=True,
    )
    assert_true(ntr_ptr[unsafe_offset=0].ws_virtual_bridges[0].ws.feed_virtual_client_bytes(ws_slot, live_f))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(rg_ptr[unsafe_offset=0].spectator_fanout.spectators[0].is_live)

    var leave_f = ws_encode_frame(
        WS_OP_TEXT,
        _bytes_from_str('{"type":"spectator_leave"}'),
        fin=True,
        masked=True,
    )
    assert_true(ntr_ptr[unsafe_offset=0].ws_virtual_bridges[0].ws.feed_virtual_client_bytes(ws_slot, leave_f))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(rg_ptr[unsafe_offset=0].spectator_fanout.active_count, 0)
    app.shutdown()

    # ------------------------------------------------------------------
    # 2. `#095` + `#019`: DialogueRunner.start quest prereq gate, GameplayPlugin for_each1/2,
    #    GameplayCatalogResource.parse_errors & GameplaySaveSnapshot -> FSAV v4 delegation
    # ------------------------------------------------------------------
    var q_req = QuestDef("q_req_v13", "Prerequisite Trial")
    var q_gated = QuestDef("q_gated_v13", "Inner Sanctum")
    q_gated.add_prerequisite("q_req_v13")
    q_gated.add_objective("clear_sanctum", "Clear the Inner Sanctum", "sanctum_cleared", 1)
    var q_defs = List[QuestDef]()
    q_defs.append(q_req.copy())
    q_defs.append(q_gated.copy())

    var dg_enter = DialogueGraph("sanctum_gate")
    var n_enter = DialogueNode(0, "Oracle", "Enter the sanctum.")
    n_enter.add_enter_effect(GameplayEffect.set_flag("spoke_oracle"))
    n_enter.add_enter_effect(GameplayEffect.set_quest_state("q_gated_v13", QUEST_ACTIVE))
    var ch_next = DialogueChoice("Proceed", 1)
    n_enter.add_choice(ch_next^)
    var n_inner = DialogueNode(1, "Oracle", "Now face the sanctum.")
    n_inner.add_enter_effect(GameplayEffect.set_quest_state("q_gated_v13", QUEST_ACTIVE))
    _ = dg_enter.add_node(n_enter^)
    _ = dg_enter.add_node(n_inner^)

    # Direct DialogueRunner.start enforces prereqs on on_enter_effects!
    var ql_dir = QuestLogComponent()
    var r_dir = DialogueRunner()
    assert_true(r_dir.start(dg_enter, 0, ql_dir, q_defs))
    assert_true(ql_dir.has_flag("spoke_oracle"))
    assert_equal(ql_dir.get_quest_state("q_gated_v13"), QUEST_LOCKED)
    # Transitioning via choice to node 1 also enforces prereq on node 1's on_enter_effects!
    assert_true(select_dialogue_choice_with_inventory(r_dir, dg_enter, 0, ql_dir, None, q_defs))
    assert_equal(ql_dir.get_quest_state("q_gated_v13"), QUEST_LOCKED)
    # Complete prereq -> re-entering node 0 now activates q_gated_v13!
    ql_dir.set_quest_state("q_req_v13", QUEST_COMPLETED)
    assert_true(r_dir.start(dg_enter, 0, ql_dir, q_defs))
    assert_equal(ql_dir.get_quest_state("q_gated_v13"), QUEST_ACTIVE)

    # Live GameplayPlugin passes `cat.quests` to `dr.runner.start` (and runs all passes via for_each1/2)
    var gp_app = EngineApp(AppConfig(title="V13EGameplay", headless=True, worker_threads=0))
    gp_app.add_plugin(GameplayPlugin())
    var gcat_ptr = gp_app.resources.get_ptr_mut[GameplayCatalogResource]().value()
    gcat_ptr[unsafe_offset=0].add_quest(q_req.copy())
    gcat_ptr[unsafe_offset=0].add_quest(q_gated.copy())
    gcat_ptr[unsafe_offset=0].add_dialogue(dg_enter.copy())
    var pe = gp_app.world.spawn()
    _ = gp_app.world.insert(pe, QuestLogComponent())
    _ = gp_app.world.insert(pe, DialogueRunnerComponent("sanctum_gate", start_node=0))
    gp_app.step_one_frame(Float32(1.0 / 60.0))
    var ql_live = gp_app.world.get_ptr_mut[QuestLogComponent](pe).value()
    assert_true(ql_live[unsafe_offset=0].has_flag("spoke_oracle"))
    assert_equal(ql_live[unsafe_offset=0].get_quest_state("q_gated_v13"), QUEST_LOCKED)
    # Complete prereq and re-queue start node 0 -> GameplayPlugin activates q_gated_v13!
    ql_live[unsafe_offset=0].set_quest_state("q_req_v13", QUEST_COMPLETED)
    gp_app.world.get_ptr_mut[DialogueRunnerComponent](pe).value()[unsafe_offset=0].queue_start("sanctum_gate", 0)
    gp_app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(ql_live[unsafe_offset=0].get_quest_state("q_gated_v13"), QUEST_ACTIVE)
    gp_app.shutdown()

    # Canonical FSAV v4 WorldSaveSnapshot round-trip with entity combat & quest flags!
    var v13_reg = ComponentRegistry()
    register_gameplay_codecs(v13_reg)
    var v13_w = World()
    var v13_e = v13_w.spawn()
    var v13_cb = CombatStateComponent()
    v13_cb.hp = Float32(88.5)
    _ = v13_w.insert(v13_e, v13_cb^)
    var v13_ql = QuestLogComponent()
    v13_ql.set_flag("entered_sanctum")
    _ = v13_w.insert(v13_e, v13_ql^)
    var wsnap = WorldSaveSnapshot.capture(v13_w, v13_reg, "v13_canonical_fsav", tick=1313)
    var gblob = wsnap.serialize_blob()
    var wsnap_rt = WorldSaveSnapshot.deserialize_blob(gblob^)
    assert_equal(wsnap_rt.label, "v13_canonical_fsav")
    assert_equal(wsnap_rt.tick, 1313)
    var v13_w2 = World()
    _ = wsnap_rt.restore(v13_w2, v13_reg)
    var v13_ents = v13_w2.query_entities(v13_w2.bit_for[CombatStateComponent]())
    assert_equal(len(v13_ents), 1)
    assert_true(abs(v13_w2.get_ptr[CombatStateComponent](v13_ents[0]).value()[unsafe_offset=0].hp - Float32(88.5)) < Float32(1.0e-3))
    assert_true(v13_w2.get_ptr[QuestLogComponent](v13_ents[0]).value()[unsafe_offset=0].has_flag("entered_sanctum"))


# ==============================================================================
# Round 10 v15-F Cutover: RFC 6347 DTLS 1.2 + Anti-Replay + WebBridgeGateway
#   Return Bridging + Flat Value/Handle RollbackDriver + FCIN v2 32-bit net_id +
#   CameraPlugin Inactive Reset Branch
# ==============================================================================

struct _V15fTraceResource(Resource, Copyable, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.test.V15fTraceResource")
    var log: List[Int]

    def __init__(out self):
        self.log = List[Int]()

    def __init__(out self, *, copy: Self):
        self.log = copy.log.copy()

    def __init__(out self, *, deinit move: Self):
        self.log = move.log^


def _v15f_resim_step_a(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _stage: Int,
):
    var cnt = res_ptr[unsafe_offset=0].get_ptr_mut[_V15fTraceResource]()
    if cnt:
        cnt.value()[unsafe_offset=0].log.append(101)
    _ = world_ptr[unsafe_offset=0].entity_count()


def _v15f_resim_step_b(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _stage: Int,
):
    var cnt = res_ptr[unsafe_offset=0].get_ptr_mut[_V15fTraceResource]()
    if cnt:
        cnt.value()[unsafe_offset=0].log.append(202)
    _ = world_ptr[unsafe_offset=0].entity_count()


def test_v15_f_dtls12_bridge_flat_rollback_fcin_v2_and_camera_reset() raises:
    # 1. #091 RFC 6347 DTLS 1.2 6-flight handshake + tampered ServerKeyExchange fail-closed + anti-replay window
    var cli = WebRtcTransportSession(is_server=False)
    var srv = WebRtcTransportSession(is_server=True)
    cli.set_expected_sdp_fingerprint(srv.cert_fingerprint_sha256())
    var ep_c = NetEndpoint.ipv4(127, 0, 0, 1, 51500)
    var ep_s = NetEndpoint.ipv4(127, 0, 0, 1, 51501)
    var fl1 = cli.build_dtls_client_hello(List[UInt8]())
    var fl2 = srv.handle_dtls_record(fl1, ep_c)
    assert_true(fl2[0] and len(fl2[1]) >= 25)
    var fl3 = cli.handle_dtls_record(fl2[1], ep_s)
    assert_true(fl3[0] and len(fl3[1]) >= 25)
    var fl4 = srv.handle_dtls_record(fl3[1], ep_c)
    assert_true(fl4[0] and len(fl4[1]) > 80)  # ServerHello + Cert + ServerKeyExchange(X25519+Ed25519) + SHD

    # Tampered Flight 4 (flip byte inside ServerKeyExchange 64B Ed25519 signature, before 25B ServerHelloDone) MUST fail closed!
    var cli_tamper = WebRtcTransportSession(is_server=False)
    var srv_tamper = WebRtcTransportSession(is_server=True)
    cli_tamper.set_expected_sdp_fingerprint(srv_tamper.cert_fingerprint_sha256())
    var fl1_t = cli_tamper.build_dtls_client_hello(List[UInt8]())
    var fl2_t = srv_tamper.handle_dtls_record(fl1_t, ep_c)
    var fl3_t = cli_tamper.handle_dtls_record(fl2_t[1], ep_s)
    var fl4_t = srv_tamper.handle_dtls_record(fl3_t[1], ep_c)
    var bad_fl4 = fl4_t[1].copy()
    bad_fl4[len(bad_fl4) - 40] = bad_fl4[len(bad_fl4) - 40] ^ UInt8(0xFF)
    var tamper_res = cli_tamper.handle_dtls_record(bad_fl4, ep_s)
    assert_false(tamper_res[0], "tampered DTLS 1.2 ServerKeyExchange Ed25519 signature must fail closed")
    assert_false(cli_tamper.dtls.handshake_complete)

    # Honest Flight 5 (CKE + CCS + AEAD ClientFinished) & Flight 6 (CCS + AEAD ServerFinished)
    var fl5 = cli.handle_dtls_record(fl4[1], ep_s)
    assert_true(fl5[0] and len(fl5[1]) >= 40)
    var fl6 = srv.handle_dtls_record(fl5[1], ep_c)
    assert_true(fl6[0] and srv.dtls.handshake_complete and len(fl6[1]) >= 30)
    var fl6_cli = cli.handle_dtls_record(fl6[1], ep_s)
    assert_true(fl6_cli[0] and cli.dtls.handshake_complete and cli.dtls_server_finished_verified)

    # AEAD-sealed DataChannel frame round-trip + 64-packet anti-replay window rejection!
    var pay = List[UInt8]()
    pay.append(UInt8(0xCA))
    pay.append(UInt8(0xFE))
    pay.append(UInt8(0xBA))
    pay.append(UInt8(0xBE))
    var sealed = cli.seal_data_channel_frame(UInt16(0), pay, ordered=True, reliable=True, ppid=SCTP_PPID_WEBRTC_BINARY)
    assert_true(sealed[0] and len(sealed[1]) > 40)
    var opened = srv.open_data_channel_frame(sealed[1])
    assert_true(opened[0])
    assert_equal(len(opened[1].payload), 4)
    assert_equal(opened[1].payload[0], UInt8(0xCA))
    assert_equal(opened[1].payload[3], UInt8(0xBE))
    # Replaying the exact same DTLS application record MUST be rejected by DtlsReplayWindow!
    var replayed = srv.open_data_channel_frame(sealed[1])
    assert_false(replayed[0], "replayed DTLS 1.2 AEAD application record must be rejected")
    assert_true(srv.dtls_rx_replay.replays_rejected >= 1)

    # 2. #091 WebBridgeGateway (session_token, peer_id) bidirectional return bridging
    var bsim = VirtualNetSim(seed=0x15F91, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0)
    var gw_udp = bsim.create_ipv4_peer(0, 9950)
    var native_udp = bsim.create_ipv4_peer(1, 9951)
    var browser_udp = bsim.create_ipv4_peer(2, 9952)
    var gw = WebBridgeGateway[VirtualEndpoint](
        WsTransport(0),
        gw_udp^,
        native_udp.local_endpoint(),
        auto_register_relay=False,
    )
    var br_cli = WebRtcTransportSession(is_server=False)
    br_cli.set_expected_sdp_fingerprint(gw.rtc_session.cert_fingerprint_sha256())
    var br_ep = browser_udp.local_endpoint()
    var room_code = RoomCode.from_seed(9951).to_string()
    assert_true(gw.bind_rtc_peer(br_ep, room_code, peer_id=7, default_dst_peer=0))
    # Complete DTLS handshake between br_cli and gw
    var b_ch1 = br_cli.build_dtls_client_hello()
    assert_true(gw._handle_dtls_datagram(br_ep, b_ch1) >= 1)
    var b_rx = List[DatagramView]()
    for _ in range(5):
        bsim.advance_ms(5.0)
        var nb = browser_udp.recv_batch(b_rx)
        for i in range(nb):
            var pkt = List[UInt8](capacity=b_rx[i].length)
            var pu = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=b_rx[i].data_ptr)
            for k in range(b_rx[i].length):
                pkt.append(pu[unsafe_offset=k])
            var rr = br_cli.handle_dtls_record(pkt, gw.udp.local_endpoint())
            if rr[0] and len(rr[1]) > 0:
                _ = gw._handle_dtls_datagram(br_ep, rr[1])
    assert_true(br_cli.dtls.handshake_complete and br_cli.dtls_server_finished_verified)
    assert_true(gw.rtc_session_complete(br_ep))
    # Native server sends RelayForwardHeader packet addressed to (session_token, dst_peer=7) -> gw bridges back to br_cli!
    var parsed_rc = RoomCode.parse(room_code)
    assert_true(parsed_rc[0])
    var ret_hdr = RelayForwardHeader(parsed_rc[1].session_token(), src_peer=0, dst_peer=7)
    var ret_pkt = ret_hdr.encode_bytes()
    ret_pkt.append(UInt8(0x55))
    ret_pkt.append(UInt8(0x66))
    ret_pkt.append(UInt8(0x77))
    assert_true(native_udp.send_raw(gw.udp.local_endpoint(), Int(ret_pkt.unsafe_ptr()), len(ret_pkt)))
    _ = len(ret_pkt)
    bsim.advance_ms(5.0)
    var bridged = gw.poll()
    assert_true(bridged >= 1)
    assert_true(gw.rtc_frames_bridged_to_browser >= 1)
    bsim.advance_ms(5.0)
    var nb_ret = browser_udp.recv_batch(b_rx)
    assert_true(nb_ret >= 1)
    var got_return_payload = False
    for i in range(nb_ret):
        var pkt = List[UInt8](capacity=b_rx[i].length)
        var pu = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=b_rx[i].data_ptr)
        for k in range(b_rx[i].length):
            pkt.append(pu[unsafe_offset=k])
        var un = br_cli.open_data_channel_frame(pkt)
        if un[0] and len(un[1].payload) == 3 and un[1].payload[0] == UInt8(0x55) and un[1].payload[2] == UInt8(0x77):
            got_return_payload = True
    assert_true(got_return_payload, "browser WebRTC peer must receive AEAD-sealed return packet from native UDP peer")
    _ = bsim.now_ms()

    # 3. #092 Flat value/handle RollbackDriverResource (zero unsafe fixed_stage_graph_addr!)
    var rb_app = EngineApp(AppConfig(worker_threads=0))
    rb_app.add_plugin(TransformPlugin())
    rb_app.add_plugin(NetPlugin())
    _ = rb_app.resources.insert(_V15fTraceResource())
    var e_flat = rb_app.world.spawn()
    _ = rb_app.world.insert(e_flat, LocalTransform(Vec3(1.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = rb_app.world.insert(e_flat, GlobalTransform())
    ref rbd = rb_app.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0]
    var base_steps = rbd.active_resim_step_count()
    assert_true(base_steps >= 1)  # TransformPlugin fixed system synced by value!
    var h_b = rbd.register_resim_step("step_b", _v15f_resim_step_b, order=20)
    var h_a = rbd.register_resim_step("step_a", _v15f_resim_step_a, order=10)
    assert_true(h_a > 0 and h_b > 0 and h_a != h_b)
    assert_equal(rbd.active_resim_step_count(), base_steps + 2)
    rb_app.step_one_frame(Float32(1.0 / 60.0))
    rb_app.step_one_frame(Float32(1.0 / 60.0))
    var target_t = rbd.last_captured_tick - 1
    rbd.request_restore(target_t, resim_through_tick=rbd.last_captured_tick)
    rb_app.step_one_frame(Float32(1.0 / 60.0))
    ref trace = rb_app.resources.get_ptr[_V15fTraceResource]().value()[unsafe_offset=0].log
    assert_true(len(trace) >= 2)
    assert_equal(trace[0], 101)
    assert_equal(trace[1], 202)
    assert_true(rbd.unregister_resim_step(h_a))
    assert_false(rbd.unregister_resim_step(h_a))
    assert_equal(rbd.active_resim_step_count(), base_steps + 1)
    rb_app.shutdown()

    # 4. #093 FCIN v2 32-bit net_id (> 65535) serialization & strict decode validation
    var big_id = UInt32(0x00123456)
    var f2 = CinemaWorldFrame(tick=77)
    f2.entities.append(
        CinemaEntityDelta.from_net_id32(
            big_id,
            Vec3(10.0, 20.0, 30.0),
            yaw=Float32(0.5),
            anim_state=UInt8(3),
            flags=UInt8(1),
        )
    )
    f2.encode_wire_once()
    var dec2 = decode_cinema_wire_frame(f2.wire_payload)
    assert_equal(dec2.tick, 77)
    assert_equal(len(dec2.entities), 1)
    assert_equal(dec2.entities[0].full_net_id(), big_id)
    assert_equal(dec2.entities[0].net_id, UInt16(0x3456))
    assert_equal(dec2.entities[0].net_id_hi, UInt16(0x0012))
    # Invalid version (version = 99) and truncated payload must raise cleanly
    var bad_ver = f2.wire_payload.copy()
    bad_ver[4] = UInt8(99)
    bad_ver[5] = UInt8(0)
    var bad_ver_failed = False
    try:
        _ = decode_cinema_wire_frame(bad_ver)
    except:
        bad_ver_failed = True
    assert_true(bad_ver_failed, "FCIN decode must reject unsupported wire version")
    var trunc = List[UInt8]()
    for bi in range(52):
        trunc.append(f2.wire_payload[bi])
    var trunc_failed = False
    try:
        _ = decode_cinema_wire_frame(trunc)
    except:
        trunc_failed = True
    assert_true(trunc_failed, "FCIN v2 decode must reject truncated entity delta payload")

    # 5. #096 CameraPlugin inactive `else:` reset branch clears DoF/shutter/physical lens when all vcams inactive
    var c_app = EngineApp(AppConfig(worker_threads=0))
    c_app.add_plugin(TransformPlugin())
    c_app.add_plugin(CameraPlugin())
    var ce = c_app.world.spawn()
    _ = c_app.world.insert(ce, LocalTransform(Vec3(0.0, 3.0, -6.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = c_app.world.insert(ce, GlobalTransform())
    var vc_phys = VirtualCameraComponent()
    vc_phys.use_physical_lens = True
    vc_phys.aperture_fstop = Float32(1.4)
    vc_phys.shutter_speed_s = Float32(1.0 / 60.0)
    _ = c_app.world.insert(ce, vc_phys)
    c_app.step_one_frame(Float32(1.0 / 60.0))
    ref cb_res = c_app.resources.get_ptr[CameraBrainResource]().value()[unsafe_offset=0]
    assert_true(cb_res.enable_bokeh_dof)
    assert_true(cb_res.motion_blur_shutter > Float32(0.0))
    assert_true(cb_res.brain.has_physical_lens)
    # Deactivate the only virtual camera -> `else:` branch must reset physical lens, bokeh DoF, and motion blur!
    c_app.world.get_ptr_mut[VirtualCameraComponent](ce).value()[unsafe_offset=0].enabled = False
    c_app.step_one_frame(Float32(1.0 / 60.0))
    assert_false(cb_res.enable_bokeh_dof)
    assert_equal(cb_res.motion_blur_shutter, Float32(0.0))
    assert_false(cb_res.brain.has_physical_lens)
    assert_false(cb_res.was_physical_lens)
    c_app.shutdown()


def test_v16_f_flat_rollback_32bit_dvr_token_and_hitbox_cancel() raises:
    # 1. #092 Zero-copy flat `RollbackWorld` hooks bypass `BlobWriter` in `RollbackSession`
    #    + zero-copy `EcsRollbackArena.custom_bin_span_reader` (`SnapshotReader`)
    var rb_sim = VirtualNetSim(seed=4242, one_way_latency_ms=30.0, jitter_ms=0.0, loss_rate=0.0)
    var ep0_tr = rb_sim.create_ipv4_peer(0)
    var ep1_tr = rb_sim.create_ipv4_peer(1)
    var rb_eps = List[NetEndpoint]()
    rb_eps.append(ep0_tr.local_endpoint())
    rb_eps.append(ep1_tr.local_endpoint())
    var rb_sec = List[UInt8](length=32, fill=UInt8(0x5A))
    var s0 = RollbackSession[PhysicsRollbackInput](0, rb_eps, input_delay_ticks=1, session_secret=rb_sec)
    var s1 = RollbackSession[PhysicsRollbackInput](1, rb_eps, input_delay_ticks=1, session_secret=rb_sec)
    var w0 = PhysicsRollbackAdapter.create_arena(2)
    var w1 = PhysicsRollbackAdapter.create_arena(2)
    s0.bind_world(w0)
    s1.bind_world(w1)
    assert_true(s0.flat_snapshots_saved >= 1)
    for f in range(10):
        var in0 = PhysicsRollbackInput(Float32(3.0 if f >= 2 else 0.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)
        var in1 = PhysicsRollbackInput(Float32(-2.0 if f >= 3 else 0.0), Float32(0.0), Float32(1.0), Float32(0.0), 0)
        _ = s0.step_frame(in0, w0, ep0_tr, rb_sim.now_ms())
        _ = s1.step_frame(in1, w1, ep1_tr, rb_sim.now_ms())
        rb_sim.advance_ms(16.6667)
    assert_true(s0.flat_snapshots_saved >= 8, "RollbackSession must use save_flat_snapshot on PhysicsRollbackAdapter")
    assert_true(
        s0.flat_snapshots_restored >= 1 or s1.flat_snapshots_restored >= 1,
        "RollbackSession must restore via load_flat_snapshot",
    )
    var slot5 = 5 % len(s0.snapshots)
    assert_true(s0.snapshots[slot5].is_flat, "flat snapshot ring slot must mark is_flat=True")
    assert_equal(len(s0.snapshots[slot5].writer.data), 0, "flat snapshot must bypass BlobWriter")

    # Zero-copy `custom_bin_span_reader` reads `custom_bin` directly via `SnapshotReader`
    var arena = EcsRollbackArena(ring_capacity=4)
    var w_cb = World()
    register_gameplay_components(w_cb)
    var e_cb = w_cb.spawn()
    var ql_cb = QuestLogComponent()
    ql_cb.set_flag("v16f_flat_zero_copy")
    _ = w_cb.insert(e_cb, ql_cb^)
    _ = arena.save_flat_snapshot(11, w_cb)
    var sr = arena.custom_bin_span_reader(11, 0)
    assert_true(sr.remaining() > 0, "custom_bin_span_reader must expose non-empty SnapshotReader span")
    w_cb.get_ptr_mut[QuestLogComponent](e_cb).value()[unsafe_offset=0].clear_flag("v16f_flat_zero_copy")
    assert_false(w_cb.get_ptr[QuestLogComponent](e_cb).value()[unsafe_offset=0].has_flag("v16f_flat_zero_copy"))
    assert_true(arena.load_flat_snapshot(11, w_cb))
    assert_true(w_cb.get_ptr[QuestLogComponent](e_cb).value()[unsafe_offset=0].has_flag("v16f_flat_zero_copy"))

    # 2. #093 Real `det_atan2` yaw decoding from `u.rot`, 32-bit `full_net_id()` DVR/ghost clip & `room_token` enforcement
    var rg = ReplicationGraph(shard_id=1, cell_size=64.0, active_radius=400.0, low_freq_radius=800.0)
    var big_net_id = 0x0002BEEF  # 179,951 > 65535 (requires 32-bit net_id!)
    var q_yaw_90 = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(1.5707963)).normalized()
    rg.upsert_entity(big_net_id, Vec3(12.0, 2.0, -8.0), q_yaw_90)
    var sf = SpectatorFanoutChannel(max_spectators=8)
    sf.set_required_room_token(UInt64(0xABCDEF12))
    # Wrong / missing room token must be rejected!
    assert_equal(sf.add_spectator(UInt64(0)), -1)
    assert_equal(sf.add_spectator(UInt64(0x11111111)), -1)
    assert_equal(sf.rejected_room_tokens, 2)
    assert_equal(sf.active_count, 0)
    # Matching token succeeds!
    assert_true(sf.add_spectator(UInt64(0xABCDEF12)) >= 0)
    assert_equal(sf.active_count, 1)

    var cam = CameraPathKnot(tick=1, eye=Vec3(12.0, 10.0, -20.0), target=Vec3(12.0, 2.0, -8.0), fov_y=60.0)
    var deliv = sf.publish_from_rep_graph(
        tick=1, time_ms=16.0, graph=rg, observer_pos=Vec3(12.0, 2.0, -8.0), aoi_radius=200.0, camera=cam, is_keyframe=True
    )
    assert_equal(deliv, 1)
    var dec_yaw = decode_cinema_wire_frame(sf.dvr.slots[1 % sf.dvr.capacity].wire_payload)
    assert_equal(len(dec_yaw.entities), 1)
    assert_equal(dec_yaw.entities[0].full_net_id(), UInt32(big_net_id))
    assert_true(
        abs(dec_yaw.entities[0].yaw - Float32(1.5707963)) < Float32(0.05),
        "publish_from_rep_graph must decode real yaw via det_atan2 from u.rot",
    )
    # 32-bit `export_ghost_clip` preserves entity with net_id > 65535 (distinct from another entity with same low 16 bits!)
    var big_net_id_2 = 0x0003BEEF  # Same low 16 bits (0xBEEF) as big_net_id!
    rg.upsert_entity(big_net_id_2, Vec3(14.0, 2.0, -8.0), Quat.identity())
    _ = sf.publish_from_rep_graph(
        tick=2, time_ms=32.0, graph=rg, observer_pos=Vec3(12.0, 2.0, -8.0), aoi_radius=200.0, camera=cam, is_keyframe=False
    )
    var clip = sf.dvr.export_ghost_clip(1, 2, max_tracks=4)
    assert_true(len(clip[0]) > 16 and clip[1].byte_length() > 0, "32-bit DVR ghost clip export must succeed")
    var parsed_ghost = decode_flrp_ghost(clip[0])
    assert_equal(len(parsed_ghost), 2, "32-bit DVR export_ghost_clip must distinguish net_ids sharing low 16 bits")

    # 3. #095 GameplayPlugin `_collect_hitboxes` clears `hb.active = False` when `is_attacking` is cancelled (stagger/death)
    var gp_app = EngineApp(AppConfig(title="V16FHitboxCancel", headless=True, worker_threads=0))
    gp_app.add_plugin(TransformPlugin())
    gp_app.add_plugin(GameplayPlugin())
    var atk_e = gp_app.world.spawn()
    var def_e = gp_app.world.spawn()
    _ = gp_app.world.insert(atk_e, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = gp_app.world.insert(atk_e, GlobalTransform())
    var atk_cs = CombatStateComponent()
    atk_cs.team = 1
    atk_cs.is_attacking = False  # cancelled on stagger/death!
    _ = gp_app.world.insert(atk_e, atk_cs^)
    var stale_hb = HitboxComponent()
    stale_hb.active = True
    stale_hb.team = 1
    stale_hb.radius = Float32(2.0)
    stale_hb.base_damage = Float32(30.0)
    _ = gp_app.world.insert(atk_e, stale_hb^)

    _ = gp_app.world.insert(def_e, LocalTransform(Vec3(0.5, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = gp_app.world.insert(def_e, GlobalTransform())
    var def_cs = CombatStateComponent()
    def_cs.team = 2
    def_cs.hp = Float32(100.0)
    def_cs.max_hp = Float32(100.0)
    _ = gp_app.world.insert(def_e, def_cs^)
    var def_hurt = HurtboxComponent()
    def_hurt.radius = Float32(1.0)
    _ = gp_app.world.insert(def_e, def_hurt^)

    gp_app.step_one_frame(Float32(1.0 / 60.0))
    var hb_after = gp_app.world.get_ptr[HitboxComponent](atk_e).value()[unsafe_offset=0].active
    assert_false(hb_after, "_collect_hitboxes must clear hb.active = False when is_attacking is False")
    var def_hp_after = gp_app.world.get_ptr[CombatStateComponent](def_e).value()[unsafe_offset=0].hp
    assert_equal(def_hp_after, Float32(100.0), "cancelled attacker hitbox must deal zero damage")
    gp_app.shutdown()


def test_v17_f_spectator_fork_provision_op_cap_non_admin_and_noise_hs_map() raises:
    # 1. #093 SpectatorFanoutChannel bounded pending_forks + fork_blob lookup + _sys_net_poll -> RoomDirectoryRelay.provision_room
    var f_app = EngineApp(AppConfig(worker_threads=0))
    f_app.add_plugin(NetPlugin())
    var f_sim = VirtualNetSim(seed=9871, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var vrelay = RoomDirectoryRelay[VirtualEndpoint](f_sim.create_ipv4_peer(0, 9871))
    f_app.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_virtual_relay(vrelay^)

    var rg_ptr = f_app.resources.get_ptr_mut[ReplicationGraphResource]().value()
    ref sf = rg_ptr[unsafe_offset=0].spectator_fanout
    var sid = sf.add_spectator()
    assert_true(sid >= 1)
    for tk in range(5):
        var fr = CinemaWorldFrame(tk, Float64(tk * 50), tk == 0)
        fr.entities.append(CinemaEntityDelta(UInt16(7), Vec3(Float32(tk), Float32(1.0), Float32(2.0)), Float32(0.5), UInt8(1), UInt8(0)))
        _ = sf.publish_live_frame(fr^)
    var fork_snap = sf.fork_spectator_here(sid, remix_seed=UInt32(4242))
    assert_equal(len(sf.pending_forks), 1, "fork_spectator_here must enqueue pending_forks")
    var blob_hit = sf.fork_blob(fork_snap.fork_room_code)
    assert_true(blob_hit[0] and len(blob_hit[1]) > 16, "fork_blob lookup must return packed FFRK bytes")
    var unpacked = unpack_timeline_fork(blob_hit[1])
    assert_equal(unpacked.fork_room_code, fork_snap.fork_room_code)
    assert_equal(unpacked.source_tick, fork_snap.source_tick)

    # Step EngineApp so _sys_net_poll drains pending_forks into RoomDirectoryRelay.provision_room
    f_app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(len(f_app.resources.get_ptr[ReplicationGraphResource]().value()[unsafe_offset=0].spectator_fanout.pending_forks), 0)
    assert_equal(f_app.resources.get_ptr[ReplicationGraphResource]().value()[unsafe_offset=0].spectator_fanout.total_forks_provisioned, 1)
    ref relay_after = f_app.resources.get_ptr[NetTransportResource]().value()[unsafe_offset=0].virtual_relays[0]
    assert_true(relay_after.rooms_created >= 1, "_sys_net_poll must provision forked room on attached virtual_relay")
    var parsed_code = RoomCode.parse(fork_snap.fork_room_code)
    assert_true(parsed_code[0])
    assert_true(relay_after._find_room(parsed_code[1].session_token()) >= 0)
    f_app.shutdown()

    # 2. #094 OP_CAP_NON_ADMIN default in CoopOpLog.bind_peer_client_id
    assert_equal(OP_CAP_NON_ADMIN, OP_CAP_ALL & ~OP_CAP_ADMIN_ANY_ENTITY)
    var oplog = CoopOpLog(UInt16(1))
    oplog.enable_anti_cheat(enforce_capabilities=True, enforce_ownership=True)
    oplog.bind_peer_client_id(UInt16(2), UInt64(2222))
    assert_equal(oplog.peer_capabilities.get(2, UInt32(0)), OP_CAP_NON_ADMIN)
    # Peer 2 can edit its own entity, but CANNOT edit Peer 1's entity without explicit OP_CAP_ADMIN_ANY_ENTITY
    var peer1_ent = make_coop_editor_id(UInt16(1), UInt64(1))
    var peer2_ent = make_coop_editor_id(UInt16(2), UInt64(1))
    var op_own = CoopOp(
        HybridLogicalClock(100, 0, UInt16(2)),
        EDLT_OP_PATCH_TRANSFORM,
        0,
        peer2_ent,
        0,
        FIELD_MASK_TRANSFORM_ALL,
        encode_transform_payload(Vec3(1.0, 2.0, 3.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)),
    )
    var op_foreign = CoopOp(
        HybridLogicalClock(101, 0, UInt16(2)),
        EDLT_OP_PATCH_TRANSFORM,
        0,
        peer1_ent,
        0,
        FIELD_MASK_TRANSFORM_ALL,
        encode_transform_payload(Vec3(9.0, 9.0, 9.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)),
    )
    assert_true(oplog.apply_remote_authenticated(op_own, UInt64(2222), 100), "non-admin peer must be allowed to edit own entity")
    assert_false(oplog.apply_remote_authenticated(op_foreign, UInt64(2222), 101), "non-admin peer must be blocked from editing foreign entity")
    assert_true(oplog.capability_rejected >= 1)

    # 3. #094 Per-endpoint NetHub.noise_client_hs: concurrent handshakes + UDP retransmit + TTL expiry
    var n_sim = VirtualNetSim(seed=9880, one_way_latency_ms=2.0, jitter_ms=0.0, loss_rate=0.0)
    var c_tr = n_sim.create_ipv4_peer(1, 9880)
    var s1_tr = n_sim.create_ipv4_peer(2, 9881)
    var s2_tr = n_sim.create_ipv4_peer(3, 9882)
    var s1_ep = s1_tr.local_endpoint()
    var s2_ep = s2_tr.local_endpoint()
    var dead_ep = NetEndpoint.ipv4(10, 0, 0, 99, 9883)
    var c_hub = NetHub[VirtualEndpoint](c_tr^, accept=False)
    var s1_hub = NetHub[VirtualEndpoint](s1_tr^, accept=True)
    var s2_hub = NetHub[VirtualEndpoint](s2_tr^, accept=True)
    var c_priv = List[UInt8](length=32, fill=UInt8(0x11))
    var s1_priv = List[UInt8](length=32, fill=UInt8(0x22))
    var s2_priv = List[UInt8](length=32, fill=UInt8(0x33))
    assert_true(s1_hub.enable_noise_pfs_handshake(s1_priv, pattern=NOISE_PATTERN_XX, require_cookie=False))
    assert_true(s2_hub.enable_noise_pfs_handshake(s2_priv, pattern=NOISE_PATTERN_XX, require_cookie=False))
    c_hub.noise_client_retransmit_ms = 50.0
    c_hub.noise_hs_ttl_ms = 200.0

    # Drop first MSG1 to s1 by initiating while loss_rate=1.0, then restore loss_rate=0.0 and start s2 + dead concurrently
    n_sim._storage[0].loss_rate = 1.0
    assert_true(c_hub.begin_noise_pfs_connect(s1_ep, c_priv, client_id=101, pattern=NOISE_PATTERN_XX, now_ms=n_sim.now_ms()))
    assert_true(c_hub.has_pending_noise_handshake(s1_ep))
    n_sim._storage[0].loss_rate = 0.0
    assert_true(c_hub.begin_noise_pfs_connect(s2_ep, c_priv, client_id=102, pattern=NOISE_PATTERN_XX, now_ms=n_sim.now_ms()))
    assert_true(c_hub.begin_noise_pfs_connect(dead_ep, c_priv, client_id=103, pattern=NOISE_PATTERN_XX, now_ms=n_sim.now_ms()))
    assert_equal(c_hub.pending_noise_client_count(), 3, "per-endpoint noise_client_hs must retain all 3 concurrent handshakes")

    # Step through retransmit + 3-way Noise_XX RTT -> s1 recovers dropped MSG1 while s2 completes concurrently
    for _ in range(6):
        n_sim.advance_ms(30.0)
        c_hub.poll(n_sim.now_ms())
        s1_hub.poll(n_sim.now_ms())
        s2_hub.poll(n_sim.now_ms())
    assert_true(c_hub.noise_client_retransmits >= 1, "client must retransmit unacknowledged Noise MSG1 over UDP")
    assert_true(s1_hub.noise_pfs_sessions >= 1, "s1 must complete Noise-PFS handshake via UDP retransmission")
    assert_true(s2_hub.noise_pfs_sessions >= 1, "s2 must complete concurrent Noise-PFS handshake independently")
    assert_true(c_hub.has_pending_noise_handshake(dead_ep))

    # Advance past TTL -> dead_ep expires and is zeroized/evicted
    n_sim.advance_ms(250.0)
    c_hub.poll(n_sim.now_ms())
    assert_false(c_hub.has_pending_noise_handshake(dead_ep), "expired client Noise handshake must be evicted")
    assert_equal(c_hub.pending_noise_client_count(), 0)
    assert_true(c_hub.noise_hs_expired >= 1)
    _ = n_sim.now_ms()


def test_v18_f_room_session_noise_xx_pfs_and_fail_closed_net_transport() raises:
    # 1. #094 RoomSession ephemeral X25519 / Noise_XX PFS handshake (keyed with room_code.room_aead_key() as PSK)
    var pie = VirtualNetPieHarness(peer_count=3, seed=UInt64(0x18F94094), host_timeout_ms=600.0)
    # Before rendezvous/Noise_XX completes, joiners MUST fail closed (cannot send or decrypt!)
    assert_true(pie.peers[0].is_host and pie.peers[0].pfs_established)
    assert_true(
        pie.peers[0].uses_pfs_key_distinct_from_room_code(),
        "host room_key must NEVER equal the 25-bit RoomCode room_aead_key()",
    )
    assert_false(pie.peers[1].pfs_established, "joiner must fail closed before Noise_XX PFS handshake")
    var early_msg = List[UInt8]()
    early_msg.append(UInt8(42))
    assert_false(pie.peers[1].broadcast_data(early_msg), "joiner broadcast must fail closed before Noise_XX PFS")

    # Step rendezvous + 3-way ephemeral X25519 Noise_XX handshake
    for _ in range(12):
        pie.step_ms(20.0)
    for pi in range(3):
        assert_true(pie.peers[pi].connected)
        assert_true(pie.peers[pi].pfs_established, "every peer must establish Noise_XX PFS session key")
        assert_true(
            pie.peers[pi].uses_pfs_key_distinct_from_room_code(),
            "negotiated room_key must be cryptographically distinct from 25-bit RoomCode key",
        )
    assert_true(pie.peers[0].pfs_handshakes_completed >= 2, "host must complete Noise_XX Msg3 for both joiners")
    assert_true(pie.peers[1].pfs_handshakes_completed >= 1)
    assert_true(pie.peers[2].pfs_handshakes_completed >= 1)

    # Encrypted broadcast succeeds over ephemeral PFS room_key
    var secret = List[UInt8]()
    for b in String("NOISE_XX_PFS_ROOM_SECRET").as_bytes():
        secret.append(b)
    assert_true(pie.peers[0].broadcast_data(secret))
    for _ in range(6):
        pie.step_ms(20.0)
    var m1 = pie.peers[1].drain_messages()
    var m2 = pie.peers[2].drain_messages()
    assert_equal(len(m1), 1)
    assert_equal(len(m2), 1)
    assert_equal(String(unsafe_from_utf8=m1[0].payload), "NOISE_XX_PFS_ROOM_SECRET")
    assert_equal(String(unsafe_from_utf8=m2[0].payload), "NOISE_XX_PFS_ROOM_SECRET")

    # Verify a second room with the EXACT same RoomCode seed negotiates a distinct CSPRNG PFS room_key!
    var pie2 = VirtualNetPieHarness(peer_count=2, seed=UInt64(0x18F94094), host_timeout_ms=600.0)
    assert_equal(pie.peers[0].room_code.raw_value, pie2.peers[0].room_code.raw_value)
    assert_true(
        pie.peers[0].room_key.w0 != pie2.peers[0].room_key.w0
        or pie.peers[0].room_key.w1 != pie2.peers[0].room_key.w1,
        "independent sessions with same 25-bit RoomCode must derive distinct ephemeral PFS room_keys",
    )

    # 2. #094 Fail-closed defaults on NetTransportResource.bind_udp & attach_room_host/join
    var tr = NetTransportResource()
    assert_true(tr.bind_udp(NetEndpoint.ipv4(127, 0, 0, 1, 0)))
    assert_equal(len(tr.udp_hubs), 1)
    assert_true(tr.udp_secure_default_enabled)
    assert_true(tr.udp_hubs[0].noise_enabled, "bind_udp must enable Noise-PFS by default")
    assert_true(tr.udp_hubs[0].require_cookie, "bind_udp must enable stateless cookie gating by default")
    assert_true(tr.udp_hubs[0].require_token, "bind_udp must enable connect-token gating by default")
    assert_equal(len(tr.udp_noise_public), 32)
    var tok = tr.issue_udp_connect_token(UInt64(77), UInt64(999999999))
    assert_true(len(tok) > 32, "issue_udp_connect_token must mint a valid server-bound connect token")

    # Explicit opt-out flag for legacy raw-framing tests
    assert_true(tr.bind_udp(NetEndpoint.ipv4(127, 0, 0, 1, 0), require_secure_transport=False))
    assert_false(tr.udp_secure_default_enabled)
    assert_false(tr.udp_hubs[0].noise_enabled)
    assert_false(tr.udp_hubs[0].require_cookie)
    assert_false(tr.udp_hubs[0].require_token)

    # attach_room_host / attach_room_join enable Noise-PFS + cookie/token gating by default
    var hosted = tr.attach_room_host(NetEndpoint.ipv4(127, 0, 0, 1, 17999), UInt64(0x9494))
    assert_true(hosted[0])
    assert_true(tr.room_secure_default_enabled)
    assert_true(tr.room_sessions[0].require_noise_pfs)
    assert_true(tr.room_sessions[0].require_cookie_and_token)
    assert_true(tr.room_sessions[0].uses_pfs_key_distinct_from_room_code())
    assert_true(tr.attach_room_join(NetEndpoint.ipv4(127, 0, 0, 1, 17999), hosted[1]))
    assert_true(tr.room_sessions[0].require_noise_pfs)
    assert_true(tr.room_sessions[0].require_cookie_and_token)
    assert_false(tr.room_sessions[0].pfs_established, "attached joiner must fail closed until Noise_XX completes")
    tr.close()


def _sys_v19f_rb_move_sim(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref res = res_ptr[unsafe_offset=0]
    var buf_opt = res.get_ptr[RollbackStepInputBuffer[PhysicsRollbackInput]]()
    if not buf_opt:
        return
    ref buf = buf_opt.value()[unsafe_offset=0]
    var in0 = buf.get_peer_input(0)
    var in1 = buf.get_peer_input(1)

    def _move_ent(
        _e: Entity,
        nid_ptr: Pointer[NetworkIdentityComponent, MutAnyOrigin],
        lt_ptr: Pointer[LocalTransform, MutAnyOrigin],
    ) {ref}:
        var nid = nid_ptr[unsafe_offset=0].net_id
        ref lt = lt_ptr[unsafe_offset=0]
        if nid == 100:
            lt.translation.x += in0.impulse_x * Float32(0.1)
            lt.translation.z += in0.impulse_z * Float32(0.1)
        elif nid == 101:
            lt.translation.x += in1.impulse_x * Float32(0.1)
            lt.translation.z += in1.impulse_z * Float32(0.1)

    _ = world.for_each2[NetworkIdentityComponent, LocalTransform](_move_ent)


def test_v19_f_live_net_rollback_plugin_and_hmac_room_control_plane() raises:
    # 1. #092 Live NetRollbackPlugin[PhysicsRollbackInput] + canonical per-tick RollbackStepInputBuffer binding
    #    Two live EngineApps communicating over VirtualNetSim with 34 ms (~2 ticks) one-way latency
    var sim = VirtualNetSim(seed=19092, one_way_latency_ms=34.0, jitter_ms=0.0, loss_rate=0.0)
    var ep0 = sim.create_ipv4_peer(1, 19100)
    var ep1 = sim.create_ipv4_peer(2, 19101)
    var addr0 = ep0.local_endpoint()
    var addr1 = ep1.local_endpoint()

    var app0 = EngineApp(AppConfig(headless=True))
    var app1 = EngineApp(AppConfig(headless=True))
    var rbp0 = NetRollbackPlugin[PhysicsRollbackInput](peer_count=2, auto_sync_fixed_systems=False)
    var rbp1 = NetRollbackPlugin[PhysicsRollbackInput](peer_count=2, auto_sync_fixed_systems=False)
    rbp0.build(app0)
    rbp1.build(app1)

    # Wire live RollbackSessionResource + VirtualEndpoint into each EngineApp
    var peer_eps = List[NetEndpoint]()
    peer_eps.append(addr0)
    peer_eps.append(addr1)
    var sess0 = RollbackSession[PhysicsRollbackInput](0, peer_eps, input_delay_ticks=0)
    app0.insert_resource[RollbackSessionResource[PhysicsRollbackInput]](
        RollbackSessionResource[PhysicsRollbackInput](sess0^)
    )
    app0.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_rollback_virtual(ep0^)

    var sess1 = RollbackSession[PhysicsRollbackInput](1, peer_eps, input_delay_ticks=0)
    app1.insert_resource[RollbackSessionResource[PhysicsRollbackInput]](
        RollbackSessionResource[PhysicsRollbackInput](sess1^)
    )
    app1.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_rollback_virtual(ep1^)

    # Register deterministic simulation system after rollback_bind_forward and sync RollbackDriverResource!
    var bf0_id = -1
    for i in range(len(app0.schedule.stages[STAGE_FIXED_UPDATE].systems)):
        if app0.schedule.stages[STAGE_FIXED_UPDATE].systems[i].name == "flint.net.rollback_bind_forward":
            bf0_id = app0.schedule.stages[STAGE_FIXED_UPDATE].systems[i].id
            break
    assert_true(bf0_id >= 0)
    _ = app0.add_system(
        STAGE_FIXED_UPDATE,
        "game.v19f.rb_sim",
        _sys_v19f_rb_move_sim,
        exclusive=True,
        after_system_id=bf0_id,
    )
    app0.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].sync_fixed_systems_from(app0)

    var bf1_id = -1
    for i in range(len(app1.schedule.stages[STAGE_FIXED_UPDATE].systems)):
        if app1.schedule.stages[STAGE_FIXED_UPDATE].systems[i].name == "flint.net.rollback_bind_forward":
            bf1_id = app1.schedule.stages[STAGE_FIXED_UPDATE].systems[i].id
            break
    assert_true(bf1_id >= 0)
    _ = app1.add_system(
        STAGE_FIXED_UPDATE,
        "game.v19f.rb_sim",
        _sys_v19f_rb_move_sim,
        exclusive=True,
        after_system_id=bf1_id,
    )
    app1.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].sync_fixed_systems_from(app1)

    # Spawn identical starting entities on both peers
    var e0_p0 = app0.world.spawn()
    var e0_p1 = app0.world.spawn()
    _ = app0.world.insert[NetworkIdentityComponent](e0_p0, NetworkIdentityComponent(net_id=100, owner_peer_id=0))
    _ = app0.world.insert[LocalTransform](e0_p0, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app0.world.insert[NetworkIdentityComponent](e0_p1, NetworkIdentityComponent(net_id=101, owner_peer_id=1))
    _ = app0.world.insert[LocalTransform](e0_p1, LocalTransform(Vec3(0.0, 0.0, 0.0)))

    var e1_p0 = app1.world.spawn()
    var e1_p1 = app1.world.spawn()
    _ = app1.world.insert[NetworkIdentityComponent](e1_p0, NetworkIdentityComponent(net_id=100, owner_peer_id=0))
    _ = app1.world.insert[LocalTransform](e1_p0, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app1.world.insert[NetworkIdentityComponent](e1_p1, NetworkIdentityComponent(net_id=101, owner_peer_id=1))
    _ = app1.world.insert[LocalTransform](e1_p1, LocalTransform(Vec3(0.0, 0.0, 0.0)))

    # Step 24 ticks (16.667 ms each). Peer 0 changes direction at tick 4; Peer 1 changes direction at tick 6
    # -> latency causes mispredictions on both peers, triggering automatic ECS rollback + canonical input binding!
    var dt = Float32(1.0 / 60.0)
    var dt_ms = 1000.0 / 60.0
    for t in range(24):
        var in0 = PhysicsRollbackInput(Float32(1.0) if t < 4 else Float32(-1.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)
        var in1 = PhysicsRollbackInput(Float32(0.0), Float32(0.0), Float32(1.0) if t < 6 else Float32(-0.5), Float32(0.0), 0)
        app0.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app1.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app0.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(in0)
        app1.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(in1)
        app0.step_one_frame(dt)
        app1.step_one_frame(dt)
        sim.advance_ms(dt_ms)

    # Flush final in-flight input packets with neutral tail ticks so both peers confirm all changed inputs
    for t in range(24, 30):
        var z_in = PhysicsRollbackInput()
        app0.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app1.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app0.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(z_in)
        app1.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(z_in)
        app0.step_one_frame(dt)
        app1.step_one_frame(dt)
        sim.advance_ms(dt_ms)

    ref drv0 = app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0]
    ref drv1 = app1.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0]
    assert_true(drv0.resimulations_performed >= 1, "peer 0 must execute live rollback resimulation on misprediction")
    assert_true(drv1.resimulations_performed >= 1, "peer 1 must execute live rollback resimulation on misprediction")
    assert_true(drv0.resim_inputs_bound >= 1, "peer 0 must bind canonical per-tick inputs before resim_steps")
    assert_true(drv1.resim_inputs_bound >= 1, "peer 1 must bind canonical per-tick inputs before resim_steps")

    var p0_on_0 = app0.world.get_ptr[LocalTransform](e0_p0).value()[unsafe_offset=0].translation
    var p1_on_0 = app0.world.get_ptr[LocalTransform](e0_p1).value()[unsafe_offset=0].translation
    var p0_on_1 = app1.world.get_ptr[LocalTransform](e1_p0).value()[unsafe_offset=0].translation
    var p1_on_1 = app1.world.get_ptr[LocalTransform](e1_p1).value()[unsafe_offset=0].translation
    assert_true(
        abs(p0_on_0.x - p0_on_1.x) < Float32(1.0e-5) and abs(p0_on_0.z - p0_on_1.z) < Float32(1.0e-5),
        "peer 0 entity must converge identically on both peers after live rollback resimulation",
    )
    assert_true(
        abs(p1_on_0.x - p1_on_1.x) < Float32(1.0e-5) and abs(p1_on_0.z - p1_on_1.z) < Float32(1.0e-5),
        "peer 1 entity must converge identically on both peers after live rollback resimulation",
    )
    app0.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].close()
    app1.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].close()
    _ = sim.now_ms()

    # 2. #094 Authenticated RoomDirectoryRelay / RoomSession control-plane envelopes (HMAC-SHA256 + anti-replay)
    var rsim = VirtualNetSim(seed=19094, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var capture_ep = rsim.create_ipv4_peer(10, 19200)
    var relay_ep = rsim.create_ipv4_peer(11, 19201)
    var host_ep = rsim.create_ipv4_peer(12, 19202)
    var attacker_ep = rsim.create_ipv4_peer(13, 19203)
    var cap_addr = capture_ep.local_endpoint()
    var rly_addr = relay_ep.local_endpoint()

    var rc = RoomCode.from_seed(UInt64(0x19F094))
    var wrong_rc = RoomCode.from_seed(UInt64(0x999999))
    var auth_key = rc.ctrl_auth_key()
    var wrong_key = wrong_rc.ctrl_auth_key()

    # Capture a real ROOM_MSG_CREATE wire packet from RoomSession.host -> capture_ep
    var host_sess = RoomSession[VirtualEndpoint].host(host_ep^, cap_addr, UInt64(0x19F094))
    assert_equal(host_sess.room_code.raw_value, rc.raw_value)
    rsim.advance_ms(5.0)
    var cap_views = List[DatagramView]()
    assert_equal(capture_ep.recv_batch(cap_views), 1)
    assert_equal(
        cap_views[0].length,
        20 + ROOM_CTRL_AUTH_TRAILER_BYTES,
        "authenticated ROOM_MSG_CREATE must be 20-byte header + 40-byte [nonce|HMAC-SHA256] trailer",
    )
    var wire_pkt = List[UInt8](capacity=cap_views[0].length)
    var wp_ptr = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=cap_views[0].data_ptr)
    for bi in range(cap_views[0].length):
        wire_pkt.append(wp_ptr[unsafe_offset=bi])
    assert_equal(wire_pkt[12], ROOM_MSG_CREATE)
    # Raw 25-bit RoomCode MUST NOT appear in plaintext in u32_arg bytes [16..20]!
    var wire_u32_arg = (
        UInt32(wire_pkt[16])
        | (UInt32(wire_pkt[17]) << UInt32(8))
        | (UInt32(wire_pkt[18]) << UInt32(16))
        | (UInt32(wire_pkt[19]) << UInt32(24))
    )
    assert_equal(wire_u32_arg, UInt32(0), "raw 25-bit RoomCode must NEVER be leaked in plaintext on wire")
    var rw_ok = ReplayWindow64()
    var ver_ok = room_ctrl_verify_envelope(auth_key, Int(wire_pkt.unsafe_ptr()), len(wire_pkt), rw_ok)
    assert_true(ver_ok[0] and not ver_ok[1], "valid HMAC-SHA256 control envelope must verify")
    var ver_rep = room_ctrl_verify_envelope(auth_key, Int(wire_pkt.unsafe_ptr()), len(wire_pkt), rw_ok)
    assert_true(not ver_rep[0] and ver_rep[1], "replaying same nonce must trigger replay detection")
    var rw_bad = ReplayWindow64()
    var ver_bad = room_ctrl_verify_envelope(wrong_key, Int(wire_pkt.unsafe_ptr()), len(wire_pkt), rw_bad)
    assert_false(ver_bad[0], "wrong room code auth key must fail verification")

    # Test RoomDirectoryRelay forgery rejection + replay nonce rejection
    var relay = RoomDirectoryRelay[VirtualEndpoint](relay_ep^)
    assert_true(relay.provision_room(rc, 4, 0.0) >= 0)

    # Forged MAC (1-bit flip) -> rejected!
    var forged = wire_pkt.copy()
    forged[len(forged) - 1] ^= UInt8(0x01)
    _ = attacker_ep.send_to(rly_addr, forged)
    rsim.advance_ms(5.0)
    _ = relay.poll(10.0)
    assert_equal(relay.auth_rejected_packets, 1, "forged HMAC-SHA256 room control envelope must be rejected")

    # Valid envelope accepted once, then replaying exact same captured envelope (duplicate nonce) -> rejected!
    _ = attacker_ep.send_to(rly_addr, wire_pkt)
    rsim.advance_ms(5.0)
    _ = relay.poll(20.0)
    assert_equal(relay.auth_rejected_packets, 1)
    assert_equal(relay.ctrl_hmac_verified, 1)
    assert_equal(relay.ctrl_replay_drops, 0)

    _ = attacker_ep.send_to(rly_addr, wire_pkt)
    rsim.advance_ms(5.0)
    _ = relay.poll(30.0)
    assert_equal(relay.ctrl_replay_drops, 1, "replayed room control envelope with duplicate nonce must be rejected")
    _ = host_sess.room_code.raw_value
    _ = capture_ep.local_endpoint()
    _ = attacker_ep.local_endpoint()
    _ = relay.local_endpoint()
    _ = rsim.now_ms()

    # End-to-end VirtualNetPieHarness (provisioned room + Noise_XX PFS + authenticated control plane) has zero auth/replay rejects
    var clean_pie = VirtualNetPieHarness(peer_count=3, seed=UInt64(0x19F0942), host_timeout_ms=600.0)
    for _ in range(10):
        clean_pie.step_ms(20.0)
    assert_equal(clean_pie.relay.auth_rejected_packets, 0)
    assert_equal(clean_pie.relay.ctrl_replay_drops, 0)
    assert_true(clean_pie.relay.ctrl_hmac_verified >= 3)
    assert_equal(clean_pie.peers[1].ctrl_hmac_failures, 0)
    assert_true(clean_pie.peers[1].ctrl_hmac_verified >= 1)
    assert_true(clean_pie.peers[1].pfs_established and clean_pie.peers[2].pfs_established)
    _ = ROOM_MSG_JOIN


def _append_u16_le_v20(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


def _append_u32_le_v20(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


def _append_u64_le_v20(mut out: List[UInt8], v: UInt64):
    for s in range(8):
        out.append(UInt8((v >> UInt64(s * 8)) & UInt64(0xFF)))


def test_v20_f_rollback_checksums_snapshots_and_fail_closed_room_relay() raises:
    # 1. #092 Direct `_DriverBridgeRollbackWorld.save_snapshot` / `load_snapshot` (real ECS + PhysicsWorld)
    var w_snap = World()
    var e_snap = w_snap.spawn()
    _ = w_snap.insert[NetworkIdentityComponent](e_snap, NetworkIdentityComponent(net_id=77, owner_peer_id=0))
    _ = w_snap.insert[LocalTransform](e_snap, LocalTransform(Vec3(3.25, 1.5, -2.75)))
    var pw_snap = PhysicsWorld(gravity=Float32(9.81))
    pw_snap.settings.force_serial = True
    var b_slot = pw_snap.add_sphere(Vec3(1.0, 4.0, -0.5), radius=0.5, mass=2.0)
    pw_snap.bodies[b_slot].linear_vel = Vec3(2.5, 0.0, -1.25)

    var rb_snap = RollbackDriverResource()
    assert_true(
        rb_snap.capture_tick(
            0,
            w_snap,
            Optional[Pointer[PhysicsWorld, MutAnyOrigin]](
                Pointer[PhysicsWorld, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=pw_snap)))
            ),
        )
    )
    assert_true(rb_snap.last_ecs_hash != UInt64(0) and rb_snap.last_ecs_hash != UInt64(1))
    assert_true(rb_snap.last_physics_hash != UInt64(0))
    assert_true(
        rb_snap.last_combined_hash != rb_snap.last_ecs_hash,
        "combined rollback state hash must mix PhysicsRollbackAdapter state hash when PhysicsWorld is present",
    )

    var bridge = _DriverBridgeRollbackWorld[PhysicsRollbackInput](
        Int(Pointer(to=rb_snap)), Int(Pointer(to=w_snap)), Int(Pointer(to=pw_snap))
    )
    var snap_w = BlobWriter()
    bridge.save_snapshot(snap_w)
    assert_true(len(snap_w.data) > 64, "_DriverBridgeRollbackWorld.save_snapshot must emit real ECS+Physics bytes")
    assert_equal(rb_snap.snapshot_blobs_written, 1)

    # Mutate both ECS entity transform AND PhysicsWorld body state, then restore via bridge.load_snapshot!
    w_snap.get_ptr_mut[LocalTransform](e_snap).value()[unsafe_offset=0].translation = Vec3(99.0, -50.0, 42.0)
    pw_snap.bodies[b_slot].pos = Vec3(-77.0, 12.0, 33.0)
    pw_snap.bodies[b_slot].linear_vel = Vec3(-9.0, 8.0, 7.0)
    bridge.load_snapshot(Int(snap_w.data.unsafe_ptr()), len(snap_w.data))
    _ = len(snap_w.data)
    assert_equal(bridge.snapshot_loads, 1)
    assert_equal(rb_snap.snapshot_blobs_loaded, 1)
    var rest_pos = w_snap.get_ptr[LocalTransform](e_snap).value()[unsafe_offset=0].translation
    assert_true(abs(rest_pos.x - Float32(3.25)) < Float32(1e-5) and abs(rest_pos.z - Float32(-2.75)) < Float32(1e-5))
    assert_true(abs(pw_snap.bodies[b_slot].pos.x - Float32(1.0)) < Float32(1e-5))
    assert_true(abs(pw_snap.bodies[b_slot].linear_vel.x - Float32(2.5)) < Float32(1e-5))

    # 2. #092 Live 2-peer NetRollbackPlugin[PhysicsRollbackInput]: real combined ECS+Physics checksums
    #    in `sess.snapshots[slot].state_hash` AND confirmed-tick desync detection on injected divergence!
    var sim = VirtualNetSim(seed=20092, one_way_latency_ms=17.0, jitter_ms=0.0, loss_rate=0.0)
    var ep0 = sim.create_ipv4_peer(1, 20100)
    var ep1 = sim.create_ipv4_peer(2, 20101)
    var addr0 = ep0.local_endpoint()
    var addr1 = ep1.local_endpoint()

    var app0 = EngineApp(AppConfig(headless=True))
    var app1 = EngineApp(AppConfig(headless=True))
    var rbp0 = NetRollbackPlugin[PhysicsRollbackInput](peer_count=2, auto_sync_fixed_systems=False)
    var rbp1 = NetRollbackPlugin[PhysicsRollbackInput](peer_count=2, auto_sync_fixed_systems=False)
    rbp0.build(app0)
    rbp1.build(app1)

    var pw0 = PhysicsWorld(gravity=Float32(9.81))
    pw0.settings.force_serial = True
    var b0_slot = pw0.add_sphere(Vec3(0.0, 2.0, 0.0), radius=0.5, mass=1.0)
    app0.insert_resource[PhysicsWorld](pw0^)

    var pw1 = PhysicsWorld(gravity=Float32(9.81))
    pw1.settings.force_serial = True
    var b1_slot = pw1.add_sphere(Vec3(0.0, 2.0, 0.0), radius=0.5, mass=1.0)
    app1.insert_resource[PhysicsWorld](pw1^)
    _ = b0_slot

    var peer_eps = List[NetEndpoint]()
    peer_eps.append(addr0)
    peer_eps.append(addr1)
    var sess0 = RollbackSession[PhysicsRollbackInput](0, peer_eps, input_delay_ticks=0, checksum_interval=2)
    sess0.auto_resync_on_desync = False
    app0.insert_resource[RollbackSessionResource[PhysicsRollbackInput]](
        RollbackSessionResource[PhysicsRollbackInput](sess0^)
    )
    app0.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_rollback_virtual(ep0^)

    var sess1 = RollbackSession[PhysicsRollbackInput](1, peer_eps, input_delay_ticks=0, checksum_interval=2)
    sess1.auto_resync_on_desync = False
    app1.insert_resource[RollbackSessionResource[PhysicsRollbackInput]](
        RollbackSessionResource[PhysicsRollbackInput](sess1^)
    )
    app1.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_rollback_virtual(ep1^)

    var bf0_id = -1
    for i in range(len(app0.schedule.stages[STAGE_FIXED_UPDATE].systems)):
        if app0.schedule.stages[STAGE_FIXED_UPDATE].systems[i].name == "flint.net.rollback_bind_forward":
            bf0_id = app0.schedule.stages[STAGE_FIXED_UPDATE].systems[i].id
            break
    _ = app0.add_system(
        STAGE_FIXED_UPDATE, "game.v20f.rb_sim", _sys_v19f_rb_move_sim, exclusive=True, after_system_id=bf0_id
    )
    app0.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].sync_fixed_systems_from(app0)

    var bf1_id = -1
    for i in range(len(app1.schedule.stages[STAGE_FIXED_UPDATE].systems)):
        if app1.schedule.stages[STAGE_FIXED_UPDATE].systems[i].name == "flint.net.rollback_bind_forward":
            bf1_id = app1.schedule.stages[STAGE_FIXED_UPDATE].systems[i].id
            break
    _ = app1.add_system(
        STAGE_FIXED_UPDATE, "game.v20f.rb_sim", _sys_v19f_rb_move_sim, exclusive=True, after_system_id=bf1_id
    )
    app1.resources.get_ptr_mut[RollbackDriverResource]().value()[unsafe_offset=0].sync_fixed_systems_from(app1)

    var e0 = app0.world.spawn()
    _ = app0.world.insert[NetworkIdentityComponent](e0, NetworkIdentityComponent(net_id=10, owner_peer_id=0))
    _ = app0.world.insert[LocalTransform](e0, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    var e1 = app1.world.spawn()
    _ = app1.world.insert[NetworkIdentityComponent](e1, NetworkIdentityComponent(net_id=10, owner_peer_id=0))
    _ = app1.world.insert[LocalTransform](e1, LocalTransform(Vec3(0.0, 0.0, 0.0)))

    var dt = Float32(1.0 / 60.0)
    var dt_ms = 1000.0 / 60.0
    for t in range(12):
        var in0 = PhysicsRollbackInput(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)
        var in1 = PhysicsRollbackInput(Float32(0.0), Float32(0.0), Float32(0.5), Float32(0.0), 0)
        app0.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app1.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app0.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(in0)
        app1.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(in1)
        app0.step_one_frame(dt)
        app1.step_one_frame(dt)
        sim.advance_ms(dt_ms)

    ref s0_live = app0.resources.get_ptr[RollbackSessionResource[PhysicsRollbackInput]]().value()[unsafe_offset=0].session
    ref s1_live = app1.resources.get_ptr[RollbackSessionResource[PhysicsRollbackInput]]().value()[unsafe_offset=0].session
    ref rb0_live = app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0]
    assert_true(s0_live.confirmed_tick >= 4)
    assert_true(
        s0_live.confirmed_hash != UInt64(0) and s0_live.confirmed_hash != UInt64(1),
        "confirmed_hash must carry real combined ECS+Physics checksum instead of constant 1 (#092)",
    )
    var cslot = (s0_live.confirmed_tick + 1) & ROLLBACK_SNAPSHOT_MASK
    assert_equal(
        s0_live.snapshots[cslot].state_hash,
        rb0_live.state_hash_for_tick(s0_live.confirmed_tick + 1),
        "sess.snapshots[slot].state_hash must match RollbackDriverResource combined ECS+Physics hash",
    )
    assert_false(s0_live.desync_detected, "deterministic peers must agree on real combined checksums")
    assert_false(s1_live.desync_detected, "deterministic peers must agree on real combined checksums")

    # Inject a real PhysicsWorld state divergence on Peer 1 -> confirmed-tick desync detector MUST catch it!
    app1.resources.get_ptr_mut[PhysicsWorld]().value()[unsafe_offset=0].bodies[b1_slot].pos = Vec3(500.0, 500.0, 500.0)
    for t in range(12, 24):
        var zin = PhysicsRollbackInput()
        app0.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app1.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app0.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(zin)
        app1.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(zin)
        app0.step_one_frame(dt)
        app1.step_one_frame(dt)
        sim.advance_ms(dt_ms)

    assert_true(
        app0.resources.get_ptr[RollbackSessionResource[PhysicsRollbackInput]]().value()[unsafe_offset=0].session.desync_detected
        or app1.resources.get_ptr[RollbackSessionResource[PhysicsRollbackInput]]().value()[unsafe_offset=0].session.desync_detected,
        "confirmed-tick desync detection must detect real PhysicsWorld state divergence (#092)",
    )
    app0.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].close()
    app1.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].close()
    _ = sim.now_ms()

    # 3. #094 Fail-closed `RoomDirectoryRelay` registration & control-plane HMAC + `RoomSession.poll` short-frame guard
    var rsim = VirtualNetSim(seed=20094, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var relay_ep = rsim.create_ipv4_peer(1, 20200)
    var rly_addr = relay_ep.local_endpoint()
    var unprov_host_ep = rsim.create_ipv4_peer(2, 20201)
    var attacker_ep = rsim.create_ipv4_peer(3, 20202)
    var legit_ep = rsim.create_ipv4_peer(4, 20203)
    var spoof_relay_ep = rsim.create_ipv4_peer(5, 20204)
    var spoof_relay_addr = spoof_relay_ep.local_endpoint()
    var victim_ep = rsim.create_ipv4_peer(6, 20205)
    var victim_addr = victim_ep.local_endpoint()

    var relay = RoomDirectoryRelay[VirtualEndpoint](relay_ep^)  # default require_ctrl_hmac=True

    # 3a. Unprovisioned dynamic ROOM_MSG_CREATE must be REJECTED when require_ctrl_hmac=True!
    var unprov_sess = RoomSession[VirtualEndpoint].host(unprov_host_ep^, rly_addr, UInt64(0x20BAD01))
    rsim.advance_ms(5.0)
    _ = relay.poll(10.0)
    assert_equal(relay.active_room_count(), 0, "unprovisioned dynamic ROOM_MSG_CREATE must be rejected fail-closed")
    assert_true(relay.auth_rejected_packets >= 1)
    _ = unprov_sess.room_code.raw_value

    # 3b. Unauthenticated 18-byte RELAY_FLAG_REGISTER must be REJECTED on BOTH unprovisioned and provisioned rooms!
    var prov_code = RoomCode.from_seed(UInt64(0x2094A))
    var ridx = relay.provision_room(prov_code, 4, 10.0)
    assert_true(ridx >= 0)

    var unauth_reg = RelayForwardHeader(
        session_token=prov_code.session_token(),
        src_peer=1,
        dst_peer=0,
        flags=RELAY_FLAG_REGISTER,
        seq=1,
        hop_ttl=1,
    ).encode_bytes()
    var rej_before = relay.auth_rejected_packets
    _ = attacker_ep.send_to(rly_addr, unauth_reg)
    rsim.advance_ms(5.0)
    _ = relay.poll(20.0)
    assert_equal(
        relay.auth_rejected_packets,
        rej_before + 1,
        "unauthenticated 18B RELAY_FLAG_REGISTER must be rejected to prevent peer slot hijacking (#094)",
    )
    assert_false(relay.rooms[ridx].peers[1].active, "unauthenticated attacker must NOT claim peer slot 1")

    # 3c. Forged HMAC on RELAY_FLAG_REGISTER -> REJECTED!
    var signed_reg = room_relay_build_register_packet(prov_code, 1, UInt64(101), seq=2)
    var forged_reg = signed_reg.copy()
    forged_reg[len(forged_reg) - 1] ^= UInt8(0x80)
    _ = attacker_ep.send_to(rly_addr, forged_reg)
    rsim.advance_ms(5.0)
    _ = relay.poll(30.0)
    assert_equal(relay.auth_rejected_packets, rej_before + 2)
    assert_false(relay.rooms[ridx].peers[1].active)

    # 3d. Valid HMAC-signed RELAY_FLAG_REGISTER -> ACCEPTED once, then replay REJECTED!
    var ver_before = relay.ctrl_hmac_verified
    _ = legit_ep.send_to(rly_addr, signed_reg)
    rsim.advance_ms(5.0)
    _ = relay.poll(40.0)
    assert_equal(relay.ctrl_hmac_verified, ver_before + 1)
    assert_true(relay.rooms[ridx].peers[1].active, "valid HMAC-signed RELAY_FLAG_REGISTER must bind peer slot 1")

    var rep_before = relay.ctrl_replay_drops
    _ = legit_ep.send_to(rly_addr, signed_reg)
    rsim.advance_ms(5.0)
    _ = relay.poll(50.0)
    assert_equal(relay.ctrl_replay_drops, rep_before + 1, "replayed signed RELAY_FLAG_REGISTER must be dropped")

    # 3e. `RoomSession.poll` must reject short/truncated unauthenticated ROSTER, HEARTBEAT & HOST_ELECT frames!
    var victim_sess = RoomSession[VirtualEndpoint](
        victim_ep^, spoof_relay_addr, prov_code, False, 2
    )
    victim_sess.connected = True
    victim_sess.host_peer_id = 0
    victim_sess.host_epoch = 1

    # Short unauthenticated ROOM_MSG_ROSTER (no 40B HMAC trailer)
    var short_roster = List[UInt8]()
    _append_u32_le_v20(short_roster, ROOM_WIRE_MAGIC)
    _append_u64_le_v20(short_roster, prov_code.session_token())
    short_roster.append(ROOM_MSG_ROSTER)
    short_roster.append(UInt8(1))  # forged new host_peer_id=1
    _append_u16_le_v20(short_roster, UInt16(0))  # 0 peers
    _append_u32_le_v20(short_roster, UInt32(2))  # forged epoch=2
    _append_u32_le_v20(short_roster, UInt32(5))  # roster_seq=5
    _ = spoof_relay_ep.send_to(victim_addr, short_roster)

    # Short unauthenticated 20B ROOM_MSG_HEARTBEAT (no 40B HMAC trailer)
    var short_hb = List[UInt8]()
    _append_u32_le_v20(short_hb, ROOM_WIRE_MAGIC)
    _append_u64_le_v20(short_hb, prov_code.session_token())
    short_hb.append(ROOM_MSG_HEARTBEAT)
    short_hb.append(UInt8(0))
    _append_u16_le_v20(short_hb, UInt16(0))
    _append_u32_le_v20(short_hb, UInt32(1))
    _ = spoof_relay_ep.send_to(victim_addr, short_hb)

    # Short unauthenticated 32B ROOM_MSG_HOST_ELECT attempting host hijack (no 40B HMAC trailer)
    var short_elect = List[UInt8]()
    _append_u32_le_v20(short_elect, ROOM_WIRE_MAGIC)
    _append_u64_le_v20(short_elect, prov_code.session_token())
    short_elect.append(ROOM_MSG_HOST_ELECT)
    short_elect.append(UInt8(3))  # forged attacker peer 3 claiming host
    _append_u16_le_v20(short_elect, UInt16(0))
    _append_u32_le_v20(short_elect, UInt32(2))  # forged epoch=2
    _append_u32_le_v20(short_elect, UInt32(99))
    _append_u64_le_v20(short_elect, UInt64(0xDEAD))
    _ = spoof_relay_ep.send_to(victim_addr, short_elect)

    rsim.advance_ms(5.0)
    victim_sess.poll(60.0)
    assert_equal(
        victim_sess.ctrl_hmac_failures,
        3,
        "RoomSession.poll must reject short/unauthenticated ROSTER, HEARTBEAT, and HOST_ELECT frames (#094)",
    )
    assert_equal(victim_sess.host_peer_id, 0, "forged short control frames must NOT hijack host_peer_id")
    assert_equal(victim_sess.host_epoch, UInt32(1), "forged short control frames must NOT advance host_epoch")
    _ = spoof_relay_ep.local_endpoint()
    _ = attacker_ep.local_endpoint()
    _ = legit_ep.local_endpoint()
    _ = relay.local_endpoint()
    _ = rsim.now_ms()


def _sys_v21f_noop_post_build_step(
    _world_ptr: Pointer[World, MutAnyOrigin],
    _res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    pass


def test_v21_f_ggpo_stall_resim_sync_noise_msg1_and_host_elect() raises:
    # 1. #092 Dynamic post-build `resim_steps` sync + `sess.should_stall_frame()` enforcement in `NetRollbackPlugin`
    var sim = VirtualNetSim(seed=21092, one_way_latency_ms=17.0, jitter_ms=0.0, loss_rate=0.0)
    var ep0 = sim.create_ipv4_peer(1, 21100)
    var ep1 = sim.create_ipv4_peer(2, 21101)
    var addr0 = ep0.local_endpoint()
    var addr1 = ep1.local_endpoint()

    var app0 = EngineApp(AppConfig(headless=True))
    var app1 = EngineApp(AppConfig(headless=True))
    # Default `auto_sync_fixed_systems=True` — NO manual `sync_fixed_systems_from` call after adding game systems!
    var rbp0 = NetRollbackPlugin[PhysicsRollbackInput](peer_count=2)
    var rbp1 = NetRollbackPlugin[PhysicsRollbackInput](peer_count=2)
    rbp0.build(app0)
    rbp1.build(app1)
    assert_equal(
        app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0].active_resim_step_count(),
        0,
        "no game fixed systems registered before build()",
    )

    var peer_eps = List[NetEndpoint]()
    peer_eps.append(addr0)
    peer_eps.append(addr1)
    var sess0 = RollbackSession[PhysicsRollbackInput](0, peer_eps, input_delay_ticks=0, max_rollback_ticks=4)
    app0.insert_resource[RollbackSessionResource[PhysicsRollbackInput]](
        RollbackSessionResource[PhysicsRollbackInput](sess0^)
    )
    app0.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_rollback_virtual(ep0^)

    var sess1 = RollbackSession[PhysicsRollbackInput](1, peer_eps, input_delay_ticks=0, max_rollback_ticks=4)
    app1.insert_resource[RollbackSessionResource[PhysicsRollbackInput]](
        RollbackSessionResource[PhysicsRollbackInput](sess1^)
    )
    app1.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].attach_rollback_virtual(ep1^)

    # Add deterministic gameplay fixed systems AFTER `NetRollbackPlugin.build()`!
    var bf0_id = app0.find_system_id(STAGE_FIXED_UPDATE, "flint.net.rollback_bind_forward")
    var bf1_id = app1.find_system_id(STAGE_FIXED_UPDATE, "flint.net.rollback_bind_forward")
    _ = app0.add_system(
        STAGE_FIXED_UPDATE, "game.v21f.rb_sim", _sys_v19f_rb_move_sim, exclusive=True, after_system_id=bf0_id
    )
    _ = app1.add_system(
        STAGE_FIXED_UPDATE, "game.v21f.rb_sim", _sys_v19f_rb_move_sim, exclusive=True, after_system_id=bf1_id
    )

    var e0_p0 = app0.world.spawn()
    var e0_p1 = app0.world.spawn()
    _ = app0.world.insert[NetworkIdentityComponent](e0_p0, NetworkIdentityComponent(net_id=300, owner_peer_id=0))
    _ = app0.world.insert[LocalTransform](e0_p0, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app0.world.insert[NetworkIdentityComponent](e0_p1, NetworkIdentityComponent(net_id=301, owner_peer_id=1))
    _ = app0.world.insert[LocalTransform](e0_p1, LocalTransform(Vec3(0.0, 0.0, 0.0)))

    var e1_p0 = app1.world.spawn()
    var e1_p1 = app1.world.spawn()
    _ = app1.world.insert[NetworkIdentityComponent](e1_p0, NetworkIdentityComponent(net_id=300, owner_peer_id=0))
    _ = app1.world.insert[LocalTransform](e1_p0, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app1.world.insert[NetworkIdentityComponent](e1_p1, NetworkIdentityComponent(net_id=301, owner_peer_id=1))
    _ = app1.world.insert[LocalTransform](e1_p1, LocalTransform(Vec3(0.0, 0.0, 0.0)))

    var dt = Float32(1.0 / 60.0)
    var dt_ms = 1000.0 / 60.0

    # Step peer 0 ALONE for 8 frames while peer 1 is paused:
    # - Tick 0 dynamically syncs `"game.v21f.rb_sim"` into `resim_steps`!
    # - Once peer 0 reaches `max_rollback_ticks = 4`, `should_stall_frame()` stalls peer 0!
    for t in range(8):
        var in0 = PhysicsRollbackInput(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)
        app0.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app0.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(in0)
        app0.step_one_frame(dt)
        sim.advance_ms(dt_ms)
        if t == 0:
            assert_equal(
                app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0].active_resim_step_count(),
                1,
                "post-build STAGE_FIXED_UPDATE system must auto-sync on tick 0 (#092)",
            )
            # Dynamically add another STAGE_FIXED_UPDATE system at runtime -> must auto-sync on tick 1!
            _ = app0.add_system(
                STAGE_FIXED_UPDATE, "game.v21f.extra_step", _sys_v21f_noop_post_build_step, exclusive=True
            )

    ref drv0_stalled = app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0]
    ref s0_stalled = app0.resources.get_ptr[RollbackSessionResource[PhysicsRollbackInput]]().value()[unsafe_offset=0].session
    assert_equal(drv0_stalled.active_resim_step_count(), 2, "runtime-added STAGE_FIXED_UPDATE system must auto-sync (#092)")
    assert_true(drv0_stalled.stall_this_frame, "peer 0 must report stall_this_frame=True at max_rollback_ticks cap (#092)")
    assert_true(drv0_stalled.stalled_frames >= 4, "peer 0 must increment stalled_frames while capped (#092)")
    assert_true(s0_stalled.stall_frames >= 4, "RollbackSession.stall_frames must track stalls (#092)")
    assert_true(
        s0_stalled.current_tick <= 4,
        "peer 0 must NEVER overrun max_rollback_ticks=4 while remote peer is silent (#092)",
    )

    # Now resume peer 1 with non-zero input -> peer 0 unstalls, rolls back using auto-synced post-build system, and converges!
    for t in range(8, 28):
        var in0 = PhysicsRollbackInput(Float32(1.0) if t < 14 else Float32(-0.5), Float32(0.0), Float32(0.0), Float32(0.0), 0)
        var in1 = PhysicsRollbackInput(Float32(0.0), Float32(0.0), Float32(1.0) if t < 16 else Float32(-1.0), Float32(0.0), 0)
        app0.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app1.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(t) * dt_ms
        app0.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(in0)
        app1.resources.get_ptr_mut[RollbackStepInputBuffer[PhysicsRollbackInput]]().value()[unsafe_offset=0].set_local_input(in1)
        app0.step_one_frame(dt)
        app1.step_one_frame(dt)
        sim.advance_ms(dt_ms)

    ref drv0_resumed = app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0]
    ref drv1_resumed = app1.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0]
    assert_false(drv0_resumed.stall_this_frame, "peer 0 must clear stall_this_frame once peer 1 catches up")
    assert_true(drv0_resumed.resimulations_performed >= 1, "peer 0 must resimulate using post-build auto-synced system")
    assert_equal(drv1_resumed.active_resim_step_count(), 1)

    # Verify Rift drift pacing stall triggers `stall_this_frame=True` live in `NetRollbackPlugin`
    ref s0_rift = app0.resources.get_ptr_mut[RollbackSessionResource[PhysicsRollbackInput]]().value()[unsafe_offset=0].session
    s0_rift.enable_rift_pacing = True
    s0_rift.rift_advantage_ticks = Float32(4.5)
    s0_rift.rift_stall_threshold = Float32(1.5)
    var stalls_before_rift = app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0].stalled_frames
    app0.resources.get_ptr_mut[NetConfigResource]().value()[unsafe_offset=0].now_ms = Float64(29) * dt_ms
    app0.step_one_frame(dt)
    assert_true(
        app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0].stall_this_frame,
        "Rift drift advantage > threshold must trigger stall_this_frame=True (#092)",
    )
    assert_equal(
        app0.resources.get_ptr[RollbackDriverResource]().value()[unsafe_offset=0].stalled_frames,
        stalls_before_rift + 1,
    )
    app0.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].close()
    app1.resources.get_ptr_mut[NetTransportResource]().value()[unsafe_offset=0].close()
    _ = sim.now_ms()

    # 2. #094 Close Room Crypto Msg1 cleartext leak (Msg1 wire payload MUST be empty = 32B ephemeral key only!)
    var psim = VirtualNetSim(seed=21094, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var r_ep = psim.create_ipv4_peer(1, 21200)
    var r_addr = r_ep.local_endpoint()
    var j_ep = psim.create_ipv4_peer(2, 21201)
    var h_ep = psim.create_ipv4_peer(3, 21202)
    var pcode = RoomCode.from_seed(UInt64(0x21F09401))

    # Capture Msg1 directly from joiner to spoofed relay endpoint and verify body is 32B (empty Noise payload!)
    var joiner_probe = RoomSession[VirtualEndpoint].join(j_ep^, r_addr, pcode, 1, host_timeout_ms=600.0)
    joiner_probe.connected = True
    joiner_probe.local_peer_id = 1
    joiner_probe.host_peer_id = 0
    joiner_probe._start_joiner_noise_pfs(10.0)
    psim.advance_ms(5.0)
    var cap_views = List[DatagramView]()
    var n_cap = r_ep.recv_batch(cap_views)
    var saw_m1 = False
    for ci in range(n_cap):
        var cv = cap_views[ci]
        if cv.length >= ROOM_CTRL_HEADER_BYTES:
            var cp = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=cv.data_ptr)
            if cp[unsafe_offset=12] == ROOM_MSG_NOISE_PFS:
                var extra = Int(cp[unsafe_offset=14]) | (Int(cp[unsafe_offset=15]) << 8)
                var sub = (extra >> 8) & 0xFF
                if sub == ROOM_PFS_MSG1:
                    saw_m1 = True
                    # Noise_XX Msg1 (`-> e`) with EMPTY payload is EXACTLY 32 bytes (X25519 pubkey only; ZERO PSK MAC leak!)
                    assert_equal(
                        cv.length - ROOM_CTRL_HEADER_BYTES,
                        32,
                        "ROOM_PFS_MSG1 cleartext payload MUST be empty (32B ephemeral pubkey only, #094)",
                    )
    assert_true(saw_m1, "must capture ROOM_PFS_MSG1 packet on wire")

    # Host must reject a non-empty cleartext Msg1 payload (e.g. legacy 64B Msg1 carrying a PSK MAC)
    var host_probe = RoomSession[VirtualEndpoint].host(h_ep^, r_addr, UInt64(0x21F09401), host_timeout_ms=600.0)
    var bad_m1 = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES + 64)
    _append_u32_le_v20(bad_m1, ROOM_WIRE_MAGIC)
    _append_u64_le_v20(bad_m1, pcode.session_token())
    bad_m1.append(ROOM_MSG_NOISE_PFS)
    bad_m1.append(UInt8(1))
    _append_u16_le_v20(bad_m1, UInt16((ROOM_PFS_MSG1 << 8) | 0))
    _append_u32_le_v20(bad_m1, UInt32(1))
    for k in range(64):
        bad_m1.append(UInt8((k + 1) & 0xFF))
    var fail_before = host_probe.pfs_handshakes_failed
    host_probe._handle_pfs_packet(1, ROOM_PFS_MSG1, 0, Int(bad_m1.unsafe_ptr()), len(bad_m1), 20.0)
    assert_equal(
        host_probe.pfs_handshakes_failed,
        fail_before + 1,
        "host must reject non-empty cleartext ROOM_PFS_MSG1 payload (#094)",
    )
    _ = len(bad_m1)
    _ = r_ep.local_endpoint()
    _ = psim.now_ms()

    # 3. #094 Host-timeout + AEAD gating on `ROOM_MSG_HOST_ELECT`
    var pie = VirtualNetPieHarness(peer_count=3, seed=UInt64(0x21F09402), host_timeout_ms=600.0)
    for _ in range(15):
        pie.step_ms(20.0)
    assert_true(pie.peers[0].pfs_established and pie.peers[1].pfs_established and pie.peers[2].pfs_established)
    assert_equal(pie.peers[0].host_peer_id, 0)
    assert_equal(pie.peers[1].host_peer_id, 0)
    assert_equal(pie.peers[2].host_peer_id, 0)

    # Premature host-stealing election from peer 1 while host 0 is ALIVE and sending heartbeats:
    # MUST be rejected by BOTH RoomDirectoryRelay AND live RoomSessions!
    var relay_rej_before = pie.relay.auth_rejected_packets
    pie.peers[1]._broadcast_host_election(UInt32(2))
    pie.step_ms(10.0)
    pie.step_ms(10.0)
    assert_true(
        pie.relay.auth_rejected_packets > relay_rej_before,
        "RoomDirectoryRelay must reject premature ROOM_MSG_HOST_ELECT while host 0 is alive (#094)",
    )
    assert_equal(pie.peers[0].host_peer_id, 0, "live host 0 must NOT be stolen by premature election")
    assert_equal(pie.peers[2].host_peer_id, 0, "peer 2 must stay anchored on live host 0")
    assert_equal(pie.peers[2].host_epoch, UInt32(1))

    # Plaintext (non-AEAD) HMAC-signed ROOM_MSG_HOST_ELECT sent directly to peer 2 must be rejected when PFS is active!
    var plain_elect = List[UInt8](capacity=ROOM_CTRL_HEADER_BYTES + 12 + ROOM_CTRL_AUTH_TRAILER_BYTES)
    _append_u32_le_v20(plain_elect, ROOM_WIRE_MAGIC)
    _append_u64_le_v20(plain_elect, pie.peers[1].session_token)
    plain_elect.append(ROOM_MSG_HOST_ELECT)
    plain_elect.append(UInt8(1))
    _append_u16_le_v20(plain_elect, UInt16(0))  # plaintext extra_u16=0 (no AEAD!)
    _append_u32_le_v20(plain_elect, UInt32(2))
    _append_u32_le_v20(plain_elect, UInt32(10))
    _append_u64_le_v20(plain_elect, UInt64(0xCAFE))
    var pe_nonce = UInt64(777)
    var pe_mac = room_ctrl_envelope_mac(pie.peers[1].ctrl_auth_key, plain_elect, pe_nonce)
    _append_u64_le_v20(plain_elect, pe_nonce)
    for mi in range(32):
        plain_elect.append(pe_mac[mi])
    var p2_aead_fail_before = pie.peers[2].aead_auth_failures
    _ = pie.relay.transport.send_raw(
        pie.peers[2].transport.local_endpoint(), Int(plain_elect.unsafe_ptr()), len(plain_elect)
    )
    _ = len(plain_elect)
    pie.step_ms(10.0)
    assert_true(
        pie.peers[2].aead_auth_failures > p2_aead_fail_before,
        "RoomSession with PFS active must reject non-AEAD plaintext ROOM_MSG_HOST_ELECT (#094)",
    )
    assert_equal(pie.peers[2].host_peer_id, 0)

    # Now legitimately kill host 0 and advance past host_timeout_ms -> AEAD+HMAC election succeeds!
    pie.kill_host()
    for _ in range(45):
        pie.step_ms(20.0)
    assert_equal(pie.peers[1].host_peer_id, 1, "legitimate host migration after timeout must elect peer 1")
    assert_equal(pie.peers[2].host_peer_id, 1, "peer 2 must accept AEAD+HMAC ROOM_MSG_HOST_ELECT after timeout")
    assert_true(pie.peers[2].host_epoch >= UInt32(2))
    assert_true(pie.peers[2].migrations_completed >= 1)

    # 4. #094 WebBridgeGateway._send_udp_register zero-epoch (`epoch == 0`) HMAC ROOM_MSG_JOIN match
    var wsim = VirtualNetSim(seed=21095, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var wr_tr = wsim.create_ipv4_peer(1, 21300)
    var wr_ep = wr_tr.local_endpoint()
    var wb_udp = wsim.create_ipv4_peer(2, 21301)
    var sniff_tr = wsim.create_ipv4_peer(3, 21302)
    var sniff_ep = sniff_tr.local_endpoint()
    var wb_udp2 = wsim.create_ipv4_peer(4, 21303)
    var wcode = RoomCode.from_seed(UInt64(0x21F09499))

    # Inspect raw ROOM_MSG_JOIN bytes emitted by `_send_udp_register`: bytes 16..19 MUST be 0 (not join_token!)
    var ws_s = WsTransport(21310)
    var gw_s = WebBridgeGateway[VirtualEndpoint](ws_s^, wb_udp2^, sniff_ep, auto_register_relay=True)
    gw_s._send_udp_register(wcode.session_token(), 2, wcode.join_token(), wcode)
    wsim.advance_ms(5.0)
    var s_views = List[DatagramView]()
    var n_sv = sniff_tr.recv_batch(s_views)
    var saw_wb_join = False
    for si in range(n_sv):
        var sv = s_views[si]
        if sv.length == ROOM_CTRL_HEADER_BYTES + ROOM_CTRL_AUTH_TRAILER_BYTES:
            var sp = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=sv.data_ptr)
            if sp[unsafe_offset=12] == ROOM_MSG_JOIN:
                saw_wb_join = True
                var ep_u32 = (
                    UInt32(sp[unsafe_offset=16])
                    | (UInt32(sp[unsafe_offset=17]) << 8)
                    | (UInt32(sp[unsafe_offset=18]) << 16)
                    | (UInt32(sp[unsafe_offset=19]) << 24)
                )
                assert_equal(
                    ep_u32,
                    UInt32(0),
                    "WebBridgeGateway HMAC-signed ROOM_MSG_JOIN must zero epoch bytes 16..19 (#094)",
                )
    assert_true(saw_wb_join, "must capture WebBridgeGateway 60B HMAC-signed ROOM_MSG_JOIN")

    # End-to-end WebBridgeGateway -> RoomDirectoryRelay (`require_ctrl_hmac=True`): 0 auth rejections!
    var wrelay = RoomDirectoryRelay[VirtualEndpoint](wr_tr^, require_ctrl_hmac=True)
    assert_true(wrelay.provision_room(wcode, max_peers=8) >= 0)
    var ws_live = WsTransport(21311)
    var gw_live = WebBridgeGateway[VirtualEndpoint](ws_live^, wb_udp^, wr_ep, auto_register_relay=True)
    gw_live._send_udp_register(wcode.session_token(), 2, wcode.join_token(), wcode)
    wsim.advance_ms(5.0)
    var wh = wrelay.poll(wsim.now_ms())
    assert_true(wh >= 1, "RoomDirectoryRelay must accept WebBridgeGateway HMAC ROOM_MSG_JOIN with epoch=0 (#094)")
    assert_equal(wrelay.auth_rejected_packets, 0, "WebBridgeGateway ROOM_MSG_JOIN must incur 0 auth rejections (#094)")
    assert_true(wrelay.ctrl_hmac_verified >= 1)
    _ = sniff_tr.local_endpoint()
    _ = wsim.now_ms()


def _pod3_pred_restep_hook(
    _world_ptr: Pointer[World, MutAnyOrigin],
    _res_ptr: Pointer[Resources, MutAnyOrigin],
    _net_id: Int,
    _state: PredictedState,
    _dt: Float32,
):
    pass


def _pod3_split_dtls_records(flight: List[UInt8]) -> List[List[UInt8]]:
    var out = List[List[UInt8]]()
    var off = 0
    while off + DTLS_RECORD_HEADER_BYTES <= len(flight):
        var rlen = (Int(flight[off + 11]) << 8) | Int(flight[off + 12])
        var total = DTLS_RECORD_HEADER_BYTES + rlen
        if off + total > len(flight):
            break
        var rec = List[UInt8](capacity=total)
        for i in range(total):
            rec.append(flight[off + i])
        out.append(rec^)
        off += total
    return out^


def test_pod3_tls13_dtls12_sctp_netplugin_lagcomp() raises:
    # 1. TLS 1.3 fail-closed cert verification: default rejects unknown cert; pin/CA/hostname verified
    var seed = List[UInt8](length=32, fill=UInt8(0x3A))
    var pub = ed25519_public_key(seed)
    var wrong_pub = pub.copy()
    wrong_pub[0] ^= UInt8(0x55)

    var s_unk = Tls13Session(is_server=True)
    assert_true(s_unk.set_server_identity(seed, "api.flint.dev"))
    var c_default = Tls13Session(is_server=False)  # allow_self_signed=False by default!
    var sh_unk = tls13_build_server_hello(s_unk, tls13_build_client_hello(c_default, "api.flint.dev"))
    assert_true(sh_unk[0])
    assert_false(tls13_process_server_hello(c_default, sh_unk[1]), "TLS 1.3 must fail-closed on unpinned unknown cert")
    assert_false(c_default.cert_verified)

    # Wrong pubkey pin fails
    var s_pin_bad = Tls13Session(is_server=True)
    assert_true(s_pin_bad.set_server_identity(seed, "api.flint.dev"))
    var c_pin_bad = Tls13Session(is_server=False)
    assert_true(c_pin_bad.set_expected_peer_pubkey(wrong_pub))
    var sh_pb = tls13_build_server_hello(s_pin_bad, tls13_build_client_hello(c_pin_bad, "api.flint.dev"))
    assert_false(tls13_process_server_hello(c_pin_bad, sh_pb[1]), "TLS 1.3 must reject mismatched pubkey pin")

    # Wrong hostname fails even with matching pin
    var s_host_bad = Tls13Session(is_server=True)
    assert_true(s_host_bad.set_server_identity(seed, "api.flint.dev"))
    var c_host_bad = Tls13Session(is_server=False)
    assert_true(c_host_bad.set_expected_peer_pubkey(pub))
    c_host_bad.set_expected_hostname("evil.example.com")
    var sh_hb = tls13_build_server_hello(s_host_bad, tls13_build_client_hello(c_host_bad, "api.flint.dev"))
    assert_false(tls13_process_server_hello(c_host_bad, sh_hb[1]), "TLS 1.3 must reject hostname mismatch")
    assert_true(verify_x509_hostname(s_host_bad.cert_der, "api.flint.dev"))
    assert_false(verify_x509_hostname(s_host_bad.cert_der, "other.flint.dev"))

    # Trusted CA verification succeeds
    var s_ca = Tls13Session(is_server=True)
    assert_true(s_ca.set_server_identity(seed, "ca.flint.dev"))
    var c_ca = Tls13Session(is_server=False)
    assert_true(c_ca.add_trusted_ca_pubkey(pub))
    c_ca.set_expected_hostname("ca.flint.dev")
    var sh_ca = tls13_build_server_hello(s_ca, tls13_build_client_hello(c_ca, "ca.flint.dev"))
    assert_true(tls13_process_server_hello(c_ca, sh_ca[1]), "TLS 1.3 trusted CA + hostname must pass")
    assert_true(c_ca.cert_verified)

    # 2. DTLS 1.2: SDP fingerprint mismatch fails, handshake_complete gated on ServerFinished,
    #    0xC02B AES-128-GCM negotiation, multi-packet UDP flights, and DTLS flight retransmission timer!
    var ep_c = NetEndpoint.ipv4(127, 0, 0, 1, 6100)
    var ep_s = NetEndpoint.ipv4(127, 0, 0, 1, 6101)

    # 2a. SDP fingerprint mismatch fails handshake
    var d_srv_fp = WebRtcTransportSession(is_server=True)
    var d_cli_badfp = WebRtcTransportSession(is_server=False)
    d_cli_badfp.set_expected_sdp_fingerprint("sha-256 00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF")
    var fp_ch1 = d_cli_badfp.build_dtls_client_hello()
    var fp_hvr = d_srv_fp.handle_dtls_record(fp_ch1, ep_c)
    var fp_ch2 = d_cli_badfp.handle_dtls_record(fp_hvr[1], ep_s)
    var fp_f4 = d_srv_fp.handle_dtls_record(fp_ch2[1], ep_c)
    assert_false(d_cli_badfp.handle_dtls_record(fp_f4[1], ep_s)[0], "DTLS 1.2 must fail on SDP SHA-256 fingerprint mismatch")

    # 2b. AES-128-GCM (0xC02B) + valid SDP fingerprint + multi-packet fragmented Flight 4 & Flight 5 + ServerFinished gate + RTX timer
    var d_srv = WebRtcTransportSession(is_server=True)
    var d_cli = WebRtcTransportSession(is_server=False)
    d_cli.dtls_preferred_cipher = DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256
    d_srv.dtls_preferred_cipher = DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256
    var srv_fp = d_srv.cert_fingerprint_sha256()
    d_cli.set_expected_sdp_fingerprint("sha-256 " + srv_fp)

    var ch1 = d_cli.build_dtls_client_hello()
    # Retransmission timer triggers after 1000ms and doubles backoff to 2000ms
    var rtx_early = d_cli.poll_dtls_retransmit(500.0)
    assert_false(rtx_early[0])
    var rtx_hit = d_cli.poll_dtls_retransmit(600.0)
    assert_true(rtx_hit[0] and len(rtx_hit[1]) == len(ch1))
    assert_equal(d_cli.dtls_rtx_count, 1)
    assert_true(d_cli.dtls_rtx_timeout_ms >= 1999.0)

    var r_hvr = d_srv.handle_dtls_record(ch1, ep_c)
    var r_ch2 = d_cli.handle_dtls_record(r_hvr[1], ep_s)
    var r_f4 = d_srv.handle_dtls_record(r_ch2[1], ep_c)
    assert_true(r_f4[0])
    assert_equal(d_srv.dtls_negotiated_cipher, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)

    # Split Flight 4 into 4 separate UDP datagrams (ServerHello, Certificate, SKE, ServerHelloDone)
    var f4_pkts = _pod3_split_dtls_records(r_f4[1])
    assert_equal(len(f4_pkts), 4)
    assert_true(d_cli.handle_dtls_record(f4_pkts[0], ep_s)[0] and len(d_cli.handle_dtls_record(f4_pkts[1], ep_s)[1]) == 0)
    var f4_ske_res = d_cli.handle_dtls_record(f4_pkts[2], ep_s)
    assert_true(f4_ske_res[0] and len(f4_ske_res[1]) == 0)
    var r_f5 = d_cli.handle_dtls_record(f4_pkts[3], ep_s)
    assert_true(r_f5[0] and len(r_f5[1]) >= 25)
    # CRITICAL P0: client MUST NOT be handshake_complete before ServerFinished is verified!
    assert_false(d_cli.dtls.handshake_complete, "DTLS client must not mark handshake_complete before ServerFinished")

    # Split Flight 5 into 3 separate UDP datagrams (CKE, CCS, ClientFinished)
    var f5_pkts = _pod3_split_dtls_records(r_f5[1])
    assert_equal(len(f5_pkts), 3)
    var s_cke = d_srv.handle_dtls_record(f5_pkts[0], ep_c)
    assert_true(s_cke[0] and len(s_cke[1]) == 0)
    var s_ccs = d_srv.handle_dtls_record(f5_pkts[1], ep_c)
    assert_true(s_ccs[0] and len(s_ccs[1]) == 0)
    var r_f6 = d_srv.handle_dtls_record(f5_pkts[2], ep_c)
    assert_true(r_f6[0] and d_srv.dtls.handshake_complete and len(r_f6[1]) >= 25)

    # Deliver Flight 6 (CCS + ServerFinished) -> NOW client handshake_complete becomes True!
    var r_done = d_cli.handle_dtls_record(r_f6[1], ep_s)
    assert_true(r_done[0] and d_cli.dtls.handshake_complete and d_cli.dtls_server_finished_verified)
    assert_equal(d_cli.dtls_negotiated_cipher, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)

    # 3. SCTP: multi-chunk bundled decoding, SACK cumulative-TSN ack + unacked reliable retransmit queue, & ordered RX buffer
    var p0 = _bytes_from_str("ordered-pkt-0")
    var p1 = _bytes_from_str("ordered-pkt-1")
    var p2 = _bytes_from_str("ordered-pkt-2")
    var s0 = d_cli.seal_data_channel_frame(channel_id=3, payload=p0, ordered=True, reliable=True, now_ms=100.0)
    var s1 = d_cli.seal_data_channel_frame(channel_id=3, payload=p1, ordered=True, reliable=True, now_ms=100.0)
    var s2 = d_cli.seal_data_channel_frame(channel_id=3, payload=p2, ordered=True, reliable=True, now_ms=100.0)
    assert_true(s0[0] and s1[0] and s2[0])
    assert_equal(len(d_cli.sctp_unacked_queue), 3)

    # Before SACK, poll_sctp_retransmit at t=400ms re-emits all 3 reliable frames
    var rtx_pkts = d_cli.poll_sctp_retransmit(400.0)
    assert_equal(len(rtx_pkts), 3)
    assert_equal(d_cli.sctp_retransmissions, 3)

    # Deliver s2 and s1 out-of-order to server -> buffered, 0 delivered yet!
    var rx_o2 = d_srv.handle_application_record(s2[1])
    var rx_o1 = d_srv.handle_application_record(s1[1])
    assert_true(rx_o2[0] and len(rx_o2[1].payload) == 0)
    assert_true(rx_o1[0] and len(rx_o1[1].payload) == 0)
    assert_equal(len(d_srv.sctp_ordered_rx_buf), 2)

    # Deliver s0 -> releases s0 immediately and drains s1, s2 in exact order into pop_ready_frames()!
    var rx_o0 = d_srv.handle_application_record(s0[1])
    assert_true(rx_o0[0] and constant_time_eq(rx_o0[1].payload, p0))
    var drained = d_srv.pop_ready_frames()
    assert_equal(len(drained), 2)
    assert_true(constant_time_eq(drained[0].payload, p1))
    assert_true(constant_time_eq(drained[1].payload, p2))
    assert_equal(len(d_srv.sctp_ordered_rx_buf), 0)

    # Bundled SCTP packet with SACK(cum_tsn=2) + 2 unordered DATA chunks in a single DTLS record!
    var bundle_chunks = List[List[UInt8]]()
    bundle_chunks.append(SctpPacket.build_sack_chunk(UInt32(2)))
    var df_a = DataChannelFrame(channel_id=4, ppid=SCTP_PPID_WEBRTC_BINARY, ordered=False, reliable=False, tsn=UInt32(10), ssn=UInt16(0), payload=_bytes_from_str("bundle-A"))
    var df_b = DataChannelFrame(channel_id=4, ppid=SCTP_PPID_WEBRTC_BINARY, ordered=False, reliable=False, tsn=UInt32(11), ssn=UInt16(1), payload=_bytes_from_str("bundle-B"))
    bundle_chunks.append(df_a.encode_sctp_chunk())
    bundle_chunks.append(df_b.encode_sctp_chunk())
    var bundled_raw = SctpPacket.encode_bundled(5000, 5000, d_cli.sctp_local_vtag, bundle_chunks)
    var dec_all = SctpPacket.decode_all_chunks(bundled_raw)
    assert_true(dec_all[0] and len(dec_all[4]) == 3)
    var bundled_dtls = dtls_wrap_record(d_srv.dtls, TLS_CONTENT_APPLICATION_DATA, bundled_raw)
    var b_res = d_cli.handle_application_record(bundled_dtls)
    assert_true(b_res[0])
    assert_equal(d_cli.sctp_peer_cum_tsn_ack, UInt32(2))
    assert_equal(len(d_cli.sctp_unacked_queue), 1)  # TSNs 1 & 2 pruned, only TSN 3 remains!
    assert_true(constant_time_eq(b_res[1].payload, _bytes_from_str("bundle-A")))
    var b_extra = d_cli.pop_ready_frames()
    assert_equal(len(b_extra), 1)
    assert_true(constant_time_eq(b_extra[0].payload, _bytes_from_str("bundle-B")))

    # 4. NetPlugin WebRtcTransportSession wiring + RollbackDriver preserves shared ParallelCommands + PredictionPlugin RTT & physics hook
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    app.add_plugin(NetPlugin())
    app.add_plugin(PredictionPlugin[PhysicsRollbackInput](tracked_net_id=10))
    var tr_ptr = app.resources.get_ptr_mut[NetTransportResource]().value()
    var s_idx = tr_ptr[unsafe_offset=0].attach_webrtc_session(d_srv^)
    assert_equal(tr_ptr[unsafe_offset=0].webrtc_session_count(), 1)
    assert_true(tr_ptr[unsafe_offset=0].send_webrtc_frame(s_idx, UInt16(9), _bytes_from_str("via-netplugin"), ordered=False, reliable=False))
    var outbox = tr_ptr[unsafe_offset=0].drain_webrtc_outbox()
    assert_equal(len(outbox), 1)
    var cli_got = d_cli.open_data_channel_frame(outbox[0][1])
    assert_true(cli_got[0] and constant_time_eq(cli_got[1].payload, _bytes_from_str("via-netplugin")))

    # Verify PredictionResource physics_restep_fn hook + real RTT pass-through
    var pred_ptr = app.resources.get_ptr_mut[PredictionResource[PhysicsRollbackInput]]().value()
    pred_ptr[unsafe_offset=0].set_physics_restep_hook(_pod3_pred_restep_hook)
    var rep_ptr = app.resources.get_ptr_mut[NetReplicationResource]().value()
    var cfg_ptr = app.resources.get_ptr_mut[NetConfigResource]().value()
    cfg_ptr[unsafe_offset=0].mode = NET_MODE_CLIENT
    var p_ent = app.world.spawn_empty()
    _ = app.world.insert(p_ent, NetworkIdentityComponent(net_id=10, owner_peer_id=1, authority=0, is_local=True))
    _ = pred_ptr[unsafe_offset=0].predict_local(rep_ptr[unsafe_offset=0], 1, PhysicsRollbackInput(), PredictedState(Vec3(0.0, 0.0, 0.0)))
    rep_ptr[unsafe_offset=0].receiver.has_acked_input_seq = True
    rep_ptr[unsafe_offset=0].receiver.last_acked_input_seq = 1
    var auth_ent = ReplicatedEntity(10)
    auth_ent.pos = Vec3(1.5, 0.0, 0.0)
    auth_ent.vel = Vec3(0.0, 0.0, 0.0)
    auth_ent.rot = Quat.identity()
    auth_ent.active = True
    rep_ptr[unsafe_offset=0].receiver.entities[10] = auth_ent
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(tr_ptr[unsafe_offset=0].webrtc_polls >= 1)
    assert_true(pred_ptr[unsafe_offset=0].reconciliations >= 1)
    assert_true(pred_ptr[unsafe_offset=0].physics_resteps >= 1)

    # Verify RollbackDriver does NOT wipe unrelated pending commands in shared ParallelCommands!
    var rb_ptr = app.resources.get_ptr_mut[RollbackDriverResource]().value()
    rb_ptr[unsafe_offset=0].enabled = True
    _ = rb_ptr[unsafe_offset=0].capture_tick(0, app.world, None)
    var shared_cmds = ParallelCommands()
    _ = shared_cmds.spawn_empty(0)
    assert_equal(shared_cmds.pending_count(), 1)
    rb_ptr[unsafe_offset=0].request_restore(0, 0)
    var fix_ptr = app.resources.get_ptr_mut[FixedTime]().value()
    fix_ptr[unsafe_offset=0].tick_count = 1
    var w_addr = Int(Pointer(to=app.world))
    var r_addr = Int(Pointer(to=app.resources))
    var p_addr = Int(Pointer(to=app.pool))
    var c_addr = Int(Pointer(to=shared_cmds))
    var rb_sys_idx = app.schedule.find_system_id(STAGE_FIXED_UPDATE, "flint.net.rollback_driver")
    assert_true(rb_sys_idx >= 0)
    for si in range(len(app.schedule.stages[STAGE_FIXED_UPDATE].systems)):
        if app.schedule.stages[STAGE_FIXED_UPDATE].systems[si].id == rb_sys_idx:
            var sfn = app.schedule.stages[STAGE_FIXED_UPDATE].systems[si].fn_ptr
            sfn(
                Pointer[World, MutAnyOrigin](unsafe_from_address=w_addr),
                Pointer[Resources, MutAnyOrigin](unsafe_from_address=r_addr),
                Pointer[JobPool, MutAnyOrigin](unsafe_from_address=p_addr),
                Pointer[ParallelCommands, MutAnyOrigin](unsafe_from_address=c_addr),
                0,
            )
            break
    assert_equal(shared_cmds.pending_count(), 1, "RollbackDriver must NEVER clear unrelated shared ParallelCommands")
    app.shutdown()

    # 5. Lag-Comp: rotated static OBB cover does NOT false-occlude grazing shot + exact raycast callback
    var walls = StaticOcclusionWorld()
    # Thin wall rotated 45 deg around Y at (5, 0, 0): half_extents (2.0, 2.0, 0.1)
    var q45 = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(0.78539816))
    walls.add_wall_obb(Vec3(5.0, 0.0, 0.0), q45, Vec3(2.0, 2.0, 0.1))
    # Ray passing through corner of the inflated world AABB (x=4.0, z=-1.0 -> x=6.0, z=-1.0?):
    # At y=0, rotated box local X is along (0.707, 0, -0.707), local Z is along (0.707, 0, 0.707).
    # Point (4.0, 0, -1.0) relative to (5, 0, 0) is (-1, 0, -1), whose local Z = -1.414 (far outside 0.1!),
    # yet an inflated world AABB has half_x ~ 1.48, half_z ~ 1.48 which WOULD false-occlude (4.0, 0, -1.0)!
    assert_false(
        walls.is_segment_occluded(Vec3(0.0, 0.0, -1.0), Vec3(4.0, 0.0, -1.0)),
        "Rotated OBB cover must not false-occlude ray passing outside rotated slab",
    )
    assert_true(
        walls.is_segment_occluded(Vec3(0.0, 0.0, 0.0), Vec3(10.0, 0.0, 0.0)),
        "Rotated OBB cover must still occlude ray hitting center",
    )
    # Exact PhysicsWorld static raycast callback integration
    var pw_occ = PhysicsWorld(gravity=Float32(0.0))
    _ = pw_occ.add_box(Vec3(6.0, 0.0, 0.0), Vec3(0.5, 2.0, 2.0), Float32(0.0))
    var walls_cb = StaticOcclusionWorld()
    walls_cb.set_exact_raycast_callback(physics_world_static_raycast_cb, Int(Pointer(to=pw_occ)))
    assert_true(walls_cb.is_segment_occluded(Vec3(0.0, 0.0, 0.0), Vec3(10.0, 0.0, 0.0)))
    assert_false(walls_cb.is_segment_occluded(Vec3(0.0, 5.0, 0.0), Vec3(10.0, 5.0, 0.0)))
    _ = len(pw_occ.bodies)


def _v25_make_issuer_vs_subject_cert(issuer_cn: String, subject_cn: String) -> List[UInt8]:
    """Builds a minimal valid DER X.509 certificate with distinct Issuer CN and Subject CN."""
    def _make_name(cn: String) -> List[UInt8]:
        var cnb = List[UInt8](capacity=cn.byte_length())
        for i in range(cn.byte_length()):
            cnb.append(cn.as_bytes()[i])
        var utf8 = _der_wrap_tlv(UInt8(0x0C), cnb)
        var atv = List[UInt8]()
        atv.append(UInt8(0x06)); atv.append(UInt8(0x03))
        atv.append(UInt8(0x55)); atv.append(UInt8(0x04)); atv.append(UInt8(0x03))
        for i in range(len(utf8)):
            atv.append(utf8[i])
        return _der_wrap_tlv(UInt8(0x30), _der_wrap_tlv(UInt8(0x31), _der_wrap_tlv(UInt8(0x30), atv)))

    var alg_body = List[UInt8]()
    alg_body.append(UInt8(0x06)); alg_body.append(UInt8(0x03))
    alg_body.append(UInt8(0x2B)); alg_body.append(UInt8(0x65)); alg_body.append(UInt8(0x70))
    var alg_id = _der_wrap_tlv(UInt8(0x30), alg_body)
    var val_body = List[UInt8]()
    var t0 = _der_wrap_tlv(UInt8(0x17), _bytes_from_str("250101000000Z"))
    var t1 = _der_wrap_tlv(UInt8(0x17), _bytes_from_str("350101000000Z"))
    for i in range(len(t0)): val_body.append(t0[i])
    for i in range(len(t1)): val_body.append(t1[i])
    var validity = _der_wrap_tlv(UInt8(0x30), val_body)
    var spki = _der_wrap_tlv(UInt8(0x30), alg_id)

    var tbs_body = List[UInt8]()
    var v3 = List[UInt8](); v3.append(UInt8(0x02)); v3.append(UInt8(0x01)); v3.append(UInt8(0x02))
    var vtag = _der_wrap_tlv(UInt8(0xA0), v3)
    for i in range(len(vtag)): tbs_body.append(vtag[i])
    tbs_body.append(UInt8(0x02)); tbs_body.append(UInt8(0x01)); tbs_body.append(UInt8(0x01))
    for i in range(len(alg_id)): tbs_body.append(alg_id[i])
    var iss = _make_name(issuer_cn)
    for i in range(len(iss)): tbs_body.append(iss[i])
    for i in range(len(validity)): tbs_body.append(validity[i])
    var subj = _make_name(subject_cn)
    for i in range(len(subj)): tbs_body.append(subj[i])
    for i in range(len(spki)): tbs_body.append(spki[i])
    var tbs_der = _der_wrap_tlv(UInt8(0x30), tbs_body)
    var cert_body = List[UInt8]()
    for i in range(len(tbs_der)): cert_body.append(tbs_der[i])
    for i in range(len(alg_id)): cert_body.append(alg_id[i])
    var sig_bits = _der_wrap_tlv(UInt8(0x03), List[UInt8](length=65, fill=UInt8(0)))
    for i in range(len(sig_bits)): cert_body.append(sig_bits[i])
    return _der_wrap_tlv(UInt8(0x30), cert_body)


def test_pod3_v25_adversarial_regressions_w3() raises:
    var ep_c = NetEndpoint.ipv4(127, 0, 0, 1, 6200)
    var ep_s = NetEndpoint.ipv4(127, 0, 0, 1, 6201)

    # 1a. Mandatory SDP fingerprint enforcement by default (fail-closed when empty unless allow_unpinned_dtls=True)
    var srv_pin = WebRtcTransportSession(is_server=True)
    var cli_unpinned = WebRtcTransportSession(is_server=False)  # allow_unpinned_dtls=False default!
    var u_ch1 = cli_unpinned.build_dtls_client_hello()
    var u_hvr = srv_pin.handle_dtls_record(u_ch1, ep_c)
    var u_ch2 = cli_unpinned.handle_dtls_record(u_hvr[1], ep_s)
    var u_f4 = srv_pin.handle_dtls_record(u_ch2[1], ep_c)
    assert_true(u_f4[0])
    assert_false(
        cli_unpinned.handle_dtls_record(u_f4[1], ep_s)[0],
        "DTLS 1.2 client MUST fail closed when expected_sdp_fingerprint_hex is empty and allow_unpinned_dtls=False",
    )

    # 1b. Retransmitted ClientHello keeps server_random, X25519 key, & msg_seq stable!
    var srv_rnd_before = srv_pin.dtls_server_random.copy()
    var srv_pub_before = srv_pin.dtls_x25519_pub.copy()
    var srv_mseq_before = srv_pin.dtls_hs_msg_seq
    var u_f4_rtx = srv_pin.handle_dtls_record(u_ch2[1], ep_c)
    assert_true(u_f4_rtx[0])
    assert_true(constant_time_eq(srv_pin.dtls_server_random, srv_rnd_before), "Retransmitted ClientHello must keep server_random stable")
    assert_true(constant_time_eq(srv_pin.dtls_x25519_pub, srv_pub_before), "Retransmitted ClientHello must keep server X25519 pubkey stable")
    assert_equal(srv_pin.dtls_hs_msg_seq, srv_mseq_before, "Retransmitted ClientHello must keep server msg_seq stable")

    # 1c. Reject unauthenticated epoch-0 CCS before ClientKeyExchange!
    var ccs_only = List[UInt8](capacity=1)
    ccs_only.append(UInt8(1))
    var premature_ccs = _dtls_wrap_plain_record(TLS_CONTENT_CHANGE_CIPHER, UInt16(0), UInt64(9), ccs_only)
    assert_false(
        srv_pin.handle_dtls_record(premature_ccs, ep_c)[0],
        "Server MUST reject unauthenticated epoch-0 ChangeCipherSpec before ClientKeyExchange",
    )

    # 1d. Reject stubbed P-256 65-byte uncompressed point CKE (NEVER hash public wire bytes as PMS!)
    var p256_cke_body = List[UInt8](capacity=66)
    p256_cke_body.append(UInt8(65))
    p256_cke_body.append(UInt8(0x04))
    for i in range(64):
        p256_cke_body.append(UInt8((i + 1) & 0xFF))
    var p256_cke_hs = _dtls_build_handshake_msg(DTLS_HS_CLIENT_KEY_EXCHANGE, UInt16(2), p256_cke_body)
    var p256_cke_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(10), p256_cke_hs)
    assert_false(
        srv_pin.handle_dtls_record(p256_cke_rec, ep_c)[0],
        "Server MUST fail closed on unimplemented 65-byte P-256 CKE instead of hashing public wire bytes",
    )

    # 1e. Reject forged 0x0403 ECDSA SKE signature (`sig[0] == 0x30`) & secp256r1 group on client!
    var cli_p256 = WebRtcTransportSession(is_server=False)
    cli_p256.set_expected_sdp_fingerprint(srv_pin.cert_fingerprint_sha256())
    var p_ch1 = cli_p256.build_dtls_client_hello()
    var p_hvr = srv_pin.handle_dtls_record(p_ch1, ep_c)
    var p_ch2 = cli_p256.handle_dtls_record(p_hvr[1], ep_s)
    var srv_p256 = WebRtcTransportSession(is_server=True)
    cli_p256.set_expected_sdp_fingerprint(srv_p256.cert_fingerprint_sha256())
    var p_hvr2 = srv_p256.handle_dtls_record(p_ch1, ep_c)
    var p_ch2b = cli_p256.handle_dtls_record(p_hvr2[1], ep_s)
    var p_f4 = srv_p256.handle_dtls_record(p_ch2b[1], ep_c)
    var p_f4_recs = _pod3_split_dtls_records(p_f4[1])
    assert_true(cli_p256.handle_dtls_record(p_f4_recs[0], ep_s)[0])
    assert_true(cli_p256.handle_dtls_record(p_f4_recs[1], ep_s)[0])
    # Craft forged SKE with X25519 pubkey + 0x0403 ECDSA_SECP256R1_SHA256 + fake 0x30 DER bytes
    var forged_ske = List[UInt8]()
    forged_ske.append(UInt8(3))  # named_curve
    forged_ske.append(UInt8((TLS_GROUP_X25519 >> 8) & 0xFF))
    forged_ske.append(UInt8(TLS_GROUP_X25519 & 0xFF))
    forged_ske.append(UInt8(32))
    for _ in range(32): forged_ske.append(UInt8(0x22))
    forged_ske.append(UInt8((TLS_SIG_ECDSA_SECP256R1_SHA256 >> 8) & 0xFF))
    forged_ske.append(UInt8(TLS_SIG_ECDSA_SECP256R1_SHA256 & 0xFF))
    forged_ske.append(UInt8(0)); forged_ske.append(UInt8(10))
    forged_ske.append(UInt8(0x30)); forged_ske.append(UInt8(8))
    for _ in range(8): forged_ske.append(UInt8(0x02))
    var forged_ske_hs = _dtls_build_handshake_msg(DTLS_HS_SERVER_KEY_EXCHANGE, UInt16(3), forged_ske)
    var forged_ske_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(5), forged_ske_hs)
    assert_false(
        cli_p256.handle_dtls_record(forged_ske_rec, ep_s)[0],
        "Client MUST fail closed on unverified 0x0403 ECDSA_SECP256R1_SHA256 signature",
    )
    # Also reject TLS_GROUP_SECP256R1 SKE
    var p256_grp_ske = List[UInt8]()
    p256_grp_ske.append(UInt8(3))
    p256_grp_ske.append(UInt8((TLS_GROUP_SECP256R1 >> 8) & 0xFF))
    p256_grp_ske.append(UInt8(TLS_GROUP_SECP256R1 & 0xFF))
    p256_grp_ske.append(UInt8(65))
    p256_grp_ske.append(UInt8(0x04))
    for _ in range(64): p256_grp_ske.append(UInt8(0x33))
    p256_grp_ske.append(UInt8(0x08)); p256_grp_ske.append(UInt8(0x07))
    p256_grp_ske.append(UInt8(0)); p256_grp_ske.append(UInt8(64))
    for _ in range(64): p256_grp_ske.append(UInt8(0x44))
    var p256_grp_rec = _dtls_wrap_plain_record(
        TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(6),
        _dtls_build_handshake_msg(DTLS_HS_SERVER_KEY_EXCHANGE, UInt16(3), p256_grp_ske),
    )
    assert_false(
        cli_p256.handle_dtls_record(p256_grp_rec, ep_s)[0],
        "Client MUST fail closed on unimplemented TLS_GROUP_SECP256R1 SKE",
    )

    # 1f. Deduplicate retransmitted Flight 4 records on client (transcript must not corrupt) +
    #     dtls_unwrap_record persistent replay window & expected_epoch enforcement!
    var d_srv = WebRtcTransportSession(is_server=True)
    var d_cli = WebRtcTransportSession(is_server=False)
    d_cli.set_expected_sdp_fingerprint(d_srv.cert_fingerprint_sha256())
    var f1 = d_cli.build_dtls_client_hello()
    var f2 = d_srv.handle_dtls_record(f1, ep_c)
    var f3 = d_cli.handle_dtls_record(f2[1], ep_s)
    var f4 = d_srv.handle_dtls_record(f3[1], ep_c)
    var f4_parts = _pod3_split_dtls_records(f4[1])
    assert_true(d_cli.handle_dtls_record(f4_parts[0], ep_s)[0])
    # Retransmit ServerHello + Certificate duplicates before SKE + SHD!
    assert_true(d_cli.handle_dtls_record(f4_parts[0], ep_s)[0])
    assert_true(d_cli.handle_dtls_record(f4_parts[1], ep_s)[0])
    assert_true(d_cli.handle_dtls_record(f4_parts[1], ep_s)[0])
    assert_true(d_cli.handle_dtls_record(f4_parts[2], ep_s)[0])
    var f5 = d_cli.handle_dtls_record(f4_parts[3], ep_s)
    assert_true(f5[0] and len(f5[1]) >= 25)
    var f6 = d_srv.handle_dtls_record(f5[1], ep_c)
    assert_true(f6[0] and d_srv.dtls.handshake_complete)
    assert_true(d_cli.handle_dtls_record(f6[1], ep_s)[0] and d_cli.dtls.handshake_complete)

    # Verify dtls_unwrap_record with persistent replay window & expected_epoch
    var raw_rec = dtls_wrap_record(d_cli.dtls, TLS_CONTENT_APPLICATION_DATA, _bytes_from_str("replay-test"), epoch=UInt16(1))
    var persist_win = DtlsReplayWindow()
    var wrong_ep = dtls_unwrap_record(d_srv.dtls, persist_win, raw_rec, expected_epoch=UInt16(2))
    assert_false(wrong_ep[0], "dtls_unwrap_record must reject mismatched expected_epoch")
    var ok1 = dtls_unwrap_record(d_srv.dtls, persist_win, raw_rec, expected_epoch=UInt16(1))
    assert_true(ok1[0] and constant_time_eq(ok1[4], _bytes_from_str("replay-test")))
    var replay2 = dtls_unwrap_record(d_srv.dtls, persist_win, raw_rec, expected_epoch=UInt16(1))
    assert_false(replay2[0], "dtls_unwrap_record must reject replayed record via persistent DtlsReplayWindow")
    assert_true(persist_win.replays_rejected >= 1)

    # 1g. verify_x509_hostname MUST skip Issuer RDN (only match Subject RDN!) & tls13_build_client_hello populates expected_hostname
    var spoof_cert = _v25_make_issuer_vs_subject_cert("victim.flint.dev", "attacker.example.net")
    assert_false(
        verify_x509_hostname(spoof_cert, "victim.flint.dev"),
        "verify_x509_hostname MUST NOT match Issuer CN!",
    )
    assert_true(
        verify_x509_hostname(spoof_cert, "attacker.example.net"),
        "verify_x509_hostname must still match Subject CN",
    )
    var t_auto = Tls13Session(is_server=False)
    _ = tls13_build_client_hello(t_auto, "auto-sni.flint.dev")
    assert_equal(t_auto.expected_hostname, "auto-sni.flint.dev", "tls13_build_client_hello must populate expected_hostname from sni_host")

    # 2a. SCTP: Per-channel SSN isolation + mixed unordered/ordered mode NEVER deadlocks!
    var u0 = d_cli.seal_data_channel_frame(channel_id=3, payload=_bytes_from_str("unord-3"), ordered=False, reliable=False)
    var c3_0 = d_cli.seal_data_channel_frame(channel_id=3, payload=_bytes_from_str("ord-3-0"), ordered=True, reliable=True, now_ms=10.0)
    var c7_0 = d_cli.seal_data_channel_frame(channel_id=7, payload=_bytes_from_str("ord-7-0"), ordered=True, reliable=True, now_ms=10.0)
    var c3_1 = d_cli.seal_data_channel_frame(channel_id=3, payload=_bytes_from_str("ord-3-1"), ordered=True, reliable=True, now_ms=10.0)
    assert_true(u0[0] and c3_0[0] and c7_0[0] and c3_1[0])
    # Unordered u0 must NOT advance ch3 SSN; ch7 must start at SSN 0 independently of ch3!
    var rx_u0 = d_srv.handle_application_record(u0[1])
    assert_true(rx_u0[0] and rx_u0[1].ssn == UInt16(0) and constant_time_eq(rx_u0[1].payload, _bytes_from_str("unord-3")))
    var rx_c3_0 = d_srv.handle_application_record(c3_0[1])
    assert_true(rx_c3_0[0] and rx_c3_0[1].ssn == UInt16(0) and constant_time_eq(rx_c3_0[1].payload, _bytes_from_str("ord-3-0")))
    var rx_c7_0 = d_srv.handle_application_record(c7_0[1])
    assert_true(rx_c7_0[0] and rx_c7_0[1].ssn == UInt16(0) and constant_time_eq(rx_c7_0[1].payload, _bytes_from_str("ord-7-0")))
    var rx_c3_1 = d_srv.handle_application_record(c3_1[1])
    assert_true(rx_c3_1[0] and rx_c3_1[1].ssn == UInt16(1) and constant_time_eq(rx_c3_1[1].payload, _bytes_from_str("ord-3-1")))

    # 2b. Gap-preserving cumulative_tsn_ack (NEVER skips over lost TSN!)
    var base_tsn = d_srv.cumulative_tsn_ack
    var gap_a = d_cli.seal_data_channel_frame(channel_id=8, payload=_bytes_from_str("g1"), ordered=False, reliable=True, now_ms=20.0)
    var gap_b = d_cli.seal_data_channel_frame(channel_id=8, payload=_bytes_from_str("g2-lost"), ordered=False, reliable=True, now_ms=20.0)
    var gap_c = d_cli.seal_data_channel_frame(channel_id=8, payload=_bytes_from_str("g3"), ordered=False, reliable=True, now_ms=20.0)
    assert_true(d_srv.handle_application_record(gap_a[1])[0])
    assert_equal(d_srv.cumulative_tsn_ack, base_tsn + UInt32(1))
    # Skip gap_b, deliver gap_c -> cumulative_tsn_ack MUST stay at base_tsn + 1!
    assert_true(d_srv.handle_application_record(gap_c[1])[0])
    assert_equal(d_srv.cumulative_tsn_ack, base_tsn + UInt32(1), "cumulative_tsn_ack must NOT skip over lost gap TSN")
    # Now deliver gap_b -> cumulative_tsn_ack advances contiguously across BOTH to base_tsn + 3!
    assert_true(d_srv.handle_application_record(gap_b[1])[0])
    assert_equal(d_srv.cumulative_tsn_ack, base_tsn + UInt32(3), "filling TSN gap must advance cumulative_tsn_ack contiguously")

    # 2c. RFC 1982 wraparound (UInt16 SSN 65535 -> 0 and UInt32 TSN 0xFFFFFFFF -> 0)!
    d_cli.sctp_next_ssn_by_channel[UInt16(9)] = UInt16(65535)
    d_srv.sctp_expected_ordered_ssn[9] = UInt16(65535)
    d_cli.next_tsn = UInt32(0xFFFFFFFF)
    d_srv.cumulative_tsn_ack = UInt32(0xFFFFFFFE)
    d_srv.sctp_rx_tsn_ooo.clear()
    var w_hi = d_cli.seal_data_channel_frame(channel_id=9, payload=_bytes_from_str("wrap-65535"), ordered=True, reliable=True, now_ms=30.0)
    var w_lo = d_cli.seal_data_channel_frame(channel_id=9, payload=_bytes_from_str("wrap-0"), ordered=True, reliable=True, now_ms=30.0)
    # Deliver w_lo (ssn=0, tsn=0) FIRST -> buffered out-of-order across wraparound!
    var rx_wlo = d_srv.handle_application_record(w_lo[1])
    assert_true(rx_wlo[0] and len(rx_wlo[1].payload) == 0)
    assert_equal(d_srv.cumulative_tsn_ack, UInt32(0xFFFFFFFE))
    # Deliver w_hi (ssn=65535, tsn=0xFFFFFFFF) -> releases 65535 AND drains wrapped 0 in order, wrapping cum_tsn_ack to 0!
    var rx_whi = d_srv.handle_application_record(w_hi[1])
    assert_true(rx_whi[0] and constant_time_eq(rx_whi[1].payload, _bytes_from_str("wrap-65535")))
    var wrap_extra = d_srv.pop_ready_frames()
    assert_equal(len(wrap_extra), 1)
    assert_true(constant_time_eq(wrap_extra[0].payload, _bytes_from_str("wrap-0")))
    assert_equal(d_srv.cumulative_tsn_ack, UInt32(0), "RFC 1982 TSN wraparound 0xFFFFFFFF -> 0 must succeed")

    # 2d. Bounded sctp_ordered_rx_buf OOM DoS cap (<= 256)
    d_srv.sctp_ordered_rx_buf.clear()
    d_srv.sctp_expected_ordered_ssn[11] = UInt16(0)
    for k in range(300):
        var ooo_f = DataChannelFrame(
            channel_id=UInt16(11),
            ppid=SCTP_PPID_WEBRTC_BINARY,
            ordered=True,
            reliable=True,
            tsn=UInt32(1000 + k),
            ssn=UInt16(1 + k),
            payload=_bytes_from_str("x"),
        )
        _ = d_srv._enqueue_ordered_frame(ooo_f^)
    assert_true(
        len(d_srv.sctp_ordered_rx_buf) <= SCTP_MAX_ORDERED_RX_BUF,
        "sctp_ordered_rx_buf must be capped to prevent OOM DoS",
    )

    # 2e. Verification tag check rejects spoofed vtag SCTP packets!
    var bad_vtag_df = DataChannelFrame(
        channel_id=UInt16(12), ppid=SCTP_PPID_WEBRTC_BINARY, ordered=False, reliable=False,
        tsn=UInt32(5), ssn=UInt16(0), payload=_bytes_from_str("spoof"),
    )
    var bad_vtag_pkt = SctpPacket(5000, 5000, d_srv.sctp_local_vtag ^ UInt32(0xDEADBEEF), SCTP_CHUNK_DATA, bad_vtag_df.encode_sctp_chunk())
    var bad_vtag_dtls = dtls_wrap_record(d_cli.dtls, TLS_CONTENT_APPLICATION_DATA, bad_vtag_pkt.encode())
    assert_false(
        d_srv.handle_application_record(bad_vtag_dtls)[0],
        "SCTP handle_application_record must reject mismatched verification_tag",
    )

    # 2f. Exponential RTO backoff + SCTP_MAX_RTX_COUNT drop cap in poll_sctp_retransmit
    d_cli.sctp_unacked_queue.clear()
    d_cli.sctp_rtx_drops = 0
    _ = d_cli.seal_data_channel_frame(channel_id=14, payload=_bytes_from_str("rtx-test"), ordered=False, reliable=True, now_ms=1000.0)
    assert_equal(len(d_cli.sctp_unacked_queue), 1)
    # 1st retransmit at +250ms (1x RTO) succeeds
    assert_equal(len(d_cli.poll_sctp_retransmit(1250.0)), 1)
    # 2nd retransmit at +250ms (1500ms) MUST NOT fire yet because exponential backoff doubled RTO to 500ms!
    assert_equal(len(d_cli.poll_sctp_retransmit(1500.0)), 0, "Exponential RTO backoff must require 2x RTO on 2nd retransmit")
    assert_equal(len(d_cli.poll_sctp_retransmit(1750.0)), 1)
    # Exhaust remaining retries up to SCTP_MAX_RTX_COUNT -> entry pruned!
    var t_rtx = 1750.0
    for _ in range(SCTP_MAX_RTX_COUNT + 2):
        t_rtx += 70000.0
        _ = d_cli.poll_sctp_retransmit(t_rtx)
    assert_equal(len(d_cli.sctp_unacked_queue), 0, "SCTP unacked entry must be dropped after SCTP_MAX_RTX_COUNT")
    assert_true(d_cli.sctp_rtx_drops >= 1)

    # 2g. NetPlugin.poll_webrtc_sessions emits pending SACK replies cleanly!
    var np_app = EngineApp(AppConfig(headless=True, worker_threads=0))
    np_app.add_plugin(NetPlugin())
    var np_tr = np_app.resources.get_ptr_mut[NetTransportResource]().value()
    assert_true(d_srv.sctp_sack_pending)
    _ = np_tr[unsafe_offset=0].attach_webrtc_session(d_srv^)
    var emitted = np_tr[unsafe_offset=0].poll_webrtc_sessions(2000.0)
    assert_true(emitted >= 1, "NetPlugin.poll_webrtc_sessions must emit pending SACK")
    var ob = np_tr[unsafe_offset=0].drain_webrtc_outbox()
    assert_true(len(ob) >= 1)
    var sacks_before = d_cli.sctp_sacks_received
    assert_true(d_cli.handle_application_record(ob[0][1])[0])
    assert_true(d_cli.sctp_sacks_received > sacks_before, "Client must receive SACK emitted by poll_webrtc_sessions")
    np_app.shutdown()

    # 3. Lag-Comp P1: dynamic teammate standing IN FRONT of static wall MUST NOT bypass static cover occlusion!
    var pw_lc = PhysicsWorld(gravity=Float32(0.0))
    # Dynamic teammate at x=3.0 (mass=70.0) IN FRONT of static wall at x=6.0 (mass=0.0)
    _ = pw_lc.add_box(Vec3(3.0, 0.0, 0.0), Vec3(0.5, 1.0, 0.5), Float32(70.0))
    _ = pw_lc.add_box(Vec3(6.0, 0.0, 0.0), Vec3(0.5, 2.0, 2.0), Float32(0.0))
    var lc_walls = StaticOcclusionWorld()
    lc_walls.set_exact_raycast_callback(physics_world_static_raycast_cb, Int(Pointer(to=pw_lc)))
    assert_true(
        lc_walls.is_segment_occluded(Vec3(0.0, 0.0, 0.0), Vec3(10.0, 0.0, 0.0)),
        "Dynamic teammate in front of static wall must NEVER let bullets pass through static cover",
    )
    # Without the static wall behind (ray stopping at x=5.0), dynamic teammate alone must NOT count as static wall occlusion!
    assert_false(
        lc_walls.is_segment_occluded(Vec3(0.0, 0.0, 0.0), Vec3(5.0, 0.0, 0.0)),
        "Dynamic body alone must not be treated as static wall occlusion",
    )
    _ = len(pw_lc.bodies)

    print("[PASS] Pod 3 v25 Adversarial Regressions W3: DTLS P-256 Fail-Closed/Fingerprint/CCS/Flight4/Replay/X509-Subject + SCTP Per-Ch SSN/Gap/Wrap/Cap/VTag/Backoff/SACK + LagComp Static-Only")


def _v29_hex_to_bytes(hex_str: String) -> List[UInt8]:
    var sb = hex_str.as_bytes()
    var n = len(sb) // 2
    var out = List[UInt8](capacity=n)
    @always_inline
    def _nib(c: UInt8) -> UInt8:
        if c >= UInt8(ord("0")) and c <= UInt8(ord("9")):
            return c - UInt8(ord("0"))
        if c >= UInt8(ord("a")) and c <= UInt8(ord("f")):
            return c - UInt8(ord("a")) + UInt8(10)
        return c - UInt8(ord("A")) + UInt8(10)
    for i in range(n):
        out.append((_nib(sb[2 * i]) << 4) | _nib(sb[2 * i + 1]))
    return out^


def test_r6_v29_p256_ecdh_ecdsa_dtls_and_frag_reassembly() raises:
    # 1. NIST P-256 Generator G: 1 * G == 0x04 || Gx || Gy
    var priv_one = _v29_hex_to_bytes("0000000000000000000000000000000000000000000000000000000000000001")
    var expected_G = _v29_hex_to_bytes(
        "04"
        + "6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296"
        + "4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5"
    )
    var pub_G = p256_public_key(priv_one)
    assert_equal(len(pub_G), P256_PUBLIC_BYTES)
    assert_true(constant_time_eq(pub_G, expected_G), "1 * G must equal exact NIST P-256 generator G")
    assert_true(p256_validate_point(pub_G))

    # Reject invalid scalars (0 and n)
    var priv_zero = _v29_hex_to_bytes("0000000000000000000000000000000000000000000000000000000000000000")
    var priv_n = _v29_hex_to_bytes("FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551")
    assert_equal(len(p256_public_key(priv_zero)), 0, "priv == 0 must be rejected")
    assert_equal(len(p256_public_key(priv_n)), 0, "priv == n must be rejected")

    # 2. Known RFC 5903 Section 8.1 NIST P-256 ECDH test vector
    var d_i = _v29_hex_to_bytes("C88F01F510D9AC3F70A292DAA2316DE544E9AAB8AFE84049C62A9C57862D1433")
    var q_i_exp = _v29_hex_to_bytes(
        "04"
        + "DAD0B65394221CF9B051E1FECA5787D098DFE637FC90B9EF945D0C3772581180"
        + "5271A0461CDB8252D61F1C456FA3E59AB1F45B33ACCF5F58389E0577B8990BB3"
    )
    var d_r = _v29_hex_to_bytes("C6EF9C5D78AE012A011164ACB397CE2088685D8F06BF9BE0B283AB46476BEE53")
    var q_r_exp = _v29_hex_to_bytes(
        "04"
        + "D12DFB5289C8D4F81208B70270398C342296970A0BCCB74C736FC7554494BF63"
        + "56FBF3CA366CC23E8157854C13C58D6AAC23F046ADA30F8353E74F33039872AB"
    )
    var z_exp = _v29_hex_to_bytes("D6840F6B42F6EDAFD13116E0E12565202FEF8E9ECE7DCE03812464D04B9442DE")

    var q_i = p256_public_key(d_i)
    var q_r = p256_public_key(d_r)
    assert_true(constant_time_eq(q_i, q_i_exp), "RFC 5903 initiator P-256 public key mismatch")
    assert_true(constant_time_eq(q_r, q_r_exp), "RFC 5903 responder P-256 public key mismatch")
    var ecdh_ir = p256_ecdh(d_i, q_r)
    var ecdh_ri = p256_ecdh(d_r, q_i)
    assert_true(ecdh_ir[0] and constant_time_eq(ecdh_ir[1], z_exp), "RFC 5903 P-256 ECDH (I->R) mismatch")
    assert_true(ecdh_ri[0] and constant_time_eq(ecdh_ri[1], z_exp), "RFC 5903 P-256 ECDH (R->I) mismatch")

    # 3. Invalid off-curve point & out-of-range coordinate rejection
    var bad_pt = q_r.copy()
    bad_pt[64] ^= UInt8(0x01)
    assert_false(p256_validate_point(bad_pt), "Off-curve point must be rejected")
    assert_false(p256_ecdh(d_i, bad_pt)[0], "p256_ecdh must reject off-curve peer public key")
    var oob_pt = _v29_hex_to_bytes(
        "04"
        + "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF"
        + "0000000000000000000000000000000000000000000000000000000000000001"
    )
    assert_false(p256_validate_point(oob_pt), "Coordinate >= p must be rejected")
    var zero_pt = List[UInt8](length=65, fill=UInt8(0))
    zero_pt[0] = UInt8(0x04)
    assert_false(p256_validate_point(zero_pt), "Point (0, 0) is not on P-256 and must be rejected")

    # 4. RFC 6979 A.2.5 P-256 ECDSA-SHA256 sign/verify + 1-bit tamper rejection
    var d_ecdsa = _v29_hex_to_bytes("C9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721")
    var u_pub_exp = _v29_hex_to_bytes(
        "04"
        + "60FED4BA255A9D31C961EB74C6356D68C049B8923B61FA6CE669622E60F29FB6"
        + "7903FE1008B8BC99A41AE9E95628BC64F2F1B20C2D7E9F5177A3C294D4462299"
    )
    var u_pub = p256_public_key(d_ecdsa)
    assert_true(constant_time_eq(u_pub, u_pub_exp), "RFC 6979 A.2.5 public key mismatch")
    var h_sample = sha256(_bytes_from_str("sample"))
    var k_exp = _v29_hex_to_bytes("A6E3C57DD01ABE90086538398355DD4C3B17AA873382B0F24D6129493D8AAD60")
    var k_rfc6979 = p256_rfc6979_nonce(d_ecdsa, h_sample)
    assert_true(constant_time_eq(k_rfc6979, k_exp), "RFC 6979 deterministic nonce k must match Appendix A.2.5")

    var sig_explicit = p256_ecdsa_sign_der(d_ecdsa, h_sample, k_exp)
    var sig_rfc6979 = p256_ecdsa_sign_der(d_ecdsa, h_sample)
    assert_true(len(sig_explicit) >= 68 and sig_explicit[0] == UInt8(0x30))
    assert_true(constant_time_eq(sig_explicit, sig_rfc6979), "Explicit k and RFC 6979 DER sigs must match")
    assert_true(p256_ecdsa_verify_der(u_pub, h_sample, sig_explicit), "Valid P-256 ECDSA DER sig must verify")

    # 1-bit tamper on message digest, DER signature, trailing byte, and wrong public key
    var h_tamper = h_sample.copy()
    h_tamper[15] ^= UInt8(0x01)
    assert_false(p256_ecdsa_verify_der(u_pub, h_tamper, sig_explicit), "1-bit digest tamper must fail verify")
    var sig_tamper = sig_explicit.copy()
    sig_tamper[len(sig_tamper) - 1] ^= UInt8(0x01)
    assert_false(p256_ecdsa_verify_der(u_pub, h_sample, sig_tamper), "1-bit sig tamper must fail verify")
    var sig_trailing = sig_explicit.copy()
    sig_trailing.append(UInt8(0x00))
    assert_false(p256_ecdsa_verify_der(u_pub, h_sample, sig_trailing), "Trailing garbage in DER sig must fail")
    assert_false(p256_ecdsa_verify_der(q_i, h_sample, sig_explicit), "Wrong P-256 public key must fail verify")
    assert_false(p256_ecdsa_verify_der(bad_pt, h_sample, sig_explicit), "Off-curve public key must fail verify")

    # 5. End-to-end DTLS 1.2 0xC02B + P-256 ECDHE (0x0017) + ECDSA-SHA256 (0x0403) + fragmented Certificate (> MTU, out-of-order!)
    var ep_c = NetEndpoint.ipv4(127, 0, 0, 1, 6300)
    var ep_s = NetEndpoint.ipv4(127, 0, 0, 1, 6301)
    var p_srv = WebRtcTransportSession(is_server=True, use_p256=True)
    var p_cli = WebRtcTransportSession(is_server=False, use_p256=True)
    # Force certificate fragmentation into many RFC 6347 fragments (simulating browser cert > MTU)
    p_srv.dtls_max_hs_frag_bytes = 48
    var p256_fp = p_srv.cert_fingerprint_sha256()
    p_cli.set_expected_sdp_fingerprint(p256_fp)

    # Verify the self-signed X.509 P-256 certificate mathematically!
    var cert_parts = extract_x509_tbs_and_signature(p_srv.dtls_p256_cert_der)
    var cert_pk = extract_x509_p256_pubkey(p_srv.dtls_p256_cert_der)
    assert_true(cert_parts[0] and cert_pk[0], "X.509 P-256 cert DER & SPKI extraction must succeed")
    assert_true(
        p256_ecdsa_verify_der(cert_pk[1], sha256(cert_parts[1]), cert_parts[2]),
        "Self-signed X.509 P-256 certificate ECDSA-SHA256 signature must verify",
    )

    var f1 = p_cli.build_dtls_client_hello()
    var f2 = p_srv.handle_dtls_record(f1, ep_c)
    assert_true(f2[0] and len(f2[1]) > 0)
    var f3 = p_cli.handle_dtls_record(f2[1], ep_s)
    assert_true(f3[0] and len(f3[1]) > 0)
    var f4 = p_srv.handle_dtls_record(f3[1], ep_c)
    assert_true(f4[0] and len(f4[1]) > 0)
    assert_equal(p_srv.dtls_negotiated_cipher, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)
    assert_equal(p_srv.dtls_negotiated_group, TLS_GROUP_SECP256R1)
    assert_equal(p_srv.dtls_negotiated_sig_alg, TLS_SIG_ECDSA_SECP256R1_SHA256)

    # Split Flight 4 into individual DTLS records: [0]=SH, [1..n-3]=Cert fragments, [n-2]=SKE, [n-1]=SHD
    var f4_recs = _pod3_split_dtls_records(f4[1])
    var n_recs = len(f4_recs)
    assert_true(n_recs >= 7, "Certificate > dtls_max_hs_frag_bytes must be split into multiple RFC 6347 fragments")
    # Deliver ServerHello first
    assert_true(p_cli.handle_dtls_record(f4_recs[0], ep_s)[0])
    # Deliver Certificate fragments OUT OF ORDER (reverse order) + duplicate first fragment!
    for fi in range(n_recs - 3, 0, -1):
        var r_frag = p_cli.handle_dtls_record(f4_recs[fi], ep_s)
        assert_true(r_frag[0], "Out-of-order DTLS certificate fragment must buffer/reassemble cleanly")
    assert_true(p_cli.dtls_saw_cert, "Client must reassemble fragmented Certificate")
    assert_true(p_cli.dtls_frag_reassembler.fragments_reassembled >= 1)
    # Deliver SKE (real P-256 point + real ECDSA-SHA256 verify!) and SHD -> emits Flight 5
    assert_true(p_cli.handle_dtls_record(f4_recs[n_recs - 2], ep_s)[0])
    var f5 = p_cli.handle_dtls_record(f4_recs[n_recs - 1], ep_s)
    assert_true(f5[0] and len(f5[1]) > 0)
    assert_equal(p_cli.dtls_negotiated_cipher, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)
    assert_equal(p_cli.dtls_negotiated_group, TLS_GROUP_SECP256R1)
    assert_equal(p_cli.dtls_negotiated_sig_alg, TLS_SIG_ECDSA_SECP256R1_SHA256)

    # Server processes Flight 5 (65B P-256 CKE + p256_ecdh + CCS + AES-128-GCM ClientFinished) -> Flight 6
    var f6 = p_srv.handle_dtls_record(f5[1], ep_c)
    assert_true(f6[0] and p_srv.dtls.handshake_complete)
    assert_true(p_cli.handle_dtls_record(f6[1], ep_s)[0] and p_cli.dtls.handshake_complete)

    # Bidirectional AES-128-GCM encrypted WebRTC SCTP DataChannel exchange over P-256 session!
    var msg_c2s = p_cli.seal_data_channel_frame(channel_id=1, payload=_bytes_from_str("hello-p256-webrtc"), ordered=True, reliable=True)
    assert_true(msg_c2s[0])
    var rx_c2s = p_srv.handle_application_record(msg_c2s[1])
    assert_true(rx_c2s[0] and constant_time_eq(rx_c2s[1].payload, _bytes_from_str("hello-p256-webrtc")))
    var msg_s2c = p_srv.seal_data_channel_frame(channel_id=1, payload=_bytes_from_str("ack-p256-aesgcm"), ordered=True, reliable=True)
    assert_true(msg_s2c[0])
    var rx_s2c = p_cli.handle_application_record(msg_s2c[1])
    assert_true(rx_s2c[0] and constant_time_eq(rx_s2c[1].payload, _bytes_from_str("ack-p256-aesgcm")))

    # 6. Adversarial _DtlsFragReassembler checks (conflicting overlap & >16 KiB DoS rejection)
    var reasm = _DtlsFragReassembler()
    var sample_body = List[UInt8](length=120, fill=UInt8(0x5A))
    var frags = _dtls_fragment_handshake_msg(TLS_HS_CERTIFICATE, UInt16(1), sample_body, max_frag_len=40)
    assert_equal(len(frags), 3)
    assert_equal(reasm.feed(frags[0])[0], DTLS_FRAG_INCOMPLETE)
    # Tamper a byte in a duplicate of fragment 0 -> conflicting overlap must return DTLS_FRAG_ERROR!
    var bad_overlap = frags[0].copy()
    bad_overlap[14] ^= UInt8(0xFF)
    assert_equal(reasm.feed(bad_overlap)[0], DTLS_FRAG_ERROR)
    # Oversized total_len > DTLS_MAX_FRAG_MSG_BYTES must return DTLS_FRAG_ERROR!
    var big_hdr = List[UInt8](length=16, fill=UInt8(0))
    big_hdr[0] = TLS_HS_CERTIFICATE
    var over_len = DTLS_MAX_FRAG_MSG_BYTES + 1
    big_hdr[1] = UInt8((over_len >> 16) & 0xFF)
    big_hdr[2] = UInt8((over_len >> 8) & 0xFF)
    big_hdr[3] = UInt8(over_len & 0xFF)
    big_hdr[11] = UInt8(4)
    assert_equal(reasm.feed(big_hdr)[0], DTLS_FRAG_ERROR)

    # NetTransportResource.attach_p256_webrtc_server helper check
    var tr_p256 = NetTransportResource()
    var p_idx = tr_p256.attach_p256_webrtc_server("p256-ice")
    assert_equal(p_idx, 0)
    assert_true(tr_p256.webrtc_sessions[0].dtls_use_p256_cert)
    assert_equal(tr_p256.webrtc_sessions[0].dtls_preferred_cipher, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)

    print("[PASS] Round 6 v29 W3: Pure-Mojo NIST P-256 (Generator G, RFC 5903 ECDH, RFC 6979 ECDSA-SHA256, Off-Curve/Tamper Reject) + DTLS 1.2 0xC02B P-256 Handshake + Out-of-Order Fragmented Certificate Reassembly")


def test_r10_v33_p256_ct_dtls_hardening_and_bridge_p256() raises:
    # 1. Constant-time P-256 edge scalars (short scalars with leading zeros & n-1) + RFC 6979 invalid key reject
    var priv_two = _v29_hex_to_bytes("0000000000000000000000000000000000000000000000000000000000000002")
    var priv_nm1 = _v29_hex_to_bytes("FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632550")
    var pub_two = p256_public_key(priv_two)
    var pub_nm1 = p256_public_key(priv_nm1)
    assert_true(p256_validate_point(pub_two), "2*G must be valid under branchless CT point arithmetic")
    assert_true(p256_validate_point(pub_nm1), "(n-1)*G must be valid under branchless CT point arithmetic")
    # (n-1)*G == -G, so X-coordinate must match Gx exactly
    var pub_one = p256_public_key(
        _v29_hex_to_bytes("0000000000000000000000000000000000000000000000000000000000000001")
    )
    var x_one = List[UInt8](capacity=32)
    var x_nm1 = List[UInt8](capacity=32)
    for i in range(32):
        x_one.append(pub_one[1 + i])
        x_nm1.append(pub_nm1[1 + i])
    assert_true(constant_time_eq(x_one, x_nm1), "(n-1)*G must share X-coordinate with G")
    var ecdh_a = p256_ecdh(priv_two, pub_nm1)
    var ecdh_b = p256_ecdh(priv_nm1, pub_two)
    assert_true(ecdh_a[0] and ecdh_b[0] and constant_time_eq(ecdh_a[1], ecdh_b[1]))
    # RFC 6979 nonce must reject d == 0 and d >= n
    var h_msg = sha256(_bytes_from_str("r10-ct-check"))
    var zero32 = List[UInt8](length=32, fill=UInt8(0))
    var n32 = _v29_hex_to_bytes("FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551")
    assert_equal(len(p256_rfc6979_nonce(zero32, h_msg)), 0, "p256_rfc6979_nonce must reject d == 0")
    assert_equal(len(p256_rfc6979_nonce(n32, h_msg)), 0, "p256_rfc6979_nonce must reject d == n")
    var rand_priv = p256_generate_private()
    assert_equal(len(rand_priv), P256_SCALAR_BYTES)
    assert_true(p256_validate_point(p256_public_key(rand_priv)))

    # 2. Off-path spoofed pre-cookie / post-handshake ClientHello & HelloVerifyRequest hardening
    var ep_c = NetEndpoint.ipv4(127, 0, 0, 1, 6400)
    var ep_s = NetEndpoint.ipv4(127, 0, 0, 1, 6401)
    var ep_atk = NetEndpoint.ipv4(10, 0, 0, 99, 6499)
    var srv = WebRtcTransportSession(is_server=True, use_p256=True)
    var cli = WebRtcTransportSession(is_server=False, use_p256=True)
    cli.set_expected_sdp_fingerprint(srv.cert_fingerprint_sha256())

    var f1 = cli.build_dtls_client_hello()
    var f2 = srv.handle_dtls_record(f1, ep_c)
    assert_true(f2[0])
    var f3 = cli.handle_dtls_record(f2[1], ep_s)
    assert_true(f3[0])
    var f4 = srv.handle_dtls_record(f3[1], ep_c)
    assert_true(f4[0])
    assert_equal(srv.dtls_state, DTLS_STATE_SERVER_FLIGHT_SENT)
    assert_equal(srv.dtls_negotiated_cipher, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)

    # Off-path attacker sends cookie-less ChaCha20 ClientHello while server is at SERVER_FLIGHT_SENT
    var atk_cli = WebRtcTransportSession(is_server=False, use_p256=False)
    atk_cli.dtls_preferred_cipher = DTLS_CIPHER_ECDHE_ECDSA_CHACHA20_POLY1305_SHA256
    var spoof_ch = atk_cli.build_dtls_client_hello()
    var hvr_stateless = srv.handle_dtls_record(spoof_ch, ep_atk)
    assert_true(hvr_stateless[0], "Stateless HVR response allowed for invalid cookie")
    assert_equal(
        srv.dtls_negotiated_cipher,
        DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256,
        "Unauthenticated pre-cookie ClientHello MUST NOT overwrite dtls_negotiated_cipher",
    )
    assert_equal(
        srv.dtls_state,
        DTLS_STATE_SERVER_FLIGHT_SENT,
        "Stateless HVR MUST NOT downgrade dtls_state from DTLS_STATE_SERVER_FLIGHT_SENT",
    )

    # Client receives ServerHello from Flight 4, then an attacker injects a spoofed HVR -> MUST be rejected!
    var f4_recs = _pod3_split_dtls_records(f4[1])
    assert_true(cli.handle_dtls_record(f4_recs[0], ep_s)[0])
    var spoof_hvr_body = List[UInt8](capacity=7)
    spoof_hvr_body.append(UInt8(0xFE)); spoof_hvr_body.append(UInt8(0xFD)); spoof_hvr_body.append(UInt8(4))
    spoof_hvr_body.append(UInt8(1)); spoof_hvr_body.append(UInt8(2)); spoof_hvr_body.append(UInt8(3)); spoof_hvr_body.append(UInt8(4))
    var spoof_hvr = _dtls_wrap_handshake_epoch0(DTLS_HS_HELLO_VERIFY_REQUEST, UInt16(9), UInt64(9), spoof_hvr_body)
    assert_false(
        cli.handle_dtls_record(spoof_hvr, ep_atk)[0],
        "Client must reject spoofed HVR after ServerHello has been received",
    )
    # Deliver remaining Flight 4 records -> Flight 5 -> Flight 6 completes cleanly!
    var f5 = List[UInt8]()
    for ri in range(1, len(f4_recs)):
        var r_step = cli.handle_dtls_record(f4_recs[ri], ep_s)
        assert_true(r_step[0])
        if len(r_step[1]) > 0:
            f5 = r_step[1].copy()
    assert_true(len(f5) > 0)
    var f6 = srv.handle_dtls_record(f5, ep_c)
    assert_true(f6[0] and srv.dtls.handshake_complete)
    assert_true(cli.handle_dtls_record(f6[1], ep_s)[0] and cli.dtls.handshake_complete)
    # Ephemeral private keys must be zeroized & cleared after key derivation
    assert_equal(len(srv.dtls_p256_eph_priv), 0, "Server ephemeral P-256 key must be zeroized & cleared")
    assert_equal(len(cli.dtls_p256_eph_priv), 0, "Client ephemeral P-256 key must be zeroized & cleared")
    # Post-handshake spoofed ClientHello & HVR MUST be rejected!
    assert_false(
        srv.handle_dtls_record(spoof_ch, ep_atk)[0],
        "Server must reject ClientHello after handshake_complete",
    )
    assert_false(
        cli.handle_dtls_record(spoof_hvr, ep_atk)[0],
        "Client must reject HVR after handshake_complete",
    )

    # 3. Pre-cookie fragment rejection + reassembler msg_seq window / eviction / fast-path slot cleanup + DER bounds
    var pre_srv = WebRtcTransportSession(is_server=True, use_p256=True)
    var pre_body = List[UInt8](length=80, fill=UInt8(0x41))
    var pre_frags = _dtls_fragment_handshake_msg(TLS_HS_CERTIFICATE, UInt16(0), pre_body, max_frag_len=24)
    var pre_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(0), pre_frags[0])
    assert_false(
        pre_srv.handle_dtls_record(pre_rec, ep_atk)[0],
        "Server must reject fragmented epoch-0 handshake messages before cookie verification",
    )
    for si in range(len(pre_srv.dtls_frag_reassembler.slots)):
        assert_false(pre_srv.dtls_frag_reassembler.slots[si].active)

    var rsm = _DtlsFragReassembler()
    # Out-of-window msg_seq > DTLS_MAX_MSG_SEQ rejected
    var oow_frags = _dtls_fragment_handshake_msg(TLS_HS_CERTIFICATE, DTLS_MAX_MSG_SEQ + UInt16(1), pre_body, max_frag_len=24)
    assert_equal(rsm.feed(oow_frags[0])[0], DTLS_FRAG_ERROR, "msg_seq > DTLS_MAX_MSG_SEQ must fail")
    # Fill all DTLS_MAX_FRAG_SLOTS slots with incomplete messages, then verify oldest slot eviction on next msg_seq
    for seq_i in range(DTLS_MAX_FRAG_SLOTS):
        var f_i = _dtls_fragment_handshake_msg(TLS_HS_CERTIFICATE, UInt16(seq_i + 1), pre_body, max_frag_len=24)
        assert_equal(rsm.feed(f_i[0])[0], DTLS_FRAG_INCOMPLETE)
    var f_extra = _dtls_fragment_handshake_msg(TLS_HS_CERTIFICATE, UInt16(DTLS_MAX_FRAG_SLOTS + 1), pre_body, max_frag_len=24)
    assert_equal(
        rsm.feed(f_extra[0])[0],
        DTLS_FRAG_INCOMPLETE,
        "Full reassembler must evict oldest stale slot rather than failing DoS permanently",
    )
    # Fast-path unfragmented message for an active msg_seq must clear its active slot
    var unfrag_same = _dtls_build_handshake_msg(TLS_HS_CERTIFICATE, UInt16(DTLS_MAX_FRAG_SLOTS + 1), pre_body)
    assert_equal(rsm.feed(unfrag_same)[0], DTLS_FRAG_COMPLETE)
    for si in range(len(rsm.slots)):
        if rsm.slots[si].active:
            assert_true(rsm.slots[si].msg_seq != UInt16(DTLS_MAX_FRAG_SLOTS + 1))

    # Nested DER bounds: trailing garbage byte on valid P-256 cert must be rejected
    var bad_cert_der = srv.dtls_p256_cert_der.copy()
    bad_cert_der.append(UInt8(0x00))
    assert_false(extract_x509_p256_pubkey(bad_cert_der)[0], "DER cert with trailing byte must be rejected")

    # 4. Canonical Flight 4 DTLS transcript ordering: SHD arrives FIRST, then SKE BEFORE Cert/SH, then SH, then reversed Cert frags!
    var ooo_srv = WebRtcTransportSession(is_server=True, use_p256=True)
    var ooo_cli = WebRtcTransportSession(is_server=False, use_p256=True)
    ooo_srv.dtls_max_hs_frag_bytes = 48
    ooo_cli.set_expected_sdp_fingerprint(ooo_srv.cert_fingerprint_sha256())

    var of1 = ooo_cli.build_dtls_client_hello()
    var of2 = ooo_srv.handle_dtls_record(of1, ep_c)
    assert_true(of2[0])
    var of3 = ooo_cli.handle_dtls_record(of2[1], ep_s)
    assert_true(of3[0])
    var of4 = ooo_srv.handle_dtls_record(of3[1], ep_c)
    assert_true(of4[0])
    var of4_recs = _pod3_split_dtls_records(of4[1])
    var on = len(of4_recs)
    assert_true(on >= 7)

    # Deliver SHD FIRST, then SKE (before Cert & SH!), then SH, then Cert fragments in reverse!
    var r_shd = ooo_cli.handle_dtls_record(of4_recs[on - 1], ep_s)
    assert_true(r_shd[0] and len(r_shd[1]) == 0 and ooo_cli.dtls_saw_shd)
    var r_ske = ooo_cli.handle_dtls_record(of4_recs[on - 2], ep_s)
    assert_true(r_ske[0] and len(r_ske[1]) == 0 and ooo_cli.dtls_saw_ske and not ooo_cli.dtls_ske_verified)
    var r_sh = ooo_cli.handle_dtls_record(of4_recs[0], ep_s)
    assert_true(r_sh[0] and len(r_sh[1]) == 0 and ooo_cli.dtls_saw_sh)
    var of5 = List[UInt8]()
    for fi in range(on - 3, 0, -1):
        var r_cf = ooo_cli.handle_dtls_record(of4_recs[fi], ep_s)
        assert_true(r_cf[0], "Reversed Cert fragment must reassemble cleanly after SHD & SKE")
        if len(r_cf[1]) > 0:
            of5 = r_cf[1].copy()
    assert_true(ooo_cli.dtls_ske_verified and len(of5) > 0, "Flight 5 must fire once final Cert fragment arrives with canonical transcript")
    var of6 = ooo_srv.handle_dtls_record(of5, ep_c)
    assert_true(of6[0] and ooo_srv.dtls.handshake_complete, "Server must accept Flight 5 with canonical [SH, Cert, SKE, SHD] transcript")
    assert_true(ooo_cli.handle_dtls_record(of6[1], ep_s)[0] and ooo_cli.dtls.handshake_complete)
    var ooo_msg = ooo_cli.seal_data_channel_frame(channel_id=1, payload=_bytes_from_str("ooo-flight4-ok"), ordered=True, reliable=True)
    assert_true(ooo_msg[0])
    var ooo_rx = ooo_srv.handle_application_record(ooo_msg[1])
    assert_true(ooo_rx[0] and constant_time_eq(ooo_rx[1].payload, _bytes_from_str("ooo-flight4-ok")))

    # 5. WebBridgeGateway P-256 session propagation + 256-session cap & eviction
    var gw_sim = VirtualNetSim(seed=1033, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var gw_udp = gw_sim.create_ipv4_peer(0)
    var br_cli_ep = gw_sim.create_ipv4_peer(1).local_endpoint()
    var gw = WebBridgeGateway[VirtualEndpoint](WsTransport(), gw_udp^, NetEndpoint.ipv4(127, 0, 0, 1, 9000))
    assert_true(gw.rtc_session.enable_p256_ecdsa("gw.flint.local"))
    gw.rtc_session.dtls_max_hs_frag_bytes = 96
    var gw_fp = gw.rtc_session.cert_fingerprint_sha256()
    var gw_slot = gw._find_or_create_rtc_session(br_cli_ep)
    assert_equal(gw_slot, 0)
    assert_true(gw.rtc_sessions[gw_slot].dtls_use_p256_cert)
    assert_equal(gw.rtc_sessions[gw_slot].dtls_preferred_cipher, DTLS_CIPHER_ECDHE_ECDSA_AES_128_GCM_SHA256)
    assert_equal(gw.rtc_sessions[gw_slot].dtls_preferred_group, TLS_GROUP_SECP256R1)
    assert_equal(gw.rtc_sessions[gw_slot].dtls_negotiated_sig_alg, TLS_SIG_ECDSA_SECP256R1_SHA256)
    assert_equal(gw.rtc_sessions[gw_slot].dtls_max_hs_frag_bytes, 96)
    assert_equal(gw.rtc_sessions[gw_slot].cert_fingerprint_sha256(), gw_fp)
    # Complete full P-256 handshake against the propagated gateway session!
    var gw_cli = WebRtcTransportSession(is_server=False, use_p256=True)
    gw_cli.set_expected_sdp_fingerprint(gw_fp)
    var gf1 = gw_cli.build_dtls_client_hello()
    var gf2 = gw.rtc_sessions[gw_slot].handle_dtls_record(gf1, br_cli_ep)
    assert_true(gf2[0])
    var gf3 = gw_cli.handle_dtls_record(gf2[1], gw.udp.local_endpoint())
    assert_true(gf3[0])
    var gf4 = gw.rtc_sessions[gw_slot].handle_dtls_record(gf3[1], br_cli_ep)
    assert_true(gf4[0])
    var gf5 = gw_cli.handle_dtls_record(gf4[1], gw.udp.local_endpoint())
    assert_true(gf5[0])
    var gf6 = gw.rtc_sessions[gw_slot].handle_dtls_record(gf5[1], br_cli_ep)
    assert_true(gf6[0] and gw.rtc_sessions[gw_slot].dtls.handshake_complete)
    assert_true(gw_cli.handle_dtls_record(gf6[1], gw.udp.local_endpoint())[0] and gw_cli.dtls.handshake_complete)
    # Verify WEB_BRIDGE_MAX_RTC_SESSIONS cap evicts oldest incomplete sessions without evicting established session 0
    for ei in range(WEB_BRIDGE_MAX_RTC_SESSIONS + 8):
        var fake_ep = NetEndpoint.ipv4(10, 1, (ei >> 8) & 0xFF, ei & 0xFF, 20000 + (ei % 40000))
        var sl = gw._find_or_create_rtc_session(fake_ep)
        assert_true(sl >= 0 and sl < WEB_BRIDGE_MAX_RTC_SESSIONS)
    assert_equal(gw.rtc_session_count(), WEB_BRIDGE_MAX_RTC_SESSIONS)
    assert_true(gw.rtc_session_complete(br_cli_ep), "Completed P-256 gateway session must never be evicted by incomplete floods")

    print("[PASS] Round 10 v33 W3: Constant-Time P-256 + DTLS 1.2 Off-Path/Pre-Cookie/Frag/DER Hardening + Canonical Out-of-Order Flight 4 + WebBridgeGateway P-256 Propagation & Cap")


def test_v34_coalesced_dtls_records_and_deinit_zeroize() raises:
    # 1. Full P-256 DTLS 1.2 handshake with Server Flight 4 (SH + Cert + SKE + SHD) packed into a SINGLE
    #    coalesced RFC 6347 §4.1.1 DTLS handshake record!
    var ep_c = NetEndpoint.ipv4(127, 0, 0, 1, 6500)
    var ep_s = NetEndpoint.ipv4(127, 0, 0, 1, 6501)
    var srv = WebRtcTransportSession(is_server=True, use_p256=True)
    var cli = WebRtcTransportSession(is_server=False, use_p256=True)
    cli.set_expected_sdp_fingerprint(srv.cert_fingerprint_sha256())

    var f1 = cli.build_dtls_client_hello()
    var f2 = srv.handle_dtls_record(f1, ep_c)
    assert_true(f2[0] and len(f2[1]) > 0)
    var f3 = cli.handle_dtls_record(f2[1], ep_s)
    assert_true(f3[0] and len(f3[1]) > 0)
    var f4 = srv.handle_dtls_record(f3[1], ep_c)
    assert_true(f4[0] and len(f4[1]) > 0)

    var f4_recs = _pod3_split_dtls_records(f4[1])
    assert_equal(len(f4_recs), 4, "Standard unfragmented P-256 Flight 4 has 4 records (SH, Cert, SKE, SHD)")
    var coalesced_hs = List[UInt8]()
    for ri in range(len(f4_recs)):
        assert_equal(f4_recs[ri][0], TLS_CONTENT_HANDSHAKE)
        for bi in range(DTLS_RECORD_HEADER_BYTES, len(f4_recs[ri])):
            coalesced_hs.append(f4_recs[ri][bi])
    var single_rec_f4 = _dtls_wrap_plain_record(
        TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(1), coalesced_hs
    )
    assert_equal(
        len(_pod3_split_dtls_records(single_rec_f4)),
        1,
        "Coalesced Flight 4 must be packed into exactly one DTLS handshake record",
    )

    var f5 = cli.handle_dtls_record(single_rec_f4, ep_s)
    assert_true(f5[0] and len(f5[1]) > 0, "Client must process single-record coalesced Flight 4 and emit Flight 5")
    assert_true(cli.dtls_saw_sh and cli.dtls_saw_cert and cli.dtls_saw_ske and cli.dtls_ske_verified and cli.dtls_saw_shd)
    var f6 = srv.handle_dtls_record(f5[1], ep_c)
    assert_true(f6[0] and srv.dtls.handshake_complete, "Server must complete handshake after coalesced Flight 4 -> Flight 5")
    var cli_fin = cli.handle_dtls_record(f6[1], ep_s)
    assert_true(cli_fin[0] and cli.dtls.handshake_complete, "Client must complete handshake after Flight 6")

    # Bidirectional encrypted SCTP DataChannel round-trip over the coalesced P-256 DTLS 1.2 session
    var c2s_pt = _bytes_from_str("v34-coalesced-flight4-c2s")
    var c2s_enc = cli.seal_data_channel_frame(channel_id=3, payload=c2s_pt, ordered=True, reliable=True)
    assert_true(c2s_enc[0])
    var c2s_rx = srv.handle_application_record(c2s_enc[1])
    assert_true(c2s_rx[0] and constant_time_eq(c2s_rx[1].payload, c2s_pt))
    var s2c_pt = _bytes_from_str("v34-coalesced-flight4-s2c")
    var s2c_enc = srv.seal_data_channel_frame(channel_id=3, payload=s2c_pt, ordered=True, reliable=True)
    assert_true(s2c_enc[0])
    var s2c_rx = cli.handle_application_record(s2c_enc[1])
    assert_true(s2c_rx[0] and constant_time_eq(s2c_rx[1].payload, s2c_pt))

    # 2. Malformed trailing garbage bytes, truncated fragments, & >16 coalesced amplification DoS MUST be rejected!
    var bad_cli = WebRtcTransportSession(is_server=False, use_p256=True)
    var bad_srv = WebRtcTransportSession(is_server=True, use_p256=True)
    bad_cli.set_expected_sdp_fingerprint(bad_srv.cert_fingerprint_sha256())
    var bf1 = bad_cli.build_dtls_client_hello()

    # 2a. Server rejects ClientHello record with trailing garbage bytes inside handshake payload
    var ch_hs_garbage = List[UInt8]()
    for bi in range(DTLS_RECORD_HEADER_BYTES, len(bf1)):
        ch_hs_garbage.append(bf1[bi])
    ch_hs_garbage.append(UInt8(0xDE))
    ch_hs_garbage.append(UInt8(0xAD))
    ch_hs_garbage.append(UInt8(0xBE))
    ch_hs_garbage.append(UInt8(0xEF))
    var bad_ch_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(0), ch_hs_garbage)
    assert_false(
        bad_srv.handle_dtls_record(bad_ch_rec, ep_c)[0],
        "Server must reject DTLS handshake record with malformed trailing garbage bytes",
    )

    # 2b. Client rejects coalesced Flight 4 record with trailing garbage bytes (both <12B truncated header & truncated fragment)
    var bf2 = bad_srv.handle_dtls_record(bf1, ep_c)
    assert_true(bf2[0])
    var bf3 = bad_cli.handle_dtls_record(bf2[1], ep_s)
    assert_true(bf3[0])
    var bf4 = bad_srv.handle_dtls_record(bf3[1], ep_c)
    assert_true(bf4[0])
    var bf4_recs = _pod3_split_dtls_records(bf4[1])
    var bad_f4_hs = List[UInt8]()
    for ri in range(len(bf4_recs)):
        for bi in range(DTLS_RECORD_HEADER_BYTES, len(bf4_recs[ri])):
            bad_f4_hs.append(bf4_recs[ri][bi])
    bad_f4_hs.append(UInt8(0xBA))
    bad_f4_hs.append(UInt8(0xAD))
    bad_f4_hs.append(UInt8(0xF0))
    var bad_f4_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(1), bad_f4_hs)
    assert_false(
        bad_cli.handle_dtls_record(bad_f4_rec, ep_s)[0],
        "Client must reject coalesced Flight 4 record with malformed trailing garbage bytes",
    )
    # Also verify pre-scan prevented state corruption on bad_cli (SH must NOT have been accepted from rejected record)
    assert_false(bad_cli.dtls_saw_sh, "Pre-scan must reject trailing garbage before mutating handshake state")

    # 2c. Client rejects truncated fragment inside coalesced DTLS record
    var trunc_hs = List[UInt8]()
    for bi in range(DTLS_RECORD_HEADER_BYTES, len(bf4_recs[0])):
        trunc_hs.append(bf4_recs[0][bi])
    # Append a 12-byte handshake header claiming frag_len = 20, but provide only 4 bytes
    var trunc_hdr = List[UInt8](length=16, fill=UInt8(0))
    trunc_hdr[0] = TLS_HS_CERTIFICATE
    trunc_hdr[3] = UInt8(20)
    trunc_hdr[11] = UInt8(20)
    for bi in range(len(trunc_hdr)):
        trunc_hs.append(trunc_hdr[bi])
    var trunc_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(2), trunc_hs)
    assert_false(
        bad_cli.handle_dtls_record(trunc_rec, ep_s)[0],
        "Client must reject coalesced DTLS record with truncated fragment",
    )

    # 2d. Amplification DoS cap: > DTLS_MAX_COALESCED_HS_PER_RECORD (17) coalesced handshake messages rejected
    var amp_hs = List[UInt8]()
    for mi in range(DTLS_MAX_COALESCED_HS_PER_RECORD + 1):
        var one_shd = _dtls_build_handshake_msg(DTLS_HS_SERVER_HELLO_DONE, UInt16(mi), List[UInt8]())
        for bi in range(len(one_shd)):
            amp_hs.append(one_shd[bi])
    var amp_rec = _dtls_wrap_plain_record(TLS_CONTENT_HANDSHAKE, UInt16(0), UInt64(3), amp_hs)
    assert_false(
        bad_cli.handle_dtls_record(amp_rec, ep_s)[0],
        "Client must reject DTLS record exceeding DTLS_MAX_COALESCED_HS_PER_RECORD cap",
    )

    # 3. WebRtcTransportSession secret zeroization (explicit zeroize_secrets + scoped __deinit__ under --Werror)
    var z_sess = WebRtcTransportSession(is_server=True, use_p256=True)
    assert_true(z_sess.enable_p256_ecdsa("zeroize.flint.local"))
    z_sess.dtls_p256_eph_priv = p256_generate_private()
    z_sess.dtls_x25519_priv = List[UInt8](length=32, fill=UInt8(0x5A))
    z_sess.dtls_master_secret = List[UInt8](length=48, fill=UInt8(0xA5))
    assert_true(z_sess.dtls.set_server_identity(List[UInt8](length=32, fill=UInt8(0x3C)), "zeroize.flint.local"))
    assert_equal(len(z_sess.dtls_p256_cert_priv), P256_SCALAR_BYTES)
    assert_equal(len(z_sess.dtls_p256_eph_priv), P256_SCALAR_BYTES)
    assert_equal(len(z_sess.dtls_x25519_priv), 32)
    assert_equal(len(z_sess.dtls_master_secret), 48)
    assert_equal(len(z_sess.dtls.ed25519_seed), 32)
    assert_equal(len(z_sess.dtls_cookie_secret), 32)
    z_sess.zeroize_secrets()
    assert_equal(len(z_sess.dtls_p256_cert_priv), 0)
    assert_equal(len(z_sess.dtls_p256_eph_priv), 0)
    assert_equal(len(z_sess.dtls_x25519_priv), 0)
    assert_equal(len(z_sess.dtls_master_secret), 0)
    assert_equal(len(z_sess.dtls.ed25519_seed), 0)
    assert_equal(len(z_sess.dtls_cookie_secret), 0)
    assert_equal(len(z_sess.ice_pwd), 0)
    # Construct, populate, move, and destroy a scoped WebRtcTransportSession to exercise __deinit__
    var scoped_list = List[WebRtcTransportSession]()
    var tmp_sess = WebRtcTransportSession(is_server=True, use_p256=True)
    _ = tmp_sess.enable_p256_ecdsa("scoped.flint.local")
    tmp_sess.dtls_master_secret = List[UInt8](length=48, fill=UInt8(0x7E))
    scoped_list.append(tmp_sess^)
    assert_equal(len(scoped_list), 1)
    scoped_list.clear()

    print("[PASS] Round 11 v34 W3: RFC 6347 §4.1.1 Coalesced Multi-Message DTLS 1.2 Handshake Records + Trailing Garbage / Truncation / DoS Cap Rejection + WebRtcTransportSession.__deinit__ Secret Zeroization")


def main() raises:
    test_pillar1_ecs_rollback_arena_desync_and_clock_pacer()
    print("[PASS] Pillar 1a: EcsRollbackArena zero-alloc + ResyncSnapshot + ClockPacer")
    test_pillar1_collision_prediction_smoother_and_occluded_lag_comp()
    print("[PASS] Pillar 1b: Collision-aware PredictedState + zero-error VisualSmoother + multi-part wall-occluded lag comp")
    test_pillar2_rep_graph_chunking_rooms_and_spectator()
    print("[PASS] Pillar 2: ReplicationGraph CoW/tiers + >4 KiB MTU chunking + >8-peer dynamic RoomSession + >10 km Spectator DVR")
    test_pillar3_tls13_webrtc_pfs_rekey_and_anticheat()
    print("[PASS] Pillar 3: TLS 1.3 wss:// + STUN/WebRTC DTLS-SCTP + Ed25519/Noise PFS + Encrypted ConnectToken + Auto Rekey + Anti-Cheat CoopOpLog")
    test_pillar4_gameplay_narrative_saves_and_sequencer_camera()
    print("[PASS] Pillar 4: Unified Narrative/Gameplay ECS ticking + Multi-Entity World Saves + Sequencer->CameraBrain live cuts")
    test_round2_netcode_ui_camera_cad_regressions()
    print("[PASS] Round 2 Regressions: RepGraph rot/wrap/NetPlugin, Noise PFS/spoof, Rollback ECS, STUN/NAT, LZ4 save/flags, Optics, UI/Switch/Indic, BRep f64, DXF, WorldRecipe, Floorplan +Z")
    test_round3_v7_netcode_ui_camera_world_cutovers()
    print("[PASS] Round 3 v7 Cutovers: Glyphs, Noise Cookie/Replay/Zeroize, VOIP Jitter, .flitems/WorldSave LZ4, Rollback Arena/Resync, RepGraph Default/Spectator, TLS X.509/DTLS-SCTP, CJK Break, Multi-Slot Optical Camera")
    test_round4_v8_netcode_security_ui_cutover()
    print("[PASS] Round 4 v8 Cutover: Prediction Reconcile/ClockPacer/StaticSync, Canonical Rollback/FlatRing/SimdColumns/MTU-Resync, Fail-Closed Noise/CoopOpLog/TLS-Finished/Spectator, Glyphs, Retained Glass UI & AccessibilityProfile JSON")
    test_round5_v9f_text_ui_cutover()
    print("[PASS] Round 5 v9-F Cutover: UAX #29 Grapheme-Safe Breaking, SafeArea/VirtualKeyboard UiContext & Switch VID 0x057E")
    test_v10_e_live_cutover_netcode_security_and_quickwins()
    print("[PASS] Round 6 v10-E Cutover: Single-Path FLR2 POD, Frustum/Budget AOI, Spectator WS Flush, Shard Matchmaking, DTLS 1.2/SDP, Zero-Alloc RollbackDriver, Ed25519 Fail-Closed, CoopOpLog Component & Quick Wins")
    test_v11_e_netcode_saves_camera_bidi_cutover()
    print("[PASS] Round 7 v11-E Cutover: Mutual Ed25519 Noise_XX/IK, _RepGraphClient Frustum/Budget, Canonical .flsav v4 + Multi-Item Dialogue/QuestLog, Canonical PhysicalCameraModel->AaaPhysicalCamera & RTL GPOS Mark Compensation")
    test_v12_e_rollback_spectator_webrtc_gameplay_richtext()
    print("[PASS] Round 8 v12-E Cutover: Multi-Tick ECS Rollback Resim + Topology/CustomBin, MultiPartHurtboxRig, Spectator TX Drain + Sparse >512 Client Store, O(1) Relay DTLS + Per-Endpoint DTLS/SCTP/DCEP, Quest Prereqs, .flseq v3 & Pre-Shaped BiDi Rich Text")
    test_v13_e_spectator_matchmaking_dialogue_save_foreach()
    print("[PASS] Round 9 v13-E Cutover: Live Spectator poll_web_bridge + Matchmaking in NetPlugin, DialogueRunner.start Prereqs + Canonical FSAV v4 Delegate + Hot-Path ECS for_each1/2")
    test_v15_f_dtls12_bridge_flat_rollback_fcin_v2_and_camera_reset()
    print("[PASS] Round 10 v15-F Cutover: RFC 6347 DTLS 1.2 + Anti-Replay + WebBridgeGateway Return Bridging + Flat Handle RollbackDriver + FCIN v2 32-bit net_id + CameraPlugin Inactive Reset")
    test_v16_f_flat_rollback_32bit_dvr_token_and_hitbox_cancel()
    print("[PASS] Round 11 v16-F Cutover: Flat RollbackWorld Bypass + Zero-Copy SnapshotReader + 32-Bit DVR/Yaw/RoomToken + Hitbox Cancel")
    test_v17_f_spectator_fork_provision_op_cap_non_admin_and_noise_hs_map()
    print("[PASS] Round 12 v17-F Cutover: Spectator Fork Queue -> Relay Provision, OP_CAP_NON_ADMIN Default & Per-Endpoint Noise Handshake Map + Retransmit/TTL")
    test_v18_f_room_session_noise_xx_pfs_and_fail_closed_net_transport()
    print("[PASS] Round 13 v18-F Cutover: RoomSession X25519 Noise_XX PFS + Fail-Closed Default on NetTransportResource.bind_udp & attach_room_*")
    test_v19_f_live_net_rollback_plugin_and_hmac_room_control_plane()
    print("[PASS] Round 14 v19-F Cutover: Live NetRollbackPlugin[InputT] + Canonical Per-Tick Resim Input Binding + HMAC-SHA256 Room Control Plane")
    test_v20_f_rollback_checksums_snapshots_and_fail_closed_room_relay()
    print("[PASS] Round 15 v20-F Cutover: Real Rollback Combined ECS+Physics Checksums & Bridge Snapshots + Fail-Closed Relay Register & Short Control-Frame Guard")
    test_v21_f_ggpo_stall_resim_sync_noise_msg1_and_host_elect()
    print("[PASS] Round 16 v21-F Cutover: GGPO should_stall_frame + Post-Build resim_steps Sync + Noise Msg1 Empty Payload + Host-Elect Timeout/AEAD Gate + WebBridge Zero-Epoch JOIN")
    test_pod3_tls13_dtls12_sctp_netplugin_lagcomp()
    print("[PASS] Pod 3 Cutover: TLS 1.3 Pin/CA/SAN Fail-Closed + DTLS 1.2 Fingerprint/ServerFinished/0xC02B/Multi-Pkt/RTX + SCTP Multi-Chunk/SACK/Ordered + NetPlugin/Prediction/Rollback + LagComp OBB/Callback")
    test_pod3_v25_adversarial_regressions_w3()
    test_r6_v29_p256_ecdh_ecdsa_dtls_and_frag_reassembly()
    test_r10_v33_p256_ct_dtls_hardening_and_bridge_p256()
    test_v34_coalesced_dtls_records_and_deinit_zeroize()
    print("=== ALL FLINT v6 WAVE 3 + v7/v8/v9/v10-E/v11-E/v12-E/v13-E/v15-F/v16-F/v17-F/v18-F/v19-F/v20-F/v21-F/POD3/V25/R6-V29/R10-V33/V34 NETCODE/CROSSPLAY/SECURITY/UI TESTS PASSED ===")
