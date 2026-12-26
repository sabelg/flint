"""Flint Engine v5 Wave 2 (`Bet G`) Unit & Integration Tests.

Covers:
  1. Freestanding WASM Arena-ECS + 6-DOF Physics + 4-Wheel Vehicle + Mobile/Gamepad/Gyro ABI (`flint.wasm.world_runtime`)
  2. Zero-Boilerplate Multiplayer Room Kit: 6-Char Room Codes, `RelayedTransport`, 4-Peer `VirtualNetPieHarness` & Host Migration (`flint.net.room`)
  3. Pure-Mojo RFC 6455 WebSocket Transport, `NetHub[WsTransport]` & `WebBridgeGateway` + `RTCDataChannel` Signaling (`flint.net.ws_transport`)
  4. Causal `EDLT` v2 Op-Log CRDT/LWW Merge, Cycle Rejection, `CoopPeerPresence` & Per-Peer Selective Undo (`flint.net.coop_oplog` + `flint.studio.studio_undo`)
"""
from std.collections import List
from std.math import abs, isfinite
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Quat, Vec3
from flint.ecs.world import World
from flint.net.coop_oplog import (
    ACTOR_AI_AGENT,
    ACTOR_HUMAN,
    CoopOp,
    CoopOpLog,
    CoopPeerPresence,
    EDLT_V2_MTU_BYTES,
    HybridLogicalClock,
    OP_CAP_ALL,
    coop_editor_id_peer,
    coop_editor_id_seq,
    decode_edlt_v2,
    decode_edlt_v2_batch,
    encode_edlt_v2,
    encode_edlt_v2_batch,
    make_coop_editor_id,
)
from flint.net.hub import NetHub
from flint.net.relay import (
    RELAY_FLAG_DATA,
    RELAY_HEADER_BYTES,
    RelayForwardHeader,
)
from flint.net.room import (
    NET_PROFILE_4G_JITTER,
    NET_PROFILE_LAN,
    RelayedTransport,
    RoomCode,
    RoomDirectoryRelay,
    VirtualNetPieHarness,
)
from flint.net.socket_udp import DatagramView, NetEndpoint
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.net.ws_transport import (
    WS_DECODE_OK,
    WS_OP_BINARY,
    WS_OP_PING,
    WS_OP_PONG,
    WS_OP_TEXT,
    WebBridgeGateway,
    WsTransport,
    ws_build_handshake_response,
    ws_compute_accept_key,
    ws_decode_frame,
    ws_encode_frame,
    ws_parse_handshake_request,
)
from flint.render.plugin import MaterialOverrideComponent
from flint.scene.transform_hierarchy import LocalTransform
from flint.studio.studio_undo import (
    EditorTransaction,
    TX_PATCH_ENTITY,
    apply_coop_edlt_v2_to_world,
    capture_edlt_v2_material_op,
    capture_edlt_v2_transform_op,
    make_inverse_edlt_v2_op,
    pop_selective_peer_undo,
    stamp_transaction_hlc,
)
from flint.platform.os import read_bytes
from flint.wasm.arena_alloc import (
    WasmSharedArena,
    flint_arena_alloc,
    flint_arena_free,
    flint_arena_init,
    flint_arena_used_bytes,
)
from flint.wasm.pcg_runtime import WasmPcgWorld, flint_pcg_world_size, flint_pcg_init, flint_pcg_cook
from flint.wasm.world_runtime import (
    WASM_SHAPE_BOX,
    WASM_SHAPE_SPHERE,
    WASM_SLAB_FLOATS_PER_ENTITY,
    WasmWorldRuntime,
    flint_world_alive_count,
    flint_world_apply_impulse,
    flint_world_attach_pcg,
    flint_world_attach_vehicle,
    flint_world_broadphase_checks,
    flint_world_despawn,
    flint_world_eval_sdf,
    flint_world_init,
    flint_world_sample_terrain_height,
    flint_world_set_input,
    flint_world_set_touch,
    flint_world_set_vehicle_input,
    flint_world_set_virtual_stick,
    flint_world_size,
    flint_world_spawn_body,
    flint_world_spawn_character,
    flint_world_state_hash,
    flint_world_step,
    flint_world_step_character,
    flint_world_sync_transform_count,
    flint_world_sync_transforms_ptr,
)


def _str_to_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def test_wasm_world_runtime_6dof_vehicle_and_determinism() raises:
    print("[Bet G] test_wasm_world_runtime_6dof_vehicle_and_determinism...")
    assert_true(flint_world_size() > 16384)

    var w1 = WasmWorldRuntime()
    var w2 = WasmWorldRuntime()
    var p1 = Int(Pointer(to=w1))
    var p2 = Int(Pointer(to=w2))
    assert_equal(flint_world_init(p1, Float32(-9.81)), Int32(0))
    assert_equal(flint_world_init(p2, Float32(-9.81)), Int32(0))

    # Spawn a dynamic 6-DOF tumbling box, a sphere, and a 4-wheel raycast vehicle
    var h_box1 = flint_world_spawn_body(p1, 100, WASM_SHAPE_BOX, 0.0, 2.5, 0.0, 0.5, 0.5, 0.5, 2.0)
    var h_sph1 = flint_world_spawn_body(p1, 101, WASM_SHAPE_SPHERE, 0.2, 4.0, 0.0, 0.4, 0.4, 0.4, 1.5)
    var h_car1 = flint_world_spawn_body(p1, 102, WASM_SHAPE_BOX, 6.0, 0.75, 0.0, 0.9, 0.35, 1.8, 12.0)
    var v1 = flint_world_attach_vehicle(p1, h_car1, 2.6, 1.6, 0.65, 260.0, 28.0)
    assert_true(h_box1 > 0 and h_sph1 > 0 and h_car1 > 0 and v1 >= 0)
    assert_equal(flint_world_alive_count(p1), Int32(3))

    # Identical setup on world 2 for determinism check
    var h_box2 = flint_world_spawn_body(p2, 100, WASM_SHAPE_BOX, 0.0, 2.5, 0.0, 0.5, 0.5, 0.5, 2.0)
    var h_sph2 = flint_world_spawn_body(p2, 101, WASM_SHAPE_SPHERE, 0.2, 4.0, 0.0, 0.4, 0.4, 0.4, 1.5)
    var h_car2 = flint_world_spawn_body(p2, 102, WASM_SHAPE_BOX, 6.0, 0.75, 0.0, 0.9, 0.35, 1.8, 12.0)
    var v2 = flint_world_attach_vehicle(p2, h_car2, 2.6, 1.6, 0.65, 260.0, 28.0)
    assert_equal(h_box1, h_box2)
    assert_equal(v1, v2)

    # Apply off-center angular impulse & drive vehicle + feed Gamepad/Touch/Gyro input
    assert_equal(flint_world_apply_impulse(p1, h_box1, 1.8, 0.0, 0.0, 0.0, 0.45, 0.0), Int32(0))
    assert_equal(flint_world_apply_impulse(p2, h_box2, 1.8, 0.0, 0.0, 0.0, 0.45, 0.0), Int32(0))
    assert_equal(flint_world_set_vehicle_input(p1, v1, 0.9, 0.2, 0.0), Int32(0))
    assert_equal(flint_world_set_vehicle_input(p2, v2, 0.9, 0.2, 0.0), Int32(0))
    assert_equal(flint_world_set_input(p1, 0.5, -0.25, 0.0, 0.0, 3, 0.0, 0.1, 0.0, 0.995), Int32(0))
    assert_equal(flint_world_set_virtual_stick(p1, 0.25, 0.0, 0.0, 0.0), Int32(0))
    assert_equal(flint_world_set_touch(p1, 0, 1, 0.25, 0.75), Int32(0))
    assert_true(abs(w1.input.move_x() - Float32(0.75)) < Float32(1e-4))

    for _ in range(90):
        _ = flint_world_step(p1, Float32(1.0 / 60.0))
        _ = flint_world_step(p2, Float32(1.0 / 60.0))

    # Bit-exact determinism across independent instances
    assert_equal(flint_world_state_hash(p1), flint_world_state_hash(p2))
    assert_equal(flint_world_sync_transform_count(p1), Int32(3))

    # Zero-copy transform slab validation
    var slab_ptr = flint_world_sync_transforms_ptr(p1)
    assert_true(slab_ptr != 0)
    var slab = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slab_ptr)
    # Entity 0 (box) should have tumbled and translated on +X and landed near ground
    assert_equal(Int(slab[unsafe_offset=0]), 100)
    assert_true(slab[unsafe_offset=2] > Float32(0.1))  # moved +X
    assert_true(slab[unsafe_offset=3] > Float32(0.2) and slab[unsafe_offset=3] < Float32(2.0))
    # Entity 2 (vehicle) should have driven forward (-Z) and steered (+X)
    var car_base = 2 * WASM_SLAB_FLOATS_PER_ENTITY
    assert_equal(Int(slab[unsafe_offset=car_base + 0]), 102)
    assert_true(slab[unsafe_offset=car_base + 4] < Float32(-0.5))  # drove forward along -Z
    assert_true(isfinite(slab[unsafe_offset=car_base + 8]))

    # Generational handle ABA protection
    assert_equal(flint_world_despawn(p1, h_sph1), Int32(1))
    assert_equal(flint_world_despawn(p1, h_sph1), Int32(0))  # stale handle rejected
    assert_equal(flint_world_alive_count(p1), Int32(2))
    var h_new = flint_world_spawn_body(p1, 105, WASM_SHAPE_SPHERE, 1.0, 1.0, 1.0, 0.3, 0.3, 0.3, 1.0)
    assert_true(h_new != h_sph1)  # incremented generation prevents ABA collision
    _ = w1.alive_count
    _ = w2.alive_count


def test_room_codes_relayed_transport_and_host_migration() raises:
    print("[Bet G] test_room_codes_relayed_transport_and_host_migration...")
    # 1. Deterministic 6-char Crockford Base32 room code + check symbol validation
    var c1 = RoomCode.from_seed(UInt64(0xCAFEBABE1234))
    var c2 = RoomCode.from_seed(UInt64(0xCAFEBABE1234))
    assert_true(c1 == c2)
    var s = c1.to_string()
    assert_equal(s.byte_length(), 7)  # XXX-XXX
    var parsed = RoomCode.parse(s)
    assert_true(parsed[0])
    assert_true(parsed[1] == c1)
    # Corrupted check char must fail
    var bad_bytes = _str_to_bytes(c1.to_compact())
    bad_bytes[5] = UInt8(48) if bad_bytes[5] != UInt8(48) else UInt8(49)
    var bad_parsed = RoomCode.parse(String(unsafe_from_utf8=bad_bytes))
    assert_false(bad_parsed[0])
    assert_true(c1.session_token() != 0)
    var k1 = c1.room_aead_key()
    var k2 = parsed[1].room_aead_key()
    assert_equal(k1.w0, k2.w0)
    assert_equal(k1.w7, k2.w7)

    # 2. RelayedTransport fallback path through RoomDirectoryRelay
    var sim = VirtualNetSim(seed=42, one_way_latency_ms=2.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0, mtu_bytes=1200, jitter_mode=0)
    var relay_tr = sim.create_ipv4_peer(50, 7777)
    var relay_ep = relay_tr.local_endpoint()
    var relay = RoomDirectoryRelay[VirtualEndpoint](relay_tr^)
    var tr_a = sim.create_ipv4_peer(0, 9100)
    var tr_b = sim.create_ipv4_peer(1, 9100)
    var ep_a = tr_a.local_endpoint()
    var ep_b = tr_b.local_endpoint()
    var tok = c1.session_token()
    # Register room and two peers on relay
    var r_a = RelayedTransport[VirtualEndpoint](tr_a^, relay_ep, tok, 0)
    var r_b = RelayedTransport[VirtualEndpoint](tr_b^, relay_ep, tok, 1)
    r_a.register_peer(1, ep_b, False)  # force relay fallback
    r_b.register_peer(0, ep_a, False)
    # Seed relay room roster directly
    var ridx = relay._alloc_room(tok, c1.raw_value)
    relay.rooms[ridx].peers[0].active = True
    relay.rooms[ridx].peers[0].endpoint = ep_a
    relay.rooms[ridx].peers[1].active = True
    relay.rooms[ridx].peers[1].endpoint = ep_b

    var msg = _str_to_bytes("HELLO_RELAY_ROOM")
    assert_true(r_a.send_raw(ep_b, Int(msg.unsafe_ptr()), len(msg)))
    assert_equal(r_a.relayed_packets_sent, 1)
    sim.advance_ms(5.0)
    _ = relay.poll(sim.now_ms())
    sim.advance_ms(5.0)
    var views = List[DatagramView]()
    var got = r_b.recv_batch(views)
    assert_equal(got, 1)
    assert_true(views[0].sender == ep_a)
    assert_equal(views[0].length, len(msg))
    _ = len(msg)
    _ = sim.now_ms()  # keep VirtualNetSim storage alive past VirtualEndpoint reads

    # 3. 4-Peer VirtualNetPieHarness: join, broadcast, kill host, deterministic Host Migration!
    var pie = VirtualNetPieHarness(peer_count=4, profile=NET_PROFILE_LAN, seed=UInt64(9001), host_timeout_ms=400.0)
    for _ in range(25):
        pie.step_ms(20.0)
    for p in range(4):
        assert_true(pie.peers[p].connected)
        assert_equal(pie.peers[p].active_peer_count(), 4)
        assert_equal(pie.peers[p].host_peer_id, 0)
        assert_equal(pie.peers[p].host_epoch, UInt32(1))

    # Host broadcasts game snapshot anchor & data to all 3 clients
    var snap = _str_to_bytes("SNAPSHOT_TICK_120")
    for p in range(4):
        pie.peers[p].record_confirmed_snapshot(120, UInt64(0xDEADBEEF), snap)
    var ping_payload = _str_to_bytes("TICK_SYNC_120")
    assert_true(pie.peers[0].broadcast_data(ping_payload))
    for _ in range(10):
        pie.step_ms(20.0)
    for p in range(1, 4):
        var msgs = pie.peers[p].drain_messages()
        assert_true(len(msgs) >= 1)
        assert_equal(msgs[0].sender_peer_id, 0)

    # Kill host (peer 0) -> peer 1 must deterministically take over at epoch 2!
    pie.kill_host()
    for _ in range(40):
        pie.step_ms(25.0)

    assert_true(pie.peers[1].is_host)
    assert_equal(pie.peers[1].host_peer_id, 1)
    assert_equal(pie.peers[1].host_epoch, UInt32(2))
    for p in range(1, 4):
        assert_equal(pie.peers[p].host_peer_id, 1)
        assert_equal(pie.peers[p].host_epoch, UInt32(2))
        assert_true(pie.peers[p].migrations_completed >= 1)

    # Confirm new host (peer 1) can continue broadcasting to surviving peers 2 & 3
    var post_mig = _str_to_bytes("POST_MIGRATION_OK")
    assert_true(pie.peers[1].broadcast_data(post_mig))
    for _ in range(10):
        pie.step_ms(20.0)
    for p in range(2, 4):
        var msgs = pie.peers[p].drain_messages()
        assert_true(len(msgs) >= 1)
        assert_equal(msgs[0].sender_peer_id, 1)

    # Also exercise 4G jitter profile harness stability
    var pie_4g = VirtualNetPieHarness(peer_count=4, profile=NET_PROFILE_4G_JITTER, seed=UInt64(4242), host_timeout_ms=800.0)
    for _ in range(30):
        pie_4g.step_ms(25.0)
    assert_true(pie_4g.peers[0].connected)


def test_rfc6455_ws_transport_and_web_bridge_gateway() raises:
    print("[Bet G] test_rfc6455_ws_transport_and_web_bridge_gateway...")
    # 1. Exact RFC 6455 Section 1.3 SHA-1 + Base64 handshake test vector
    var accept = ws_compute_accept_key("dGhlIHNhbXBsZSBub25jZQ==")
    assert_equal(accept, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")

    # 2. HTTP/1.1 Upgrade parser with `?room=` query extraction
    var room = RoomCode.from_seed(UInt64(7777))
    var room_str = room.to_string()
    var http_req = (
        String("GET /ws?room=") + room_str + " HTTP/1.1\r\n"
        + "Host: relay.flint.local\r\n"
        + "Upgrade: websocket\r\n"
        + "Connection: Upgrade\r\n"
        + "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        + "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    var req_bytes = _str_to_bytes(http_req)
    var hs = ws_parse_handshake_request(req_bytes)
    assert_true(hs.valid)
    assert_equal(hs.room_code, room_str)
    assert_equal(hs.sec_key, "dGhlIHNhbXBsZSBub25jZQ==")
    var resp = ws_build_handshake_response(hs.sec_key)
    var resp_str = String(unsafe_from_utf8=resp)
    assert_true(resp_str.find("101 Switching Protocols").or_else(-1) >= 0)
    assert_true(resp_str.find("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=").or_else(-1) >= 0)

    # 3. Masked 7-bit and 16-bit RFC 6455 frame encode/decode round-trip
    var payload_big = List[UInt8](capacity=300)
    for i in range(300):
        payload_big.append(UInt8((i * 13 + 7) & 0xFF))
    var enc_big = ws_encode_frame(WS_OP_BINARY, payload_big, True, True, UInt32(0x37FA213D))
    var dec_big = ws_decode_frame(enc_big, 0)
    assert_equal(dec_big.status, WS_DECODE_OK)
    assert_equal(dec_big.opcode, WS_OP_BINARY)
    assert_equal(len(dec_big.payload), 300)
    for i in range(300):
        assert_equal(dec_big.payload[i], payload_big[i])

    # 4. `NetHub[WsTransport]` interoperability check (trait NetTransport!)
    var ws_hub_tr = WsTransport(0)
    var vc = ws_hub_tr.inject_virtual_client()
    assert_true(vc[0] >= 0)
    assert_true(ws_hub_tr.feed_virtual_client_bytes(vc[0], req_bytes))
    var hub = NetHub[WsTransport](ws_hub_tr^, accept=True)
    hub.poll(10.0)
    var srv_hs = hub.transport.drain_virtual_server_bytes(vc[0])
    assert_true(len(srv_hs) > 50)
    # Send PING -> verify automatic PONG
    var ping_f = ws_encode_frame(WS_OP_PING, _str_to_bytes("hb"), True, True, UInt32(0x11223344))
    assert_true(hub.transport.feed_virtual_client_bytes(vc[0], ping_f))
    hub.poll(20.0)
    assert_equal(hub.transport.pongs_sent, 1)
    var pong_raw = hub.transport.drain_virtual_server_bytes(vc[0])
    var pong_dec = ws_decode_frame(pong_raw, 0)
    assert_equal(pong_dec.status, WS_DECODE_OK)
    assert_equal(pong_dec.opcode, WS_OP_PONG)

    # 5. `WebBridgeGateway`: browser WS <-> native UDP RelayForwardHeader + RTCDataChannel JSON signaling!
    var sim = VirtualNetSim(seed=88, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0, dup_rate=0.0, mtu_bytes=1200, jitter_mode=0)
    var native_tr = sim.create_ipv4_peer(0, 7777)
    var native_ep = native_tr.local_endpoint()
    var gw_udp = sim.create_ipv4_peer(1, 7778)
    var gw_ws = WsTransport(0)
    var b1 = gw_ws.inject_virtual_client()
    var b2 = gw_ws.inject_virtual_client()
    assert_true(gw_ws.feed_virtual_client_bytes(b1[0], req_bytes))
    assert_true(gw_ws.feed_virtual_client_bytes(b2[0], req_bytes))

    var gw = WebBridgeGateway[VirtualEndpoint](gw_ws^, gw_udp^, native_ep)
    _ = gw.poll()  # upgrades both browser peers & auto-binds room from `?room=`
    _ = gw.ws.drain_virtual_server_bytes(b1[0])
    _ = gw.ws.drain_virtual_server_bytes(b2[0])

    # Browser 1 sends binary game packet -> native UDP receives RelayForwardHeader + payload
    var game_pkt = _str_to_bytes("INPUT_FRAME_42")
    var ws_bin = ws_encode_frame(WS_OP_BINARY, game_pkt, True, True, UInt32(0xAABBCCDD))
    assert_true(gw.ws.feed_virtual_client_bytes(b1[0], ws_bin))
    # Browser 1 also sends RTCDataChannel SDP offer over WS_OP_TEXT -> Browser 2 receives it!
    var sdp_offer = String('{"type":"offer","room":"') + room_str + '","sdp":"v=0..."}'
    var ws_txt = ws_encode_frame(WS_OP_TEXT, _str_to_bytes(sdp_offer), True, True, UInt32(0x01020304))
    assert_true(gw.ws.feed_virtual_client_bytes(b1[0], ws_txt))

    _ = gw.poll()
    assert_equal(gw.bridged_to_native, 1)
    assert_equal(gw.signaling_relayed, 1)

    sim.advance_ms(5.0)
    var nat_views = List[DatagramView]()
    assert_equal(native_tr.recv_batch(nat_views), 1)
    var parsed_rly = RelayForwardHeader.parse_from_ptr(nat_views[0].data_ptr, nat_views[0].length)
    assert_true(parsed_rly[0])
    assert_equal(parsed_rly[1].session_token, room.session_token())
    assert_equal(nat_views[0].length - RELAY_HEADER_BYTES, len(game_pkt))

    # Browser 2 received the relayed RTCDataChannel SDP offer text frame
    var b2_rx = gw.ws.drain_virtual_server_bytes(b2[0])
    var b2_f = ws_decode_frame(b2_rx, 0)
    assert_equal(b2_f.status, WS_DECODE_OK)
    assert_equal(b2_f.opcode, WS_OP_TEXT)
    var b2_txt = String(unsafe_from_utf8=b2_f.payload)
    assert_true(b2_txt.find('"type":"offer"').or_else(-1) >= 0)

    # Native UDP sends snapshot back -> Browser 1 receives binary WS frame
    var reply_hdr = RelayForwardHeader(
        session_token=room.session_token(),
        src_peer=0,
        dst_peer=gw.bridge_peers[b1[0]].peer_id,
        flags=RELAY_FLAG_DATA,
        seq=1,
        hop_ttl=1,
    )
    var reply_payload = _str_to_bytes("STATE_SNAP_42")
    var udp_reply = List[UInt8](unsafe_uninit_length=RELAY_HEADER_BYTES + len(reply_payload))
    reply_hdr.write_into(udp_reply)
    for k in range(len(reply_payload)):
        udp_reply[RELAY_HEADER_BYTES + k] = reply_payload[k]
    assert_true(native_tr.send_raw(gw.udp.local_endpoint(), Int(udp_reply.unsafe_ptr()), len(udp_reply)))
    _ = len(udp_reply)
    sim.advance_ms(5.0)
    _ = gw.poll()
    assert_equal(gw.bridged_to_browser, 1)
    var b1_rx = gw.ws.drain_virtual_server_bytes(b1[0])
    var b1_f = ws_decode_frame(b1_rx, 0)
    assert_equal(b1_f.status, WS_DECODE_OK)
    assert_equal(b1_f.opcode, WS_OP_BINARY)
    assert_equal(String(unsafe_from_utf8=b1_f.payload), "STATE_SNAP_42")
    _ = sim.now_ms()  # keep VirtualNetSim storage alive past VirtualEndpoint reads


def test_causal_edlt_v2_coop_oplog_and_selective_undo() raises:
    print("[Bet G] test_causal_edlt_v2_coop_oplog_and_selective_undo...")
    # 1. Collision-free 64-bit entity IDs & HLC total order
    var id_h = make_coop_editor_id(UInt16(1), UInt64(42))
    var id_ai = make_coop_editor_id(UInt16(2), UInt64(42))
    assert_true(id_h != id_ai)
    assert_equal(coop_editor_id_peer(id_h), UInt16(1))
    assert_equal(coop_editor_id_seq(id_h), UInt64(42))
    assert_equal(coop_editor_id_peer(id_ai), UInt16(2))

    # 2. Simultaneous Human (peer 1) + AI Agent (peer 2) + Remote Human (peer 3) co-editing
    var peer_human = CoopOpLog(UInt16(1), ACTOR_HUMAN)
    var peer_ai = CoopOpLog(UInt16(2), ACTOR_AI_AGENT)
    var peer_bob = CoopOpLog(UInt16(3), ACTOR_HUMAN)
    peer_human.grant_peer_caps(UInt16(2), OP_CAP_ALL)
    peer_human.grant_peer_caps(UInt16(3), OP_CAP_ALL)
    peer_ai.grant_peer_caps(UInt16(1), OP_CAP_ALL)
    peer_ai.grant_peer_caps(UInt16(3), OP_CAP_ALL)
    peer_bob.grant_peer_caps(UInt16(1), OP_CAP_ALL)
    peer_bob.grant_peer_caps(UInt16(2), OP_CAP_ALL)

    var op_spawn_a = peer_human.emit_spawn(1000, Vec3(1.0, 2.0, 3.0))
    var op_spawn_b = peer_ai.emit_spawn(1000, Vec3(4.0, 0.0, 0.0))
    var eid_a = op_spawn_a.entity_id
    var eid_b = op_spawn_b.entity_id

    # Compact binary size check: 40-250 B per op (never MB blobs!)
    var enc_spawn = encode_edlt_v2(op_spawn_a)
    assert_true(len(enc_spawn) >= 40 and len(enc_spawn) <= 250)
    var dec_spawn = decode_edlt_v2(enc_spawn, 0)
    assert_true(dec_spawn[0])
    assert_equal(dec_spawn[1].entity_id, eid_a)

    # Human moves entity A while AI simultaneously edits entity A's material!
    var op_human_tr = peer_human.emit_patch_transform(eid_a, Vec3(10.0, 5.0, -2.0), Quat(0.0, 0.0, 0.0, 1.0), Vec3(2.0, 2.0, 2.0), 1050)
    var op_ai_mat = peer_ai.emit_patch_material(eid_a, Vec3(0.1, 0.8, 0.9), 0.15, 0.9, Vec3(0.0, 0.4, 0.6), 1.0, 1050)
    var enc_tr = encode_edlt_v2(op_human_tr)
    var enc_mat = encode_edlt_v2(op_ai_mat)
    assert_true(len(enc_tr) >= 40 and len(enc_tr) <= 120)
    assert_true(len(enc_mat) >= 40 and len(enc_mat) <= 120)

    # Concurrent cyclic reparent conflict: Human sets A.parent = B, AI sets B.parent = A!
    var op_rep_ab = peer_human.emit_reparent(eid_a, eid_b, 1100)
    var op_rep_ba = peer_ai.emit_reparent(eid_b, eid_a, 1100)

    # MTU batching check (<= 1180 B)
    var all_ops = List[CoopOp]()
    all_ops.append(op_spawn_a.copy())
    all_ops.append(op_spawn_b.copy())
    all_ops.append(op_human_tr.copy())
    all_ops.append(op_ai_mat.copy())
    all_ops.append(op_rep_ab.copy())
    all_ops.append(op_rep_ba.copy())
    var batched = encode_edlt_v2_batch(all_ops, EDLT_V2_MTU_BYTES)
    assert_equal(batched[1], 6)
    assert_true(len(batched[0]) <= EDLT_V2_MTU_BYTES)
    var unbatched = decode_edlt_v2_batch(batched[0])
    assert_equal(len(unbatched), 6)

    # Deliver in DIFFERENT permutations + duplicates across all 3 peers!
    # Peer 1 gets AI ops in forward order + duplicate
    _ = peer_human.apply_op(op_spawn_b, 1105)
    _ = peer_human.apply_op(op_ai_mat, 1105)
    _ = peer_human.apply_op(op_rep_ba, 1105)
    assert_false(peer_human.apply_op(op_ai_mat, 1106))  # idempotent duplicate ignored
    # Peer 2 gets Human ops in reverse order
    _ = peer_ai.apply_op(op_rep_ab, 1105)
    _ = peer_ai.apply_op(op_human_tr, 1105)
    _ = peer_ai.apply_op(op_spawn_a, 1105)
    # Peer 3 (late joiner) gets scrambled batch
    _ = peer_bob.apply_op(unbatched[5], 1110)
    _ = peer_bob.apply_op(unbatched[3], 1110)
    _ = peer_bob.apply_op(unbatched[1], 1110)
    _ = peer_bob.apply_op(unbatched[4], 1110)
    _ = peer_bob.apply_op(unbatched[2], 1110)
    _ = peer_bob.apply_op(unbatched[0], 1110)

    # ALL 3 PEERS MUST CONVERGE TO BIT-IDENTICAL STATE HASH!
    assert_equal(peer_human.state_hash(), peer_ai.state_hash())
    assert_equal(peer_human.state_hash(), peer_bob.state_hash())

    # Both Human's transform AND AI's material survived on entity A!
    var ent_a = peer_bob.get_entity(eid_a)
    assert_true(ent_a[0] and ent_a[1].alive)
    assert_true(abs(ent_a[1].pos.x - Float32(10.0)) < Float32(1e-4))
    assert_true(abs(ent_a[1].metallic - Float32(0.9)) < Float32(1e-4))

    # Cycle was deterministically rejected: cannot have A->B AND B->A
    var ent_b = peer_bob.get_entity(eid_b)
    assert_false(ent_a[1].parent_id == eid_b and ent_b[1].parent_id == eid_a)
    assert_true(ent_b[1].parent_id == eid_a or ent_a[1].parent_id == eid_b)

    # 3. 20 Hz CoopPeerPresence round-trip (~55 B)
    var pres = CoopPeerPresence(UInt16(2), ACTOR_AI_AGENT, Vec3(3.0, 4.0, 5.0), Vec3(0.0, 1.0, 0.0), 60.0, eid_a, Vec3(10.0, 5.0, -2.0))
    var pres_raw = pres.encode_bytes()
    assert_true(len(pres_raw) <= 64)
    var pres_dec = CoopPeerPresence.decode_bytes(pres_raw)
    assert_true(pres_dec[0])
    assert_equal(pres_dec[1].peer_id, UInt16(2))
    assert_equal(pres_dec[1].selected_entity_id, eid_a)

    # 4. Studio `studio_undo.mojo` causal EDLT v2 + Per-Peer Selective Undo on a real ECS `World`!
    var world = World()
    var e = world.spawn()
    _ = world.insert[LocalTransform](e, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    _ = world.insert[MaterialOverrideComponent](e, MaterialOverrideComponent())

    var hlc_before = HybridLogicalClock(1000, 0, 1)
    var cap_before = capture_edlt_v2_transform_op(world, e, eid_a, hlc_before, ACTOR_HUMAN)
    assert_true(cap_before[0])

    # Apply human transform op to live world & record transaction for peer 1
    assert_true(apply_coop_edlt_v2_to_world(world, e, op_human_tr))
    var undo_stack = List[EditorTransaction]()
    var tx_human = EditorTransaction(TX_PATCH_ENTITY, Int(e.index), "Human Move")
    stamp_transaction_hlc(tx_human, op_human_tr.hlc, eid_a, cap_before[1], op_human_tr)
    undo_stack.append(tx_human^)

    # Intervening AI agent material edit (peer 2) pushed ON TOP of Human's undo entry!
    var cap_mat_before = capture_edlt_v2_material_op(world, e, eid_a, HybridLogicalClock(1040, 0, 2), ACTOR_AI_AGENT)
    assert_true(cap_mat_before[0])
    assert_true(apply_coop_edlt_v2_to_world(world, e, op_ai_mat))
    var tx_ai = EditorTransaction(TX_PATCH_ENTITY, Int(e.index), "AI Material")
    stamp_transaction_hlc(tx_ai, op_ai_mat.hlc, eid_a, cap_mat_before[1], op_ai_mat)
    undo_stack.append(tx_ai^)

    # Human presses Ctrl+Z -> selective peer undo pops peer 1's Move WITHOUT clobbering AI's material edit!
    var popped = pop_selective_peer_undo(undo_stack, UInt16(1))
    assert_true(popped[0])
    assert_equal(popped[1].label, "Human Move")
    assert_equal(len(undo_stack), 1)
    assert_equal(undo_stack[0].peer_id, UInt16(2))  # AI's transaction stays intact!

    var inv = make_inverse_edlt_v2_op(popped[1], HybridLogicalClock(1200, 0, 1))
    assert_true(inv[0])
    assert_true(apply_coop_edlt_v2_to_world(world, e, inv[1]))

    # Verify live World: Transform reverted to (0,0,0), while AI's metallic=0.9 material remained intact!
    var tp = world.get_ptr[LocalTransform](e)
    var mp = world.get_ptr[MaterialOverrideComponent](e)
    assert_true(Bool(tp) and Bool(mp))
    assert_true(abs(tp.value()[unsafe_offset=0].translation.x) < Float32(1e-4))
    assert_true(abs(mp.value()[unsafe_offset=0].metallic - Float32(0.9)) < Float32(1e-4))


def test_wasm_pcg_collision_character_and_webgpu_worker_wiring() raises:
    print("[Bet G] test_wasm_pcg_collision_character_and_webgpu_worker_wiring...")
    # 1. Cook a deterministic WasmPcgWorld and bind it to WasmWorldRuntime
    var pcg = WasmPcgWorld(1337)
    assert_true(pcg.cook() > Int32(0))
    var w = WasmWorldRuntime()
    var wp = Int(Pointer(to=w))
    var pp = Int(Pointer(to=pcg))
    assert_equal(flint_world_init(wp, Float32(-9.81)), Int32(0))
    assert_equal(flint_world_attach_pcg(wp, pp), Int32(0))

    var ground_h = flint_world_sample_terrain_height(wp, Float32(4.0), Float32(4.0))
    assert_true(isfinite(ground_h))
    var sdf_far = flint_world_eval_sdf(wp, Float32(4.0), ground_h + Float32(50.0), Float32(4.0))
    assert_true(isfinite(sdf_far) and sdf_far > Float32(0.0))

    # 2. Spawn a capsule character above terrain, let it settle, then walk + jump
    var ch = flint_world_spawn_character(
        wp, 500, Float32(4.0), ground_h + Float32(2.5), Float32(4.0),
        Float32(0.4), Float32(0.9), Float32(6.0), Float32(8.0),
    )
    assert_true(ch > 0)
    _ = flint_world_set_input(wp, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Int32(0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
    for _ in range(45):
        _ = flint_world_step(wp, Float32(1.0 / 60.0))
    # Character should settle on or above the PCG terrain surface
    var idx = w.resolve_handle(ch)
    assert_true(idx >= 0)
    assert_true(w.pos_y[idx] >= ground_h + Float32(0.4), "character must rest on PCG terrain, y=" + String(w.pos_y[idx]) + " ground=" + String(ground_h))

    # Walk + jump impulse lifts character and moves horizontally (lx=1.0, buttons=1 for jump)
    var x_before = w.pos_x[idx]
    var y_before = w.pos_y[idx]
    _ = flint_world_set_input(wp, Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0), Int32(1), Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
    assert_equal(flint_world_step_character(wp, ch, Float32(1.0 / 60.0)), Int32(1))
    _ = flint_world_set_input(wp, Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0), Int32(0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
    for _ in range(8):
        _ = flint_world_step(wp, Float32(1.0 / 60.0))
    assert_true(w.pos_x[idx] > x_before + Float32(0.2), "character horizontal movement failed")
    assert_true(w.pos_y[idx] > y_before + Float32(0.15), "character jump lift failed")

    # 3. Verify live WebGPU compute draw paths, HTML compute/IBL hooks, and real Dedicated Worker scaffold
    var webgpu_js = String(unsafe_from_utf8=read_bytes("tools/sketch_webgpu.js"))
    assert_true("drawIndexedIndirect" in webgpu_js)
    assert_true("foliageIndirectBuf" in webgpu_js)
    assert_true("skinOutBuf" in webgpu_js)
    assert_true("particleBuf" in webgpu_js)
    assert_true("computeDrawsWired" in webgpu_js)

    var web_html = String(unsafe_from_utf8=read_bytes("tools/sketch_web.html"))
    assert_true("initComputeEngine" in web_html)
    assert_true("setEnvironmentProbe" in web_html)
    assert_true("setLut3D" in web_html)

    var wasm_py = String(unsafe_from_utf8=read_bytes("tools/sketch_wasm.py"))
    assert_true("new Worker(" in wasm_py)
    assert_true("SharedArrayBuffer" in wasm_py)
    assert_true("--atomics" in wasm_py)
    assert_true("flint_world_attach_pcg" in wasm_py)
    assert_true("flint_world_step_character" in wasm_py)


def test_v7_wasm_shared_arena_broadphase_and_webgpu_parity() raises:
    print("[Bet G v7] test_v7_wasm_shared_arena_broadphase_and_webgpu_parity...")
    # 1. Freestanding WasmSharedArena bump + coalescing free-list allocator C-ABI
    var arena = WasmSharedArena()
    var ap = Int(Pointer(to=arena))
    assert_equal(flint_arena_init(ap, 131072, Int32(262144)), Int32(0))
    var a1 = flint_arena_alloc(ap, Int32(4096), Int32(64))
    var a2 = flint_arena_alloc(ap, Int32(4096), Int32(64))
    var a3 = flint_arena_alloc(ap, Int32(4096), Int32(64))
    assert_true(a1 >= 131072 and a2 == a1 + 4096 and a3 == a2 + 4096)
    assert_equal(flint_arena_used_bytes(ap), Int32(12288))
    # Free a1 and a2 -> adjacent blocks must coalesce so an 8192-byte request reuses a1!
    assert_equal(flint_arena_free(ap, a1), Int32(1))
    assert_equal(flint_arena_free(ap, a2), Int32(1))
    var a_merged = flint_arena_alloc(ap, Int32(8192), Int32(64))
    assert_equal(a_merged, a1, "coalesced free-list must satisfy 8KB request at reused a1 address")
    _ = arena.alloc_count

    # 2. Spatial-hash broadphase avoids O(N^2) checks for spatially separated bodies while resolving contacts
    var w = WasmWorldRuntime()
    var wp = Int(Pointer(to=w))
    assert_equal(flint_world_init(wp, Float32(-9.81)), Int32(0))
    # Spawn 24 widely separated bodies (spacing 12m > 4m cell size): naive pairs = 24*23/2 = 276
    for i in range(24):
        var bx = Float32(i * 12)
        _ = flint_world_spawn_body(wp, Int32(200 + i), WASM_SHAPE_SPHERE, bx, Float32(1.0), Float32(0.0), Float32(0.4), Float32(0.4), Float32(0.4), Float32(1.0))
    _ = flint_world_step(wp, Float32(1.0 / 60.0))
    var sep_checks = flint_world_broadphase_checks(wp)
    assert_true(sep_checks < Int32(40), "spatial-hash broadphase must avoid O(N^2)=276 checks, got " + String(sep_checks))

    # Now spawn two overlapping spheres at the same cell and verify contact separation resolves
    var h_ov1 = flint_world_spawn_body(wp, Int32(301), WASM_SHAPE_SPHERE, Float32(0.0), Float32(2.0), Float32(50.0), Float32(0.5), Float32(0.5), Float32(0.5), Float32(1.0))
    var h_ov2 = flint_world_spawn_body(wp, Int32(302), WASM_SHAPE_SPHERE, Float32(0.4), Float32(2.0), Float32(50.0), Float32(0.5), Float32(0.5), Float32(0.5), Float32(1.0))
    _ = flint_world_step(wp, Float32(1.0 / 60.0))
    assert_true(flint_world_broadphase_checks(wp) >= Int32(1), "overlapping pair in same cell must be checked")
    var i1 = w.resolve_handle(h_ov1)
    var i2 = w.resolve_handle(h_ov2)
    assert_true(abs(w.pos_x[i2] - w.pos_x[i1]) > Float32(0.5), "overlapping spheres must push apart")
    _ = w.alive_count

    # 3. Verify v7 browser WebGPU/WebGL2/AudioWorklet/WASM parity invariants
    var draws_js = String(unsafe_from_utf8=read_bytes("tools/sketch_draws.js"))
    assert_true("flintVisibleInFrustum" in draws_js)

    var web_html = String(unsafe_from_utf8=read_bytes("tools/sketch_web.html"))
    assert_false("visible: () => true" in web_html, "WebGPU must run real frustum culling, not visible: () => true")
    assert_true('createFlintDrawPlanner(gl, urlParams.get("cacheBounds") !== "off")' in web_html)
    assert_true("u_lutTex" in web_html and "u_texelSize" in web_html)

    var webgpu_js = String(unsafe_from_utf8=read_bytes("tools/sketch_webgpu.js"))
    assert_true("@location(4) uv1" in webgpu_js)
    assert_true("sheen_spec" in webgpu_js)
    assert_true("lookdev_toon" in webgpu_js)
    assert_true("lookdev_glass" in webgpu_js)
    assert_true("flint_eval_pmrem_env" in webgpu_js)

    var compute_js = String(unsafe_from_utf8=read_bytes("tools/sketch_webgpu_compute.js"))
    assert_true("FLINT_COMPUTE_3DGS_SORT_WGSL" in compute_js)
    assert_true("dispatchSplatSort" in compute_js)

    var worklet_js = String(unsafe_from_utf8=read_bytes("tools/sketch_audio_worklet.js"))
    assert_true("FLINT_AUDIO_TELEMETRY_FLOATS = 41" in worklet_js)
    assert_true("bandEnergies" in worklet_js)
    assert_true("busPeaks" in worklet_js)
    assert_true("spectralCentroidHz" in worklet_js)
    assert_true("truePeakDbtp" in worklet_js)
    assert_true("activeRt60Sec" in worklet_js)

    var wasm_py = String(unsafe_from_utf8=read_bytes("tools/sketch_wasm.py"))
    assert_true("--import-memory" in wasm_py)
    assert_true("--unified-world-pcg" in wasm_py)
    assert_true("flint_arena_init" in wasm_py and "flint_arena_alloc" in wasm_py)
    assert_true("compile_unified_world_pcg" in wasm_py)
    assert_true("createFlintUnifiedWasmWorker" in wasm_py)
    assert_true("flint_world_broadphase_checks" in wasm_py)

    var runtime_js = String(unsafe_from_utf8=read_bytes("tools/sketch_runtime.js"))
    assert_true("loadFlintWorldWorkerRuntime" in runtime_js)
    assert_true("createFlintUnifiedWasmWorker" in runtime_js)
    assert_true("#flint-pcg-wasm" in web_html)
    assert_true("loadFlintWorldWorkerRuntime" in web_html)
    assert_true("gpuSplatSortActive" in web_html)
    assert_true("computeEngine.dispatchSplatSort(" in webgpu_js)
    assert_true("hasGpuSplatSort" in webgpu_js)
    assert_true("splatCpuOrderUploadsSkipped" in webgpu_js)
    assert_true("splatParamAlign" in compute_js)
    assert_true("hasDynamicOffset: true" in compute_js)
    assert_true("splatSortBindGroupCreates" in compute_js)
    var web_py = String(unsafe_from_utf8=read_bytes("tools/sketch_web.py"))
    assert_true('"loadFlintWorldWorkerRuntime"' in web_py)
    assert_true("netJoinRoom" in wasm_py and "netSend" in wasm_py and "netRecv" in wasm_py and "syncNetState" in wasm_py)

    # 4. Verify WasmSharedArena allocates both WasmWorldRuntime + WasmPcgWorld inside one contiguous slab
    var world_sz = Int(flint_world_size())
    var pcg_sz = Int(flint_pcg_world_size())
    var slab = List[UInt8](length=world_sz + pcg_sz + 8192, fill=0)
    var slab_arena = WasmSharedArena()
    var sap = Int(Pointer(to=slab_arena))
    assert_equal(flint_arena_init(sap, Int(slab.unsafe_ptr()), Int32(len(slab))), Int32(0))
    var wp_alloc = flint_arena_alloc(sap, Int32(world_sz), Int32(64))
    var pp_alloc = flint_arena_alloc(sap, Int32(pcg_sz), Int32(64))
    assert_true(wp_alloc >= Int(slab.unsafe_ptr()) and pp_alloc >= wp_alloc + world_sz)
    assert_equal(flint_world_init(wp_alloc, Float32(-9.81)), Int32(0))
    assert_equal(flint_pcg_init(pp_alloc, UInt32(4242)), Int32(0))
    assert_true(flint_pcg_cook(pp_alloc) > Int32(0))
    assert_equal(flint_world_attach_pcg(wp_alloc, pp_alloc), Int32(0))
    assert_true(isfinite(flint_world_sample_terrain_height(wp_alloc, Float32(1.0), Float32(1.0))))
    _ = slab^


def main() raises:
    test_wasm_world_runtime_6dof_vehicle_and_determinism()
    test_wasm_pcg_collision_character_and_webgpu_worker_wiring()
    test_v7_wasm_shared_arena_broadphase_and_webgpu_parity()
    test_room_codes_relayed_transport_and_host_migration()
    test_rfc6455_ws_transport_and_web_bridge_gateway()
    test_causal_edlt_v2_coop_oplog_and_selective_undo()
    print("ALL BET G PURE-MOJO TESTS PASSED!")
