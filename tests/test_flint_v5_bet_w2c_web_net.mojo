"""Flint Engine v5 — Wave 3A (`Bet W2` Lane W2-C) Comprehensive Verification Tests.

Covers:
  1. Authentic `ScalableRenderer.register_surface_shader()` GLSL ES 3.00 + WGSL caching (no stub fallback)
  2. `WasmWorldRuntime` quantized crossplay pose sync packet pack/apply round-trip
  3. Encrypted `RoomSession` (ChaCha20-Poly1305 AEAD via HKDF-SHA256 `room_key`, tamper rejection,
     and `ROOM_MSG_SNAPSHOT_ANCHOR` transmission on deterministic Host Migration)
  4. All 5 `WebBridgeGateway` & `WsTransport` fixes (UDP registration, slot reclaim, collision-free
     peer IDs across >8 slots, `{type:'join'}` -> `{type:'roster'}` reply, and `WS_OP_CONT` reassembly)
  5. `CoopOpLog` fixes (`EDLT_OP_ENV_PATCH` without bogus entity 0, `meta_name` + tweaks in `state_hash`)
  6. `NetPlugin` room/bridge lifecycle + `_sys_net_fixed_step` `GlobalTransform`-first lag-comp fix
  7. `StudioCoopBridge` causal `EDLT` v2 live co-editing & selective peer undo + `AgentTheatre3D`
     remote peer 3D frustum/cursor/HUD overlays
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true
from flint.app.engine_app import AppConfig, EngineApp, FixedTime
from flint.core.math import Mat4, Quat, Vec3
from flint.ecs.world import Entity, World
from flint.net.coop_oplog import OP_CAP_ALL
from flint.net import (
    ACTOR_AI_AGENT,
    ACTOR_HUMAN,
    CoopOp,
    CoopOpLog,
    CoopPeerPresence,
    EDLT_OP_ENV_PATCH,
    EDLT_OP_PATCH_META,
    EDLT_OP_TWEAK_SET,
    HybridLogicalClock,
    NetEndpoint,
    RELAY_FLAG_REGISTER,
    RELAY_HEADER_BYTES,
    RelayForwardHeader,
    RoomCode,
    RoomDirectoryRelay,
    RoomSession,
    VirtualEndpoint,
    VirtualNetPieHarness,
    VirtualNetSim,
    WS_OP_BINARY,
    WS_OP_CLOSE,
    WS_OP_CONT,
    WS_OP_TEXT,
    WebBridgeGateway,
    WsTransport,
    ws_decode_frame,
    ws_encode_frame,
)
from flint.net.plugin import (
    NET_MODE_SERVER,
    NetConfigResource,
    NetPlugin,
    NetReplicationResource,
    NetTransportResource,
    NetworkIdentityComponent,
    ReplicationComponent,
)
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import MaterialOverrideComponent
from flint.render.render_world import DebugLineBatch, RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.render.shader_dsl import ShaderDsl
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform
from flint.studio.agent_theatre_3d import (
    emit_coop_peer_3d_overlays,
    emit_coop_peer_hud_overlays,
)
from flint.studio.studio_undo import EditorTransaction, StudioCoopBridge
from flint.ui.draw_list import UiDrawList
from flint.wasm.world_runtime import (
    WASM_SHAPE_BOX,
    WasmWorldRuntime,
    apply_world_net_pose_packet,
    pack_world_net_pose_packet,
)


def _custom_rune_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var glow = dsl.param_float("rune_glow", Float32(1.75))
    var pulse = glow + dsl.audio_beat_pulse() * dsl.f32(0.5)
    return SurfaceShaderOutputs(
        base_color=inp.color,
        roughness=dsl.f32(0.18),
        metallic=dsl.f32(0.85),
        emissive=dsl.vec3(pulse, pulse * dsl.f32(0.4), dsl.f32(0.1)),
        opacity=dsl.f32(1.0),
    )


def test_authentic_surface_shader_wgsl_glsl_caching() raises:
    var ren = ScalableRenderer(tier=RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var shader = SurfaceShader("w2c_rune_crystal", _custom_rune_eval)
    var sh_id = ren.register_surface_shader(shader)
    assert_true(sh_id >= 0)
    var web_src = ren.get_surface_shader_web_sources(sh_id)
    assert_true(web_src[0].find("flint_eval_surface").or_else(-1) >= 0)
    assert_true(web_src[1].find("fn flint_eval_surface").or_else(-1) >= 0)
    assert_true(web_src[1].find("flint_audio").or_else(-1) >= 0)

    # Raw SPIR-V shader registration (without GLSL/WGSL) keeps empty web sources so downgrade stays accurate
    var raw_spv = shader.compile_spirv(enable_ray_query=False, use_tile_list=True)
    var raw_reg = ren.register_surface_shader_material_spirv("raw_spirv_only", raw_spv)
    assert_true(raw_reg[1] >= 0)
    var raw_src = ren.get_surface_shader_web_sources(raw_reg[1])
    assert_equal(raw_src[0].byte_length(), 0)
    assert_equal(raw_src[1].byte_length(), 0)
    print("[PASS] test_authentic_surface_shader_wgsl_glsl_caching")


def test_wasm_world_runtime_net_pose_sync() raises:
    var w_tx = WasmWorldRuntime()
    w_tx.reset(Float32(-9.81))
    var h1 = w_tx.spawn_body(Int32(42), WASM_SHAPE_BOX, 3.5, 1.25, -4.0, 0.5, 0.5, 0.5, 2.0)
    assert_true(h1 > 0)

    var pkt = List[UInt8](length=256, fill=UInt8(0))
    var packed_len = pack_world_net_pose_packet(w_tx, Int32(2), Int(pkt.unsafe_ptr()), Int32(len(pkt)))
    assert_equal(Int(packed_len), 12 + 32)

    var w_rx = WasmWorldRuntime()
    w_rx.reset(Float32(-9.81))
    var h2 = w_rx.spawn_body(Int32(42), WASM_SHAPE_BOX, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 2.0)
    assert_true(h2 > 0)
    var applied = apply_world_net_pose_packet(w_rx, Int(pkt.unsafe_ptr()), packed_len)
    _ = len(pkt)
    assert_equal(Int(applied), 1)
    assert_true(w_rx.pos_x[0] > Float32(3.4) and w_rx.pos_x[0] < Float32(3.6))
    assert_true(w_rx.pos_z[0] < Float32(-3.9) and w_rx.pos_z[0] > Float32(-4.1))
    print("[PASS] test_wasm_world_runtime_net_pose_sync")


def test_encrypted_room_session_and_snapshot_anchor_migration() raises:
    var pie = VirtualNetPieHarness(peer_count=3, seed=UInt64(0xCAFEBABE), host_timeout_ms=400.0)
    for _ in range(15):
        pie.step_ms(20.0)
    assert_true(pie.peers[0].connected)
    assert_true(pie.peers[1].connected)
    assert_true(pie.peers[2].connected)
    assert_true(pie.peers[0].is_host)

    # Record a confirmed snapshot on peer 1 (next host candidate) before host disappears
    var snap_blob = List[UInt8]()
    for ch in String("ANCHOR-STATE-TICK-777").as_bytes():
        snap_blob.append(ch)
    pie.peers[1].record_confirmed_snapshot(UInt32(777), UInt64(0xDEADBEEF12345678), snap_blob)

    # Broadcast secret payload from host -> peers; verify encrypted transport & exact decryption
    var secret = List[UInt8]()
    for ch in String("TOP_SECRET_ROOM_PAYLOAD").as_bytes():
        secret.append(ch)
    assert_true(pie.peers[0].broadcast_data(secret))
    assert_equal(pie.peers[0].aead_packets_sent, 1)

    for _ in range(8):
        pie.step_ms(20.0)

    var p1_msgs = pie.peers[1].drain_messages()
    var p2_msgs = pie.peers[2].drain_messages()
    assert_equal(len(p1_msgs), 1)
    assert_equal(len(p2_msgs), 1)
    assert_equal(String(unsafe_from_utf8=p1_msgs[0].payload), "TOP_SECRET_ROOM_PAYLOAD")
    assert_equal(String(unsafe_from_utf8=p2_msgs[0].payload), "TOP_SECRET_ROOM_PAYLOAD")
    assert_true(pie.peers[1].aead_packets_received >= 1)

    # Verify wrong-key / tampered ciphertext is rejected by ChaCha20-Poly1305 AEAD
    var bogus = List[UInt8](length=48, fill=UInt8(0x5A))
    var pt_check = List[UInt8]()
    var dec_ok = pie.peers[1]._decrypt_body(Int(bogus.unsafe_ptr()), len(bogus), 28, UInt32(1), pt_check)
    _ = len(bogus)
    assert_false(dec_ok)
    assert_true(pie.peers[1].aead_auth_failures >= 1)

    # Kill host -> deterministic Host Migration MUST transmit AEAD-encrypted ROOM_MSG_SNAPSHOT_ANCHOR!
    pie.kill_host()
    for _ in range(40):
        pie.step_ms(20.0)

    assert_true(pie.peers[1].is_host)
    assert_equal(pie.peers[1].host_epoch, UInt32(2))
    assert_true(pie.peers[1].snapshot_anchors_sent >= 1)
    assert_equal(pie.peers[2].host_peer_id, 1)
    assert_equal(pie.peers[2].host_epoch, UInt32(2))
    assert_true(pie.peers[2].snapshot_anchors_received >= 1)
    assert_equal(pie.peers[2].last_confirmed_tick, UInt32(777))
    assert_equal(pie.peers[2].last_state_hash, UInt64(0xDEADBEEF12345678))
    assert_equal(String(unsafe_from_utf8=pie.peers[2].last_snapshot_blob), "ANCHOR-STATE-TICK-777")
    print("[PASS] test_encrypted_room_session_and_snapshot_anchor_migration")


def _build_ws_handshake(room_str: String) -> List[UInt8]:
    var req = (
        "GET /ws?room="
        + room_str
        + " HTTP/1.1\r\n"
        + "Host: localhost:7778\r\n"
        + "Upgrade: websocket\r\n"
        + "Connection: Upgrade\r\n"
        + "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        + "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    var out = List[UInt8](capacity=req.byte_length())
    for b in req.as_bytes():
        out.append(b)
    return out^


def test_web_bridge_gateway_all_five_fixes() raises:
    var sim = VirtualNetSim(seed=UInt64(0xBEEF2026), one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var relay_tr = sim.create_ipv4_peer(1, 7777)
    var relay_ep = relay_tr.local_endpoint()
    var bridge_udp = sim.create_ipv4_peer(2, 7779)
    var relay = RoomDirectoryRelay[VirtualEndpoint](relay_tr^)
    var ws = WsTransport(7778)
    var gw = WebBridgeGateway[VirtualEndpoint](ws^, bridge_udp^, relay_ep, auto_register_relay=True)

    var code = RoomCode.from_seed(UInt64(0x99887766))
    var code_str = code.to_string()
    _ = relay.provision_room(code, max_peers=16)

    # Bug 3: Connect 10 virtual browser clients (>7!) to same room -> verify ZERO peer_id collisions
    var slots = List[Int]()
    for _ in range(10):
        var slot = gw.ws.inject_virtual_client()[0]
        assert_true(slot >= 0)
        slots.append(slot)
        assert_true(gw.ws.feed_virtual_client_bytes(slot, _build_ws_handshake(code_str)))

    _ = gw.poll()
    for i in range(10):
        assert_true(gw.bridge_peers[slots[i]].active)
        var pid_i = gw.bridge_peers[slots[i]].peer_id
        assert_true(pid_i >= 1)
        for j in range(i + 1, 10):
            assert_true(pid_i != gw.bridge_peers[slots[j]].peer_id)

    # Bug 1: Verify UDP registration reached RoomDirectoryRelay (relay created/registered peers!)
    sim.advance_ms(5.0)
    var relay_handled = relay.poll(sim.now_ms())
    assert_true(relay_handled >= 1)
    assert_true(relay.rooms_created >= 1)

    # Drain handshake responses from slot 0 & slot 1
    _ = gw.ws.drain_virtual_server_bytes(slots[0])
    _ = gw.ws.drain_virtual_server_bytes(slots[1])

    # Bug 4: Send `{type:"join"}` text frame -> must reply `{type:"roster",...}`, NOT echo join as signaling
    var join_bytes = List[UInt8]()
    for b in String('{"type":"join","room":"' + code_str + '"}').as_bytes():
        join_bytes.append(b)
    var join_frame = ws_encode_frame(WS_OP_TEXT, join_bytes, True, True, UInt32(0x11223344))
    assert_true(gw.ws.feed_virtual_client_bytes(slots[0], join_frame))
    var sig_before = gw.signaling_relayed
    _ = gw.poll()
    assert_equal(gw.signaling_relayed, sig_before)  # join was NOT blindly echoed as signaling!
    var roster_wire = gw.ws.drain_virtual_server_bytes(slots[0])
    var roster_dec = ws_decode_frame(roster_wire, 0)
    assert_equal(roster_dec.status, 0)
    assert_equal(roster_dec.opcode, WS_OP_TEXT)
    var roster_txt = String(unsafe_from_utf8=roster_dec.payload)
    assert_true(roster_txt.find('"type":"roster"').or_else(-1) >= 0)
    assert_true(roster_txt.find('"peers":10').or_else(-1) >= 0)

    # Bug 5: Fragmented WS_OP_CONT multi-frame reassembly (binary payload split into 2 frames!)
    var p_part1 = List[UInt8]()
    var p_part2 = List[UInt8]()
    for b in String("HELLO_").as_bytes():
        p_part1.append(b)
    for b in String("FRAGMENTED_W2C").as_bytes():
        p_part2.append(b)
    var f1 = ws_encode_frame(WS_OP_BINARY, p_part1, False, True, UInt32(0x55667788))
    var f2 = ws_encode_frame(WS_OP_CONT, p_part2, True, True, UInt32(0x99AABBCC))
    assert_true(gw.ws.feed_virtual_client_bytes(slots[0], f1))
    assert_true(gw.ws.feed_virtual_client_bytes(slots[0], f2))
    var before_native = gw.bridged_to_native
    _ = gw.poll()
    assert_equal(gw.bridged_to_native, before_native + 1)

    # Bug 2: Closing a WS connection via WS_OP_CLOSE reclaims bridge_peers[slot] on next poll()
    var close_f = ws_encode_frame(WS_OP_CLOSE, List[UInt8](), True, True, UInt32(0x01020304))
    assert_true(gw.ws.feed_virtual_client_bytes(slots[9], close_f))
    _ = gw.poll()
    assert_false(gw.ws.conns[slots[9]].active)
    assert_false(gw.bridge_peers[slots[9]].active)
    _ = sim.now_ms()
    print("[PASS] test_web_bridge_gateway_all_five_fixes")


def test_coop_oplog_fixes_and_studio_bridge_theatre() raises:
    # 1. CoopOpLog: EDLT_OP_ENV_PATCH must not allocate bogus entity 0; meta_name & tweaks affect state_hash
    var log = CoopOpLog(UInt16(1), ACTOR_HUMAN)
    var h0 = log.state_hash()
    var env_bytes = List[UInt8]()
    for b in String("sunset_env_v2").as_bytes():
        env_bytes.append(b)
    var env_op = CoopOp(log.clock.tick_local(100), EDLT_OP_ENV_PATCH, ACTOR_HUMAN, 0, 0, 0, env_bytes^)
    assert_true(log.apply_op(env_op, 100))
    assert_equal(len(log.entities), 0)  # No bogus entity 0!
    assert_true(log.state_hash() != h0)

    var e_op = log.emit_spawn(110, Vec3(1.0, 2.0, 3.0))
    var h_before_meta = log.state_hash()
    var name_bytes = List[UInt8]()
    for b in String("HeroTower").as_bytes():
        name_bytes.append(b)
    var meta_op = CoopOp(log.clock.tick_local(120), EDLT_OP_PATCH_META, ACTOR_HUMAN, e_op.entity_id, 0, 0, name_bytes^)
    assert_true(log.apply_op(meta_op, 120))
    assert_true(log.state_hash() != h_before_meta)

    # 2. StudioCoopBridge: live Human + AI edit -> MTU batch sync -> selective Human undo keeps AI material edit!
    var world_a = World()
    var world_b = World()
    var ent_a = world_a.spawn()
    var ent_b = world_b.spawn()
    _ = world_a.insert[LocalTransform](ent_a, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    _ = world_b.insert[LocalTransform](ent_b, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    var init_mat = MaterialOverrideComponent()
    init_mat.base_color = Vec3(0.5, 0.5, 0.5)
    init_mat.roughness = Float32(0.5)
    _ = world_a.insert[MaterialOverrideComponent](ent_a, init_mat.copy())
    _ = world_b.insert[MaterialOverrideComponent](ent_b, init_mat.copy())

    var bridge_human = StudioCoopBridge(UInt16(1), ACTOR_HUMAN)
    var bridge_ai = StudioCoopBridge(UInt16(2), ACTOR_AI_AGENT)
    bridge_human.oplog.grant_peer_caps(UInt16(2), OP_CAP_ALL)
    bridge_ai.oplog.grant_peer_caps(UInt16(1), OP_CAP_ALL)
    var shared_cid = bridge_human.ensure_coop_id(ent_a)
    bridge_ai.bind_entity(ent_b, shared_cid)

    var undo_stack = List[EditorTransaction]()
    # Human moves entity to (5, 0, 0)
    _ = world_a.insert[LocalTransform](ent_a, LocalTransform(Vec3(5.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    var rec_tr = bridge_human.record_transform_edit(
        world_a, ent_a, Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0), 200, undo_stack
    )
    assert_true(rec_tr[0])

    # AI changes material color to gold
    var gold_mat = MaterialOverrideComponent()
    gold_mat.base_color = Vec3(0.95, 0.78, 0.22)
    gold_mat.roughness = Float32(0.2)
    gold_mat.metallic = Float32(0.9)
    gold_mat.enabled = True
    _ = world_b.insert[MaterialOverrideComponent](ent_b, gold_mat^)
    var ai_undo = List[EditorTransaction]()
    var rec_mat = bridge_ai.record_material_edit(world_b, ent_b, init_mat, 210, ai_undo)
    assert_true(rec_mat[0])

    # Exchange MTU batches between Human & AI
    var h_batches = bridge_human.drain_outbound_batches()
    var ai_batches = bridge_ai.drain_outbound_batches()
    assert_equal(len(h_batches), 1)
    assert_equal(len(ai_batches), 1)
    assert_equal(bridge_ai.ingest_remote_batch(world_b, h_batches[0], 220), 1)
    assert_equal(bridge_human.ingest_remote_batch(world_a, ai_batches[0], 220), 1)
    assert_equal(bridge_human.oplog.state_hash(), bridge_ai.oplog.state_hash())

    # Human presses Ctrl+Z (selective peer undo) -> reverts transform to (0,0,0) while preserving AI gold material!
    var undone = bridge_human.selective_undo_local(world_a, undo_stack, 250)
    assert_true(undone[0])
    var pos_after = world_a.get_ptr[LocalTransform](ent_a).value()[].translation
    assert_true(pos_after.x > Float32(-0.01) and pos_after.x < Float32(0.01))
    ref mat_after = world_a.get_ptr[MaterialOverrideComponent](ent_a).value()[]
    assert_true(mat_after.base_color.x > Float32(0.9))

    # 3. Remote peer presence -> AgentTheatre3D 3D frustums/cursors + HUD pills
    var remote_h = CoopPeerPresence(UInt16(2), ACTOR_HUMAN, Vec3(2.0, 3.0, 6.0), Vec3(0.0, 0.0, 0.0), 55.0, shared_cid, Vec3(1.0, 0.5, 0.0))
    var remote_ai = CoopPeerPresence(UInt16(3), ACTOR_AI_AGENT, Vec3(-3.0, 2.5, 5.0), Vec3(0.0, 0.0, 0.0), 55.0, shared_cid, Vec3(-1.0, 0.5, 0.0))
    bridge_human.upsert_remote_presence(remote_h)
    bridge_human.upsert_remote_presence(remote_ai)
    assert_equal(len(bridge_human.remote_peers), 2)

    var lines = DebugLineBatch()
    var segs = emit_coop_peer_3d_overlays(bridge_human.remote_peers, lines, Float32(1.0))
    assert_true(segs >= 18)  # At least 8 frustum + 1 ray per peer + brackets/rings
    var dl = UiDrawList()
    var prims = emit_coop_peer_hud_overlays(
        bridge_human.remote_peers, dl, Mat4(), Float32(0.0), Float32(0.0), Float32(1280.0), Float32(720.0), Float32(1.0)
    )
    assert_true(prims > 0)
    print("[PASS] test_coop_oplog_fixes_and_studio_bridge_theatre")


def test_net_plugin_global_transform_lag_comp_and_room_lifecycle() raises:
    var app = EngineApp(AppConfig(worker_threads=1))
    app.add_plugin(NetPlugin())
    app.resources.get_ptr_mut[NetConfigResource]().value()[].mode = NET_MODE_SERVER

    # Spawn a parented/socketed entity whose LocalTransform is (0,0,0) but GlobalTransform is (10, 2, -5)
    var e = app.world.spawn()
    _ = app.world.insert[NetworkIdentityComponent](e, NetworkIdentityComponent(net_id=7))
    var rc = ReplicationComponent()
    rc.record_lag_comp = True
    rc.hitbox_radius = Float32(0.75)
    _ = app.world.insert[ReplicationComponent](e, rc)
    _ = app.world.insert[LocalTransform](e, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    var gt = GlobalTransform()
    gt.translation = Vec3(10.0, 2.0, -5.0)
    _ = app.world.insert[GlobalTransform](e, gt^)

    # Step fixed update -> LagCompHistory MUST record GlobalTransform (10,2,-5), NOT LocalTransform (0,0,0)!
    app.step_one_frame(Float32(1.0 / 60.0))
    ref rep = app.resources.get_ptr[NetReplicationResource]().value()[]
    var hit_world = rep.lag_comp.raycast_at_tick(1, Vec3(10.0, 2.0, 0.0), Vec3(0.0, 0.0, -1.0), Float32(20.0))
    assert_true(hit_world.hit)
    assert_equal(hit_world.entity_id, 7)

    # Verify RoomSession lifecycle attaches and cleans up via NetTransportResource
    ref tr = app.resources.get_ptr_mut[NetTransportResource]().value()[]
    var attached = tr.attach_room_host(NetEndpoint.ipv4(127, 0, 0, 1, 17777), UInt64(0x1234))
    assert_true(attached[0])
    assert_equal(tr.active_room_code(), attached[1].to_string())
    app.step_one_frame(Float32(1.0 / 60.0))
    tr.close()
    assert_equal(tr.active_room_code().byte_length(), 0)
    print("[PASS] test_net_plugin_global_transform_lag_comp_and_room_lifecycle")


def main() raises:
    test_authentic_surface_shader_wgsl_glsl_caching()
    test_wasm_world_runtime_net_pose_sync()
    test_encrypted_room_session_and_snapshot_anchor_migration()
    test_web_bridge_gateway_all_five_fixes()
    test_coop_oplog_fixes_and_studio_bridge_theatre()
    test_net_plugin_global_transform_lag_comp_and_room_lifecycle()
    print("=== ALL BET W2-C WEB/NET/CO-OP TESTS PASSED ===")
