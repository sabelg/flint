"""Wave 1 Netcode & Crypto Security Hardening regression suite (`tests/test_flint_v5_net_security.mojo`).

Covers:
1. [P0] StatelessCookieAuth HMAC-SHA256 (zero Poly1305 one-time key reuse, cross-endpoint non-forgeability)
2. [P1] Fail-closed CSPRNG (`secure_random_bytes` / `fill_secure_random` / `x25519_generate_private`)
3. [P1] NetHub authenticated handshake (`expected_server_pub` pinning, server-pub-bound connect tokens,
        per-connection nonce-derived session keys across reconnects, bounded connect-token replay cache,
        unsolicited `CHAN_HANDSHAKE_COOKIE` rejection)
4. [P0] NetChannel unordered reassembly DoS defenses (frag_cnt <= 64, lazy storage, idle expiry, LRU eviction,
        total byte cap, no ACK on rejected unordered assembly), old-packet wire seq rejection (`age > 64`),
        independent `RELIABLE_UNORDERED` track (zero HoL blocking across >64 msgs), `_SENT_TRACK_SIZE >= 1024`
5. [P0] SnapshotClientReceiver `count > max_entities` & duplicate `eid` ghost-resurrection defense,
        32-bit `acked_input_seq` wraparound, 64-slot baseline ring
6. [P0] RollbackSession ChaCha20-Poly1305 AEAD, per-match CSPRNG secret, replay/tamper defense,
        `peer_next_needed` & `remote_sim_tick` bounds checks, and fixed `PhysicsRollbackAdapter` gravity (+9.81).
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true
from flint.core.lz4 import hash_list
from flint.core.math import Quat, Vec3
from flint.net.bitpack import BitWriter
from flint.net.channel import (
    CHAN_RELIABLE_UNORDERED,
    CHAN_UNRELIABLE_RAW,
    IPV6_SAFE_MTU_BYTES,
    MAX_INCOMING_RELIABLE_MESSAGES,
    MAX_UNORDERED_ASSEMBLIES,
    MAX_UNORDERED_FRAG_COUNT,
    NetChannel,
    PacketWireHeader,
    UNORDERED_ASSEMBLY_IDLE_MS,
    WIRE_HEADER_BYTES,
    WIRE_MAGIC_VER,
)
from flint.net.crypto import (
    AEAD_TAG_BYTES,
    AeadKey,
    StatelessCookieAuth,
    aead_seal,
    aead_seal_raw,
)
from flint.net.hub import NetHub
from flint.net.kex import (
    CONNECT_TOKEN_BYTES,
    fill_secure_random,
    is_all_zero,
    issue_connect_token,
    secure_random_bytes,
    verify_connect_token,
    x25519_generate_private,
    x25519_public_key,
)
from flint.net.replicator import (
    DIRTY_DESTROY,
    DIRTY_POS,
    SnapshotClientReceiver,
    SnapshotReplicator,
)
from flint.net.rollback import (
    DEFAULT_ROLLBACK_SESSION_TOKEN,
    PhysicsRollbackAdapter,
    PhysicsRollbackInput,
    RollbackSession,
    _RB_AEAD_HEADER_BYTES,
    _RB_AEAD_OVERHEAD_BYTES,
    _RB_WIRE_MAGIC,
)
from flint.net.socket_udp import DatagramView, NetEndpoint
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim


def _bytes_of(s: String) -> List[UInt8]:
    var out = List[UInt8]()
    var b = s.as_bytes()
    for i in range(len(b)):
        out.append(b[i])
    return out^


def _hex(s: String) -> List[UInt8]:
    var out = List[UInt8]()
    var b = s.as_bytes()
    var i = 0
    while i + 1 < len(b):
        var hi = Int(b[i])
        var lo = Int(b[i + 1])
        hi = hi - 48 if hi <= 57 else (hi - 87 if hi >= 97 else hi - 55)
        lo = lo - 48 if lo <= 57 else (lo - 87 if lo >= 97 else lo - 55)
        out.append(UInt8(hi * 16 + lo))
        i += 2
    return out^


def _eq_bytes(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _arr16_to_list(a: Array[UInt8, 16]) -> List[UInt8]:
    var out = List[UInt8](capacity=16)
    for i in range(16):
        out.append(a[i])
    return out^


def _put_u16_le(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


def _put_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


def _put_u64_le(mut buf: List[UInt8], v: UInt64):
    for s in range(8):
        buf.append(UInt8((v >> UInt64(s * 8)) & 0xFF))


def _keys_equal(a: AeadKey, b: AeadKey) -> Bool:
    return (
        a.w0 == b.w0
        and a.w1 == b.w1
        and a.w2 == b.w2
        and a.w3 == b.w3
        and a.w4 == b.w4
        and a.w5 == b.w5
        and a.w6 == b.w6
        and a.w7 == b.w7
    )


def _pump(
    mut sim: VirtualNetSim,
    mut srv: NetHub[VirtualEndpoint],
    mut cli: NetHub[VirtualEndpoint],
    frames: Int,
):
    for _ in range(frames):
        var now = sim.now_ms()
        cli.poll(now)
        srv.poll(now)
        sim.advance_ms(10.0)


# ---------------------------------------------------------------------------
# 1. StatelessCookieAuth HMAC-SHA256 (no Poly1305 OTK reuse)
# ---------------------------------------------------------------------------

def test_1_stateless_cookie_hmac() raises:
    var secret = AeadKey.from_u64x4(
        0x1122334455667788,
        0x99AABBCCDDEEFF00,
        0x0123456789ABCDEF,
        0xFEDCBA9876543210,
    )
    var auth = StatelessCookieAuth(secret, bucket_ms=10000.0)
    var ep_a = NetEndpoint.ipv4(10, 0, 0, 1, 5000)
    var ep_b = NetEndpoint.ipv4(10, 0, 0, 2, 5000)
    var ep_c = NetEndpoint.ipv4(10, 0, 0, 3, 5000)
    var ep_a_port2 = NetEndpoint.ipv4(10, 0, 0, 1, 5001)
    var ep_a_scope2 = NetEndpoint(ep_a.addr_hi, ep_a.addr_lo, ep_a.port, UInt32(7))

    # Same bucket (bucket 0) for all endpoints
    var ca = _arr16_to_list(auth.issue_cookie(ep_a, 5000.0))
    var cb = _arr16_to_list(auth.issue_cookie(ep_b, 5000.0))
    var cc = _arr16_to_list(auth.issue_cookie(ep_c, 5000.0))
    var cap2 = _arr16_to_list(auth.issue_cookie(ep_a_port2, 5000.0))
    var cas2 = _arr16_to_list(auth.issue_cookie(ep_a_scope2, 5000.0))

    assert_true(not _eq_bytes(ca, cb))
    assert_true(not _eq_bytes(ca, cc))
    assert_true(not _eq_bytes(cb, cc))
    assert_true(not _eq_bytes(ca, cap2))
    assert_true(not _eq_bytes(ca, cas2))

    # Each cookie verifies ONLY for its own endpoint
    assert_true(auth.verify_cookie(ep_a, Int(ca.unsafe_ptr()), 5000.0))
    assert_true(auth.verify_cookie(ep_b, Int(cb.unsafe_ptr()), 5000.0))
    assert_true(auth.verify_cookie(ep_c, Int(cc.unsafe_ptr()), 5000.0))
    assert_false(auth.verify_cookie(ep_c, Int(ca.unsafe_ptr()), 5000.0))
    assert_false(auth.verify_cookie(ep_c, Int(cb.unsafe_ptr()), 5000.0))
    assert_false(auth.verify_cookie(ep_a_port2, Int(ca.unsafe_ptr()), 5000.0))
    assert_false(auth.verify_cookie(ep_a_scope2, Int(ca.unsafe_ptr()), 5000.0))

    # Algebraic combination of ca and cb cannot forge ep_c's cookie
    var forged = List[UInt8](capacity=16)
    for i in range(16):
        forged.append(ca[i] ^ cb[i])
    assert_false(auth.verify_cookie(ep_c, Int(forged.unsafe_ptr()), 5000.0))
    _ = len(forged)

    # Grace window: bucket 0 cookie still valid in bucket 1 (15000ms), rejected in bucket 2 (25000ms)
    assert_true(auth.verify_cookie(ep_a, Int(ca.unsafe_ptr()), 15000.0))
    assert_false(auth.verify_cookie(ep_a, Int(ca.unsafe_ptr()), 25000.0))
    _ = len(ca)
    _ = len(cb)
    _ = len(cc)
    _ = len(cap2)
    _ = len(cas2)

    # Nonce-bound cookies reject altered nonce
    var n1 = _bytes_of("0123456789ABCDEF")
    var n2 = _bytes_of("0123456789ABCDEE")
    var cn = _arr16_to_list(auth.issue_cookie_with_nonce(ep_a, 5000.0, n1))
    assert_true(auth.verify_cookie_with_nonce(ep_a, Int(cn.unsafe_ptr()), 5000.0, n1))
    assert_false(auth.verify_cookie_with_nonce(ep_a, Int(cn.unsafe_ptr()), 5000.0, n2))
    _ = len(cn)
    print("[PASS] 1. StatelessCookieAuth HMAC-SHA256 non-forgeability & nonce binding")


# ---------------------------------------------------------------------------
# 2. Fail-closed CSPRNG
# ---------------------------------------------------------------------------

def test_2_csprng_fail_closed() raises:
    var r1 = secure_random_bytes(32)
    var r2 = secure_random_bytes(32)
    assert_equal(len(r1), 32)
    assert_equal(len(r2), 32)
    assert_false(is_all_zero(r1))
    assert_false(is_all_zero(r2))
    assert_false(_eq_bytes(r1, r2))

    var empty = secure_random_bytes(0)
    assert_equal(len(empty), 0)

    var neg_failed = False
    try:
        _ = secure_random_bytes(-1)
    except:
        neg_failed = True
    assert_true(neg_failed, "negative count must fail closed with error")

    var buf = List[UInt8](length=8, fill=UInt8(0xAA))
    assert_false(fill_secure_random(buf, -4))
    assert_equal(len(buf), 0)

    var priv1 = x25519_generate_private()
    var priv2 = x25519_generate_private()
    assert_equal(len(priv1), 32)
    assert_false(_eq_bytes(priv1, priv2))
    assert_false(is_all_zero(x25519_public_key(priv1)))
    print("[PASS] 2. Fail-closed getrandom(2) CSPRNG & X25519 keygen")


# ---------------------------------------------------------------------------
# 3. NetHub handshake hardening
# ---------------------------------------------------------------------------

def test_3_hub_handshake_security() raises:
    var sim = VirtualNetSim(seed=0x5EC001, one_way_latency_ms=10.0, jitter_ms=0.0, loss_rate=0.0)
    var srv = NetHub[VirtualEndpoint](sim.create_ipv4_peer(0, 9600), True)
    var cli = NetHub[VirtualEndpoint](sim.create_ipv4_peer(1, 9600), False)
    var mitm_ep = sim.create_ipv4_peer(2, 9600)
    var cli2 = NetHub[VirtualEndpoint](sim.create_ipv4_peer(3, 9600), False)
    var bystander = NetHub[VirtualEndpoint](sim.create_ipv4_peer(4, 9600), False)
    var srv_ep = srv.local_endpoint()

    var srv_priv = _hex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
    var srv_pub = x25519_public_key(srv_priv)
    var wrong_pub = x25519_public_key(
        _hex("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d")
    )
    var cli_priv = _hex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
    var token_key = _bytes_of("matchmaker-v5-secret")

    assert_true(srv.enable_secure_handshake(AeadKey.from_u64x4(10, 20, 30, 40), srv_priv))
    srv.require_connect_tokens(token_key, 0x464C, bind_server_pub=True)

    # (a) Unsolicited CHAN_HANDSHAKE_COOKIE to bystander (no pending handshake) MUST be ignored
    var unsol = List[UInt8]()
    var unsol_hdr = PacketWireHeader(WIRE_MAGIC_VER, UInt8(6), 0, 0, 0)  # CHAN_HANDSHAKE_COOKIE
    unsol_hdr.write_into(unsol)
    for i in range(16):
        unsol.append(UInt8(i + 1))
    assert_true(mitm_ep.send_raw(bystander.local_endpoint(), Int(unsol.unsafe_ptr()), len(unsol)))
    _ = len(unsol)
    sim.advance_ms(20.0)
    var ign_before = bystander.datagrams_ignored
    bystander.poll(sim.now_ms())
    assert_equal(bystander.datagrams_ignored, ign_before + 1)
    sim.advance_ms(20.0)
    var echo_views = List[DatagramView](capacity=8)
    assert_equal(mitm_ep.recv_batch(echo_views), 0, "unsolicited cookie must NOT elicit echo reflection")

    # (b) Pinning expected_server_pub rejects MITM / wrong server public key
    var tok_wrong_pin = issue_connect_token(token_key, 0x464C, 11, 60000, 0, 1001, srv_pub)
    assert_true(cli.begin_secure_connect(srv_ep, cli_priv, tok_wrong_pin, wrong_pub))
    _pump(sim, srv, cli, 8)
    assert_false(cli.kx_established, "mismatched expected_server_pub must fail handshake")
    assert_true(cli.kx_rejected >= 1)
    assert_equal(srv.open_count(), 0)

    # (c) Server rejects connect token bound to a different server pubkey
    var tok_wrong_srv = issue_connect_token(token_key, 0x464C, 12, 60000, 0, 1002, wrong_pub)
    assert_true(cli.begin_secure_connect(srv_ep, cli_priv, tok_wrong_srv, srv_pub))
    _pump(sim, srv, cli, 8)
    assert_equal(srv.open_count(), 0)
    assert_true(srv.tokens_rejected >= 1)

    # (d) Valid pinned server_pub + server-bound connect token succeeds
    var tok_good = issue_connect_token(token_key, 0x464C, 777, 5000, 0, 0xAABBCCDD, srv_pub)
    assert_true(cli.begin_secure_connect(srv_ep, cli_priv, tok_good, srv_pub))
    _pump(sim, srv, cli, 10)
    assert_true(cli.kx_established)
    assert_equal(srv.open_count(), 1)
    var cid1 = cli.kx_cid
    var tx_key_1 = cli.chans[cid1].aead_key
    var rx_key_1 = cli.chans[cid1].aead_rx_key

    # (e) Replaying the exact same connect token (same nonce 0xAABBCCDD) BEFORE expiry is rejected!
    srv.drop(0)
    cli.drop(cid1)
    assert_equal(srv.open_count(), 0)
    var tok_rej_before = srv.tokens_rejected
    assert_true(cli2.begin_secure_connect(srv_ep, cli_priv, tok_good, srv_pub))
    _pump(sim, srv, cli2, 10)
    assert_equal(srv.open_count(), 0, "replayed connect token nonce must be rejected")
    assert_true(srv.tokens_rejected > tok_rej_before)

    # (f) Reconnection with SAME static client & server X25519 keys + fresh token derives FRESH session keys!
    var tok_reconn = issue_connect_token(token_key, 0x464C, 777, 20000, 0, 0xAABBCCEE, srv_pub)
    assert_true(cli.begin_secure_connect(srv_ep, cli_priv, tok_reconn, srv_pub))
    _pump(sim, srv, cli, 10)
    assert_true(cli.kx_established)
    assert_equal(srv.open_count(), 1)
    var cid2 = cli.kx_cid
    var tx_key_2 = cli.chans[cid2].aead_key
    var rx_key_2 = cli.chans[cid2].aead_rx_key
    assert_false(_keys_equal(tx_key_1, tx_key_2), "reconnection must derive fresh tx key")
    assert_false(_keys_equal(rx_key_1, rx_key_2), "reconnection must derive fresh rx key")
    # Traffic flows cleanly after reconnect
    assert_true(cli.send_reliable(cid2, _bytes_of("reconnected!")))
    var got_reconn = False
    for _ in range(15):
        _pump(sim, srv, cli, 1)
        var pop = srv.pop_reliable(0)
        if pop[0]:
            got_reconn = _eq_bytes(pop[1], _bytes_of("reconnected!"))
            break
    assert_true(got_reconn)

    # (g) Expired replay cache entries are pruned automatically
    sim.advance_ms(6000.0)  # past tok_good expire_ms=5000
    srv.drop(0)
    cli.drop(cid2)
    var tok_after_prune = issue_connect_token(token_key, 0x464C, 778, 30000, 0, 0xAABBCCFF, srv_pub)
    assert_true(cli.begin_secure_connect(srv_ep, cli_priv, tok_after_prune, srv_pub))
    _pump(sim, srv, cli, 10)
    assert_equal(srv.open_count(), 1)
    # tok_good (expire 5000) was pruned; only tok_reconn (20000) and tok_after_prune (30000) remain
    assert_equal(len(srv._token_replay_cache), 2)
    print("[PASS] 3. NetHub server_pub pinning, token binding, nonce-derived reconnect keys, replay cache & unsolicited cookie drop")


# ---------------------------------------------------------------------------
# 4. NetChannel DoS, old-packet replay, independent unordered track & window
# ---------------------------------------------------------------------------

def _craft_unord_frag_pkt(
    wire_seq: UInt16,
    useq: UInt16,
    msg_id: UInt16,
    frag_idx: UInt16,
    frag_cnt: UInt16,
    plen: Int,
    fill_byte: UInt8 = 0x5A,
) -> List[UInt8]:
    var pkt = List[UInt8](capacity=WIRE_HEADER_BYTES + 20 + plen)
    var hdr = PacketWireHeader(WIRE_MAGIC_VER, CHAN_RELIABLE_UNORDERED, wire_seq, 0, 0)
    hdr.write_into(pkt)
    _put_u16_le(pkt, UInt16(0))  # cum_uack
    _put_u64_le(pkt, UInt64(0))  # usack_bits
    _put_u16_le(pkt, useq)
    _put_u16_le(pkt, msg_id)
    _put_u16_le(pkt, frag_idx)
    _put_u16_le(pkt, frag_cnt)
    _put_u16_le(pkt, UInt16(plen))
    for _ in range(plen):
        pkt.append(fill_byte)
    return pkt^


def test_4_channel_security_and_unordered_track() raises:
    var peer = NetEndpoint.ipv4_loopback(9610)
    var ch = NetChannel(peer, IPV6_SAFE_MTU_BYTES)
    assert_true(len(ch.sent_records) >= 1024, "_SENT_TRACK_SIZE must be >= 1024")

    # (a) _record_remote_wire_seq rejects age > 64 old-packet replay
    for s in range(71):
        var raw_pkt = List[UInt8]()
        var hdr = PacketWireHeader(WIRE_MAGIC_VER, CHAN_UNRELIABLE_RAW, UInt16(s), 0, 0)
        hdr.write_into(raw_pkt)
        raw_pkt.append(UInt8(s & 0xFF))
        var v = DatagramView(peer, Int(raw_pkt.unsafe_ptr()), len(raw_pkt))
        assert_true(ch.ingest_datagram(v, Float64(s)))
        _ = len(raw_pkt)
    # Drain the 71 delivered messages
    for _ in range(71):
        assert_true(ch.pop_unreliable_raw_message()[0])
    assert_false(ch.pop_unreliable_raw_message()[0])

    # Replay wire_seq = 0 (age = 70 > 64) -> MUST be rejected (not delivered!)
    var dup_before = ch.duplicate_packets_ignored
    var old_pkt = List[UInt8]()
    var old_hdr = PacketWireHeader(WIRE_MAGIC_VER, CHAN_UNRELIABLE_RAW, UInt16(0), 0, 0)
    old_hdr.write_into(old_pkt)
    old_pkt.append(UInt8(0xEE))
    var old_v = DatagramView(peer, Int(old_pkt.unsafe_ptr()), len(old_pkt))
    assert_true(ch.ingest_datagram(old_v, 100.0))
    _ = len(old_pkt)
    assert_false(ch.pop_unreliable_raw_message()[0], "age > 64 replayed packet must be dropped")
    assert_equal(ch.duplicate_packets_ignored, dup_before + 1)

    # (b) Unordered frag_cnt > MAX_UNORDERED_FRAG_COUNT (64) rejected without marking received/ACKed
    var ch2 = NetChannel(peer, IPV6_SAFE_MTU_BYTES)
    var bad_u = _craft_unord_frag_pkt(1, 0, 1, 0, UInt16(MAX_UNORDERED_FRAG_COUNT + 1), 16)
    var bad_uv = DatagramView(peer, Int(bad_u.unsafe_ptr()), len(bad_u))
    assert_false(ch2.ingest_datagram(bad_uv, 10.0), "unordered frag_cnt > 64 must be rejected")
    _ = len(bad_u)
    assert_equal(len(ch2.unordered_assemblies), 0)
    assert_false(ch2.in_unord_received[0], "rejected unordered frag must NOT be marked received")
    assert_false(ch2.needs_ack_flush, "rejected unordered frag must NOT schedule ACK")
    assert_false(ch2.has_remote_wire_seq, "rejected unordered frag must NOT ACK wire seq")

    # (c) Lazy allocation, LRU eviction across >16 concurrent partial assemblies, and idle expiry
    for m in range(MAX_UNORDERED_ASSEMBLIES):
        var p = _craft_unord_frag_pkt(UInt16(m + 1), UInt16(m), UInt16(m + 1), 0, 10, 100)
        var pv = DatagramView(peer, Int(p.unsafe_ptr()), len(p))
        assert_true(ch2.ingest_datagram(pv, Float64(m * 10)))
        _ = len(p)
    assert_equal(len(ch2.unordered_assemblies), MAX_UNORDERED_ASSEMBLIES)
    assert_equal(ch2.unordered_assembly_bytes, MAX_UNORDERED_ASSEMBLIES * 100)
    # Lazy storage: only 1 fragment stored per slot even though frag_cnt == 10!
    assert_equal(len(ch2.unordered_assemblies[0].frag_data), 1)
    assert_equal(Int(ch2.unordered_assemblies[0].msg_id), 1)

    # 17th partial unordered message triggers LRU eviction of oldest slot (msg_id=1 at t=0)
    var p17 = _craft_unord_frag_pkt(UInt16(100), UInt16(16), UInt16(99), 0, 10, 100)
    var pv17 = DatagramView(peer, Int(p17.unsafe_ptr()), len(p17))
    assert_true(ch2.ingest_datagram(pv17, 200.0))
    _ = len(p17)
    assert_equal(len(ch2.unordered_assemblies), MAX_UNORDERED_ASSEMBLIES)
    assert_equal(ch2.unordered_assembly_bytes, MAX_UNORDERED_ASSEMBLIES * 100)
    assert_equal(Int(ch2.unordered_assemblies[0].msg_id), 99)

    # Idle expiry frees all stale slots
    ch2._expire_unordered_assemblies(200.0 + UNORDERED_ASSEMBLY_IDLE_MS + 10.0)
    assert_equal(ch2.unordered_assembly_bytes, 0)
    for i in range(len(ch2.unordered_assemblies)):
        assert_false(ch2.unordered_assemblies[i].active)

    # (d) Full incoming_reliable_unordered queue rejects & does NOT mark in_unord_received / ACK
    var ch3 = NetChannel(peer, IPV6_SAFE_MTU_BYTES)
    for i in range(MAX_INCOMING_RELIABLE_MESSAGES):
        var p = _craft_unord_frag_pkt(UInt16(i + 1), UInt16(i), UInt16(i), 0, 1, 8)
        var pv = DatagramView(peer, Int(p.unsafe_ptr()), len(p))
        assert_true(ch3.ingest_datagram(pv, Float64(i)))
        _ = len(p)
    ch3.needs_ack_flush = False
    var over_seq = UInt16(MAX_INCOMING_RELIABLE_MESSAGES)
    var p_over = _craft_unord_frag_pkt(UInt16(500), over_seq, UInt16(500), 0, 1, 8)
    var pv_over = DatagramView(peer, Int(p_over.unsafe_ptr()), len(p_over))
    assert_false(ch3.ingest_datagram(pv_over, 500.0), "queue-full unordered packet must be rejected")
    _ = len(p_over)
    assert_equal(Int(ch3.next_expected_unord_seq), Int(over_seq))
    assert_false(ch3.in_unord_received[Int(over_seq) & 127], "rejected unordered frag must NOT be marked received")
    assert_false(ch3.needs_ack_flush)
    assert_true(ch3.remote_wire_seq != UInt16(500))

    # (e) Independent RELIABLE_UNORDERED track: 80 unordered msgs deliver & ACK while ordered rel_seq=0 is stalled!
    var sim = VirtualNetSim(seed=0x401B10C, one_way_latency_ms=5.0, jitter_ms=0.0, loss_rate=0.0)
    var ep0 = sim.create_ipv4_peer(0, 9620)
    var ep1 = sim.create_ipv4_peer(1, 9620)
    var cha = NetChannel(ep1.local_endpoint(), IPV6_SAFE_MTU_BYTES)
    var chb = NetChannel(ep0.local_endpoint(), IPV6_SAFE_MTU_BYTES)
    # Prevent ordered retx during this test so ordered rel_seq=0 stays permanently stalled
    assert_true(cha.send_reliable(_bytes_of("stalled-ordered-head")))
    sim.drop_next_outbound_packets(0, 1)  # drop ordered rel_seq = 0
    cha.poll(ep0, sim.now_ms())
    cha.out_frags[0].last_sent_ms = 1.0e9  # suppress ordered retx while testing unordered track
    sim.advance_ms(10.0)
    chb.poll(ep1, sim.now_ms())
    assert_equal(Int(cha.oldest_unacked_rel_seq), 0)
    assert_equal(Int(chb.next_expected_rel_seq), 0)

    # Now send 80 unordered messages (> 64-slot window!) while ordered remains completely stalled
    var delivered_unord = 0
    for i in range(80):
        var m = List[UInt8](length=16, fill=UInt8(i & 0xFF))
        assert_true(cha.send_reliable_unordered(m))
        cha.poll(ep0, sim.now_ms())
        sim.advance_ms(6.0)
        chb.poll(ep1, sim.now_ms())
        sim.advance_ms(6.0)
        cha.poll(ep0, sim.now_ms())
        while True:
            var pop = chb.pop_reliable_unordered_message()
            if not pop[0]:
                break
            delivered_unord += 1
    assert_equal(delivered_unord, 80, "all 80 unordered msgs must deliver despite stalled ordered head")
    assert_equal(Int(cha.oldest_unacked_unord_seq), 80, "all 80 unordered msgs must be ACKed")
    assert_equal(Int(cha.oldest_unacked_rel_seq), 0, "ordered head is still stalled at 0")

    # (f) Multi-fragment unordered message (4.5 KiB) reassembles cleanly
    var big_u = List[UInt8](capacity=4600)
    for i in range(4600):
        big_u.append(UInt8((i * 13 + 7) & 0xFF))
    assert_true(cha.send_reliable_unordered(big_u))
    var got_big = False
    for _ in range(20):
        cha.poll(ep0, sim.now_ms())
        sim.advance_ms(6.0)
        chb.poll(ep1, sim.now_ms())
        var pop = chb.pop_reliable_unordered_message()
        if pop[0]:
            assert_equal(hash_list(pop[1]), hash_list(big_u))
            got_big = True
            break
    assert_true(got_big, "multi-fragment unordered message must reassemble cleanly")
    assert_true(sim.now_ms() >= 0.0)
    print("[PASS] 4. NetChannel age>64 drop, unordered DoS caps/LRU/expiry/no-ACK, independent track & SACK window")


# ---------------------------------------------------------------------------
# 5. SnapshotClientReceiver ghost resurrection, count cap, u32 wraparound, 64-slot ring
# ---------------------------------------------------------------------------

def test_5_replicator_hardening() raises:
    var rep = SnapshotReplicator(
        max_entities=16,
        max_clients=1,
        max_packet_bytes=1000,
        interest_radius=200.0,
        world_bounds=256.0,
    )
    var cli = SnapshotClientReceiver(16, 256.0)
    rep.set_client_view(0, Vec3(0.0, 0.0, 0.0), 200.0)
    rep.set_entity(3, Vec3(5.0, 1.0, 2.0), Quat.identity(), Vec3(), UInt32(9))
    rep.prepare_tick()
    var p0 = rep.build_client_packet(0)
    var r0 = cli.apply_packet(p0[1])
    assert_true(r0[0])
    rep.notify_client_ack(0, r0[1])
    assert_true(cli.entities[3].active)

    # (a) count > max_entities rejected
    var w_over = BitWriter(64)
    w_over.write_u16(0x5235)  # _REPL_MAGIC
    w_over.write_u16(UInt16(1))
    w_over.write_u16(UInt16(0))
    w_over.write_u16(UInt16(17))  # > max_entities (16)
    w_over.write_u32(UInt32(0))
    w_over.write_bool(True)
    w_over.write_bool(False)
    w_over.write_bool(False)
    assert_false(cli.apply_packet(w_over.finish())[0], "count > max_entities must be rejected")

    # (b) Duplicate eid in same packet (update + destroy ghost resurrection) rejected!
    var w_dup = BitWriter(128)
    w_dup.write_u16(0x5235)
    w_dup.write_u16(UInt16(2))
    w_dup.write_u16(UInt16(0))
    w_dup.write_u16(UInt16(2))  # count = 2
    w_dup.write_u32(UInt32(0))
    w_dup.write_bool(True)  # has_base
    w_dup.write_bool(False)
    w_dup.write_bool(False)
    # Entry 1: update eid 3 (DIRTY_POS with small delta)
    w_dup.write_int_bounded(3, 0, 15)
    w_dup.write_bits(UInt64(DIRTY_POS), 4)
    w_dup.write_bool(True)
    w_dup.write_int_bounded(1, -127, 127)
    w_dup.write_int_bounded(0, -127, 127)
    w_dup.write_int_bounded(0, -127, 127)
    # Entry 2: destroy SAME eid 3 -> would previously resurrect zeroed ghost!
    w_dup.write_int_bounded(3, 0, 15)
    w_dup.write_bits(UInt64(DIRTY_DESTROY), 4)
    assert_false(cli.apply_packet(w_dup.finish())[0], "duplicate eid within one packet must be rejected")
    assert_equal(Int(cli.last_decoded_seq), 0)
    assert_true(cli.entities[3].active)
    assert_equal(Int(cli.entities[3].state_flags), 9)

    # (c) Wraparound-safe 32-bit acked_input_seq (0xFFFFFFFE -> 0xFFFFFFFF -> 0 -> 1)
    rep.set_client_acked_input_seq(0, 0xFFFFFFFE)
    assert_equal(Int(rep.clients[0].last_acked_input_seq), 0xFFFFFFFE)
    rep.prepare_tick()
    var pw1 = rep.build_client_packet(0)
    assert_true(cli.apply_packet(pw1[1])[0])
    assert_equal(cli.last_acked_input_seq, 0xFFFFFFFE)

    rep.set_client_acked_input_seq(0, 0xFFFFFFFF)
    assert_equal(Int(rep.clients[0].last_acked_input_seq), 0xFFFFFFFF)
    rep.set_client_acked_input_seq(0, 0)
    assert_equal(Int(rep.clients[0].last_acked_input_seq), 0)
    rep.set_client_acked_input_seq(0, 1)
    assert_equal(Int(rep.clients[0].last_acked_input_seq), 1)
    # Stale pre-wrap seq must NOT regress
    rep.set_client_acked_input_seq(0, 0xFFFFFFFE)
    assert_equal(Int(rep.clients[0].last_acked_input_seq), 1)

    rep.prepare_tick()
    var pw2 = rep.build_client_packet(0)
    assert_true(cli.apply_packet(pw2[1])[0])
    assert_equal(cli.last_acked_input_seq, 1)

    # (d) 64-slot baseline ring preserves ACKed baseline 0 across >32 unacked packets (50 unacked!)
    assert_equal(len(rep.clients[0].baselines), 64)
    assert_equal(len(cli.baselines), 64)
    var rep64 = SnapshotReplicator(max_entities=8, max_clients=1, max_packet_bytes=1000, interest_radius=200.0, world_bounds=256.0)
    var cli64 = SnapshotClientReceiver(8, 256.0)
    rep64.set_client_view(0, Vec3(0.0, 0.0, 0.0), 200.0)
    rep64.set_entity(1, Vec3(10.0, 0.0, 0.0), Quat.identity(), Vec3(), UInt32(42))
    rep64.prepare_tick()
    var base0 = rep64.build_client_packet(0)
    assert_true(cli64.apply_packet(base0[1])[0])
    rep64.notify_client_ack(0, base0[0])
    # Build 50 unacked packets (would overwrite slot 0 in a 32-slot ring, safe in 64-slot ring!)
    for step in range(50):
        rep64.set_entity(2, Vec3(Float32(step), 0.0, 0.0), Quat.identity(), Vec3(), UInt32(step))
        rep64.prepare_tick()
        _ = rep64.build_client_packet(0)
    # Next packet (seq 51) still delta-compresses against base 0 and preserves stationary entity 1
    rep64.set_entity(2, Vec3(51.0, 0.0, 0.0), Quat.identity(), Vec3(), UInt32(51))
    rep64.prepare_tick()
    var p51 = rep64.build_client_packet(0)
    assert_equal(Int(p51[0]), 51)
    assert_true(cli64.apply_packet(p51[1])[0], "delta against 51-tick-old baseline must succeed in 64-slot ring")
    assert_true(cli64.entities[1].active and cli64.entities[1].state_flags == 42)
    assert_true(cli64.entities[2].active and cli64.entities[2].state_flags == 51)
    print("[PASS] 5. Replicator count cap, duplicate-eid ghost defense, 32-bit wraparound & 64-slot baseline ring")


# ---------------------------------------------------------------------------
# 6. RollbackSession AEAD, per-match secret, tick bounds & arena gravity
# ---------------------------------------------------------------------------

def _seal_rb_packet(
    key: AeadKey,
    token: UInt64,
    sender_id: Int,
    nonce: UInt64,
    pkt_seq: UInt16,
    remote_sim_tick: Int,
    first_t: Int,
    peer_next_needed: Int,
    inp: PhysicsRollbackInput,
) -> List[UInt8]:
    var pt = BitWriter(128)
    pt.write_u16(pkt_seq)
    pt.write_u16(UInt16(0))
    pt.write_u32(UInt32(remote_sim_tick))
    pt.write_u32(UInt32(first_t))
    pt.write_u32(UInt32(peer_next_needed))
    pt.write_u8(UInt8(1))
    pt.write_bool(False)
    pt.write_bool(False)
    inp.encode_bits(pt)
    var pt_bytes = pt.finish()

    var pkt = List[UInt8](capacity=_RB_AEAD_OVERHEAD_BYTES + len(pt_bytes))
    _put_u32_le(pkt, _RB_WIRE_MAGIC)
    _put_u64_le(pkt, token)
    pkt.append(UInt8(sender_id & 0xFF))
    _put_u64_le(pkt, nonce)
    var n1 = UInt32(nonce & 0xFFFFFFFF)
    var n2 = UInt32(nonce >> 32)
    aead_seal_raw(
        key,
        UInt32(0),
        n1,
        n2,
        Int(pkt.unsafe_ptr()),
        _RB_AEAD_HEADER_BYTES,
        Int(pt_bytes.unsafe_ptr()),
        len(pt_bytes),
        pkt,
    )
    _ = len(pt_bytes)
    return pkt^


def test_aead_block_boundaries() raises:
    # Independent ChaCha20Poly1305 known answers (Python cryptography).
    # Key, AAD and plaintext all start at byte 0 and increment by one.
    var key = AeadKey.from_u64x4(
        0x0706050403020100, 0x0F0E0D0C0B0A0908, 0x1716151413121110, 0x1F1E1D1C1B1A1918,
    )
    var cases: List[Tuple[Int, Int, String]] = [
        (0, 0, "dae3df77302210dfc7e276eb46e9e5d1"),
        (21, 73, "b20c1cc17f2d664193954b0beee8097a"),
        (16, 64, "dafc231f94a414d17fb9ff23790c237d"),
        (1, 15, "a133085361acbefad8b1b984f919e181"),
    ]
    for i in range(len(cases)):
        var aad = List[UInt8]()
        var plaintext = List[UInt8]()
        for j in range(cases[i][0]):
            aad.append(UInt8(j))
        for j in range(cases[i][1]):
            plaintext.append(UInt8(j))
        var sealed = List[UInt8]()
        aead_seal(key, UInt64(42 + i), aad, plaintext, sealed)
        var tag = _hex(cases[i][2])
        assert_equal(len(sealed), len(plaintext) + AEAD_TAG_BYTES)
        for j in range(AEAD_TAG_BYTES):
            assert_equal(sealed[len(plaintext) + j], tag[j])


def test_6_rollback_aead_bounds_and_gravity() raises:
    var sim = VirtualNetSim(seed=0xAEAD55, one_way_latency_ms=5.0, jitter_ms=0.0, loss_rate=0.0)
    var ep0 = sim.create_ipv4_peer(0, 9630)
    var ep1 = sim.create_ipv4_peer(1, 9630)
    var addrs = List[NetEndpoint]()
    addrs.append(ep0.local_endpoint())
    addrs.append(ep1.local_endpoint())

    # (a) session_token=0 with no secret generates random CSPRNG credentials (NEVER hardcoded FLNT_RB5!)
    var s_rand_a = RollbackSession[PhysicsRollbackInput](0, addrs, session_token=0)
    var s_rand_b = RollbackSession[PhysicsRollbackInput](0, addrs, session_token=0)
    assert_true(s_rand_a.session_token != UInt64(0))
    assert_true(s_rand_a.session_token != DEFAULT_ROLLBACK_SESSION_TOKEN)
    assert_true(s_rand_a.session_token != s_rand_b.session_token)

    # (b) Per-match secret derives matching session_token & per-direction AEAD keys
    var match_secret = RollbackSession[PhysicsRollbackInput].generate_session_secret()
    var pw0 = PhysicsRollbackAdapter.create_arena(num_peers=2)
    var pw1 = PhysicsRollbackAdapter.create_arena(num_peers=2)
    var s0 = RollbackSession[PhysicsRollbackInput](
        0, addrs, input_delay_ticks=2, max_rollback_ticks=8, session_token=0, session_secret=match_secret
    )
    var s1 = RollbackSession[PhysicsRollbackInput](
        1, addrs, input_delay_ticks=2, max_rollback_ticks=8, session_token=0, session_secret=match_secret
    )
    assert_equal(s0.session_token, s1.session_token)
    assert_true(s0.session_token != DEFAULT_ROLLBACK_SESSION_TOKEN)
    assert_true(_keys_equal(s0.peer_tx_keys[1], s1.peer_rx_keys[0]))
    assert_true(_keys_equal(s1.peer_tx_keys[0], s0.peer_rx_keys[1]))
    assert_false(_keys_equal(s0.peer_tx_keys[1], s0.peer_rx_keys[1]), "directional keys must differ")
    s0.bind_world(pw0)
    s1.bind_world(pw1)

    # Capture a real AEAD packet from peer 1 -> peer 0
    _ = s1.step_frame(PhysicsRollbackInput(1.0, 0.0, 0.0, 0.0, 0), pw1, ep1, sim.now_ms())
    sim.advance_ms(10.0)
    var views = List[DatagramView](capacity=8)
    assert_equal(ep0.recv_batch(views), 1)
    var captured = views[0].to_bytes()
    assert_true(ep0.local_endpoint().port > 0)
    assert_true(len(captured) >= _RB_AEAD_OVERHEAD_BYTES + 17)

    # Tamper 1 bit of ciphertext -> AEAD authentication failure
    var bad_ct = captured.copy()
    bad_ct[len(bad_ct) - AEAD_TAG_BYTES - 1] ^= UInt8(0x01)
    assert_true(ep1.send_raw(ep0.local_endpoint(), Int(bad_ct.unsafe_ptr()), len(bad_ct)))
    _ = len(bad_ct)
    sim.advance_ms(10.0)
    s0.poll_network(pw0, ep0, sim.now_ms())
    assert_equal(s0.crypto_auth_failures, 1)
    assert_equal(s0.packets_received, 0)

    # Deliver original valid packet -> succeeds
    assert_true(ep1.send_raw(ep0.local_endpoint(), Int(captured.unsafe_ptr()), len(captured)))
    sim.advance_ms(10.0)
    s0.poll_network(pw0, ep0, sim.now_ms())
    assert_equal(s0.packets_received, 1)

    # Replay exact same valid packet -> ReplayWindow64 drops it!
    assert_true(ep1.send_raw(ep0.local_endpoint(), Int(captured.unsafe_ptr()), len(captured)))
    _ = len(captured)
    sim.advance_ms(10.0)
    s0.poll_network(pw0, ep0, sim.now_ms())
    assert_equal(s0.crypto_replay_drops, 1)
    assert_equal(s0.packets_received, 1)

    # (c) Bounds checks on peer_next_needed and remote_sim_tick even with valid AEAD key!
    var drops_before = s0.spoofed_packets_dropped
    var acked_before = s0.peer_acked_local_tick[1]
    var rtick_before = s0.peer_remote_tick[1]
    var bad_next = _seal_rb_packet(
        s0.peer_rx_keys[1],
        s0.session_token,
        1,
        UInt64(100),
        UInt16(10),
        s0.current_tick,
        0,
        s0.local_scheduled_tick + 50,  # out of bounds!
        PhysicsRollbackInput(),
    )
    assert_true(ep1.send_raw(ep0.local_endpoint(), Int(bad_next.unsafe_ptr()), len(bad_next)))
    _ = len(bad_next)
    var bad_drift = _seal_rb_packet(
        s0.peer_rx_keys[1],
        s0.session_token,
        1,
        UInt64(101),
        UInt16(11),
        s0.current_tick + 300,  # > current_tick + 256!
        0,
        s0.local_scheduled_tick + 1,
        PhysicsRollbackInput(),
    )
    assert_true(ep1.send_raw(ep0.local_endpoint(), Int(bad_drift.unsafe_ptr()), len(bad_drift)))
    _ = len(bad_drift)
    sim.advance_ms(10.0)
    s0.poll_network(pw0, ep0, sim.now_ms())
    assert_true(sim.now_ms() >= 0.0)  # keep sim alive across poll_network
    assert_equal(s0.spoofed_packets_dropped, drops_before + 2)
    assert_equal(s0.peer_acked_local_tick[1], acked_before)
    assert_equal(s0.peer_remote_tick[1], rtick_before)

    # (d) PhysicsRollbackAdapter.create_arena gravity (+9.81 pulls bodies downward onto floor!)
    var arena = PhysicsRollbackAdapter.create_arena(num_peers=2)
    assert_true(arena.world.gravity > Float32(9.80) and arena.world.gravity < Float32(9.82))
    var neutral = List[PhysicsRollbackInput](length=2, fill=PhysicsRollbackInput())
    for t in range(60):
        arena.step_rollback_tick(Int(neutral.unsafe_ptr()), 2, t)
    _ = len(neutral)
    var p0_slot = arena.world.find_slot_by_id(arena.player_body_ids[0])
    assert_true(p0_slot >= 0)
    var p0_y = arena.world.bodies[p0_slot].pos.y
    # Player sphere (r=0.75) started at y=1.0 over floor y=0.0 -> must fall downward to ~0.75, NEVER rise!
    assert_true(
        p0_y < Float32(0.85) and p0_y > Float32(0.65),
        "arena gravity must pull player sphere down onto floor (got y=" + String(p0_y) + ")",
    )
    print("[PASS] 6. RollbackSession AEAD, per-match secret, tick bounds & arena gravity (+9.81)")


def main() raises:
    test_1_stateless_cookie_hmac()
    test_2_csprng_fail_closed()
    test_3_hub_handshake_security()
    test_4_channel_security_and_unordered_track()
    test_5_replicator_hardening()
    test_aead_block_boundaries()
    test_6_rollback_aead_bounds_and_gravity()
    print("[PASS] ALL WAVE 1 NETCODE & CRYPTO SECURITY TESTS PASSED")
