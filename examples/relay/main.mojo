"""Flint Engine v5 — Pure-Mojo Multiplayer Room Relay & Browser WebSocket Crossplay Bridge (`flint relay --ws-bridge`).

Zero C/C++ wrapper libraries (no OpenSSL, libwebsockets, or libdatachannel):
  - Runs `RoomDirectoryRelay[UdpSocket]` on `--udp-port` (default 7777) for native UDP `RoomSession` / `RelayedTransport` peers
  - Optionally runs `WebBridgeGateway[UdpSocket]` on `--ws-port` (default 7778) when `--ws-bridge` is enabled,
    bridging `<flint-stage room="...">` browser WebSocket frames <-> native UDP rooms and relaying JSON `RTCDataChannel`
    SDP/ICE signaling + `{type:'roster'}` messages.

Usage:
    flint relay [--udp-port 7777] [--ws-port 7778] [--ws-bridge] [--max-ticks 0]
"""
from std.collections import List
from std.sys import argv
from std.time import monotonic, sleep
from flint.net.room import RoomDirectoryRelay
from flint.net.socket_udp import NetEndpoint, UdpSocket
from flint.net.ws_transport import WebBridgeGateway, WsTransport


def _parse_int_arg(s: String, default_val: Int) -> Int:
    try:
        return Int(s)
    except:
        return default_val


def main():
    var args = argv()
    var udp_port = 7777
    var ws_port = 7778
    var ws_bridge = False
    var max_ticks = 0

    var i = 1
    while i < len(args):
        var tok = String(args[i])
        if tok == "--udp-port" and i + 1 < len(args):
            udp_port = _parse_int_arg(String(args[i + 1]), udp_port)
            i += 2
        elif tok == "--ws-port" and i + 1 < len(args):
            ws_port = _parse_int_arg(String(args[i + 1]), ws_port)
            i += 2
        elif tok == "--ws-bridge":
            ws_bridge = True
            i += 1
        elif tok == "--max-ticks" and i + 1 < len(args):
            max_ticks = _parse_int_arg(String(args[i + 1]), 0)
            i += 2
        elif tok == "--help" or tok == "-h":
            print("Usage: flint-relay [--udp-port 7777] [--ws-port 7778] [--ws-bridge] [--max-ticks N]")
            return
        else:
            i += 1

    var relay_sock = UdpSocket()
    var relay_ep = NetEndpoint.any_dual_stack(udp_port)
    if not relay_sock.bind(relay_ep):
        print("[flint relay] ERROR: Failed to bind UDP port", udp_port)
        return
    var bound_udp_port = Int(relay_sock.local_endpoint().port)
    var relay = RoomDirectoryRelay[UdpSocket](relay_sock^)

    var bridges = List[WebBridgeGateway[UdpSocket]]()
    var bound_ws_port = 0
    if ws_bridge:
        var ws = WsTransport.bind_tcp(ws_port)
        if ws.listen_fd < 0:
            print("[flint relay] ERROR: Failed to bind WS TCP port", ws_port)
            return
        bound_ws_port = Int(ws.local_endpoint().port)
        var bridge_udp = UdpSocket()
        if not bridge_udp.bind(NetEndpoint.any_dual_stack(0)):
            print("[flint relay] ERROR: Failed to bind bridge internal UDP socket")
            return
        var target_relay = NetEndpoint.ipv4(127, 0, 0, 1, bound_udp_port)
        bridges.append(WebBridgeGateway[UdpSocket](ws^, bridge_udp^, target_relay, auto_register_relay=True))

    if ws_bridge:
        print(
            "[flint relay] Listening UDP :"
            + String(bound_udp_port)
            + " + RFC 6455 WS bridge :"
            + String(bound_ws_port)
        )
    else:
        print("[flint relay] Listening UDP :" + String(bound_udp_port))

    var start_ns = monotonic()
    var ticks = 0
    while max_ticks == 0 or ticks < max_ticks:
        var now_ms = Float64(monotonic() - start_ns) / 1_000_000.0
        var moved = relay.poll(now_ms)
        if len(bridges) > 0:
            moved += bridges[0].poll()
        ticks += 1
        if moved == 0 and (max_ticks == 0 or ticks < max_ticks):
            sleep(0.002)

    print(
        "[flint relay] Stopped after",
        ticks,
        "ticks (rooms=",
        relay.rooms_created,
        ", forwarded=",
        relay.packets_forwarded,
        ")",
    )
