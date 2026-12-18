#!/usr/bin/env python3
"""Flint Neon Wake — Zero-Dependency HTTP + 12-Player Real-Time WebSocket Server.

Serves the Flint repo root over HTTP (so `/tools/sketch_webgpu.js` and
`/examples/neon_wake/` load cleanly) AND handles RFC 6455 WebSocket connections
on `/ws` for up to 12 live browser pilots at 30 Hz with automatic AI backfill.

Usage:
    python3 examples/neon_wake/server.py [--host 127.0.0.1] [--port 8765]
"""

import argparse
import asyncio
import base64
import hashlib
import json
import mimetypes
import os
import struct
import time
from pathlib import Path
from urllib.parse import unquote

WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_SLOTS = 12

MIME_OVERRIDES = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
    ".wgsl": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}


class NeonWakeRoom:
    """Manages up to 12 real-time connected pilots and broadcasts 30 Hz snapshots."""

    def __init__(self) -> None:
        self.slots: dict[int, dict] = {}
        self.writers: dict[int, asyncio.StreamWriter] = {}

    def allocate_slot(self, writer: asyncio.StreamWriter, callsign: str) -> int | None:
        for slot in range(MAX_SLOTS):
            if slot not in self.slots:
                self.slots[slot] = {
                    "slot": slot,
                    "callsign": callsign[:14] if callsign else f"PILOT-{slot + 1}",
                    "x": 0.0,
                    "y": 18.0,
                    "z": 140.0,
                    "yaw": 3.14159,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "speed": 80.0,
                    "boosting": False,
                    "shield": False,
                    "updated": time.monotonic(),
                }
                self.writers[slot] = writer
                return slot
        return None

    def release_slot(self, slot: int) -> None:
        self.slots.pop(slot, None)
        self.writers.pop(slot, None)

    def update_state(self, slot: int, msg: dict) -> None:
        p = self.slots.get(slot)
        if not p:
            return
        for k in ("x", "y", "z", "yaw", "pitch", "roll", "speed"):
            if k in msg:
                try:
                    p[k] = float(msg[k])
                except (TypeError, ValueError):
                    pass
        if "boosting" in msg:
            p["boosting"] = bool(msg["boosting"])
        if "shield" in msg:
            p["shield"] = bool(msg["shield"])
        if "callsign" in msg and isinstance(msg["callsign"], str) and msg["callsign"].strip():
            p["callsign"] = msg["callsign"].strip()[:14]
        p["updated"] = time.monotonic()


def encode_ws_text(payload: str) -> bytes:
    data = payload.encode("utf-8")
    n = len(data)
    if n < 126:
        header = bytes([0x81, n])
    elif n < 65536:
        header = struct.pack("!BBH", 0x81, 126, n)
    else:
        header = struct.pack("!BBQ", 0x81, 127, n)
    return header + data


async def read_ws_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    try:
        hdr = await reader.readexactly(2)
    except (asyncio.IncompleteReadError, ConnectionResetError, OSError):
        return None
    b0, b1 = hdr[0], hdr[1]
    opcode = b0 & 0x0F
    masked = (b1 & 0x80) != 0
    length = b1 & 0x7F
    try:
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]
        if length > 65536:
            return None
        mask_key = await reader.readexactly(4) if masked else b""
        payload = bytearray(await reader.readexactly(length))
    except (asyncio.IncompleteReadError, ConnectionResetError, OSError):
        return None
    if masked:
        for i in range(length):
            payload[i] ^= mask_key[i & 3]
    return opcode, bytes(payload)


class NeonWakeServer:
    def __init__(self, repo_root: Path, host: str, port: int) -> None:
        self.repo_root = repo_root.resolve()
        self.host = host
        self.port = port
        self.room = NeonWakeRoom()

    def _safe_resolve(self, url_path: str) -> Path | None:
        clean = unquote(url_path.split("?", 1)[0])
        if clean in ("", "/"):
            clean = "/examples/neon_wake/index.html"
        elif clean.endswith("/"):
            clean = clean + "index.html"
        rel = clean.lstrip("/")
        candidate = (self.repo_root / rel).resolve()
        try:
            candidate.relative_to(self.repo_root)
        except ValueError:
            return None
        if candidate.is_file():
            return candidate
        return None

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=10.0)
            if not req_line:
                return
            parts = req_line.decode("latin-1", errors="replace").strip().split()
            if len(parts) < 2:
                return
            method, target = parts[0].upper(), parts[1]
            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not line or line in (b"\r\n", b"\n"):
                    break
                decoded = line.decode("latin-1", errors="replace").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            # Check RFC 6455 WebSocket upgrade on /ws
            if headers.get("upgrade", "").lower() == "websocket" and target.startswith("/ws"):
                ws_key = headers.get("sec-websocket-key", "")
                if ws_key:
                    await self._handle_websocket(reader, writer, ws_key)
                return

            # Serve static files (GET / HEAD)
            if method not in ("GET", "HEAD"):
                writer.write(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return

            file_path = self._safe_resolve(target)
            if file_path is None:
                body = b"404 Not Found"
                resp = (
                    f"HTTP/1.1 404 Not Found\r\n"
                    f"Content-Type: text/plain\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii") + (body if method == "GET" else b"")
                writer.write(resp)
                await writer.drain()
                return

            ext = file_path.suffix.lower()
            mime = MIME_OVERRIDES.get(ext) or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            data = file_path.read_bytes()
            header = (
                f"HTTP/1.1 200 OK\r\n"
                f"Content-Type: {mime}\r\n"
                f"Content-Length: {len(data)}\r\n"
                f"Cache-Control: no-cache\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(header)
            if method == "GET":
                writer.write(data)
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _handle_websocket(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, ws_key: str
    ) -> None:
        accept = base64.b64encode(hashlib.sha1((ws_key + WS_MAGIC_GUID).encode("ascii")).digest()).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")
        writer.write(handshake)
        await writer.drain()

        slot = self.room.allocate_slot(writer, "")
        if slot is None:
            writer.write(encode_ws_text(json.dumps({"type": "full"})))
            await writer.drain()
            return

        try:
            welcome = json.dumps({"type": "welcome", "slot": slot, "humans": len(self.room.slots)})
            writer.write(encode_ws_text(welcome))
            await writer.drain()

            while True:
                frame = await read_ws_frame(reader)
                if frame is None:
                    break
                opcode, payload = frame
                if opcode == 0x8:  # Close
                    break
                if opcode == 0x9:  # Ping -> Pong
                    writer.write(bytes([0x8A, len(payload)]) + payload)
                    await writer.drain()
                    continue
                if opcode == 0x1:  # Text JSON state
                    try:
                        msg = json.loads(payload.decode("utf-8"))
                    except Exception:
                        continue
                    if isinstance(msg, dict):
                        self.room.update_state(slot, msg)
        finally:
            self.room.release_slot(slot)

    async def broadcast_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0 / 30.0)
            if not self.room.writers:
                continue
            players = list(self.room.slots.values())
            humans = len(players)
            dead: list[int] = []
            for slot, writer in list(self.room.writers.items()):
                msg = json.dumps({"type": "snapshot", "yourSlot": slot, "humans": humans, "players": players})
                try:
                    writer.write(encode_ws_text(msg))
                    await writer.drain()
                except Exception:
                    dead.append(slot)
            for slot in dead:
                self.room.release_slot(slot)

    async def run(self) -> None:
        server = await asyncio.start_server(self.handle_client, self.host, self.port)
        bcast = asyncio.create_task(self.broadcast_loop())
        print(f"[Flint Neon Wake] Serving WebGPU + 12-player WS at http://{self.host}:{self.port}/examples/neon_wake/", flush=True)
        try:
            async with server:
                await server.serve_forever()
        finally:
            bcast.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description="Flint Neon Wake HTTP + WebSocket Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    srv = NeonWakeServer(repo_root, args.host, args.port)
    try:
        asyncio.run(srv.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
