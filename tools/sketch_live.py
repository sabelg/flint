"""Serve a native sketch and forward browser/IDE input over a private socket pair.

Also provides an opt-in authenticated loopback dev-bridge (`--ide-bridge` / `--embed-token`)
used by `tools/ide_companion/` (VS Code / Cursor / Zed) to dock the live hot-reload Vulkan
viewport, synchronize F6 tweaks, and dispatch `ide.open(path, line, col)` navigation events.
"""
import argparse
import contextlib
import hmac
import json
import secrets
import signal
import socket
import struct
import subprocess
import threading
import time
import urllib.parse
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("sketch_live.html")
EXTENT = struct.Struct("<ii")
COUNT = struct.Struct("<i")
EVENT_SIZE = 12
MAX_EVENTS = 256
MAX_JSON_BODY = 65536
MAX_OPEN_QUEUE = 64


def receive(peer, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        received = peer.recv_into(view)
        if not received:
            raise EOFError("native sketch stopped")
        view = view[received:]
    return data


def sanitize_workspace_file(workspace_root: Path, raw_path: str):
    """Confines `ide.open` paths strictly inside `workspace_root` (no traversal)."""
    if not raw_path or "\x00" in raw_path:
        return None
    root = workspace_root.resolve()
    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return str(resolved)


class Preview(ThreadingHTTPServer):
    def __init__(
        self,
        port,
        peer,
        *,
        embed_token="",
        frame_ancestors="",
        workspace_root=None,
        guest_path="",
    ):
        super().__init__(("127.0.0.1", port), Handler)
        self.authority = f"127.0.0.1:{self.server_port}"
        self.peer = peer
        self.lock = threading.Lock()
        self.bridge_lock = threading.Lock()
        self.timeout = 0.3
        self.embed_token = embed_token or ""
        self.frame_ancestors = (frame_ancestors or "").strip()
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else Path.cwd().resolve()
        self.guest_path = str(guest_path or "")
        self.ide_open_queue = []
        self.ide_open_seq = 0
        self.tweaks = {}

    def verify_bridge_token(self, headers, query_params) -> bool:
        if not self.embed_token:
            return False
        supplied = headers.get("X-Flint-Token", "")
        if not supplied:
            vals = query_params.get("token")
            if vals:
                supplied = vals[0]
        if not supplied:
            return False
        return hmac.compare_digest(supplied, self.embed_token)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_request(self, code="-", size="-"):
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)

    def _split_url(self):
        parsed = urllib.parse.urlsplit(self.path)
        return parsed.path, urllib.parse.parse_qs(parsed.query)

    def _check_loopback_host(self) -> bool:
        return self.headers.get("Host") == self.server.authority

    def reply(self, data, mime, *, encoding=None, allow_embed=False, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if allow_embed and self.server.frame_ancestors:
            self.send_header(
                "Content-Security-Policy",
                f"frame-ancestors 'self' {self.server.frame_ancestors}",
            )
        else:
            self.send_header("X-Frame-Options", "DENY")
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.end_headers()
        self.wfile.write(data)

    def reply_json(self, obj, status=200):
        payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.reply(payload, "application/json; charset=utf-8", status=status)

    def _read_json_body(self):
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return None, 400
        if size < 0 or size > MAX_JSON_BODY:
            return None, 400
        raw = self.rfile.read(size)
        if len(raw) != size:
            return None, 400
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, 400
        if not isinstance(obj, dict):
            return None, 400
        return obj, 200

    def do_GET(self):
        if not self._check_loopback_host():
            self.send_error(403)
            return
        route, query = self._split_url()
        if route == "/":
            authed_embed = bool(
                self.server.embed_token and self.server.verify_bridge_token(self.headers, query)
            )
            self.reply(
                PAGE.read_bytes(),
                "text/html; charset=utf-8",
                allow_embed=authed_embed,
            )
            return
        if route == "/api/health":
            if not self.server.verify_bridge_token(self.headers, query):
                self.send_error(403, "Missing or invalid X-Flint-Token")
                return
            self.reply_json(
                {
                    "ok": True,
                    "authority": self.server.authority,
                    "guest": self.server.guest_path,
                    "workspace_root": str(self.server.workspace_root),
                    "ide_bridge": True,
                }
            )
            return
        if route == "/api/ide/open":
            if not self.server.verify_bridge_token(self.headers, query):
                self.send_error(403, "Missing or invalid X-Flint-Token")
                return
            since = 0
            try:
                since = int((query.get("since") or ["0"])[0])
            except ValueError:
                since = 0
            with self.server.bridge_lock:
                events = [ev for ev in self.server.ide_open_queue if ev["seq"] > since]
                head = self.server.ide_open_seq
            self.reply_json({"ok": True, "seq": head, "events": events})
            return
        if route == "/api/tweaks":
            if not self.server.verify_bridge_token(self.headers, query):
                self.send_error(403, "Missing or invalid X-Flint-Token")
                return
            with self.server.bridge_lock:
                snapshot = dict(self.server.tweaks)
            self.reply_json({"ok": True, "tweaks": snapshot})
            return
        self.send_error(404)

    def do_POST(self):
        if not self._check_loopback_host():
            self.send_error(403)
            return
        route, query = self._split_url()

        if route == "/api/ide/open":
            if not self.server.verify_bridge_token(self.headers, query):
                self.send_error(403, "Missing or invalid X-Flint-Token")
                return
            body, code = self._read_json_body()
            if body is None:
                self.send_error(code)
                return
            safe_path = sanitize_workspace_file(self.server.workspace_root, str(body.get("path", "")))
            if not safe_path:
                self.reply_json({"ok": False, "error": "path outside workspace_root"}, status=400)
                return
            line = max(1, int(body.get("line", 1)))
            col = max(1, int(body.get("col", 1)))
            with self.server.bridge_lock:
                self.server.ide_open_seq += 1
                ev = {
                    "seq": self.server.ide_open_seq,
                    "path": safe_path,
                    "line": line,
                    "col": col,
                    "ts": round(time.time(), 3),
                }
                self.server.ide_open_queue.append(ev)
                if len(self.server.ide_open_queue) > MAX_OPEN_QUEUE:
                    self.server.ide_open_queue = self.server.ide_open_queue[-MAX_OPEN_QUEUE:]
            self.reply_json({"ok": True, "event": ev})
            return

        if route == "/api/tweaks":
            if not self.server.verify_bridge_token(self.headers, query):
                self.send_error(403, "Missing or invalid X-Flint-Token")
                return
            body, code = self._read_json_body()
            if body is None:
                self.send_error(code)
                return
            name = str(body.get("name", "")).strip()
            if not name:
                self.reply_json({"ok": False, "error": "tweak name required"}, status=400)
                return
            with self.server.bridge_lock:
                self.server.tweaks[name] = body.get("value")
                snapshot = dict(self.server.tweaks)
            self.reply_json({"ok": True, "tweaks": snapshot})
            return

        if route != "/frame":
            self.send_error(404)
            return
        if self.headers.get("Origin") != f"http://{self.server.authority}":
            if not self.server.verify_bridge_token(self.headers, query):
                self.send_error(403)
                return
        if self.headers.get_content_type() != "application/octet-stream":
            self.send_error(415)
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = -1
        if size < 0 or size > MAX_EVENTS * EVENT_SIZE or size % EVENT_SIZE:
            self.send_error(400)
            return
        events = self.rfile.read(size)
        if len(events) != size:
            self.send_error(400)
            return
        try:
            with self.server.lock:
                peer = self.server.peer
                peer.sendall(COUNT.pack(size // EVENT_SIZE) + events)
                header = receive(peer, EXTENT.size)
                width, height = EXTENT.unpack(header)
                if min(width, height) <= 0 or width * height > 40_000_000:
                    raise ValueError("invalid native framebuffer extent")
                pixels = receive(peer, width * height * 4)
        except (EOFError, OSError, ValueError):
            with contextlib.suppress(OSError):
                self.server.peer.shutdown(socket.SHUT_RDWR)
            self.send_error(503, "Native sketch stopped")
            return
        try:
            self.reply(zlib.compress(header + pixels, 1), "application/octet-stream", encoding="deflate")
        except (BrokenPipeError, ConnectionResetError):
            pass  # A tab may close while its requested frame is rendering.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("guest")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--ide-bridge",
        action="store_true",
        help="Enable authenticated loopback dev-bridge endpoints for VS Code / Cursor / Zed.",
    )
    parser.add_argument(
        "--embed-token",
        default="",
        help="Explicit bearer token for X-Flint-Token / ?token= IDE bridge auth.",
    )
    parser.add_argument(
        "--frame-ancestors",
        default="vscode-webview: cursor-webview: http://127.0.0.1:*",
        help="CSP frame-ancestors allowed when authenticated with --embed-token.",
    )
    parser.add_argument(
        "--workspace-root",
        default="",
        help="Workspace directory confining /api/ide/open paths (defaults to cwd).",
    )
    args = parser.parse_args()
    embed_token = args.embed_token
    if args.ide_bridge and not embed_token:
        embed_token = secrets.token_urlsafe(24)

    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())

    local, native = socket.socketpair()
    with local, native, Preview(
        args.port,
        local,
        embed_token=embed_token,
        frame_ancestors=args.frame_ancestors if embed_token else "",
        workspace_root=args.workspace_root or None,
        guest_path=args.guest,
    ) as server:
        command = [args.host, args.guest, "--watch", args.guest, "--stream-fd", str(native.fileno())]
        with subprocess.Popen(command, pass_fds=(native.fileno(),)) as host:
            native.close()
            print(f"[Flint Sketch] Live browser at http://{server.authority}/", flush=True)
            if embed_token:
                print(
                    f"[Flint IDE Bridge] url=http://{server.authority}/ token={embed_token}",
                    flush=True,
                )
            try:
                while not stopped.is_set() and host.poll() is None:
                    server.handle_request()
            finally:
                with contextlib.suppress(OSError):
                    local.shutdown(socket.SHUT_RDWR)
                try:
                    host.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    host.terminate()
                    host.wait()
            return host.returncode if not stopped.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
