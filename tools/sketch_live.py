"""Serve a native sketch and forward browser input over a private socket pair."""
import argparse
import contextlib
import signal
import socket
import struct
import subprocess
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("sketch_live.html")
EXTENT = struct.Struct("<ii")
COUNT = struct.Struct("<i")
EVENT_SIZE = 12
MAX_EVENTS = 256


def receive(peer, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        received = peer.recv_into(view)
        if not received:
            raise EOFError("native sketch stopped")
        view = view[received:]
    return data


class Preview(ThreadingHTTPServer):
    def __init__(self, port, peer):
        super().__init__(("127.0.0.1", port), Handler)
        self.authority = f"127.0.0.1:{self.server_port}"
        self.peer = peer
        self.lock = threading.Lock()
        self.timeout = 0.3


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_request(self, code="-", size="-"):
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)

    def reply(self, data, mime, *, encoding=None):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != self.server.authority:
            self.send_error(403)
        elif self.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/frame":
            self.send_error(404)
            return
        if (
            self.headers.get("Host") != self.server.authority
            or self.headers.get("Origin") != f"http://{self.server.authority}"
        ):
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
    args = parser.parse_args()
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())

    local, native = socket.socketpair()
    with local, native, Preview(args.port, local) as server:
        command = [args.host, args.guest, "--watch", args.guest, "--stream-fd", str(native.fileno())]
        with subprocess.Popen(command, pass_fds=(native.fileno(),)) as host:
            native.close()
            print(f"[Flint Sketch] Live browser at http://{server.authority}/", flush=True)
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
