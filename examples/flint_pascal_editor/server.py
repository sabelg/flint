#!/usr/bin/env python3
"""Local HTTP + /api/mcp bridge for Flint Pascal Scan-to-BIM Editor.

Serves the interactive WebGPU + Mojo WASM editor AND bridges POST /api/mcp
to the compiled Pure-Mojo `flint-bim-mcp` stdio daemon so browser users and
external MCP agents (Claude Code, Cursor, Antigravity) share one live project.
"""

import argparse
import http.server
import json
import os
import subprocess
import threading
from pathlib import Path


class McpBridge:
    def __init__(self, binary: Path, project_path: Path):
        self.binary = binary
        self.project_path = project_path
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            [str(binary), str(project_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def call(self, payload: str) -> str:
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(payload.replace("\n", " ") + "\n")
            self.proc.stdin.flush()
            return self.proc.stdout.readline().strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Flint Pascal Scan-to-BIM Local Server + MCP Bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=43820)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent / "dist")
    parser.add_argument("--mcp-bin", type=Path, default=None)
    parser.add_argument("--project", type=Path, default=Path("flint_pascal_project.json"))
    args = parser.parse_args()

    bridge = McpBridge(args.mcp_bin, args.project) if args.mcp_bin and args.mcp_bin.is_file() else None
    serve_dir = str(args.dir.resolve())

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=serve_dir, **kw)

        def end_headers(self):
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def do_POST(self):
            if self.path == "/api/mcp":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8", errors="replace")
                if bridge is None:
                    out = json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32000, "message": "Local MCP daemon not attached; using in-browser Mojo WASM engine"}})
                else:
                    out = bridge.call(body)
                data = out.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

    httpd = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[Flint Pascal Editor] Serving {serve_dir} on http://{args.host}:{args.port}/ (MCP bridge={'ON' if bridge else 'in-browser WASM'})")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
