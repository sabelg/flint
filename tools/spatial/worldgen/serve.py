"""Private preview server for a generated twin: the built page plus designs kept in the entity database.

    python serve.py <site folder> --db <scene.db> [--port 8797]

Binds to loopback only. Designs are stored as proposals in the entity database (the `proposal` table that
Phase I introduced), as operations on entity UUIDs: move, rotate, scale, hide, remove, replace and add.
The reconstructed entities and their evidence are never modified by a design.
"""
import argparse
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Scene  # noqa: E402

LIMIT = 2 * 1024 * 1024


def make_handler(root, db_path):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

        def reply(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def design_name(self):
            return unquote(self.path.split("/api/designs/", 1)[1]) if "/api/designs/" in self.path else None

        def end_headers(self):
            if not self.path.startswith("/api/"):
                self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def do_GET(self):
            if self.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return None
            if self.path.rstrip("/") == "/api/designs":
                scene = Scene(db_path)
                rows = [scene.proposal(name) for name in scene.proposals()]
                return self.reply(200, [{"name": r["name"], "layer": r["layer"], "ops": len(r["ops"]), "updated": r["updated"]} for r in rows])
            name = self.design_name()
            if name is not None:
                try:
                    return self.reply(200, Scene(db_path).proposal(name))
                except KeyError:
                    return self.reply(404, {"error": "unknown design"})
            return super().do_GET()

        def do_POST(self):
            if self.path.rstrip("/") != "/api/designs":
                return self.reply(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= LIMIT:
                return self.reply(413, {"error": "design too large"})
            try:
                body = json.loads(self.rfile.read(length))
                name = str(body["name"]).strip()[:80]
                if not name or not isinstance(body["ops"], list):
                    raise ValueError("a design needs a name and a list of operations")
                Scene(db_path).save_proposal(name, body["ops"])
            except (KeyError, ValueError, json.JSONDecodeError) as error:
                return self.reply(400, str(error).encode(), "text/plain; charset=utf-8")
            return self.reply(200, {"saved": name, "ops": len(body["ops"])})

        def do_DELETE(self):
            name = self.design_name()
            if name is None:
                return self.reply(404, {"error": "not found"})
            Scene(db_path).delete_proposal(name)
            return self.reply(200, {"deleted": name})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site", type=Path)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8797)
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.site.resolve(), args.db))
    print(f"generated twin on http://127.0.0.1:{args.port}/ (loopback only)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
