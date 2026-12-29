"""Flint Spatial Studio: private loopback server for one spatial project.

Serves the viewer, the generated scene assets, entity data from the project
database, on-demand crops of the original photographs (opened read-only), and
stores user corrections and design proposals. Nothing here rewrites a
reconstruction record or an original file.

Usage: server.py <scene folder> [--port 8795] [--three <folder with build/ and examples/>]
"""

import argparse
import io
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model import LAYERS, MATURITY, Scene  # noqa: E402

TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png", ".bin": "application/octet-stream",
    ".f32": "application/octet-stream", ".u8": "application/octet-stream", ".svg": "image/svg+xml",
}
LOCK = threading.Lock()
NAME = re.compile(r"^[\w .-]{1,60}$")


def inside(root, relative):
    path = (root / relative).resolve()
    if root.resolve() not in path.parents and path != root.resolve():
        raise PermissionError(relative)
    return path


class Handler(BaseHTTPRequestHandler):
    server_version = "FlintSpatialStudio"
    scene_dir = None
    three = None
    port = 8795

    def log_message(self, *args):
        pass

    def send(self, code, body, kind="application/json", cache="no-store"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def file(self, path):
        if not path.is_file():
            return self.send(404, {"error": "not found"})
        self.send(200, path.read_bytes(), TYPES.get(path.suffix.lower(), "application/octet-stream"))

    def guard(self, write=False):
        host = self.headers.get("Host", "")
        if host not in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            self.send(403, {"error": "This studio only answers on its loopback address"})
            return False
        if write:
            origin = self.headers.get("Origin")
            if self.headers.get("X-Flint-Spatial") != "1" or (origin and origin != f"http://{host}"):
                self.send(403, {"error": "Writes must come from the studio page"})
                return False
        return True

    def scene(self):
        return Scene(self.scene_dir / "scene.db")

    def body(self):
        size = int(self.headers.get("Content-Length") or 0)
        if size > 4_000_000:
            raise ValueError("Request too large")
        return json.loads(self.rfile.read(size) or b"null")

    def do_GET(self):
        if not self.guard():
            return
        url = urlparse(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        try:
            if path in ("/", "/index.html"):
                return self.file(HERE / "index.html")
            if path == "/favicon.ico":
                return self.send(204, b"", "image/x-icon")
            if path.startswith("/static/"):
                return self.file(inside(HERE, path[8:]))
            if path.startswith("/three/"):
                return self.file(inside(self.three, path[7:]))
            if path.startswith("/assets/"):
                return self.file(inside(self.scene_dir / "assets", path[8:]))
            if path == "/api/scene":
                with LOCK:
                    scene = self.scene()
                    data = {
                        "project": {k: scene.get(k) for k in ("name", "frame", "quality", "terrain", "plantation", "captures", "limits")},
                        "maturity": MATURITY,
                        "layers": LAYERS,
                        "entities": scene.entities(),
                        "photos": [
                            {"id": p["id"], "file": p["file"], "width": p["width"], "height": p["height"], "pose": p["pose"],
                             "group": (p["meta"] or {}).get("group")}
                            for p in scene.photos()
                        ],
                        "proposals": scene.proposals(),
                        "compare": getattr(self, "compare", None),
                    }
                    scene.close()
                return self.send(200, data)
            if path.startswith("/api/entity/"):
                with LOCK:
                    scene = self.scene()
                    item = scene.entity(path[12:])
                    item["observations"] = scene.observations(item["uuid"])
                    item["representations"] = scene.representations(item["uuid"])
                    scene.close()
                return self.send(200, item)
            if path.startswith("/api/proposals/"):
                with LOCK:
                    scene = self.scene()
                    data = scene.proposal(path[15:])
                    scene.close()
                return self.send(200, data)
            if path == "/api/crop":
                return self.crop(query)
        except KeyError:
            return self.send(404, {"error": "not found"})
        except PermissionError:
            return self.send(403, {"error": "outside the project"})
        self.send(404, {"error": "not found"})

    do_HEAD = do_GET

    def crop(self, query):
        """A window of an original photograph, read-only, optionally marked at the observation."""
        from PIL import Image, ImageDraw

        Image.MAX_IMAGE_PIXELS = None
        photo = query["photo"][0]
        with LOCK:
            scene = self.scene()
            row = scene.db.execute(
                "select p.file, s.source from photo p join session s on s.id=p.session where p.id=?", (photo,)
            ).fetchone()
            scene.close()
        if not row:
            raise KeyError(photo)
        source = Path(row["source"]) / row["file"]
        if not source.is_file():
            raise KeyError(photo)
        im = Image.open(source)
        size = min(1600, int(query.get("size", ["480"])[0]))
        if "x" in query:
            x, y = float(query["x"][0]), float(query["y"][0])
            half = max(40.0, float(query.get("r", ["200"])[0]))
            box = [int(x - half), int(y - half), int(x + half), int(y + half)]
            im = im.crop(box).resize((size, size), Image.LANCZOS)
            if query.get("mark", ["1"])[0] == "1":
                d, c = ImageDraw.Draw(im), size / 2
                d.ellipse([c - 7, c - 7, c + 7, c + 7], outline=(255, 235, 59), width=2)
        else:
            im.thumbnail((size, size), Image.LANCZOS)
        out = io.BytesIO()
        im.convert("RGB").save(out, "JPEG", quality=86)
        self.send(200, out.getvalue(), "image/jpeg", "private, max-age=3600")

    def write(self):
        if not self.guard(write=True):
            return
        path = unquote(urlparse(self.path).path)
        try:
            with LOCK:
                scene = self.scene()
                try:
                    if path.startswith("/api/entity/") and self.command == "PATCH":
                        data = self.body()
                        scene.correct(path[12:], data["field"], data.get("value"))
                        result = scene.entity(path[12:])
                    elif path.startswith("/api/proposals/") and self.command == "PUT":
                        name = path[15:]
                        if not NAME.match(name):
                            raise ValueError("Use letters, digits, spaces, dots or dashes in the name")
                        data = self.body()
                        scene.save_proposal(name, data["ops"], data.get("layer", "proposed"))
                        result = {"saved": name, "proposals": scene.proposals()}
                    elif path.startswith("/api/proposals/") and self.command == "DELETE":
                        scene.delete_proposal(path[15:])
                        result = {"proposals": scene.proposals()}
                    else:
                        return self.send(404, {"error": "not found"})
                finally:
                    scene.close()
            self.send(200, result)
        except KeyError as error:
            self.send(404, {"error": f"not found: {error}"})
        except (ValueError, TypeError) as error:
            self.send(400, {"error": str(error)})

    do_PATCH = do_PUT = do_DELETE = write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene")
    parser.add_argument("--port", type=int, default=8795)
    parser.add_argument("--three", default=None)
    parser.add_argument("--compare", default=None, help="URL of an earlier version of this scene for side-by-side comparison")
    opts = parser.parse_args()
    Handler.scene_dir = Path(opts.scene).resolve()
    Handler.three = Path(opts.three or Handler.scene_dir.parent / "vendor/three").resolve()
    Handler.port = opts.port
    Handler.compare = opts.compare
    server = ThreadingHTTPServer(("127.0.0.1", opts.port), Handler)
    print(f"Flint Spatial Studio on http://127.0.0.1:{opts.port}/ serving {Handler.scene_dir}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
