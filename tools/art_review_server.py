"""Loopback companion for the Flint Studio Timeline."""
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
from urllib.parse import parse_qs, quote, urlsplit
import webbrowser

import art_landscape
from art_review import ROOT, LOOKS, configure, inputs, key, locked, read, run, save, sha


def project_file(workspace, name):
    path = (workspace / name).resolve(strict=True)
    path.relative_to(workspace)
    if not path.is_file():
        raise ValueError("Choose a file in this project")
    return path


class SceneFiles(SimpleHTTPRequestHandler):
    """Isolate interactive exports on their own loopback origin."""
    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        path = Path(self.translate_path(self.path)).resolve()
        if not path.is_relative_to(Path(self.directory)) or not path.is_file():
            return self.send_error(404)
        return super().do_GET()

    def do_HEAD(self):
        return self.send_error(405)


def landscape(folder, workspace, body):
    fern = body.get("asset") == "fern"
    source = ROOT / "tools/art_landscape.py"
    recipes = folder / "variations"
    recipes.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=recipes) as temp:
        work = Path(temp)
        recipe = work / "recipe.json"
        save(recipe, body["recipe"])
        # Validate/normalize before storing an artist-authored recipe.
        values = art_landscape.normalized(recipe, art_landscape.PATINA if fern else art_landscape.CONTROLS)
        save(recipe, values)
        frame = int(body.get("frame", 0))
        solo = body.get("solo", "beauty")
        if body["action"] == "variation":
            cmd = [sys.executable, source, "patina" if fern else "preview", recipe, work / "result"]
            if not fern:
                cmd += ["--frame", str(frame), "--width", "640", "--solo", solo]
                if (folder / "session.json").is_file():
                    cfg = read(folder / "session.json")["config"]
                    if cfg["pins"]["village"]:
                        inputs(cfg)
                        cmd += ["--job", cfg["job"]]
            process = subprocess.run(cmd, text=True, capture_output=True)
            if process.returncode:
                raise ValueError((process.stderr or process.stdout)[-1800:])
            result = work / "result"
            image = "mask.png" if fern and solo == "mask" else "preview.png"
            name = key([sha(result / image), values, solo, frame])
            record = dict(variation=name, asset="fern" if fern else "alder", recipe=values, solo=solo,
                          frame=frame, image=image, path=str(recipes / name))
            dest = recipes / name
            if not dest.exists():
                shutil.copyfile(recipe, result / "recipe.json")
                save(result / "variation.json", record)
                result.rename(dest)
            return record
        if fern:
            raise ValueError("Only Alder landscape takes can replace an Alder shot")
        state = read(folder / "session.json")
        cfg = state["config"]
        if not cfg["pins"]["village"] or cfg["look"] != "natural":
            raise ValueError("Pin an Alder Pass shot with the natural finish first")
        job_path = Path(cfg["job"])
        job = read(job_path)
        # Bake the geometry once. The finisher applies the mist at the approved camera time.
        mist = values["mist_height_m"]
        save(recipe, dict(values, mist_height_m=0))
        subprocess.run([sys.executable, source, "export", recipe, work / "scene.glb"], check=True)
        dest = recipes / sha(work / "scene.glb")
        dest.mkdir(exist_ok=True)
        model = dest / "scene.glb"
        if not model.exists() or sha(model) != dest.name:
            (work / "scene.glb").replace(model)
        for k in ("sequence", "environment"):
            if k in job:
                job[k] = str((job_path.parent / job[k]).resolve())
        job["scene"] = str(model)
        take = dest / (key([job, values]) + ".json")
        save(take, job)
        save(take.with_suffix(".recipe.json"), values)
        return configure(folder, workspace, take, Path(cfg["reference"]), cfg["look"], cfg["points"], mist=mist, contact=cfg.get("contact"))


def serve(folder, workspace, no_browser, contact):
    token = secrets.token_urlsafe(32)
    exports = {}
    folder.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data):
            blob = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def trusted(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def send_file(self, path):
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile)

        def do_GET(self):
            if not self.trusted():
                return self.send_error(403)
            query = urlsplit(self.path)
            if query.path == "/":
                return self.send_file(ROOT / "tools/art_review.html")
            params = parse_qs(query.query)
            if params.get("token", [""])[0] != token:
                return self.send_error(403)
            try:
                if query.path == "/variation.png":
                    name = params["id"][0]
                    if len(name) != 64 or any(c not in "0123456789abcdef" for c in name):
                        raise ValueError("Invalid variation")
                    var_dir = folder / "variations" / name
                    selected = read(var_dir / "variation.json")["image"]
                    if selected not in ("preview.png", "mask.png"):
                        raise ValueError("Invalid layer image")
                    return self.send_file(var_dir / selected)
                if query.path == "/frame":
                    state = read(folder / "session.json")
                    result = state[params["take"][0]]
                    side = params["side"][0]
                    i = int(params["frame"][0])
                    if side not in ("finished", "reference") or i not in result["frames"]:
                        raise ValueError("Unknown capture")
                    return self.send_file(folder / result[side] / f"{i}.png")
                if query.path == "/film":
                    return self.send_file(folder / read(folder / "session.json")["master"]["movie"])
                self.send_error(404)
            except (KeyError, TypeError, ValueError, OSError):
                self.send_error(404)

        def do_POST(self):
            if (not self.trusted() or self.headers.get("X-Flint-Token") != token
                    or self.headers.get("Content-Type") != "application/json"
                    or self.headers.get("Origin", origin) != origin):
                return self.send_error(403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32768 or self.path != "/action":
                    raise ValueError("Invalid review request")
                body = json.loads(self.rfile.read(length))
                action = body["action"]
                if action == "status":
                    state = read(folder / "session.json") if (folder / "session.json").exists() else {}
                    example = "examples/sketches/alder_pass/natural-light.json"
                    fern = "build/art-contact/fern-exchange.html"
                    saved = [read(p) for p in sorted((folder / "variations").glob("*/variation.json"),
                                                     key=lambda p: p.stat().st_mtime, reverse=True)]
                    return self.reply(dict(state=state, saved=saved, controls=art_landscape.CONTROLS, patina=art_landscape.PATINA,
                                           looks=LOOKS, project=str(workspace), example=example if (workspace/example).exists() else "",
                                           fern=fern if (workspace/fern).is_file() else ""))
                if action == "close":
                    self.reply({})
                    Thread(target=self.server.shutdown, daemon=True).start()
                    return
                with locked(folder):
                    if action == "pin":
                        result = configure(folder, workspace, project_file(workspace, body["job"]),
                                           (workspace / body["reference"]).resolve(), body["look"],
                                           body.get("frames"), body.get("reset", False), body.get("mist", 0), body.get("contact"))
                    elif action in ("proof", "approve", "render"):
                        result = run(folder, action, body.get("id"))
                    elif action in ("variation", "apply"):
                        result = landscape(folder, workspace, body)
                    elif action == "contact":
                        path = project_file(workspace, body["file"])
                        if path.suffix.lower() != ".html":
                            raise ValueError("Choose an exported HTML scene")
                        if path.parent not in exports:
                            srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(SceneFiles, directory=str(path.parent)))
                            Thread(target=srv.serve_forever, daemon=True).start()
                            exports[path.parent] = srv
                        result = dict(url=f"http://127.0.0.1:{exports[path.parent].server_port}/{quote(path.name)}?flint-contact=1")
                        if body.get("preset"):
                            result["url"] += "&flint-contact-preset=" + quote(body["preset"], safe="")
                    else:
                        raise ValueError("Unknown action")
                self.reply(result)
            except (KeyError, TypeError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
                self.reply(dict(error=str(err)))

        def log_message(self, *args):
            pass  # Frame URLs carry the desk token.

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        origin = f"http://127.0.0.1:{server.server_port}"
        url = origin + "/#" + token + ("&contact" if contact else "")
        print(url, flush=True)
        if not no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        finally:
            for srv in exports.values():
                srv.shutdown()
                srv.server_close()
