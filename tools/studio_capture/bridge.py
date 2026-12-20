import asyncio
import datetime
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
from pathlib import Path

from desktop import Desktop
from jobs import HERE, PROJECT, ROOT, RUNTIME, start, state

here = HERE
sys.path.insert(0, str(RUNTIME / "lib"))
from aiohttp import WSMsgType, web
from library import install

os.umask(0o077)
root, project = ROOT, PROJECT
sock = project / os.getenv("FLINT_SOCKET", "park.sock")
desktop = Desktop()
legacy = len(sys.argv) > 1
scenes = Path(os.environ.get("FLINT_SCENES", here.parents[1] / "build/park/scenes"))
host = "127.0.0.1:" + str(int(os.getenv("FLINT_PORT", "8765")))
origin = "http://" + host
flight_id = re.compile(r"flight-[0-9]{8}-[0-9]{6}-[a-f0-9]{6}")
uploads = set()
images = {".jpg", ".jpeg", ".tiff", ".tif", ".png"}
videos = {".mp4", ".mov"}
allowed = images | videos | {".srt", ".gpx"}


@web.middleware
async def guard(request, handler):
    if request.host != host or (
        request.path != "/" and request.headers.get("Sec-Fetch-Site") == "cross-site"
    ):
        raise web.HTTPForbidden()
    if (request.method != "GET" or request.path == "/live") and request.headers.get(
        "Origin"
    ) != origin:
        raise web.HTTPForbidden()
    if request.method == "POST" and request.headers.get("X-Flight") != "1":
        raise web.HTTPForbidden()
    return await handler(request)


routes = web.RouteTableDef()


@routes.get("/")
async def page(request):
    return web.FileResponse(
        here / ("index.html" if legacy else "workspace.html"),
        headers={
            "Cache-Control": "no-store",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        },
    )


@routes.get("/example")
async def example(request):
    return web.FileResponse(project / "farm-terrain.html")


@routes.get("/native")
async def native(request):
    return web.FileResponse(
        here / "native.html",
        headers={"X-Frame-Options": "DENY", "Cache-Control": "no-store"},
    )


@routes.post("/desktop")
async def resize(request):
    try:
        w, h = int(request.query["width"]), int(request.query["height"])
        scale = float(request.query["scale"])
    except (ValueError, KeyError) as e:
        raise web.HTTPBadRequest() from e
    if legacy or not (1024 <= w <= 3840 and 640 <= h <= 2160 and 1 <= scale <= 2):
        raise web.HTTPBadRequest(text="Unsupported display size")
    try:
        await desktop.fit(w, h, scale)
    except ValueError as e:
        raise web.HTTPConflict(text=str(e)) from e
    return web.Response(text="Ready")


async def cleanup(app):
    await desktop.stop()
    sock.unlink(missing_ok=True)


@routes.get("/live")
async def live(request):
    endpoint = sys.argv[1] if legacy else desktop.rfb
    if endpoint is None:
        raise web.HTTPConflict()
    reader, writer = await asyncio.open_unix_connection(endpoint)
    ws = web.WebSocketResponse(compress=False, heartbeat=25)
    await ws.prepare(request)

    async def to_browser():
        while data := await reader.read(131072):
            await ws.send_bytes(data)

    async def to_display():
        async for message in ws:
            if message.type == WSMsgType.BINARY:
                writer.write(message.data)
                await writer.drain()

    tasks = [asyncio.create_task(c()) for c in (to_browser, to_display)]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        await ws.close()
    return ws


def lookup(request):
    key = request.match_info["key"]
    folder = root / key
    if not flight_id.fullmatch(key) or folder.is_symlink() or not folder.is_dir():
        raise web.HTTPNotFound()
    return folder


PRODUCTS = {
    "glb": "Model GLB",
    "dtm": "Ground TIFF",
    "dsm": "Surface TIFF",
    "cloud": "Cloud LAZ",
    "frames": "Frame selection",
    "shots": "Registered cameras",
    "ortho": "Orthomosaic",
    "log": "Build log",
    "map": "Map metadata",
    "contours": "Contours GeoJSON",
}


def outputs(folder):
    key = folder.name
    work = folder / "work" if (folder / "work").is_dir() else folder
    layers = work if (work / "map.json").exists() else scenes.parent / key
    paths = {
        "glb": project / "assets" / (key + ".glb"),
        "dtm": work / "odm_dem/dtm.tif",
        "dsm": work / "odm_dem/dsm.tif",
        "ortho": work / "odm_orthophoto/odm_orthophoto.tif",
        "cloud": work / "odm_georeferencing/odm_georeferenced_model.laz",
        "log": folder / "build.log",
        "frames": work / "selection.json",
        "shots": work / "odm_report/shots.geojson",
        "map": layers / "map.json",
        "lines": layers / "contours.isolines",
        "contours": layers / "contours.geojson",
    }
    return paths


def quality(paths):
    try:

        def load(key):
            path = paths[key]
            if (
                not path.is_file()
                or path.is_symlink()
                or path.stat().st_size > 12_000_000
            ):
                return {}
            return json.loads(path.read_text())

        frames = load("frames")
        if not frames:
            return ""
        shots = load("shots").get("features", [])
        segments = frames["segments"]
        count = frames["selected"]
        weak = sum(segment.get("weakTracks", 0) for segment in segments)
        gps = sum(bool(f["gps"]) for segment in segments for f in segment["frames"])
        total = sum(len(segment["frames"]) for segment in segments)
        text = f"{len(shots)} reported camera poses · {count} selected views."
        if segments:
            text += f" GPS on {gps}/{total} video views. {weak} weak tracks."
        if len(shots) < count:
            text += " Inspect registration gaps."
        return " ".join([text, *frames["warnings"][:3]])
    except (OSError, KeyError, ValueError, TypeError):
        return "Inspect the camera report and frame selection."


@routes.get("/flights")
async def flights(request):
    data = []
    for folder in sorted(root.iterdir(), reverse=True):
        if (
            not flight_id.fullmatch(folder.name)
            or folder.is_symlink()
            or not folder.is_dir()
        ):
            continue
        log = folder / "build.log"
        last = ""
        if log.is_file() and not log.is_symlink():
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 2048))
                last = re.sub(
                    r"\x1b\[[0-9;]*m",
                    "",
                    " ".join(f.read().decode(errors="ignore").splitlines()[-1:]),
                )[:170]
        if not (folder / "images").is_dir():
            continue
        names = sorted(
            f.name
            for f in (folder / "images").iterdir()
            if f.suffix.lower() in allowed or f.name in ("gcp_list.txt", "camera.json")
        )
        files = outputs(folder)
        pending = list(folder.glob("*.upload"))
        status = state(folder)
        stage = (folder / "stage").read_text() if (folder / "stage").exists() else ""
        if status == "Processing" and stage.startswith("Solving") and log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 65536))
                marks = re.findall(rb"Running (\w+) stage", stream.read())
            if marks:
                stage = {
                    "opensfm": "Camera reconstruction",
                    "openmvs": "Dense reconstruction",
                    "odm_filterpoints": "Filtering points",
                    "odm_meshing": "Mesh reconstruction",
                    "mvs_texturing": "Texture generation",
                    "odm_georeferencing": "Georeferencing",
                    "odm_dem": "Terrain generation",
                    "odm_orthophoto": "Orthomosaic",
                }.get(marks[-1].decode(), stage)
        products = {
            k: title
            for k, title in PRODUCTS.items()
            if files[k].is_file() and (k == "log" or status == "Ready")
        }
        data.append(
            {
                "key": folder.name,
                "products": products,
                "state": status,
                "quality": quality(files) if status == "Ready" else "",
                "count": len(names),
                "names": names,
                "last": last,
                "stage": stage,
                "pending": bool(pending),
                "partialBytes": sum(p.stat().st_size for p in pending if p.exists()),
                "layers": (folder / "work/map.json").exists()
                or (scenes.parent / folder.name / "map.json").exists(),
            }
        )
    return web.json_response(data, headers={"Cache-Control": "no-store"})


@routes.post("/new")
async def new(request):
    key = datetime.datetime.now().strftime("flight-%Y%m%d-%H%M%S-") + secrets.token_hex(
        3
    )
    (root / key / "images").mkdir(parents=True)
    return web.Response(text=key)


CHUNK = 8 * 1024 * 1024


@routes.post("/upload/{key}")
async def upload(request):
    folder = lookup(request)
    name = request.query.get("name", "")
    if not re.fullmatch(r"[\w][\w .()-]{0,165}\.[a-zA-Z0-9]+", name) or (
        Path(name).suffix.lower() not in allowed
        and name not in ("gcp_list.txt", "camera.json")
    ):
        raise web.HTTPBadRequest(
            text="Use JPG, PNG, TIFF, MP4, MOV, SRT, GPX or gcp_list.txt with a simple filename."
        )
    try:
        total = int(request.query["total"])
        offset = int(request.query["offset"])
        digest = request.query["digest"]
    except (KeyError, ValueError):
        raise web.HTTPBadRequest(text="Missing chunk information.")
    size = min(CHUNK, total - offset)
    if not (
        0 <= offset < total
        and offset % CHUNK == 0
        and re.fullmatch("[a-f0-9]{64}", digest)
    ):
        raise web.HTTPBadRequest(text="Invalid range or digest.")
    if folder in uploads or state(folder) != "Uploading":
        raise web.HTTPConflict(text="This flight is closed or busy.")
    dest = folder / "images" / name
    temp = folder / (hashlib.sha256(name.encode()).hexdigest() + ".upload")
    current = dest if dest.exists() else temp
    uploads.add(folder)
    try:
        stored = current.stat().st_size if current.exists() else 0
        if (dest.exists() and stored != total) or stored < offset or stored > total:
            raise web.HTTPConflict(
                text="Size or offset mismatch. Choose the original file or start a new flight."
            )
        if stored >= offset + size:
            with current.open("rb") as src:
                src.seek(offset)
                if hashlib.sha256(src.read(size)).hexdigest() != digest:
                    raise web.HTTPConflict(
                        text="The file changed. Start a new flight to preserve the original."
                    )
        elif not request.content_length:
            return web.Response(status=202, text="Send chunk")
        else:
            if (
                request.content_length != size
                or total - stored + 5 * 1024**3 > shutil.disk_usage(root).free
            ):
                raise web.HTTPBadRequest(
                    text="Invalid upload length or insufficient space."
                )
            data = await request.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise web.HTTPBadRequest(
                    text="Chunk failed verification. Select the file again."
                )
            with temp.open("r+b" if temp.exists() else "xb") as dst:
                dst.seek(offset)
                dst.write(data)
                dst.flush()
                os.fsync(dst.fileno())
        if temp.exists() and temp.stat().st_size == total:
            if not dest.exists():
                os.link(temp, dest)
            if temp.samefile(dest):
                temp.unlink()
        return web.Response(text="Verified")
    finally:
        uploads.discard(folder)


@routes.post("/cancel/{key}")
async def cancel(request):
    folder = lookup(request)
    if state(folder) != "Processing" or not (folder / "capture.lock").exists():
        raise web.HTTPConflict(text="No active capture job.")
    (folder / "cancel").touch()
    return web.Response(text="Cancellation requested")


@routes.post("/build/{key}")
async def build(request):
    folder = lookup(request)
    if folder in uploads or state(folder) not in (
        "Uploading",
        "Failed",
        "Interrupted",
        "Cancelled",
    ):
        raise web.HTTPConflict(text="Flight busy or already published.")
    if any(folder.glob("*.upload")):
        raise web.HTTPConflict(
            text="Reselect the interrupted file to complete the upload."
        )
    ext = [p.suffix.lower() for p in (folder / "images").iterdir()]
    if not any(s in videos for s in ext) and sum(s in images for s in ext) < 3:
        raise web.HTTPBadRequest(
            text="Select a video or at least three overlapping photos."
        )
    try:
        start(folder)
    except ValueError as error:
        raise web.HTTPConflict(text=str(error))
    return web.Response(text="Started")


@routes.get("/reference/{name}")
async def reference(request):
    name = request.match_info["name"]
    if name == "yokohama":
        return web.FileResponse(here / "yokohama.html")
    if name not in ("villa", "aspen"):
        raise web.HTTPNotFound()
    return web.FileResponse(scenes / (name + ".html"))


@routes.get("/review/{key}")
async def review(request):
    lookup(request)
    return web.FileResponse(here / "review.html")


@routes.get("/file/{key}/{kind}")
async def result(request):
    folder = lookup(request)
    key = folder.name
    kind = request.match_info["kind"]
    paths = outputs(folder)
    file = paths.get(kind)
    if (
        not file
        or (kind != "log" and state(folder) != "Ready")
        or not file.is_file()
        or file.is_symlink()
        or not any(
            file.resolve().is_relative_to(d.resolve())
            for d in (folder, project, scenes.parent / key)
        )
    ):
        raise web.HTTPNotFound(text="This output is unavailable.")
    return web.FileResponse(
        file,
        headers={"Content-Disposition": 'attachment; filename="' + file.name + '"'},
    )


@routes.get("/review-js/{name}")
async def script(request):
    name = request.match_info["name"]
    if name not in ("navigation.js", "cartography.js", "review.js"):
        raise web.HTTPNotFound()
    return web.FileResponse(here / name)


app = web.Application(middlewares=[guard], client_max_size=CHUNK + 1)
install(routes, scenes)
app.add_routes(routes)
app.on_shutdown.append(cleanup)
for sub in ["core", "vendor"]:
    app.router.add_static("/" + sub, RUNTIME / "deps/usr/share/novnc" / sub)
app.router.add_static("/three/", scenes.parent / "three")
root.mkdir(parents=True, exist_ok=True)
sock.unlink(missing_ok=True)
web.run_app(
    app,
    path=str(sock),
    print=lambda _: print(
        f"Open {origin} in Chrome. Keep SSH open. Press Ctrl+C to stop.",
        flush=True,
    ),
    access_log=None,
    shutdown_timeout=2,
)
