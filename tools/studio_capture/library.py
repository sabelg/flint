"""Expose only staged, trusted models. Each saved proposal has a new immutable ID."""

import datetime
import json
import re
import secrets
import struct

from aiohttp import web

from jobs import HERE, PROJECT


def install(routes, scenes):
    library = scenes.parent / "library"
    versions = PROJECT / "designs"
    versions.mkdir(exist_ok=True)
    base = HERE.parents[1]
    files = {
        "villa.wasm": base / "examples/nature_villa/nature_villa.wasm",
        "walk.js": base / "tools/sketch_walk.js",
        "math.js": base / "tools/sketch_wasm_math.js",
    }
    ultra = base / "tools/automotive/ultra"
    files["tacoma.jpg"] = ultra / "tacoma.jpg"

    @routes.get("/automotive/{name}")
    async def automotive(request):
        name = request.match_info["name"]
        if name not in ("tacoma.json", "tacoma.js", "coachwork.js", "inspection.js", "vehicle.js", "showroom.js"):
            raise web.HTTPNotFound()
        return web.FileResponse(ultra / name, headers={"Cache-Control": "no-store"})

    for name in [
        "river.hdr",
        "workshop.hdr",
        "day.hdr",
        "car.glb",
        "alder.glb",
        "aspen.glb",
        "room.glb",
        "city.glb",
        "van.glb",
    ]:
        files[name] = library / name

    for preview in [
        "car",
        "room",
        "alder",
        "city",
        "van",
        "villa",
        "aspen",
        "yokohama",
        "yokohama-tour",
        "villa-tour",
        "aspen-tour",
    ]:
        files[preview + ".jpg"] = library / (preview + ".jpg")

    @routes.get("/plateau/{name}")
    async def plateau(request):
        name = request.match_info["name"]
        if not re.fullmatch(r"[A-Za-z0-9_]+\.(?:bin|webp|jpg|js|json)", name):
            raise web.HTTPNotFound()
        return web.FileResponse(scenes.parent / "yokohama" / name)

    @routes.get("/library/{name}")
    async def resource(request):
        path = files.get(request.match_info["name"])
        if not path or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "private,max-age=3600"})

    @routes.get("/workspace/{name}")
    async def module(request):
        name = request.match_info["name"]
        if name not in (
            "editor.js",
            "automotive.js",
            "automotive.css",
            "editor.css",
            "villa.js",
            "scene.js",
            "capture.js",
            "volume.js",
            "journey.js",
            "completion.js",
            "splats.js",
            "yokohama.js",
            "native-landscape.js",
        ):
            raise web.HTTPNotFound()
        return web.FileResponse(HERE / name, headers={"Cache-Control": "no-store"})

    @routes.get("/designs")
    async def list_designs(request):
        result = []
        for p in sorted(versions.glob("design-*.json"), reverse=True):
            if not p.is_symlink() and re.fullmatch(
                "design-[0-9]{14}-[a-f0-9]{12}", p.stem
            ):
                result.append(p.stem)
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    @routes.get("/designs/{name}")
    async def read_design(request):
        name = request.match_info["name"]
        if not re.fullmatch("design-[0-9]{14}-[a-f0-9]{12}", name):
            raise web.HTTPNotFound()
        f = versions / (name + ".json")
        if not f.is_file() or f.is_symlink():
            raise web.HTTPNotFound()
        return web.FileResponse(f)

    @routes.post("/designs")
    async def save(request):
        try:
            data = await request.json()
        except (ValueError, RecursionError) as e:
            raise web.HTTPBadRequest() from e
        if (
            not isinstance(data, dict)
            or data.get("format") != "flint-workspace-1"
            or not isinstance(data.get("nodes"), list)
        ):
            raise web.HTTPBadRequest(text="Invalid scene document")
        key = datetime.datetime.now().strftime(
            "design-%Y%m%d%H%M%S-"
        ) + secrets.token_hex(6)
        pending = versions / (key + ".pending")
        with pending.open("x") as dest:
            json.dump(data, dest, allow_nan=False)
        path = versions / (key + ".json")
        path.hardlink_to(pending)
        pending.unlink()
        return web.Response(text=key)

    @routes.post("/designs/{name}/asset")
    async def publish_asset(request):
        # Exclusive versioned copies only. Never expose an arbitrary file path.
        key = request.match_info["name"]
        if (
            not re.fullmatch("design-[0-9]{14}-[a-f0-9]{12}", key)
            or not (versions / (key + ".json")).is_file()
        ):
            raise web.HTTPNotFound()
        size = request.content_length
        if not size or size < 28 or size > 256 * 1024**2:
            raise web.HTTPBadRequest(
                text="Native handoff accepts embedded GLB up to 256 MiB"
            )
        folder = PROJECT / "assets"
        folder.mkdir(exist_ok=True)
        target = folder / (key + ".glb")
        if target.exists():
            raise web.HTTPConflict(text="This version already has a native asset")
        temp = folder / (key + "-" + secrets.token_hex(6) + ".partial")
        try:
            with temp.open("xb") as out:
                async for block in request.content.iter_chunked(512 * 1024):
                    out.write(block)
            with temp.open("rb") as src:
                magic, version, total, length, kind = struct.unpack(
                    "<4sIII4s", src.read(20)
                )
                if (
                    magic != b"glTF"
                    or version != 2
                    or size != total
                    or temp.stat().st_size != size
                    or kind != b"JSON"
                    or length > min(size - 20, 16 * 1024**2)
                ):
                    raise web.HTTPBadRequest(text="Invalid GLB header")
                doc = json.loads(src.read(length))
                if not doc.get("meshes") or any(
                    "uri" in obj
                    for group in ("buffers", "images")
                    for obj in doc.get(group, [])
                ):
                    raise web.HTTPBadRequest(text="Expected a self-contained mesh")
            target.hardlink_to(temp)
        except FileExistsError as e:
            raise web.HTTPConflict() from e
        except (ValueError, struct.error, TypeError, AttributeError) as e:
            raise web.HTTPBadRequest(text="Invalid GLB document") from e
        finally:
            temp.unlink(missing_ok=True)
        return web.Response(text=target.name)
