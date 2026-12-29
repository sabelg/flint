"""Serve bounded, content-versioned derivatives from completed private flights."""

import asyncio
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from aiohttp import web

from jobs import HERE, PROJECT, RUNTIME, state

FORMATS = {
    "lines",
    "grid",
    "geojson",
    "csv",
    "dxf",
    "height",
    "slope",
    "percent",
    "accum",
    "flow",
    "coverage",
    "flags",
}


def install_survey(routes, lookup, outputs):
    gate = asyncio.Semaphore(1)

    async def create(target, tool, args):
        if target.is_file():
            return
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            path = Path(temp) / target.name
            child = await asyncio.create_subprocess_exec(
                str(RUNTIME.parent / "flint-platform-env/bin/python"),
                str(HERE / tool),
                *map(str, args),
                str(path),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
            try:
                _, err = await asyncio.wait_for(child.communicate(), timeout=90)
            except (TimeoutError, asyncio.CancelledError) as error:
                if child.returncode is None:
                    child.kill()
                await child.wait()
                if isinstance(error, asyncio.CancelledError):
                    raise
                raise web.HTTPGatewayTimeout(
                    text="Analysis timed out. Try a larger interval."
                ) from error
            if child.returncode:
                message = err.decode(errors="replace").strip().splitlines()[-1:] or [
                    "Analysis failed"
                ]
                print("Survey:", message[0], flush=True)
                if message[0].startswith("ValueError: Too many"):
                    raise web.HTTPBadRequest(text=message[0][12:])
                raise web.HTTPUnprocessableEntity(
                    text="Check the elevation grid and its coordinate reference."
                )
            os.replace(path, target)

    @routes.get("/survey/{key}/{mode}/{kind}")
    async def survey(request):
        folder = lookup(request)
        params = request.match_info
        kind, mode = params["kind"], params["mode"]
        step = request.query.get("step", "0.25")
        if (
            state(folder) != "Ready"
            or kind not in FORMATS
            or mode not in ("dtm", "smooth", "dsm")
            or (mode == "dsm" and kind in ("flow", "accum"))
        ):
            raise web.HTTPNotFound(text="Unavailable survey layer")
        if (
            not re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,3})?", step)
            or not 0.01 <= float(step) <= 1000
        ):
            raise web.HTTPBadRequest(
                text="Use an interval of 0.01 to 1000 m with up to three decimals."
            )
        files = outputs(folder)
        work = files["dtm"].parent.parent
        paths = [
            files[k] for k in ("dtm", "dsm", "map", "frame", "dense", "ortho", "lines")
        ]
        paths.append(work / "opensfm/reconstruction.json")
        if any(
            p.is_symlink()
            or (
                p not in [files["map"], files["lines"]]
                and not p.resolve().is_relative_to(folder.resolve())
            )
            for p in paths
            if p.exists()
        ):
            raise web.HTTPForbidden()
        if not all(
            files[k].is_file()
            for k in ["map", "dtm", "ortho", "dsm" if mode == "dsm" else "dtm"]
        ):
            raise web.HTTPNotFound(
                text="This project has no compatible elevation data."
            )
        meta = json.loads(files["map"].read_text())
        if not meta.get("metric"):
            raise web.HTTPBadRequest(text="Projected metric data required.")
        if kind == "coverage" and not files["frame"].is_file():
            raise web.HTTPNotFound(text="No calibrated frame")
        signature = [
            (p.name, p.stat().st_mtime_ns, p.stat().st_size)
            for p in paths
            if p.is_file()
        ]
        stamp = hashlib.sha256(repr(signature).encode()).hexdigest()[:16]
        cache = PROJECT / "survey-cache-v1" / folder.name / stamp / mode
        cache.mkdir(parents=True, exist_ok=True)
        grid = cache / "analysis.bin"
        interval = float(step)
        extension = kind if kind in ("lines", "dxf", "geojson", "csv") else "tif"
        name = (
            f"{mode}-{interval:g}m.{kind}"
            if extension != "tif"
            else f"{mode}-{kind}.tif"
        )
        target = grid if kind == "grid" else cache / name
        async with gate:
            await create(
                grid, "survey_grid.py", [work, files["frame"], files["map"], mode]
            )
            if kind != "grid":
                count = interval / meta.get("interval", 1)
                reuse = (
                    mode == "dtm"
                    and abs(count - round(count)) < 1e-7
                    and files["lines"].is_file()
                )
                lines = (
                    files["lines"] if reuse else cache / f"{mode}-{interval:g}m.lines"
                )
                if lines.is_symlink():
                    raise web.HTTPForbidden()
                if reuse and kind == "lines" and abs(count - 1) < 1e-7:
                    target = lines
                else:
                    await create(
                        target,
                        "survey_export.py",
                        [grid, files["map"], lines, interval, kind],
                    )
                if extension != "tif":
                    for old in sorted(
                        (
                            p
                            for p in cache.iterdir()
                            if p.suffix not in (".bin", ".tif") and p.is_file()
                        ),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )[16:]:
                        if old != target:
                            old.unlink()
        return web.FileResponse(
            target,
            headers={
                "Cache-Control": "private, no-cache",
                "Content-Disposition": f'attachment; filename="{target.name}"',
            },
        )
