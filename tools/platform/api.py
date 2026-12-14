"""Flint private processing API. Start one ASGI process and a separate worker."""

import json
import os
import shutil
import time
from collections import defaultdict, deque
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import store

HERE = Path(__file__).resolve().parent
store.init()
app = FastAPI(
    title="Flint",
    version="1.0",
    openapi_url="/v1/openapi.json",
    docs_url=None,
    redoc_url=None,
)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=os.getenv("FLINT_HOSTS", "localhost,127.0.0.1,testserver").split(","),
)
bearer = HTTPBearer(auto_error=False)
BearerCredential = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
rates = defaultdict(deque)
Id = Annotated[str, StringConstraints(pattern="^[0-9a-f]{32}$")]
Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)
]
Profile = Literal[
    "fast", "mobile", "standard", "ultra", "precision", "geospatial", "custom"
]
Kind = Literal["object", "automotive", "terrain", "architecture"]
TYPES = {
    ".ply": "application/octet-stream",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".glb": "model/gltf-binary",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
    ".dng": "image/x-adobe-dng",
    ".splat": "application/octet-stream",
}


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Project(Model):
    name: Label


class Capture(Model):
    kind: Kind
    assets: list[Id] = Field(min_length=1, max_length=240)
    source: Label
    license: Label
    device: Label | None = None
    state: Label | None = None
    coordinate_system: Label | None = None
    vertical_reference: Label | None = None
    metadata: dict = Field(default_factory=dict)


class Priority(Model):
    priority: int = Field(ge=-5, le=5)


class SessionCode(Model):
    code: str = Field(min_length=30, max_length=100)


class Analysis(Model):
    capture: Id


class Reconstruction(Analysis):
    profile: Profile = "standard"
    max_image_size: int | None = Field(default=None, ge=480, le=3000)
    max_features: int | None = Field(default=None, ge=800, le=10000)


class DepthFrame(Model):
    depth: Id
    color: Id
    fx: float = Field(gt=0)
    fy: float = Field(gt=0)
    cx: float
    cy: float
    camera_to_world: list[tuple[float, float, float, float]] = Field(
        min_length=4, max_length=4
    )


class DepthCapture(Analysis):
    metres_per_unit: float = Field(gt=0, le=1)
    coordinate_system: Label
    frames: list[DepthFrame] = Field(min_length=1, max_length=64)
    pixel_stride: int = Field(default=4, ge=1, le=64)


class GaussianStudy(Model):
    reconstruction: Id
    quality: Literal["preview", "standard", "ultra"] = "standard"


class ControlPoint(Model):
    name: Label
    local_xyz: tuple[float, float, float]
    east_north_height_m: tuple[float, float, float]


class SurveyControl(Model):
    epsg: int = Field(ge=1, le=999999)
    vertical_reference: Label
    source: Label
    fit: list[ControlPoint] = Field(min_length=3, max_length=200)
    check: list[ControlPoint] = Field(min_length=1, max_length=200)


class Aerial(Model):
    reconstruction: Id
    cell_m: float = Field(ge=0.1, le=100)
    ground_control: SurveyControl | None = None


class Terrain(Analysis):
    interval_m: float = Field(gt=0, le=1000)
    vertical_reference: Label
    vertical_rmse_m: float = Field(gt=0)
    vertical_unit: Literal["metre"]
    surface: Literal["DSM", "DTM"]
    platform_polygon_xy: list[tuple[float, float]] | None = Field(
        default=None, min_length=3, max_length=200
    )
    platform_elevation_m: float | None = None


class Cylinder(Model):
    diameter_mm: float = Field(ge=5, le=500)
    height_mm: float = Field(ge=5, le=1000)
    text: str = Field(min_length=1, max_length=80)
    design_width_mm: float = Field(ge=1, le=1000)
    design_height_mm: float = Field(ge=1, le=500)
    angle_deg: float = Field(ge=-180, le=180, default=0)
    material: Literal["metal", "wood", "leather", "plastic"] = "metal"
    logo: Id | None = None
    font: Literal["sans", "serif", "mono"] = "sans"
    rotation_deg: float = Field(ge=-180, le=180, default=0)


@app.middleware("http")
async def bounds(req, call_next):
    size = req.headers.get("content-length")
    upload = req.url.path.endswith("/assets") and req.method == "POST"
    if req.method in ("POST", "PUT", "PATCH"):
        if not size or not size.isdecimal() or req.headers.get("transfer-encoding"):
            return JSONResponse({"detail": "Content-Length required"}, 411)
        if int(size) > (store.UPLOAD_LIMIT if upload else 131072):
            return JSONResponse({"detail": "Request exceeds limit"}, 413)
        if req.headers.get("origin") and req.headers["origin"] != str(
            req.base_url
        ).rstrip("/"):
            return JSONResponse({"detail": "Origin rejected"}, 403)
    now = time.monotonic()
    key = req.client.host if req.client else "local"
    bucket = rates[key]
    while bucket and now - bucket[0] > 60:
        bucket.popleft()
    if len(bucket) >= int(os.getenv("FLINT_REQUESTS_PER_MINUTE", "1200")):
        return JSONResponse({"detail": "Rate limit exceeded"}, 429)
    bucket.append(now)
    response = await call_next(req)
    if req.method in ("POST", "PUT", "PATCH"):
        with store.db() as conn:
            conn.execute(
                "INSERT INTO audit VALUES(?,?,?,?,?)",
                (
                    time.time(),
                    getattr(req.state, "app_id", None),
                    req.method,
                    req.url.path[:256],
                    response.status_code,
                ),
            )
            conn.execute("DELETE FROM audit WHERE time<?", (time.time() - 90 * 86400,))
    response.headers.update(
        {
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        }
    )
    return response


def identity(req: Request, auth: BearerCredential):
    with store.db() as conn:
        if auth:
            row = conn.execute(
                "SELECT id FROM apps WHERE key_hash=?",
                (store.hashed(auth.credentials),),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT app,scope FROM app_tokens WHERE hash=? AND expires>?",
                    (store.hashed(auth.credentials), time.time()),
                ).fetchone()
                if (
                    row
                    and row["scope"] == "read"
                    and req.method != "GET"
                    and not req.url.path.endswith("/viewer-ticket")
                ):
                    raise HTTPException(403, "Read-only token")
        else:
            row = conn.execute(
                "SELECT app FROM sessions WHERE hash=? AND kind='session' AND expires>?",
                (store.hashed(req.cookies.get("flint_session", "")), time.time()),
            ).fetchone()
    if row is None:
        raise HTTPException(401, "Authentication required")
    req.state.app_id = row[0]
    return row[0]


Application = Annotated[str, Depends(identity)]


def owned(project: Id, app_id: Application):
    with store.db() as conn:
        row = conn.execute(
            "SELECT id FROM projects WHERE id=? AND app=?", (project, app_id)
        ).fetchone()
    if not row:
        raise HTTPException(404, "Unknown project")
    return project


OwnedProject = Annotated[str, Depends(owned)]


def one(conn, table, project, key):
    row = conn.execute(
        f"SELECT * FROM {table} WHERE project=? AND id=?", (project, key)
    ).fetchone()
    if not row:
        raise HTTPException(404, "Resource unavailable")
    return dict(row)


@app.get("/health")
def health():
    with store.db() as conn:
        conn.execute("SELECT count(*) FROM jobs").fetchone()
    return {"service": "flint", "api": "v1"}


@app.post("/v1/session")
def login(body: SessionCode, response: Response, request: Request):
    with store.db(True) as conn:
        row = conn.execute(
            "DELETE FROM sessions WHERE hash=? AND kind='code' AND expires>? RETURNING app",
            (store.hashed(body.code), time.time()),
        ).fetchone()
        if not row:
            raise HTTPException(401, "Code expired or invalid")
        key = store.issue_session(conn, row[0], "session", 3600 * 8)
    response.set_cookie(
        "flint_session",
        key,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
        max_age=28800,
    )
    return {"expires_in": 28800}


@app.get("/v1/capabilities")
def capabilities():
    return {
        "api": 1,
        "capture": {"stored": sorted(TYPES), "inspected": ["JPEG", "PNG"]},
        "stable": [
            "projects",
            "immutable assets",
            "capture manifests",
            "persistent jobs",
        ],
        "experimental": {
            "photogrammetry": "COLMAP sparse CPU"
            if os.getenv("FLINT_COLMAP")
            else "unavailable",
            "rgbd": "registered RGB and calibrated 16-bit axial PNG depth to metric PLY/GLB",
            "aerial": "GPS or ground-control aligned sparse mesh, surface and ortho GeoTIFF",
            "gaussian_training": "experimental Brush Vulkan"
            if os.getenv("FLINT_BRUSH")
            else "unavailable",
            "articulation": "affine covariance transform on a synthetic hinge",
            "terrain": "projected metre GeoTIFF contours, slope, profiles and cut/fill",
            "customization": "dimensioned cylindrical preview",
            "viewer": "WebGL 2 GLB and compact splats",
        },
        "unavailable": [
            "dense MVS service",
            "native phone poses",
            "certified laser output",
        ],
    }


@app.post("/v1/projects", status_code=201)
def create_project(body: Project, app_id: Application):
    key = store.uid()
    with store.db(True) as conn:
        conn.execute(
            "INSERT INTO projects VALUES(?,?,?,?)",
            (key, app_id, body.name, time.time()),
        )
    return {"id": key, "name": body.name}


@app.get("/v1/projects")
def projects(app_id: Application):
    with store.db() as conn:
        return [
            dict(r)
            for r in conn.execute(
                "SELECT id,name,created FROM projects WHERE app=? ORDER BY created DESC",
                (app_id,),
            )
        ]


@app.post(
    "/v1/projects/{project}/assets",
    status_code=201,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/octet-stream": {
                    "schema": {"type": "string", "format": "binary"}
                }
            },
        }
    },
)
async def upload(
    request: Request,
    name: Annotated[str, Query(min_length=1, max_length=180)],
    project: OwnedProject,
):
    ext = Path(name).suffix.lower()
    if (
        Path(name).name != name
        or ext not in TYPES
        or any(ord(c) < 32 or c in "\\/" for c in name)
    ):
        raise HTTPException(422, "Unsupported file name or media type")
    if shutil.disk_usage(store.ROOT).free < store.FREE_RESERVE + store.UPLOAD_LIMIT:
        raise HTTPException(507, "Insufficient storage")
    with NamedTemporaryFile(dir=store.ROOT / "tmp") as temp:
        async for chunk in request.stream():
            if temp.tell() + len(chunk) > store.UPLOAD_LIMIT:
                raise HTTPException(413, "Upload too large")
            temp.write(chunk)
        if not temp.tell():
            raise HTTPException(422, "Empty file")
        temp.flush()
        temp.seek(0)
        prefix = temp.read(32)
        signatures = {
            "image/jpeg": (b"\xff\xd8\xff",),
            "image/png": (b"\x89PNG\r\n\x1a\n",),
            "image/tiff": (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"),
            "model/gltf-binary": (b"glTF",),
        }
        signatures["image/x-adobe-dng"] = signatures["image/tiff"]
        if TYPES[ext] in signatures and not prefix.startswith(signatures[TYPES[ext]]):
            raise HTTPException(422, "Header and declared media disagree")
        if ext == ".ply" and not prefix.startswith((b"ply\r\n", b"ply\n")):
            raise HTTPException(422, "Invalid PLY header")
        if ext == ".splat" and os.fstat(temp.fileno()).st_size % 32:
            raise HTTPException(422, "Invalid splat record length")
        try:
            with store.db(True) as conn:
                key = store.register(conn, project, Path(temp.name), name, TYPES[ext])
        except ValueError as exc:
            raise HTTPException(413, str(exc)) from exc
    return {"id": key, "name": name}


@app.post("/v1/projects/{project}/captures", status_code=201)
def capture(body: Capture, project: OwnedProject):
    with store.db(True) as conn:
        for key in body.assets:
            one(conn, "assets", project, key)
        previous = conn.execute(
            "SELECT id FROM captures WHERE project=? AND manifest=?",
            (project, body.model_dump_json()),
        ).fetchone()
        if previous:
            return {"id": previous["id"], "version": 1}
        key = store.uid()
        conn.execute(
            "INSERT INTO captures VALUES(?,?,?,?)",
            (key, project, body.model_dump_json(), time.time()),
        )
    return {"id": key, "version": 1}


@app.get("/v1/projects/{project}/captures/{key}")
def capture_manifest(key: Id, project: OwnedProject):
    with store.db() as conn:
        row = one(conn, "captures", project, key)
        manifest = json.loads(row["manifest"])
        manifest["files"] = [
            one(conn, "assets", project, a) for a in manifest["assets"]
        ]
    return {"id": key, "version": 1, "created": row["created"], **manifest}


def enqueue(project, operation, body):
    spec = {"operation": operation, **body.model_dump()}
    with store.db(True) as conn:
        if "capture" in spec:
            one(conn, "captures", project, spec["capture"])
        if "reconstruction" in spec:
            source = one(conn, "jobs", project, spec["reconstruction"])
            parent = json.loads(source["spec"])
            if source["state"] != "done" or parent["operation"] != "reconstruction":
                raise HTTPException(
                    422, "Requires a completed photographic reconstruction"
                )
            spec["capture"] = parent["capture"]
        if spec.get("logo"):
            one(conn, "assets", project, spec["logo"])
        encoded = json.dumps(spec, sort_keys=True)
        generation = 3 if operation == "gaussian" else 2
        fingerprint = store.digest(f"pipeline-v{generation}:{encoded}".encode())
        row = conn.execute(
            "SELECT id,state FROM jobs WHERE project=? AND fingerprint=?",
            (project, fingerprint),
        ).fetchone()
        if row:
            return dict(row)
        if (
            conn.execute(
                "SELECT count(*) FROM jobs WHERE project=? AND state IN ('queued','running')",
                (project,),
            ).fetchone()[0]
            >= 20
        ):
            raise HTTPException(429, "Project queue full")
        key = store.uid()
        conn.execute(
            "INSERT INTO jobs(id,project,fingerprint,spec,state,stage,created) VALUES(?,?,?,?,?,?,?)",
            (key, project, fingerprint, encoded, "queued", "queued", time.time()),
        )
    return {"id": key, "state": "queued"}


@app.post("/v1/projects/{project}/depth-clouds", status_code=202)
def depth_cloud(body: DepthCapture, project: OwnedProject):
    return enqueue(project, "depth", body)


@app.post("/v1/projects/{project}/gaussian-splats", status_code=202)
def gaussian_study(body: GaussianStudy, project: OwnedProject):
    if not os.environ.get("FLINT_BRUSH"):
        raise HTTPException(503, "GPU training unavailable")
    return enqueue(project, "gaussian", body)


@app.post("/v1/projects/{project}/models", status_code=202)
def import_model(body: Analysis, project: OwnedProject):
    return enqueue(project, "model", body)


@app.post("/v1/projects/{project}/articulation-control", status_code=202)
def control_model(project: OwnedProject):
    return enqueue(project, "articulation", Model())


@app.post("/v1/projects/{project}/analysis", status_code=202)
def analysis(body: Analysis, project: OwnedProject):
    return enqueue(project, "analysis", body)


@app.post("/v1/projects/{project}/reconstructions", status_code=202)
def reconstruct(body: Reconstruction, project: OwnedProject):
    custom = body.max_image_size is not None or body.max_features is not None
    if custom != (body.profile == "custom"):
        raise HTTPException(
            422, "Custom profile requires explicit image size or feature count"
        )
    if not os.getenv("FLINT_COLMAP"):
        raise HTTPException(503, "COLMAP unavailable")
    return enqueue(project, "reconstruction", body)


@app.post("/v1/projects/{project}/aerial-surfaces", status_code=202)
def aerial(body: Aerial, project: OwnedProject):
    return enqueue(project, "aerial", body)


@app.post("/v1/projects/{project}/terrains", status_code=202)
def terrain(body: Terrain, project: OwnedProject):
    if (body.platform_polygon_xy is None) != (body.platform_elevation_m is None):
        raise HTTPException(422, "Provide both proposal polygon and target elevation")
    if body.interval_m < 2 * body.vertical_rmse_m:
        raise HTTPException(422, "Interval below twice the supplied vertical RMSE")
    return enqueue(project, "terrain", body)


@app.post("/v1/projects/{project}/customizations", status_code=202)
def customize(body: Cylinder, project: OwnedProject):
    return enqueue(project, "customization", body)


def job_view(row):
    return {
        k: json.loads(row[k]) if k in ("result", "spec") and row[k] else row[k]
        for k in (
            "id",
            "state",
            "stage",
            "created",
            "attempts",
            "spec",
            "result",
            "error",
        )
    }


@app.get("/v1/projects/{project}/jobs")
def jobs(project: OwnedProject):
    with store.db() as conn:
        return [
            job_view(row)
            for row in conn.execute(
                "SELECT * FROM jobs WHERE project=? ORDER BY created DESC LIMIT 200",
                (project,),
            )
        ]


@app.get("/v1/projects/{project}/jobs/{key}")
def job(key: Id, project: OwnedProject):
    with store.db() as conn:
        return job_view(one(conn, "jobs", project, key))


@app.put("/v1/projects/{project}/jobs/{key}/priority")
def set_priority(body: Priority, key: Id, project: OwnedProject):
    with store.db(True) as conn:
        if one(conn, "jobs", project, key)["state"] != "queued":
            raise HTTPException(409, "Only queued work can be reprioritized")
        conn.execute(
            "INSERT OR REPLACE INTO job_priorities VALUES(?,?)", (key, body.priority)
        )
    return {"id": key, "priority": body.priority}


@app.post("/v1/projects/{project}/jobs/{key}/{action}")
def control(
    key: Id, action: Literal["cancel", "retry", "viewer-ticket"], project: OwnedProject
):
    with store.db(True) as conn:
        row = one(conn, "jobs", project, key)
        if (
            action == "viewer-ticket"
            and row["state"] in ("done", "partial")
            and visual_files(json.loads(row["result"]))
        ):
            secret = store.token()
            conn.execute("DELETE FROM tickets WHERE expires<=?", (time.time(),))
            conn.execute(
                "INSERT INTO tickets VALUES(?,?,?,?)",
                (store.hashed(secret), project, key, time.time() + 300),
            )
            return {"viewer": f"/viewer/v1/{project}/{key}#{secret}", "expires_in": 300}
        allowed = (
            ("queued", "running") if action == "cancel" else ("failed", "cancelled")
        )
        if action == "viewer-ticket" or row["state"] not in allowed:
            raise HTTPException(409, "Operation unavailable in current state")
        state = "cancelled" if action == "cancel" else "queued"
        conn.execute(
            "UPDATE jobs SET state=?,stage=?,error=NULL WHERE id=?", (state, state, key)
        )
        return {"state": state}


@app.get("/v1/projects/{project}/assets/{key}")
def download(
    project: Id,
    key: Id,
    req: Request,
    auth: BearerCredential,
):
    ticket = req.headers.get("X-Flint-Viewer")
    with store.db() as conn:
        if ticket:
            row = conn.execute(
                """SELECT result FROM tickets JOIN jobs ON jobs.id=tickets.job WHERE hash=?
                             AND tickets.project=? AND expires>?""",
                (store.hashed(ticket), project, time.time()),
            ).fetchone()
            if not row or key not in visual_files(json.loads(row[0])).values():
                raise HTTPException(404, "Resource unavailable")
        else:
            owned(project, identity(req, auth))
        asset = one(conn, "assets", project, key)
    return FileResponse(
        store.ROOT / "blobs" / asset["digest"],
        media_type=asset["media"],
        filename=asset["name"],
    )


def visual_files(result):
    return {n: k for n, k in result["files"].items() if n.endswith((".glb", ".splat"))}


@app.get("/v1/view/{project}/{key}")
def view_manifest(project: Id, key: Id, req: Request):
    with store.db() as conn:
        row = conn.execute(
            "SELECT 1 FROM tickets WHERE hash=? AND project=? AND job=? AND expires>?",
            (
                store.hashed(req.headers.get("X-Flint-Viewer", "")),
                project,
                key,
                time.time(),
            ),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Viewer ticket unavailable")
        result = json.loads(one(conn, "jobs", project, key)["result"])
        fields = {
            "bounds",
            "count",
            "diameter_mm",
            "first",
            "mesh_units",
            "node",
            "opening_view",
            "pivot",
            "representation",
            "surface",
        }
        return {
            "version": result["version"],
            "files": visual_files(result),
            "metrics": {k: v for k, v in result["metrics"].items() if k in fields},
        }


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(HERE / "web/index.html")


@app.get("/docs", include_in_schema=False)
def docs():
    return FileResponse(HERE / "web/docs.html")


@app.get("/viewer/v1/{project}/{key}", include_in_schema=False)
def viewer(project: Id, key: Id):
    return FileResponse(HERE / "web/viewer.html")


from fastapi.staticfiles import StaticFiles

app.mount("/ui", StaticFiles(directory=HERE / "web"), name="ui")


@app.get("/sdk/v1/flint-viewer.js", include_in_schema=False)
def sdk():
    return FileResponse(HERE / "web/sdk.js", media_type="text/javascript")


@app.get("/renderer/v1/splats.js", include_in_schema=False)
def splats():
    return FileResponse(HERE.parent / "flint_splats.js", media_type="text/javascript")


app.mount("/three", StaticFiles(directory=HERE / "node_modules/three"), name="three")
