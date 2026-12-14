"""Flint private processing API. Start one ASGI process and a separate worker."""

import json
import os
import re
import shutil
import subprocess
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


def build_revision():
    try:
        return subprocess.check_output(
            ["git", "-C", str(HERE), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unversioned"


BUILD = build_revision()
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
    ".json": "application/json",
    ".ply": "application/octet-stream",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".glb": "model/gltf-binary",
    ".webp": "image/webp",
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


class OpeningView(Model):
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    vertical_fov_deg: float = Field(default=45, ge=12, le=100)
    reference_aspect: float | None = Field(default=None, ge=0.2, le=5)


class VisualReview(Model):
    assessment: Literal["partial", "reference", "experimental", "conceptual"]
    observation: Label
    comparison: Id
    orbit: Id
    recording: Id | None = None
    renderer: Label
    load_seconds: float = Field(ge=0, le=3600)
    orbit_fps: float | None = Field(default=None, gt=0, le=2000)


class ProductionRender(Model):
    source_job: Id
    model: Id
    camera: OpeningView
    end_camera: OpeningView | None = None
    resolution: Literal["preview", "high", "production"] = "high"
    frames: int = Field(default=1, ge=1, le=72)
    environment: Literal["studio-small-09.hdr", "alder-river.hdr", "daylight.hdr"] = (
        "studio-small-09.hdr"
    )
    mood: Literal["overcast_studio", "golden_hour"] = "overcast_studio"
    exposure: float = Field(default=1, ge=0.05, le=8)
    sun: tuple[float, float, float] = (35, 48, 2.2)


class Priority(Model):
    priority: int = Field(ge=-5, le=5)


class SessionCode(Model):
    code: str = Field(min_length=30, max_length=100)


class Analysis(Model):
    capture: Id


class Reconstruction(Analysis):
    profile: Profile = "standard"
    mask_job: Id | None = None
    max_image_size: int | None = Field(default=None, ge=480, le=3000)
    max_features: int | None = Field(default=None, ge=800, le=10000)


class MaskStudy(Analysis):
    # Normalized top-left, bottom-right of an operator-supplied foreground rectangle.
    rectangle: tuple[float, float, float, float]


class MergeCapture(Model):
    captures: list[Id] = Field(min_length=2, max_length=12)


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


class DenseStudy(Model):
    reconstruction: Id
    resolution: Literal[480, 640, 960] = 640
    georeference: bool = False
    cell_m: float = Field(default=0.5, ge=0.1, le=100)


class VideoFrames(Analysis):
    max_frames: int = Field(default=24, ge=3, le=60)


class GaussianStudy(Model):
    reconstruction: Id
    quality: Literal["preview", "standard", "ultra"] = "standard"
    sh_degree: Literal[0, 1] = 0
    steps: int | None = Field(default=None, ge=500, le=12000, multiple_of=500)
    max_splats: int | None = Field(default=None, ge=5000, le=1000000)
    resume_job: Id | None = None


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


class SiteElement(Model):
    kind: Literal["house", "pool", "wall", "path", "tree"]
    position: tuple[float, float, float]
    yaw: float = Field(default=0, ge=-180, le=180)


class SitePlan(Model):
    survey: Id
    elements: list[SiteElement] = Field(min_length=1, max_length=128)


class MetricScale(Model):
    source_job: Id
    model: Id
    point_a: tuple[float, float, float]
    point_b: tuple[float, float, float]
    distance_mm: float = Field(gt=0, le=100000000)
    reference: Label


class TileStudy(Model):
    survey: Id


class Aerial(Model):
    reconstruction: Id
    cell_m: float = Field(ge=0.1, le=100)
    ground_control: SurveyControl | None = None


class Terrain(Analysis):
    orthophoto: Id | None = None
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
    shape: Literal["cylinder", "tumbler", "bottle"] = "cylinder"
    offset_y_mm: float = Field(default=0, ge=-500, le=500)
    material: Literal["metal", "wood", "leather", "plastic", "matte", "polished"] = (
        "metal"
    )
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
            "native_render": "Flint Stage3D stills up to 3840 × 2160 and bounded HD tours"
            if (
                Path(os.getenv("FLINT_NATIVE_DIR", "/__unconfigured__")) / "render"
            ).is_file()
            else "unavailable",
            "photogrammetry": "COLMAP sparse CPU"
            if os.getenv("FLINT_COLMAP")
            else "unavailable",
            "dense_mvs": "COLMAP CUDA PatchMatch; requires compatible GPU"
            if os.getenv("FLINT_COLMAP")
            else "unavailable",
            "video": "bounded MP4/MOV frame selection",
            "foreground_masks": "GrabCut with operator rectangle, usable by sparse feature extraction",
            "terrain_streaming": "georeferenced overview and independent spatial tiles",
            "rgbd": "registered RGB and calibrated 16-bit axial PNG depth to metric PLY/GLB",
            "aerial": "GPS or ground-control aligned sparse mesh, surface and ortho GeoTIFF",
            "gaussian_training": "experimental Brush Vulkan"
            if os.getenv("FLINT_BRUSH")
            else "unavailable",
            "articulation": "affine covariance transform on a synthetic hinge",
            "terrain": "projected metre GeoTIFF contours, slope, profiles and cut/fill",
            "customization": "dimensioned cylindrical preview",
            "viewer": "WebGL 2 meshes, hybrid splats and PLATEAU. WebGPU photographic meshes on compatible secure clients",
        },
        "unavailable": [
            "native phone poses",
            "certified laser output",
        ],
    }


@app.get("/v1/build")
def build():
    return {"revision": BUILD, "https_url": os.getenv("FLINT_STUDIO_HTTPS", "")}


class PresentationSelection(Model):
    job: Id
    status: Literal["candidate", "approved"]


def presentation_state(conn, project):
    state = {"candidate": None, "approved": None}
    for status in state:
        row = conn.execute(
            "SELECT job FROM presentation_versions WHERE project=? AND status=? ORDER BY seq DESC LIMIT 1",
            (project, status),
        ).fetchone()
        if row:
            state[status] = row[0]
    return state


@app.get("/v1/projects/{project}/presentation")
def selected_presentation(project: OwnedProject):
    with store.db() as conn:
        return presentation_state(conn, project)


@app.post("/v1/projects/{project}/presentation")
def select_presentation(
    body: PresentationSelection, project: OwnedProject, req: Request
):
    with store.db(True) as conn:
        job = one(conn, "jobs", project, body.job)
        if job["state"] != "done" or not visual_files(
            json.loads(job["result"] or '{"files":{}}')
        ):
            raise HTTPException(422, "Select a completed visual resource")
        state = presentation_state(conn, project)
        if body.status == "approved":
            if req.headers.get("authorization") or not req.cookies.get("flint_session"):
                raise HTTPException(
                    403, "Visual approval requires a signed-in Studio operator"
                )
            if state["candidate"] != body.job:
                raise HTTPException(409, "Review the current candidate before approval")
        if state[body.status] != body.job:
            conn.execute(
                "INSERT INTO presentation_versions(project,job,status,created) VALUES(?,?,?,?)",
                (project, body.job, body.status, time.time()),
            )
        return presentation_state(conn, project)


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
                """SELECT id, name, created,
                    EXISTS(SELECT 1 FROM presentation_versions WHERE project=projects.id) AS curated,
                    EXISTS(SELECT 1 FROM presentation_versions WHERE project=projects.id AND status='approved') AS approved
                   FROM projects WHERE app=? ORDER BY approved DESC, curated DESC, created DESC""",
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
        if ext == ".webp" and not (prefix[:4] == b"RIFF" and prefix[8:12] == b"WEBP"):
            raise HTTPException(422, "Invalid WebP header")
        if ext == ".json":
            if os.fstat(temp.fileno()).st_size > 2 << 20:
                raise HTTPException(413, "Metadata JSON exceeds two MiB")
            temp.seek(0)
            try:
                if not isinstance(json.load(temp), (dict, list)):
                    raise HTTPException(422, "Metadata must be a JSON object or array")
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise HTTPException(422, "Invalid metadata JSON") from exc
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
    # Keep fingerprints of older v1 requests when all new options are at their legacy defaults.
    legacy_defaults = {
        "mask_job": None,
        "orthophoto": None,
        "resume_job": None,
        "steps": None,
        "max_splats": None,
        "sh_degree": 0,
        "shape": "cylinder",
        "offset_y_mm": 0,
    }
    for name, value in legacy_defaults.items():
        if spec.get(name) == value:
            spec.pop(name, None)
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
        if spec.get("mask_job"):
            mask = one(conn, "jobs", project, spec["mask_job"])
            src = json.loads(mask["spec"])
            if (
                mask["state"] != "done"
                or src.get("operation") != "masks"
                or src["capture"] != spec["capture"]
            ):
                raise HTTPException(422, "Mask job must match the selected capture")
        if operation in ("scale", "production"):
            source = one(conn, "jobs", project, spec["source_job"])
            result = json.loads(source["result"] or "{}")
            if spec["model"] not in [
                v for k, v in result.get("files", {}).items() if k.endswith(".glb")
            ]:
                raise HTTPException(422, "Choose a GLB from this source job")
        if spec.get("survey"):
            original = one(conn, "jobs", project, spec["survey"])
            result = json.loads(original["result"] or "{}")
            if "survey.glb" not in result.get("files", {}):
                raise HTTPException(422, "Requires a completed georeferenced survey")
        if spec.get("resume_job"):
            previous = one(conn, "jobs", project, spec["resume_job"])
            prior = json.loads(previous["spec"])
            old = json.loads(previous["result"] or "{}")
            target = (
                spec.get("steps")
                or {"preview": 500, "standard": 1500, "ultra": 4500}[spec["quality"]]
            )
            if (
                prior.get("operation") != "gaussian"
                or prior.get("reconstruction") != spec["reconstruction"]
                or prior.get("quality") != spec["quality"]
                or "checkpoint.ply" not in old.get("files", {})
                or target <= old["metrics"]["steps"]
                or prior.get("sh_degree", 0) > spec.get("sh_degree", 0)
            ):
                raise HTTPException(
                    422,
                    "Resume requires a compatible checkpoint, same cameras and a later target",
                )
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


@app.post("/v1/projects/{project}/metric-models", status_code=202)
def scale_model(body: MetricScale, project: OwnedProject):
    return enqueue(project, "scale", body)


@app.post("/v1/projects/{project}/terrain-proposals", status_code=202)
def terrain_proposal(body: SitePlan, project: OwnedProject):
    return enqueue(project, "site_plan", body)


@app.post("/v1/projects/{project}/terrain-tiles", status_code=202)
def tiled_survey(body: TileStudy, project: OwnedProject):
    return enqueue(project, "tiles", body)


@app.post("/v1/projects/{project}/capture-merges", status_code=201)
def merge_captures(body: MergeCapture, project: OwnedProject):
    with store.db() as conn:
        sources = [
            json.loads(one(conn, "captures", project, key)["manifest"])
            for key in dict.fromkeys(body.captures)
        ]
    if (
        len(sources) < 2
        or len(
            {
                (
                    s["kind"],
                    s.get("state"),
                    s.get("coordinate_system"),
                    s.get("vertical_reference"),
                )
                for s in sources
            }
        )
        != 1
    ):
        raise HTTPException(
            422,
            "Choose distinct sessions with compatible object state and coordinate references",
        )
    assets = list(dict.fromkeys(a for s in sources for a in s["assets"]))
    if len(assets) > 240:
        raise HTTPException(422, "Combined capture exceeds the 240 asset limit")
    first = sources[0]
    merged = Capture(
        kind=first["kind"],
        source="Combined original sessions",
        license="Per-source terms preserved in parent sessions",
        assets=assets,
        state=first.get("state"),
        coordinate_system=first.get("coordinate_system"),
        vertical_reference=first.get("vertical_reference"),
        metadata={"parent_captures": list(dict.fromkeys(body.captures))},
    )
    return capture(merged, project)


@app.post("/v1/projects/{project}/foreground-masks", status_code=202)
def foreground_masks(body: MaskStudy, project: OwnedProject):
    x, y, x1, y1 = body.rectangle
    if not 0 <= x < x1 <= 1 or not 0 <= y < y1 <= 1 or (x1 - x) * (y1 - y) > 0.95:
        raise HTTPException(422, "Supply a foreground box with an exterior margin")
    return enqueue(project, "masks", body)


@app.post("/v1/projects/{project}/video-frames", status_code=202)
def video_frames(body: VideoFrames, project: OwnedProject):
    return enqueue(project, "video", body)


@app.post("/v1/projects/{project}/dense-surfaces", status_code=202)
def dense_surface(body: DenseStudy, project: OwnedProject):
    if not os.getenv("FLINT_COLMAP"):
        raise HTTPException(503, "COLMAP unavailable")
    return enqueue(project, "dense", body)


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


@app.post("/v1/projects/{project}/production-renders", status_code=202)
def native_render(body: ProductionRender, project: OwnedProject):
    if not (
        Path(os.getenv("FLINT_NATIVE_DIR", "/__unconfigured__")) / "render"
    ).is_file():
        raise HTTPException(503, "Native renderer unavailable")
    if (body.end_camera is None) != (body.frames == 1) or (
        body.frames > 1 and body.resolution == "production"
    ):
        raise HTTPException(
            422, "Supply one camera for a still or two for a bounded HD tour"
        )
    az, el, power = body.sun
    if not (-360 <= az <= 360 and -90 <= el <= 90 and 0 <= power <= 15):
        raise HTTPException(422, "Invalid sun parameters")
    return enqueue(project, "production", body)


@app.post("/v1/projects/{project}/customizations", status_code=202)
def customize(body: Cylinder, project: OwnedProject):
    return enqueue(project, "customization", body)


def job_view(row, conn=None):
    data = {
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

    metrics = (data["result"] or {}).get("metrics", {})
    op = data["spec"]["operation"]
    if conn is not None and op == "model" and data["spec"].get("capture"):
        manifest = json.loads(
            one(conn, "captures", row["project"], data["spec"]["capture"])["manifest"]
        )
        m = manifest.get("metadata", {})
        data["display"] = {
            "role": m.get("role"),
            "title": m.get("title")
            or {
                "honda": "Honda · exterior RGB-D parcial",
                "concept": "Concepto articulado",
            }.get(m.get("role")),
        }
    category = {
        "reconstruction": "sparse_landmarks",
        "dense": "dense_photographic_mesh",
        "tiles": "tiled_survey",
        "site_plan": "conceptual_survey_proposal",
        "scale": "model_with_reference_scale",
        "video": "selected_frames",
        "gaussian": "gaussian_splats",
        "aerial": "interpolated_surface",
        "customization": "parametric_design",
        "articulation": "synthetic_control",
        "terrain": "elevation_model",
        "depth": "depth_cloud",
        "model": "imported_resource",
    }.get(op, "capture_analysis")
    coverage = metrics.get(
        "supported_cell_fraction",
        metrics.get("georeferencing", {}).get("supported_cell_fraction"),
    )
    data["assessment"] = {
        "representation": category,
        "processing": data["state"],
        "coverage_fraction": coverage,
        "validation": "unreviewed",
        "quality": "intermediate"
        if op in ("analysis", "reconstruction")
        else "unrated",
    }
    if conn is not None:
        review = conn.execute(
            "SELECT id,report FROM visual_reviews WHERE project=? AND job=? ORDER BY created DESC LIMIT 1",
            (row["project"], row["id"]),
        ).fetchone()
        if review:
            info = json.loads(review["report"])
            data["visual_review"] = {"id": review["id"], **info}
            data["assessment"].update(
                quality=info["assessment"], validation="visually_reviewed"
            )
    return data


@app.post("/v1/projects/{project}/jobs/{key}/opening-views", status_code=201)
def opening_view(body: OpeningView, key: Id, project: OwnedProject):
    import math

    direction = [a - b for a, b in zip(body.eye, body.target)]
    if (
        not 1e-9 < math.hypot(*direction) < 1e12
        or not 0.999 < math.hypot(*body.up) < 1.001
        or abs(sum(a * b for a, b in zip(direction, body.up)))
        > 0.9999 * math.hypot(*direction)
    ):
        raise HTTPException(
            422, "Supply a finite camera with an orthogonalizable unit up vector"
        )
    with store.db(True) as conn:
        row = one(conn, "jobs", project, key)
        result = json.loads(row["result"] or "{}")
        if not result or not visual_files(result):
            raise HTTPException(422, "Choose a viewable job")
        encoded = body.model_dump_json(exclude_none=True)
        uid = store.uid()
        conn.execute(
            "INSERT INTO opening_views VALUES(?,?,?,?,?) ON CONFLICT(project,job,camera) DO UPDATE SET created=excluded.created",
            (uid, project, key, encoded, time.time()),
        )
        saved = conn.execute(
            "SELECT id FROM opening_views WHERE project=? AND job=? AND camera=?",
            (project, key, encoded),
        ).fetchone()
        return {"id": saved[0]}


@app.post("/v1/projects/{project}/jobs/{key}/visual-reviews", status_code=201)
def record_visual_review(body: VisualReview, key: Id, project: OwnedProject):
    with store.db(True) as conn:
        row = one(conn, "jobs", project, key)
        if row["state"] not in ("done", "partial"):
            raise HTTPException(409, "Review requires a published result")
        for asset, types in (
            (body.comparison, ("image/png", "image/jpeg")),
            (body.orbit, ("image/webp",)),
            (body.recording, ("video/mp4",)),
        ):
            if (
                asset is not None
                and one(conn, "assets", project, asset)["media"] not in types
            ):
                raise HTTPException(422, "Unexpected evidence media")
        encoded = body.model_dump_json()
        found = conn.execute(
            "SELECT id FROM visual_reviews WHERE project=? AND job=? AND report=?",
            (project, key, encoded),
        ).fetchone()
        if found:
            return {"id": found[0]}
        review_id = store.uid()
        conn.execute(
            "INSERT INTO visual_reviews VALUES(?,?,?,?,?)",
            (review_id, project, key, encoded, time.time()),
        )
        return {"id": review_id}


@app.get("/v1/projects/{project}/jobs")
def jobs(project: OwnedProject):
    with store.db() as conn:
        return [
            job_view(row, conn)
            for row in conn.execute(
                "SELECT * FROM jobs WHERE project=? ORDER BY created DESC LIMIT 200",
                (project,),
            )
        ]


@app.get("/v1/projects/{project}/jobs/{key}")
def job(key: Id, project: OwnedProject):
    with store.db() as conn:
        return job_view(one(conn, "jobs", project, key), conn)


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
    if result.get("scene_profile") == "flint-stage-v1":
        return {"stage.bundle": result["files"]["stage.bundle"]}
    if result.get("scene_profile") == "plateau-twilight-v1":
        return {
            n: k
            for n, k in result["files"].items()
            if n
            in {"manifest.json", "sky_sunset.jpg", "hero_props.bin", "hero_brick.webp"}
            or re.fullmatch(r"c_[0-9]+\.bin|tex_[0-9]+_[0-9]+\.webp", n)
        }
    return {
        n: k
        for n, k in result["files"].items()
        if (
            n.endswith((".glb", ".splat"))
            or n in {"contours.isolines", "contours.geojson"}
            and result["metrics"].get("cartography")
            or n == "model.sh1"
            and "model.splat" in result["files"]
        )
    }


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
        row = one(conn, "jobs", project, key)
        result = json.loads(row["result"])
        spec = json.loads(row["spec"])
        capture = {}
        if spec.get("capture"):
            capture = json.loads(
                one(conn, "captures", project, spec["capture"])["manifest"]
            )
        meta = capture.get("metadata", {})
        presentation = {
            "kind": capture.get("kind"),
            "operation": spec["operation"],
            "appearance": meta.get("appearance")
            if meta.get("appearance") in ("photo", "studio")
            else None,
        }
        saved = conn.execute(
            "SELECT camera FROM opening_views WHERE project=? AND job=? ORDER BY created DESC LIMIT 1",
            (project, key),
        ).fetchone()
        if saved:
            presentation["opening_view"] = json.loads(saved[0])
        presentation["native_still"] = (
            Path(os.getenv("FLINT_NATIVE_DIR", "/__unconfigured__")) / "render"
        ).is_file()
        if (store.ROOT / "lighting/studio-small-09.hdr").is_file():
            presentation["studio_environment"] = "/renderer/v1/studio-small-09.hdr"
        if meta.get("role") in ("residence", "interior"):
            presentation["architectural_light"] = meta["role"]
            if (store.ROOT / "lighting/daylight.hdr").is_file():
                presentation["daylight_environment"] = "/renderer/v1/daylight.hdr"
            views = meta.get("camera_views", {})
            if isinstance(views, dict):
                presentation["camera_views"] = {}
                for name, view in list(views.items())[:12]:
                    if isinstance(name, str) and 0 < len(name) <= 60:
                        try:
                            presentation["camera_views"][name] = (
                                OpeningView.model_validate(view).model_dump(
                                    exclude_none=True
                                )
                            )
                        except ValueError:
                            continue
        if meta.get("role") == "alder-natural":
            presentation["outdoor_profile"] = "alder-natural"
        if meta.get("role") == "honda":
            presentation["appearance"] = "photo"
        if result.get("scene_profile") in ("plateau-twilight-v1", "flint-stage-v1"):
            presentation["scene_profile"] = result["scene_profile"]
        if spec["operation"] == "dense":
            presentation["appearance"] = "photo"
        if isinstance(meta.get("title"), str):
            presentation["title"] = meta["title"][:120]

        if meta.get("role") == "concept" and "model.glb" in result["files"]:
            presentation["rig"] = json.loads(
                (
                    HERE.parents[1] / "docs/research/automotive/concept-rig.json"
                ).read_text()
            )["articulation"]
        if meta.get("role") == "honda":
            presentation["title"] = "Honda · exterior RGB-D parcial"
        if meta.get("role") == "concept":
            presentation["title"] = "Concepto articulado · CC BY 4.0"
        if spec["operation"] == "tiles":
            presentation["survey"] = spec["survey"]
        if "survey.glb" in result["files"]:
            presentation["survey"] = key
        if spec["operation"] == "customization":
            presentation["design"] = {
                k: spec.get(k, 0)
                for k in (
                    "angle_deg",
                    "offset_y_mm",
                    "design_height_mm",
                    "design_width_mm",
                    "rotation_deg",
                )
            }
        fields = {
            "bounds",
            "count",
            "diameter_mm",
            "first",
            "mesh_units",
            "tiles",
            "cartography",
            "height_mm",
            "node",
            "opening_view",
            "pivot",
            "representation",
            "surface",
        }
        return {
            "build": BUILD,
            "version": result["version"],
            "presentation": presentation,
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


@app.get("/renderer/v1/studio-small-09.hdr", include_in_schema=False)
def photographic_environment():
    path = store.ROOT / "lighting/studio-small-09.hdr"
    if not path.is_file():
        raise HTTPException(404, "Studio HDRI unavailable")
    return FileResponse(path, media_type="image/vnd.radiance")


@app.get("/renderer/v1/daylight.hdr", include_in_schema=False)
def architectural_daylight():
    path = store.ROOT / "lighting/daylight.hdr"
    if not path.is_file():
        raise HTTPException(404, "Architectural sky unavailable")
    return FileResponse(path, media_type="image/vnd.radiance")


@app.get("/renderer/v1/alder-river.hdr", include_in_schema=False)
def landscape_environment():
    path = store.ROOT / "lighting/alder-river.hdr"
    if not path.is_file():
        raise HTTPException(404, "Landscape HDRI unavailable")
    return FileResponse(path, media_type="image/vnd.radiance")


@app.get("/renderer/v1/workshop.hdr", include_in_schema=False)
def workshop_environment():
    return FileResponse(
        HERE.parents[1] / "examples/sketches/learn/work_light/workshop.hdr",
        media_type="image/vnd.radiance",
    )


@app.get("/renderer/v1/splats.js", include_in_schema=False)
def splats():
    return FileResponse(HERE.parent / "flint_splats.js", media_type="text/javascript")


app.mount("/three", StaticFiles(directory=HERE / "node_modules/three"), name="three")
