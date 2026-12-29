"""Experimental orthoprojection on supported sparse triangles. No ground classification."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import rasterio
import trimesh
from PIL import Image, ImageOps
from rasterio.transform import from_origin
from rasterio.warp import transform
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.transform import Rotation

OUT = Path("output")


def similarity(src, dst):
    a, b = src - src.mean(0), dst - dst.mean(0)
    u, s, vh = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ vh))
    rot = (u * np.array([1, 1, sign])) @ vh
    if s[0] <= 0 or s[1] < s[0] * 0.001:
        raise ValueError("Reference geometry does not constrain a similarity transform")
    scale = float((s @ [1, 1, sign]) / (a * a).sum())
    return scale, rot, dst.mean(0) - scale * src.mean(0) @ rot


def ground_alignment(control):
    crs = rasterio.crs.CRS.from_epsg(control["epsg"])
    if not crs.is_projected or abs(crs.linear_units_factor[1] - 1.0) > 1e-9:
        raise ValueError("Ground coordinates must use a projected CRS with metre units")
    fit, check = control["fit"], control["check"]
    for key in ("name", "local_xyz", "east_north_height_m"):
        values = [
            str(row[key]) if key == "name" else tuple(row[key]) for row in fit + check
        ]
        if len(set(values)) != len(values):
            raise ValueError("Use distinct control and check points")

    def arrays(rows):
        return [
            np.array([row[key] for row in rows], float)
            for key in ("local_xyz", "east_north_height_m")
        ]

    scale, rot, offset = similarity(*arrays(fit))
    source, target = arrays(check)
    residual = scale * source @ rot + offset - target
    return (
        scale,
        rot,
        offset,
        crs.to_string(),
        {
            "vertical_reference": control["vertical_reference"],
            "reference": "supplied ground control",
            "reference_source": control["source"],
            "fit_ground_points": len(fit),
            "ground_checkpoints": len(check),
            "ground_horizontal_rmse_m": float(
                np.sqrt(np.mean(np.sum(residual[:, :2] ** 2, axis=1)))
            ),
            "ground_vertical_rmse_m": float(np.sqrt(np.mean(residual[:, 2] ** 2))),
            "checkpoint_residuals_m": {
                r["name"]: d.tolist() for r, d in zip(check, residual)
            },
            "terrain_accuracy": "residuals at supplied checkpoints only",
        },
    )


def gps_alignment(views):
    if len(views) < 8:
        raise ValueError(
            "At least eight registered geotagged views with altitude required"
        )
    lon, lat, alt = np.array(
        [[v[0]["longitude"], v[0]["latitude"], v[0]["altitude_exif_m"]] for v in views]
    ).T
    zone = min(60, int(np.floor((np.median(lon) + 180) / 6)) + 1)
    crs = f"EPSG:{(32600 if np.median(lat) >= 0 else 32700) + zone}"
    east, north = transform("EPSG:4326", crs, lon.tolist(), lat.tolist())
    gps = np.column_stack((east, north, alt))
    centres = np.array([v[3] for v in views])
    check = np.arange(len(gps)) % 4 == 2
    scale, rot, offset = similarity(centres[~check], gps[~check])
    residual = scale * centres[check] @ rot + offset - gps[check]
    xy_rmse = float(np.sqrt(np.mean(np.sum(residual[:, :2] ** 2, axis=1))))
    z_rmse = float(np.sqrt(np.mean(residual[:, 2] ** 2)))
    span = np.ptp(gps[:, :2], axis=0).max()
    if xy_rmse > span * 0.15 or z_rmse > span * 0.15:
        raise ValueError(
            "Held-out camera GPS alignment inconsistent with flight extent"
        )
    return (
        scale,
        rot,
        offset,
        crs,
        {
            "vertical_reference": "EXIF altitude, datum unknown",
            "check_cameras": int(check.sum()),
            "camera_gps_horizontal_rmse_m": xy_rmse,
            "camera_gps_vertical_rmse_m": z_rmse,
            "ground_checkpoints": 0,
            "terrain_accuracy": "unknown",
            "reference": "camera GPS only",
        },
    )


def aerial(spec, inputs, dense_points=None):
    previous = spec["derived"]
    report = json.loads(Path(previous["capture.json"]).read_text())
    frames = {r["sfm_name"]: r for r in report["images"] if r.get("sfm_name")}
    paths = {r["id"]: r["path"] for r in inputs}
    with zipfile.ZipFile(previous["cameras.zip"]) as archive:

        def lines(name):
            return [
                s
                for s in archive.read(name).decode().splitlines()
                if not s.startswith("#")
            ]

        rows = lines("images.txt")[::2]
        cameras = {int(s.split()[0]): s.split()[1:] for s in lines("cameras.txt")}
        points = np.loadtxt(
            io.BytesIO(archive.read("points3D.txt")), usecols=(1, 2, 3, 7), ndmin=2
        )
    control = spec.get("ground_control")
    views = []
    for row in sorted(rows, key=lambda s: s.split()[-1]):
        tokens = row.split()
        fr = frames[tokens[-1]]
        if not control and not all(
            k in fr for k in ("latitude", "longitude", "altitude_exif_m")
        ):
            continue
        cam = cameras[int(tokens[8])]
        if cam[0] != "SIMPLE_RADIAL":
            raise ValueError("Unsupported projection")
        w, x, y, z = map(float, tokens[1:5])
        rot = Rotation.from_quat([x, y, z, w]).as_matrix()
        t = np.asarray(tokens[5:8], float)
        views.append((fr, rot, t, -t @ rot, list(map(float, cam[1:]))))
    if not views:
        raise ValueError("At least one registered source photograph required")
    if control:
        scale, rot, offset, crs, evidence = ground_alignment(control)
    else:
        scale, rot, offset, crs, evidence = gps_alignment(views)
    sample = (
        points[points[:, 3] <= 2, :3]
        if dense_points is None
        else dense_points[:: max(1, int(np.ceil(len(dense_points) / 60000)))]
    )
    p = sample * scale @ rot + offset
    if len(p) < 30:
        raise ValueError("Insufficient supported landmarks")
    # Clip isolated horizontal outliers. Refuse large faces across gaps.
    p = p[
        np.all(
            (p[:, :2] >= np.quantile(p[:, :2], 0.005, axis=0))
            & (p[:, :2] <= np.quantile(p[:, :2], 0.995, axis=0)),
            axis=1,
        )
    ]
    tri = Delaunay(p[:, :2])
    base = p[tri.simplices, :2]
    spacing = float(np.median(cKDTree(p[:, :2]).query(p[:, :2], k=2)[0][:, 1]))
    supported = np.linalg.norm(base - np.roll(base, 1, axis=1), axis=2).max(1) <= max(
        0.1, spacing * 8
    )
    low, high = p[:, :2].min(0), p[:, :2].max(0)
    cell = max(spec["cell_m"], max(high - low) / 768)
    width, height = np.ceil((high - low) / cell).astype(int)
    grid = from_origin(low[0], high[1], cell, cell)
    rr, cc = np.indices((height, width))
    xx, yy = grid * (cc + 0.5, rr + 0.5)
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    face = tri.find_simplex(xy)
    valid = (face >= 0) & supported[face]
    if not valid.any():
        raise ValueError("No supported raster cells")
    f = face[valid]
    bary = np.einsum(
        "nij,nj->ni", tri.transform[f, :2], xy[valid] - tri.transform[f, 2]
    )
    weights = np.column_stack((bary, 1 - bary.sum(1)))
    z = (p[tri.simplices[f], 2] * weights).sum(1)
    world = (np.column_stack((xy[valid], z)) - offset) @ rot.T / scale
    color = np.zeros((len(z), 3), np.uint8)
    quality = np.full(len(z), -np.inf)
    for fr, R, t, eye, cam in views:
        W, H, focal, cx, cy, k = cam
        q = world @ R.T + t
        uv = q[:, :2] / np.maximum(1e-7, q[:, 2:])
        radial = (uv * uv).sum(1)
        uv *= focal * (1 + k * radial[:, None])
        uv += [cx, cy]
        score = -radial - 0.002 * np.linalg.norm(q, axis=1)
        use = (
            (q[:, 2] > 0)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < W - 1)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < H - 1)
            & (score > quality)
        )
        if use.any():
            with Image.open(paths[fr["asset"]], formats=("JPEG", "PNG")) as im:
                if im.width * im.height > 32_000_000:
                    raise ValueError("Oversize photograph")
                rgb = np.asarray(
                    ImageOps.exif_transpose(im)
                    .convert("RGB")
                    .resize((int(W), int(H)), Image.Resampling.LANCZOS)
                )
            col, row = uv[use].astype(int).T
            color[use] = rgb[row, col]
            quality[use] = score[use]
    ds = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "crs": crs,
        "transform": grid,
        "compress": "deflate",
    }
    elevation = np.full(height * width, -9999, np.float32)
    elevation[valid] = z
    with rasterio.open(
        OUT / "surface.tif", "w", count=1, dtype="float32", nodata=-9999, **ds
    ) as dst:
        dst.write(elevation.reshape(height, width), 1)
        dst.update_tags(
            vertical_reference=evidence["vertical_reference"],
            product="Sparse interpolated visible surface"
            if dense_points is None
            else "Photographic dense surface",
        )
    rgb = np.zeros((height * width, 3), np.uint8)
    rgb[valid] = color
    mask = np.zeros(height * width, np.uint8)
    mask[valid] = 255 * np.isfinite(quality)
    with rasterio.open(
        OUT / "orthomosaic.tif", "w", count=4, dtype="uint8", photometric="RGB", **ds
    ) as dst:
        dst.write(
            np.dstack(
                (rgb.reshape(height, width, 3), mask.reshape(height, width))
            ).transpose(2, 0, 1)
        )
        dst.colorinterp = tuple(
            rasterio.enums.ColorInterp[n] for n in ["red", "green", "blue", "alpha"]
        )
    origin = p.mean(0)
    vertices = (p - origin)[:, [0, 2, 1]]
    vertices[:, 2] *= -1
    # Delaunay triangles are counter-clockwise in east/north, producing upward normals in this basis.
    mesh = trimesh.Trimesh(vertices, tri.simplices[supported], process=False)
    uv = (p[:, :2] - [low[0], high[1] - height * cell]) / [width * cell, height * cell]
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, image=Image.fromarray(rgb.reshape(height, width, 3))
    )
    mesh.export(OUT / "survey.glb")
    return {
        "representation": "orthoprojected sparse visible surface"
        if dense_points is None
        else "dense photographic visible surface",
        "mesh_units": "m",
        "crs": crs,
        **evidence,
        "origin_easting_northing_height": origin.tolist(),
        "grid_spacing_m": cell,
        "supported_cell_fraction": float(valid.mean()),
    }


def terrain_tiles(spec, inputs):
    """Package a prior metric survey with a coarse overview and independently cropped tiles."""
    mesh = trimesh.load(
        spec["survey_path"], file_type="glb", force="mesh", process=False
    )
    vertices, faces, uv = (
        np.asarray(mesh.vertices),
        np.asarray(mesh.faces),
        np.asarray(mesh.visual.uv),
    )
    mat = mesh.visual.material
    atlas = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if atlas is None:
        raise ValueError("Survey lacks an orthophoto texture")
    atlas = atlas.convert("RGB")
    if not len(faces):
        raise ValueError("Empty terrain")
    lo = vertices.min(0)
    span = np.maximum(vertices.max(0) - lo, 1e-8)
    cells = np.clip(((vertices[faces].mean(1) - lo) / span * 4).astype(int), 0, 3)
    tile_ids = cells[:, 0] + 4 * cells[:, 2]
    tiles = []
    for t in np.unique(tile_ids):
        used, idx = np.unique(faces[tile_ids == t], return_inverse=True)
        u = uv[used]
        pixels = u * [atlas.width, atlas.height]
        lower = np.maximum(0, np.floor(pixels.min(0) - 1)).astype(int)
        upper = np.minimum(
            [atlas.width, atlas.height], np.ceil(pixels.max(0) + 1)
        ).astype(int)
        if np.any(upper <= lower):
            continue
        cropped = atlas.crop(
            (lower[0], atlas.height - upper[1], upper[0], atlas.height - lower[1])
        )
        tile = trimesh.Trimesh(vertices[used], idx.reshape(-1, 3), process=False)
        tile.visual = trimesh.visual.TextureVisuals(
            uv=(pixels - lower) / (upper - lower), image=cropped
        )
        file = f"tile-{int(t)}.glb"
        tile.export(OUT / file)
        tiles.append({"file": file, "bounds": tile.bounds.tolist()})
    # Cluster adjacent vertices for the navigation overview. Full tiles preserve the measured surface.
    _, idx = np.unique(
        np.floor((vertices - lo) / span * [86, 24, 86]).astype(int),
        axis=0,
        return_inverse=True,
    )
    counts = np.bincount(idx)

    def average(values):
        return np.column_stack(
            [np.bincount(idx, weights=col) / counts for col in values.T]
        )

    mapped = idx[faces]
    keep = (
        (mapped[:, 0] != mapped[:, 1])
        & (mapped[:, 1] != mapped[:, 2])
        & (mapped[:, 0] != mapped[:, 2])
    )
    overview = trimesh.Trimesh(average(vertices), mapped[keep], process=False)
    atlas.thumbnail((512, 512))
    overview.visual = trimesh.visual.TextureVisuals(uv=average(uv), image=atlas)
    overview.export(OUT / "overview.glb")
    return {
        "representation": "multiresolution photographic survey",
        "mesh_units": "m",
        "tiles": tiles,
        "overview_faces": len(overview.faces),
        "source_faces": len(faces),
        **spec["survey_evidence"],
    }


def site_plan(spec, inputs):
    presets = json.loads(Path("/engine/site-elements.json").read_text())
    scene = trimesh.load_scene(spec["survey_path"], file_type="glb", process=False)
    lo, hi = scene.bounds
    for i, placement in enumerate(spec["elements"]):
        pos = np.asarray(placement["position"], float)
        if np.any(pos < lo - 0.5) or np.any(pos > hi + 0.5):
            raise ValueError("Placement outside survey bounds")
        for index, (shape, dimensions, center, color) in enumerate(
            presets[placement["kind"]]["parts"]
        ):
            if shape == "box":
                mesh = trimesh.creation.box(dimensions)
            elif shape == "sphere":
                mesh = trimesh.creation.icosphere(subdivisions=2)
                mesh.apply_scale(np.asarray(dimensions) / 2)
            else:
                mesh = trimesh.creation.cylinder(
                    radius=dimensions[0] / 2, height=dimensions[1], sections=24
                )
                mesh.apply_transform(
                    trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
                )
            mesh.visual.face_colors = list(bytes.fromhex(color[1:])) + [255]
            mesh.apply_translation(center)
            mesh.apply_transform(
                trimesh.transformations.rotation_matrix(
                    np.radians(placement["yaw"]), [0, 1, 0]
                )
            )
            mesh.apply_translation(pos)
            scene.add_geometry(mesh, node_name=f"{placement['kind']}_{i}_{index}")
    scene.export(OUT / "proposal.glb")
    (OUT / "operations.json").write_text(
        json.dumps(
            {"version": 1, "survey": spec["survey"], "elements": spec["elements"]}
        )
    )
    return {
        "representation": "conceptual site proposal",
        "mesh_units": "m",
        "original_survey": spec["survey"],
        "placements": len(spec["elements"]),
        **spec["survey_evidence"],
    }
