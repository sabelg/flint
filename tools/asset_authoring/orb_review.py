"""Single-photo, given-mesh Stanford-ORB authoring and novel-light evaluation."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .atlas_geometry import raster, vertex_normals
from .fit_capture import linear, norm, srgb
from .hidden_back import Atlas, Scene, embed, image, truth


def frame(root, scene, name):
    meta = json.loads(
        (root / "blender_LDR" / scene / "transforms_test.json").read_text()
    )
    record = next(f for f in meta["frames"] if Path(f["file_path"]).name == name)
    return np.array(record["transform_matrix"]), meta["camera_angle_x"]


def projection(points, faces, pose, fov, size):
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = -xyz[:, 2]
    if np.min(depth) <= 0:
        raise ValueError("Scan crosses the camera plane")
    screen = (
        xyz[:, :2] * [1, -1] * (size / (2 * np.tan(fov / 2) * depth[:, None]))
        + (size - 1) / 2
    )
    return raster(screen, faces, size, 1 / depth)


def photo(root, scene, name, size, mask=False):
    folder = "test_mask" if mask else "test"
    im = Image.open(root / "blender_LDR" / scene / folder / (name + ".png"))
    return np.asarray(
        im.convert("L" if mask else "RGB").resize(
            (size, size), Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS
        )
    )


def scan(obj):
    # Weld spatial clusters while keeping separate UV corners at a chart seam.
    positions, texcoords, indices, uv_indices = [], [], [], []
    with obj.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                positions.append(fields[1:4])
            elif fields[0] == "vt":
                texcoords.append(fields[1:3])
            elif fields[0] == "f":
                pairs = [p.split("/") for p in fields[1:]]
                if len(pairs) != 3:
                    raise ValueError("Expected a triangulated ORB scan")
                indices.extend(int(p[0]) - 1 for p in pairs)
                uv_indices.extend(int(p[1]) - 1 for p in pairs)
    vertices = np.asarray(positions, float)
    keys = np.rint(
        (vertices - vertices.min(0)) * 45 / np.ptp(vertices, axis=0).max()
    ).astype(int)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    centers = np.stack(
        [np.bincount(group, weights=x) / np.bincount(group) for x in vertices.T], axis=1
    )
    uv = np.asarray(texcoords, float)[uv_indices]
    clusters, inverse = np.unique(
        np.column_stack((group[indices], np.rint(uv * 48).astype(int))),
        axis=0,
        return_inverse=True,
    )
    v = centers[clusters[:, 0]]
    u = np.stack(
        [np.bincount(inverse, weights=x) / np.bincount(inverse) for x in uv.T], axis=1
    )
    u[:, 1] = 1 - u[:, 1]
    faces = inverse.reshape(-1, 3)
    tri = v[faces]
    good = (
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        > 1e-12
    )
    return v, np.clip(u, 0, 1), faces[good]


def match_overlap(sample, anchor, shared, covered, xyz, channels):
    """Estimate a per-channel offset only when it transfers across an overlap split."""
    ids = np.flatnonzero(shared)
    offsets = np.zeros(len(channels))
    diagnostics = []
    if len(ids) >= 64:
        coords = xyz[ids]
        axis = int(np.argmax(np.ptp(coords, axis=0)))
        halves = np.array_split(ids[np.argsort(coords[:, axis], kind="stable")], 2)
        for j, ch in enumerate(channels):
            dif = anchor[:, ch].astype(float) - sample[:, ch]
            gains = []
            for train, test in (halves, halves[::-1]):
                guess = np.clip(sample[test, ch] + np.median(dif[train]), 0, 255)
                gains.append(
                    float(
                        np.abs(dif[test]).mean()
                        - np.abs(anchor[test, ch] - guess).mean()
                    )
                )
            if min(gains) > 1:
                offsets[j] = np.median(dif[ids])
            diagnostics.append(gains)
    result = sample.copy()
    for ch, shift in zip(channels, offsets):
        result[covered, ch] = np.rint(np.clip(sample[covered, ch] + shift, 0, 255))
    return result, dict(
        shared=len(ids), offsets=offsets.tolist(), fold_gains=diagnostics
    )


def prepare(
    root,
    scene,
    name,
    maps,
    output,
    size,
    registered=None,
    match_registered=False,
    da3=None,
    refine_da3=False,
    shared_lens=False,
):
    if match_registered and not registered:
        raise ValueError("Matching requires a registered anchor observation")
    if da3 is not None and not registered:
        raise ValueError("DA3 requires an anchor with a registered mesh")
    if (refine_da3 or shared_lens) and da3 is None:
        raise ValueError("DA3 camera options require paired predictions")
    if da3 is None:
        pose, fov = frame(root, scene, name)
    if registered:
        meta = json.loads((registered / "source.json").read_text())
        if scene != meta["scene"] or size != meta["atlas_size"]:
            raise ValueError(
                "Additional views must share the original scan frame and atlas"
            )
        model = Scene.read(registered / "mesh.glb")
        atlas = Atlas(model, size)
        first_pose, first_fov = frame(root, scene, meta["frame"])
        world = atlas.points @ first_pose[:3, :3].T
        faces, uv = atlas.faces, atlas.uv
    else:
        v, uv, faces = scan(root / "ground_truth" / scene / "mesh_blender" / "mesh.obj")
        # Store geometry in the designated input-camera basis. Only the rigid basis changes.
        v = v @ pose[:3, :3]
        model = Scene.empty()
        model.add_mesh("ORB scan", v.tolist(), faces.ravel().tolist())
        prim = model.select(None, 0)
        prim["attributes"]["TEXCOORD_0"] = model.append(uv.tolist(), 5126, "VEC2")
        prim["material"] = 0
        pbr = {}
        model.doc["materials"] = [{"pbrMetallicRoughness": pbr}]
        embed(
            model,
            pbr,
            "baseColorTexture",
            Image.new("RGB", (size, size), (128, 128, 128)),
        )
        atlas = Atlas(model, size)
        world = v @ pose[:3, :3].T
    resolution = 512
    depth_gate = None
    if da3 is None:
        owner, bary = projection(world, faces, pose, fov, resolution)
    else:
        from .da3_registration import registered_view, pinhole

        names = [meta["frame"], name]
        paths = [root / "blender_LDR" / scene / "test" / (n + ".png") for n in names]
        masks = [photo(root, scene, n, resolution, True) > 127 for n in names]
        points = ((world - first_pose[:3, 3]) @ first_pose[:3, :3]) * [1, -1, -1]
        owner, bary, depth_gate, registration = registered_view(
            da3,
            paths,
            points,
            faces,
            pinhole(first_fov, resolution),
            masks,
            refine_da3,
            shared_lens,
        )
    mask = photo(root, scene, name, resolution, True).ravel() > 127
    hit = owner >= 0
    iou = float((hit & mask).sum() / (hit | mask).sum())
    if iou < 0.8:
        raise ValueError(f"Input registration IoU {iou:.3f} below 0.8")
    pix = atlas.pixels(atlas.interpolate(uv, owner, bary))
    accepted = mask[hit] & atlas.surface[pix]
    if depth_gate is not None:
        accepted &= depth_gate[hit]
        if accepted.sum() < 32:
            raise ValueError("Too few depth-consistent second-view samples")
    if registered is None:
        accepted &= atlas.camera_mask(0)[pix]
    ids = pix[accepted]
    counts = np.bincount(ids, minlength=size * size)

    def bake(pixels):
        values = pixels.reshape(-1, 3)[hit][accepted]
        return np.stack(
            [
                np.rint(
                    np.bincount(ids, weights=x, minlength=len(counts))
                    / np.maximum(counts, 1)
                )
                for x in values.T
            ],
            axis=1,
        ).astype("uint8")

    output.mkdir(parents=True)
    (output / "mesh.glb").write_bytes(model.encode())
    image(np.uint8(counts > 0) * 255, size).save(output / "known.png")
    alignment = {}
    for key, src in (("color", "albedo.png"), ("finish", "metal-rough.png")):
        data = np.asarray(
            Image.open(maps / src)
            .convert("RGB")
            .resize((resolution, resolution), Image.Resampling.BILINEAR)
        )
        samples = bake(data)
        if match_registered:
            with Image.open(registered / "known.png") as anchor_mask:
                shared = (np.asarray(anchor_mask).ravel() > 0) & (counts > 0)
            with Image.open(registered / (key + ".png")) as anchor:
                samples, alignment[key] = match_overlap(
                    samples,
                    np.asarray(anchor.convert("RGB")).reshape(-1, 3),
                    shared,
                    counts > 0,
                    atlas.xyz,
                    (0, 1, 2) if key == "color" else (1, 2),
                )
        image(samples, size).save(output / (key + ".png"))
    image(bake(photo(root, scene, name, resolution)), size).save(output / "photo.png")
    (output / "observation.json").write_text(
        json.dumps(dict(mask="known.png", albedo="color.png", metal_rough="finish.png"))
    )
    meta = dict(
        scene=scene,
        frame=name,
        atlas_size=size,
        faces=len(faces),
        input_iou=iou,
        observed=int((counts > 0).sum()),
    )
    if depth_gate is not None:
        meta["da3_registration"] = registration
    if match_registered:
        meta["overlap_alignment"] = alignment
    (output / "source.json").write_text(json.dumps(meta, indent=2))
    print(meta)


def next_pose(root, prepared, risk_file):
    meta = json.loads((prepared / "source.json").read_text())
    scene = meta["scene"]
    pose, _ = frame(root, scene, meta["frame"])
    atlas = Atlas(Scene.read(prepared / "mesh.glb"), meta["atlas_size"])
    world = atlas.points @ pose[:3, :3].T
    with Image.open(risk_file) as im:
        if im.size != (atlas.size, atlas.size) or im.mode != "L":
            raise ValueError("Expected a registered grayscale RGB error atlas")
        risk = np.asarray(im).ravel()
    known = np.asarray(Image.open(prepared / "known.png")).ravel() > 0
    views = []
    for path in sorted((root / "blender_LDR" / scene / "test").glob("*.png")):
        if path.stem == meta["frame"]:
            continue
        transform, angle = frame(root, scene, path.stem)
        owner, bary = projection(world, atlas.faces, transform, angle, 512)
        ids = np.unique(atlas.pixels(atlas.interpolate(atlas.uv, owner, bary)))
        ids = ids[~known[ids] & atlas.surface[ids]]
        views.append(
            dict(frame=path.stem, gain=int(risk[ids].sum()), new_texels=len(ids))
        )
    if not views:
        raise ValueError("No other camera poses")
    return dict(selected=max(views, key=lambda v: v["gain"])["frame"], candidates=views)


def illuminate(environment, normals, view, base, finish):
    """Direct GGX quadrature in the ORB camera frame, with +Z at the left and +Y at the top."""
    env = np.asarray(environment, dtype=float)
    h, w = env.shape[:2]
    radiance = env.reshape(16, h // 16, 32, w // 32, 3).mean((1, 3)).reshape(-1, 3)
    u, v = np.meshgrid(
        (np.arange(32) + 0.5) * 2 * np.pi / 32 - np.pi,
        (np.arange(16) + 0.5) * np.pi / 16,
    )
    light = np.stack(
        (np.sin(u) * np.sin(v), np.cos(v), -np.cos(u) * np.sin(v)), -1
    ).reshape(-1, 3)
    weights = np.sin(v).ravel() * 2 * np.pi**2 / (16 * 32)
    result = np.zeros_like(base)
    for start in range(0, len(view), 256):
        s = slice(start, start + 256)
        n = normals[s]
        eye = view[s]
        half = norm(eye[:, None] + light)
        nl = np.maximum(n @ light.T, 0)
        nv = np.maximum((n * eye).sum(1)[:, None], 1e-4)
        nh = np.maximum((n[:, None] * half).sum(2), 0)
        vh = np.clip((eye[:, None] * half).sum(2), 0, 1)
        a2 = np.maximum(0.08, finish[s, 0:1]) ** 4
        d = a2 / (np.pi * (nh**2 * (a2 - 1) + 1) ** 2)
        vis = 0.5 / np.maximum(
            nl * np.sqrt(a2 + (1 - a2) * nv**2) + nv * np.sqrt(a2 + (1 - a2) * nl**2),
            1e-8,
        )
        metal = finish[s, 1:2]
        f0 = 0.04 * (1 - metal) + base[s] * metal
        fresnel = f0[:, None] + (1 - f0[:, None]) * (1 - vh[:, :, None]) ** 5
        brdf = (1 - fresnel) * base[s, None] * (1 - metal[:, None]) / np.pi + (d * vis)[
            :, :, None
        ] * fresnel
        result[s] = np.einsum("ijk,ij,j,jk->ik", brdf, nl, weights, radiance)
    return result


def score_orb(root, prepared, assets, output):
    import OpenEXR

    meta = json.loads((prepared / "source.json").read_text())
    scene = meta["scene"]
    source = meta["frame"]
    size = meta["atlas_size"]
    input_pose, input_fov = frame(root, scene, source)
    atlas = Atlas(Scene.read(prepared / "mesh.glb"), size)
    world = atlas.points @ input_pose[:3, :3].T
    world_n = vertex_normals(world, atlas.faces)
    known = np.asarray(Image.open(prepared / "known.png")).ravel() > 0
    resolution = 160
    methods = {}
    asset_hashes = {}
    for p in assets:
        label = p.parent.name
        if sum(a.parent.name == label for a in assets) > 1:
            label = p.parent.parent.name + "/" + label
        if label in methods:
            raise ValueError("Each candidate needs a unique method name")
        candidate = Scene.read(p)
        geo = Atlas(candidate, size)
        if not all(
            np.array_equal(getattr(geo, k), getattr(atlas, k))
            for k in ("points", "faces", "uv")
        ):
            raise ValueError(
                "Rebake each candidate on the prepared scan and UV layout before scoring"
            )
        asset_hashes[label] = hashlib.sha256(p.read_bytes()).hexdigest()
        methods[label] = truth(candidate, size)
    records = json.loads(
        (root / "blender_LDR" / scene / "transforms_novel.json").read_text()
    )["frames"]
    source_frames = json.loads(
        (root / "blender_LDR" / scene / "transforms_test.json").read_text()
    )["frames"]
    same_scene = [
        dict(r, scene_name=scene, camera_angle_x=input_fov)
        for r in source_frames
        if Path(r["file_path"]).name != source
    ]
    records = [
        dict(
            scene_name=scene,
            file_path="test/" + source,
            transform_matrix=input_pose,
            camera_angle_x=input_fov,
        ),
        *same_scene,
        *records,
    ]
    exposure = {}
    rows = []
    skipped = []
    output.mkdir(parents=True)
    for record in records:
        target = record["scene_name"]
        name = Path(record["file_path"]).name
        pose = np.array(record["transform_matrix"])
        env = root / "ground_truth" / target / "env_map" / (name + ".exr")
        if (
            not env.exists()
            or not (root / "blender_LDR" / target / "test" / (name + ".png")).exists()
        ):
            skipped.append(dict(scene=target, frame=name))
            continue
        owner, bary = projection(
            world, atlas.faces, pose, record["camera_angle_x"], resolution
        )
        visible = owner >= 0
        mask = photo(root, target, name, resolution, True).ravel() > 127
        reference = photo(root, target, name, resolution).reshape(-1, 3)
        uv = atlas.pixels(atlas.interpolate(atlas.uv, owner, bary))
        keep = mask[visible]
        xyz = atlas.interpolate(world, owner, bary)[keep]
        normals = norm(atlas.interpolate(world_n, owner, bary)[keep] @ pose[:3, :3])
        view = norm((pose[:3, 3] - xyz) @ pose[:3, :3])
        uv = uv[keep]
        loc = np.flatnonzero(visible)[keep]
        chart = atlas.surface[uv]
        observed_chart = known[uv[chart]]
        lighting = OpenEXR.File(str(env)).channels()["RGB"].pixels[:, :, :3]
        row = dict(
            scene=target,
            frame=name,
            input_view=target == scene and name == source,
            novel_light=target != scene,
            newly_visible=int((~observed_chart).sum()),
            mesh_foreground_hits=len(uv),
            silhouette_iou=float((visible & mask).sum() / (visible | mask).sum()),
            scored=int(chart.sum()),
            methods={},
        )
        if not chart.any():
            raise ValueError("Empty registered target")
        for method, (color, mr) in methods.items():
            pred = illuminate(
                lighting, normals, view, linear(color[uv, :3] / 255), mr[uv, 1:3] / 255
            )
            if row["input_view"]:
                truth_linear = linear(reference[loc[chart]] / 255)
                exposure[method] = float(
                    np.clip(
                        (pred[chart] * truth_linear).sum()
                        / max((pred[chart] ** 2).sum(), 1e-8),
                        0.01,
                        100,
                    )
                )
            rgb = np.rint(255 * np.clip(srgb(pred * exposure[method]), 0, 1))
            error = np.abs(rgb[chart] - reference[loc[chart]]).mean(1)
            foreground_prediction = np.zeros_like(reference)
            foreground_prediction[loc] = rgb
            rendered_mae = float(
                np.abs(
                    foreground_prediction[mask].astype(float) - reference[mask]
                ).mean()
            )
            foreground_prediction[loc[~chart]] = 0
            row["methods"][method] = dict(
                rendered_foreground_mae=rendered_mae,
                foreground_mae=float(
                    np.abs(
                        foreground_prediction[mask].astype(float) - reference[mask]
                    ).mean()
                ),
                mae=float(error.mean()),
                observed_mae=(
                    float(error[observed_chart].mean())
                    if observed_chart.any()
                    else None
                ),
                newly_visible_mae=(
                    float(error[~observed_chart].mean())
                    if (~observed_chart).any()
                    else None
                ),
            )
            if row["input_view"] or sum(r["scene"] == target for r in rows) == 0:
                img = np.full_like(reference, 180)
                img[loc] = rgb
                filename = method.replace("/", "-")
                image(img, resolution).save(output / f"{target}-{name}-{filename}.png")
                image(reference, resolution).save(output / f"{target}-{name}-photo.png")
        rows.append(row)
    novel = [r for r in rows if r["novel_light"]]
    if not novel:
        raise ValueError(
            "No independent lighting capture with registered image and HDR probe"
        )
    report = dict(
        source=meta,
        asset_sha256=asset_hashes,
        exposure_from_input=exposure,
        skipped_views=skipped,
        views=rows,
        mean_novel_rendered_foreground_mae={
            m: float(
                np.mean([r["methods"][m]["rendered_foreground_mae"] for r in novel])
            )
            for m in methods
        },
        mean_novel_foreground_mae={
            m: float(np.mean([r["methods"][m]["foreground_mae"] for r in novel]))
            for m in methods
        },
        mean_novel_rgb_mae={
            m: float(np.mean([r["methods"][m]["mae"] for r in novel])) for m in methods
        },
    )
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(report["mean_novel_rgb_mae"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    evaluate = commands.add_parser("score")
    plan = commands.add_parser("next")
    plan.add_argument("--prepared", type=Path, required=True)
    plan.add_argument("--risk", type=Path, required=True)
    for command in (prep, evaluate, plan):
        command.add_argument("root", type=Path)
        command.add_argument("output", type=Path)
    prep.add_argument("--registered", type=Path)
    prep.add_argument(
        "--da3", type=Path, help="Paired DA3 predictions in anchor, target order"
    )
    prep.add_argument(
        "--shared-lens",
        action="store_true",
        help="Use anchor intrinsics when both photographs share the same lens and crop",
    )
    prep.add_argument(
        "--refine-da3",
        action="store_true",
        help="Fit the estimated camera to the target mask",
    )
    prep.add_argument(
        "--match-registered",
        action="store_true",
        help="Align new estimates to shared texels of the registered anchor",
    )
    prep.add_argument("--scene", required=True)
    prep.add_argument("--frame", required=True)
    prep.add_argument("--maps", type=Path, required=True)
    prep.add_argument("--size", type=int, choices=(128, 256, 512, 1024), default=256)
    evaluate.add_argument("--prepared", type=Path, required=True)
    evaluate.add_argument("--asset", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "stage"
        if args.action == "prepare":
            prepare(
                args.root,
                args.scene,
                args.frame,
                args.maps,
                stage,
                args.size,
                args.registered,
                args.match_registered,
                args.da3,
                args.refine_da3,
                args.shared_lens,
            )
        elif args.action == "next":
            stage.mkdir()
            (stage / "report.json").write_text(
                json.dumps(next_pose(args.root, args.prepared, args.risk), indent=2)
            )
        else:
            score_orb(args.root, args.prepared, args.asset, stage)
        stage.rename(args.output)
