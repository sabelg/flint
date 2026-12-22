"""Offline material variants, calibrated reference transfer, and relighting review."""

import io
import json
import math
import tempfile
from pathlib import Path

from acvd.scene import Scene
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .native import run
from .stages import embedded_png


def unit(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError("expected a number from zero to one")
    return value


def image_from_texture(scene, mapping):
    texture = scene.entry("textures", mapping["index"])
    image = scene.entry("images", texture["source"])
    view = scene.entry("bufferViews", image["bufferView"])
    start = view.get("byteOffset", 0)
    data = scene.binary[start : start + view["byteLength"]]
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("RGBA")


def embed(scene, pbr, slot, image):
    mapping = pbr.get(slot, {})
    sampler = None
    if "index" in mapping:
        index = mapping["index"]
        texture = scene.entry("textures", index)
        sampler = texture.get("sampler")

        # Standard glTF material texture bindings contain an index. Preserve any
        # shared binding, including normal and occlusion maps on the same image.
        def count_bindings(obj):
            if isinstance(obj, list):
                return sum(count_bindings(item) for item in obj)
            if isinstance(obj, dict):
                return int(obj.get("index") == index) + sum(
                    count_bindings(v) for v in obj.values()
                )
            return 0

        image_id = texture["source"]
        users = sum(t.get("source") == image_id for t in scene.doc["textures"])
        if (
            not scene.doc.get("extensionsUsed")
            and users == 1
            and count_bindings(scene.doc["materials"]) == 1
        ):
            embedded_png(scene, image, replace_image=image_id)
            scene.compact()
            return
    pbr[slot] = dict(mapping, index=embedded_png(scene, image, sampler))


def image_file(path, mode):
    with Image.open(path) as im:
        return im.convert(mode)


def project(a, work, scene, pbr, base, mr):
    spec = json.loads(a.reference.read_text())
    side = base.width
    if not 2 <= side <= 4096 or base.height != side:
        raise ValueError("projection requires a square base atlas up to 4096 pixels")
    if mr.size != base.size:
        raise ValueError(
            "material and base atlases must share dimensions for projection"
        )
    folder = a.reference.parent
    obs = image_file(folder / spec["albedo"], "RGBA")
    if obs.width != obs.height or not 8 <= obs.width <= 4096:
        raise ValueError("expected a square reference image, 8 to 4096 pixels")
    if "mask" in spec:
        with Image.open(folder / spec["mask"]) as mask:
            alpha = (
                mask.getchannel("A")
                if "A" in mask.getbands() and mask.getchannel("A").getextrema()[0] < 255
                else mask.convert("L")
            )
            if alpha.size != obs.size:
                raise ValueError("mask dimensions differ from the observation")
            obs.putalpha(ImageChops.multiply(obs.getchannel("A"), alpha))
    if obs.getchannel("A").getextrema()[1] < 192:
        raise ValueError("reference contains no selected pixels")
    center = spec["center"]
    angles = spec["azimuth_deg"], spec["elevation_deg"]
    width = spec["width_m"]
    distance = spec.get("camera_distance_m", 0)
    tolerance = spec.get("depth_tolerance_m", 0.01)
    if (
        len(center) != 3
        or not all(
            math.isfinite(x) for x in (*center, *angles, width, distance, tolerance)
        )
        or width <= 0
    ):
        raise ValueError("expected a finite orthographic camera with positive width_m")
    with tempfile.TemporaryDirectory(dir=work) as temp:
        scratch = Path(temp)
        (scratch / "base.rgba").write_bytes(base.tobytes())
        (scratch / "orm.rgba").write_bytes(mr.tobytes())
        if a.transfer == "detail":
            # Premultiply the mask before blurring to avoid dark rings at cutout edges.
            smooth = (
                obs.convert("RGBa")
                .filter(ImageFilter.GaussianBlur(max(1, obs.width / 128)))
                .convert("RGBA")
            )
            detail = ImageChops.subtract(
                obs.convert("L"), smooth.convert("L"), offset=128
            )
            detail = detail.point(lambda value: max(112, min(144, value)))
            signal = Image.merge("RGBA", (detail, detail, detail, obs.getchannel("A")))
        else:
            signal = obs
        (scratch / "reference.rgba").write_bytes(signal.tobytes())
        has_mr = "metal_rough" in spec
        observed_mr = b""
        if has_mr:
            observed = image_file(folder / spec["metal_rough"], "RGBA")
            if observed.size != obs.size:
                raise ValueError("reference material map dimensions differ from albedo")
            observed_mr = observed.tobytes()
        (scratch / "reference-orm.rgba").write_bytes(observed_mr)
        depth = b""
        if "depth_mm" in spec:
            with Image.open(folder / spec["depth_mm"]) as im:
                if (
                    im.size != obs.size
                    or im.mode not in ("I", "I;16")
                    or distance <= 0
                    or tolerance <= 0
                ):
                    raise ValueError(
                        "depth needs aligned 16-bit millimetres, positive camera_distance_m and depth_tolerance_m"
                    )
                depth = im.convert("I;16").tobytes()
        (scratch / "depth.u16").write_bytes(depth)
        result = run(
            "material",
            a.source,
            scratch,
            obs.width,
            side,
            width,
            *angles,
            *center,
            distance,
            tolerance,
            a.transfer,
            capture=True,
        )
        kept, rejected, gutters = map(
            int, result.stdout.strip().splitlines()[-1].split()
        )
        silhouette = Image.frombytes(
            "L", obs.size, (scratch / "silhouette.u8").read_bytes()
        )
        foreground = obs.getchannel("A").point(lambda x: 255 if x >= 192 else 0)
        union = ImageChops.lighter(foreground, silhouette).histogram()[255]
        intersection = ImageChops.darker(foreground, silhouette).histogram()[255]
        iou = intersection / union
        Image.merge("RGB", (foreground, silhouette, silhouette)).save(
            work / "alignment.png"
        )
        info = {
            "transfer": a.transfer,
            "silhouette_iou": iou,
            "min_iou": a.min_iou,
            "observed_texels": kept,
            "rejected_by_depth": rejected,
            "gutter_texels": gutters,
        }
        if iou < a.min_iou or not kept:
            return False, info
        restored = Image.frombytes(
            "RGBA", base.size, (scratch / "base.rgba").read_bytes()
        )
        embed(scene, pbr, "baseColorTexture", restored)
        if has_mr:
            mr = Image.frombytes("RGBA", base.size, (scratch / "orm.rgba").read_bytes())
            embed(scene, pbr, "metallicRoughnessTexture", mr.convert("RGB"))
        mask = Image.frombytes("L", base.size, (scratch / "locked.u8").read_bytes())
        mask.save(work / "observed-texels.png")
    return True, info


def review_pair(source, asset, points, work):
    axes = list(zip(*points))
    center = [(min(axis) + max(axis)) / 2 for axis in axes]
    radius = max(math.dist(p, center) for p in points)
    if not radius > 0:
        raise ValueError("cannot frame an empty extent")
    sheet = Image.new("RGB", (384 * 3, 4 * 412), "white")
    draw = ImageDraw.Draw(sheet)
    for candidate, path in enumerate((source, asset)):
        with tempfile.TemporaryDirectory(dir=work) as temp:
            run("relight", path, temp, *center, radius)
            for light, label in enumerate(("daylight", "side light")):
                y = (2 * candidate + light) * 412
                for v, view in enumerate(("front", "side", "back")):
                    x = v * 384
                    with Image.open(Path(temp) / f"{light}-{v}.png") as im:
                        sheet.paste(im.convert("RGB"), (x, y + 28))
                    draw.text(
                        (x + 8, y + 6),
                        f"{'Result' if candidate else 'Input'} / {label} / {view}",
                        fill="black",
                    )
    sheet.save(work / "relighting.jpg", quality=92)


def material(a, work):
    if all(v is None for v in (a.metallic, a.roughness, a.mr_atlas, a.reference)):
        raise ValueError(
            "supply a material factor, a metallic-roughness atlas or a reference"
        )
    scene = Scene.read(a.source)
    if any("uri" in img for img in scene.doc.get("images", [])):
        raise ValueError("embed external images before exporting a standalone GLB")
    prim = scene.select(None, 0)
    if len(scene.doc["meshes"][0]["primitives"]) != 1 or len(scene.doc["nodes"]) != 1:
        raise ValueError("material authoring expects a single static prop primitive")
    node = scene.doc["nodes"][0]
    if (
        node.get("mesh") != 0
        or set(node).intersection(
            ("matrix", "translation", "rotation", "scale", "skin")
        )
        or prim.get("targets")
    ):
        raise ValueError("bake the static prop into mesh-local coordinates first")
    points, indices = scene.triangles(prim)
    if (
        not points
        or not indices
        or len(indices) % 3
        or min(indices) < 0
        or max(indices) >= len(points)
        or not all(math.isfinite(x) for p in points for x in p)
    ):
        raise ValueError("invalid triangle geometry")
    if "material" not in prim:
        materials = scene.doc.setdefault("materials", [])
        prim["material"] = len(materials)
        materials.append({})
    pbr = scene.entry("materials", prim["material"]).setdefault(
        "pbrMetallicRoughness", {}
    )
    if a.metallic is not None:
        pbr["metallicFactor"] = a.metallic
    if a.roughness is not None:
        pbr["roughnessFactor"] = a.roughness
    mr_slot = "metallicRoughnessTexture"
    if a.reference or a.mr_atlas:
        uv = prim["attributes"].get("TEXCOORD_0")
        if uv is None or any(
            pbr.get(k, {}).get("texCoord", 0) or pbr.get(k, {}).get("extensions")
            for k in ("baseColorTexture", mr_slot)
        ):
            raise ValueError(
                "material atlas inputs require untransformed TEXCOORD_0 bindings"
            )
    mr = None
    if a.mr_atlas:
        mr = image_file(a.mr_atlas, "RGBA")
        embed(scene, pbr, mr_slot, mr.convert("RGB"))
    report = {"accepted": True, "triangles": len(indices) // 3}
    if a.reference:
        uv = prim["attributes"]["TEXCOORD_0"]
        uv_rows = scene.rows(uv)
        if (
            scene.entry("accessors", uv)["componentType"] != 5126
            or scene.entry("accessors", uv)["type"] != "VEC2"
            or len(uv_rows) != len(points)
            or any(not 0 <= v <= 1 for row in uv_rows for v in row)
        ):
            raise ValueError("projection requires float UVs within a single atlas tile")
        if "baseColorTexture" not in pbr:
            raise ValueError("provide an existing base color atlas for unseen texels")
        base = image_from_texture(scene, pbr["baseColorTexture"])
        if mr is None:
            mr = (
                image_from_texture(scene, pbr[mr_slot])
                if mr_slot in pbr
                else Image.new("RGBA", base.size, "white")
            )
        accepted, metrics = project(a, work, scene, pbr, base, mr)
        report.update(accepted=accepted, projection=metrics)
        if not accepted:
            return report
    asset = work / "asset.glb"
    asset.write_bytes(scene.encode())
    output = Scene.read(asset)
    if output.triangles(output.select(None, 0)) != (points, indices):
        raise ValueError("material export changed the geometry")
    if a.review:
        review_pair(a.source, asset, points, work)
        report["review"] = "relighting.jpg"
    report.update(
        asset=asset.name,
        metallic_factor=pbr.get("metallicFactor", 1),
        roughness_factor=pbr.get("roughnessFactor", 1),
    )
    return report
