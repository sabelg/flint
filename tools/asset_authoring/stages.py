"""Edit a selected GLB surface or prepare one output branch of a ComfyUI graph."""

import copy
import io
import json
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from acvd.quality import isolate
from acvd.scene import Scene
from PIL import Image


def embedded_png(scene, image, sampler=None, replace_image=None):
    """Embed a PNG. Return its new texture index when adding a binding."""
    png = io.BytesIO()
    image.save(png, format="PNG")
    scene.binary.extend(bytes(-len(scene.binary) % 4))
    offset = len(scene.binary)
    data = png.getvalue()
    scene.binary.extend(data)
    views = scene.doc["bufferViews"]
    views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
    images = scene.doc.setdefault("images", [])
    entry = {"bufferView": len(views) - 1, "mimeType": "image/png"}
    if replace_image is not None:
        images[replace_image].update(entry)
        return None
    images.append(entry)
    textures = scene.doc.setdefault("textures", [])
    texture = {"source": len(images) - 1}
    if sampler is not None:
        texture["sampler"] = sampler
    textures.append(texture)
    return len(textures) - 1


def texture(a, work):
    scene = Scene.read(a.source)
    node = scene.entry("nodes", a.node)
    prim = scene.select(str(node["mesh"]), a.primitive)
    prim = isolate(scene, prim, a.node, a.primitive)
    attrs = prim["attributes"]
    materials = scene.doc.setdefault("materials", [])
    material = (
        copy.deepcopy(scene.entry("materials", prim["material"]))
        if "material" in prim
        else {}
    )
    pbr = material.setdefault("pbrMetallicRoughness", {})
    current = pbr.get("baseColorTexture", {})
    # Match the atlas channel that the material uses. A newly projected UV set must
    # never change the normal, occlusion or roughness map on the original UV set.
    if a.projection == "uv":
        channel = current.get("texCoord", 0)
        if "TEXCOORD_" + str(channel) not in attrs:
            raise ValueError("the selected surface has no UV atlas")
    else:
        points, _ = scene.triangles(prim)
        i, j = ("xyz".index(c) for c in a.projection)
        u, v = zip(*[(p[i], p[j]) for p in points])
        du, dv = max(u) - min(u), max(v) - min(v)
        if min(du, dv) <= 0:
            raise ValueError("surface is edge-on to the selected projection")
        channel = 0
        while f"TEXCOORD_{channel}" in attrs:
            channel += 1
        if channel > 1:
            raise ValueError(
                "both native UV channels are occupied; use a UV bake for this surface"
            )
        min_u, min_v = min(u), min(v)
        coords = [((x - min_u) / du, 1 - (y - min_v) / dv) for x, y in zip(u, v)]
        attrs[f"TEXCOORD_{channel}"] = scene.append(coords, 5126, "VEC2", vertex=True)
    sampler = scene.entry("textures", current["index"]).get("sampler") if "index" in current else None
    with Image.open(a.image) as img:
        index = embedded_png(scene, img.convert("RGBA"), sampler)
    mapping = copy.deepcopy(current) if a.projection == "uv" else {}
    mapping.update(index=index, texCoord=channel)
    pbr["baseColorTexture"] = mapping
    prim["material"] = len(materials)
    materials.append(material)
    (work / "asset.glb").write_bytes(scene.encode())
    return {
        "asset": "asset.glb",
        "node": a.node,
        "primitive": a.primitive,
        "projection": a.projection,
    }


def branch(graph, output):
    result = {}
    visiting = set()

    def visit(key):
        if key in result:
            return
        if key in visiting or key not in graph:
            raise ValueError(f"cyclic or missing ComfyUI node {key}")
        visiting.add(key)
        node = graph[key]
        if not isinstance(node.get("class_type"), str):
            raise TypeError("export the workflow in ComfyUI API format")
        for value in node["inputs"].values():
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and type(value[1]) is int
            ):
                visit(value[0])
        visiting.remove(key)
        result[key] = copy.deepcopy(node)

    visit(output)
    return result


def comfy(a, work):
    graph = branch(json.loads(a.workflow.read_text()), a.output_node)
    node = graph[a.output_node]
    if node["class_type"] != "[Comfy3D] Save 3D Mesh":
        raise ValueError("choose the 3D Pack Save 3D Mesh output node")
    name = "flint-" + uuid4().hex + ".glb"
    node["inputs"]["save_path"] = name
    (work / "stage.json").write_text(json.dumps(graph, indent=2))
    if a.port is None:
        return {"workflow": "stage.json", "nodes": len(graph), "submitted": False}
    if not 1 <= a.port <= 65535 or not a.output_dir:
        raise ValueError(
            "local execution requires a valid port and --output-dir for ComfyUI"
        )
    base = f"http://127.0.0.1:{a.port}"
    request = Request(
        base + "/prompt",
        data=json.dumps({"prompt": graph}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=15) as response:
        job = json.load(response)["prompt_id"]
    deadline = time.monotonic() + a.timeout
    while time.monotonic() < deadline:
        with urlopen(base + "/history/" + job, timeout=15) as response:
            entry = json.load(response).get(job)
        if entry:
            if entry["status"]["status_str"] != "success":
                raise ValueError(f"ComfyUI stage {job} failed")
            source = a.output_dir / name
            scene = Scene.read(source)
            if not scene.doc.get("meshes"):
                raise ValueError("ComfyUI produced an empty mesh")
            (work / "asset.glb").write_bytes(scene.encode())
            return {
                "workflow": "stage.json",
                "asset": "asset.glb",
                "prompt_id": job,
                "submitted": True,
            }
        time.sleep(1)
    raise ValueError(f"timed out waiting for local ComfyUI prompt {job}")
