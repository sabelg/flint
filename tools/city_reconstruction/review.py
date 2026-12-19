"""Read the native compiler's GLB, render evidence views and export its URDF."""

import json
import struct
import subprocess
import xml.etree.ElementTree as ET


def glb_meshes(file):
    raw = file.read_bytes()
    if raw[:4] != b"glTF" or len(raw) != struct.unpack_from("<I", raw, 8)[0]:
        raise ValueError("incomplete city GLB")
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])
    start = 28 + n

    def accessor(idx, dims):
        a = doc["accessors"][idx]
        v = doc["bufferViews"][a["bufferView"]]
        fmt = "<" + {5123: "H", 5125: "I", 5126: "f"}[a["componentType"]] * dims
        offset = start + v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", struct.calcsize(fmt))
        return [
            struct.unpack_from(fmt, raw, offset + i * stride) for i in range(a["count"])
        ]

    meshes = []
    for m in doc["meshes"]:
        prim = m["primitives"][0]
        meshes.append(
            (
                accessor(prim["attributes"]["POSITION"], 3),
                [v[0] for v in accessor(prim["indices"], 1)],
            )
        )
    return doc, meshes


def export_review(folder, assembly, spec, views, compiler):
    from PIL import Image

    doc, meshes = glb_meshes(folder / "building.glb")
    nodes = {n["name"]: n for n in doc["nodes"]}
    joints = sum(len(a["channels"]) for a in doc.get("animations", []))
    if joints != assembly["checks"]["moving_parts"]:
        raise ValueError("missing animation channels")
    robot = ET.Element("robot", name=spec["id"])
    ET.SubElement(robot, "link", name="site")
    shape_files = {}
    for p in assembly["parts"]:
        name = p["id"]
        node = nodes[name + "/shape"]
        verts, inds = meshes[node["mesh"]]
        ox, oy, oz = p["offset"]
        sx, sy, sz = p["size"]
        x, y, z = p["pivot"]
        a = p["yaw"]
        tint = p["color"]
        rgb = ((tint >> 16) & 255, (tint >> 8) & 255, tint & 255)
        link = ET.SubElement(robot, "link", name=name)
        for tag in ("visual", "collision"):
            elem = ET.SubElement(link, tag)
            ET.SubElement(elem, "origin", xyz=f"{ox} {-oz} {oy}")
            geom = ET.SubElement(elem, "geometry")
            if "rings" in p or "profile" in p:
                mid = node["mesh"]
                if mid not in shape_files:
                    filename = f"slab-{mid}.obj"
                    shape_files[mid] = filename
                    with (folder / filename).open("w") as fp:
                        for px, py, pz in verts:
                            fp.write(f"v {px} {-pz} {py}\n")
                        for i in range(0, len(inds), 3):
                            fp.write(
                                "f %d %d %d\n" % tuple(j + 1 for j in inds[i : i + 3])
                            )
                ET.SubElement(
                    geom, "mesh", filename=shape_files[mid], scale=f"{sx} {sz} {sy}"
                )
            else:
                ET.SubElement(geom, "box", size=f"{sx} {sz} {sy}")
            if tag == "visual":
                mat = ET.SubElement(elem, "material", name=f"material_{tint:x}")
                ET.SubElement(
                    mat, "color", rgba=" ".join(str(v / 255) for v in rgb) + " 1"
                )
        joint = ET.SubElement(
            robot, "joint", name=name + "_mount", type=p.get("joint", "fixed")
        )
        ET.SubElement(joint, "parent", link="site")
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(joint, "origin", xyz=f"{x} {-z} {y}", rpy=f"0 0 {a}")
        if "joint" in p:
            ET.SubElement(joint, "axis", xyz="0 0 1")
            ET.SubElement(
                joint,
                "limit",
                lower="0",
                upper=str(p["limit"]),
                effort="10",
                velocity="1",
            )
    ET.ElementTree(robot).write(
        folder / "building.urdf", encoding="utf-8", xml_declaration=True
    )
    xs, zs = zip(*spec["rings"][0])
    h = spec["height"]
    center = [(min(xs) + max(xs)) / 2, h * 0.43, (min(zs) + max(zs)) / 2]
    radius = max(max(xs) - min(xs), max(zs) - min(zs), h) * 1.65
    default = {
        "eye": [center[0] + radius, center[1] + radius * 0.60, center[2] + radius],
        "target": center,
        "fov": 40,
    }
    records = []
    for idx, view in enumerate([default, *views]):
        camera = view.get("camera", view)
        w, hp = 640, 480
        reference = None
        if view.get("file"):
            with Image.open(view["file"]) as src:
                reference = src.convert("RGB")
                reference.thumbnail((840, 640))
                w, hp = reference.size
        fname = f"review-{idx}.png"
        params = folder / f"camera-{idx}.json"
        params.write_text(json.dumps({**camera, "width": w, "height": hp}))
        pixels = int(
            subprocess.check_output(
                [compiler, "review", params, folder / "building.glb", folder / fname]
            )
        )
        with Image.open(folder / fname) as rendered:
            img = rendered.convert("RGB")
        if reference:
            pair = Image.new("RGB", (2 * w, hp))
            pair.paste(reference)
            pair.paste(img, (w, 0))
            img = pair
        img.save(folder / fname)
        records.append(
            {
                "image": fname,
                "camera": camera,
                "reference": view.get("source"),
                "visible_pixels": pixels,
            }
        )
    return records
