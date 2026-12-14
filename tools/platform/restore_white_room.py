"""Convert Jay-Artist's CC BY 3.0 White Room (Bitterli Tungsten archive) to a self-contained glTF reference."""

import argparse
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation


def convert(source, output):
    scene = trimesh.Scene()
    lights = []
    with zipfile.ZipFile(source) as z:
        prefix = "living-room-2/"
        doc = json.loads(z.read(prefix + "scene.json"))
        materials = {}
        for record in doc["bsdfs"]:
            name = record["name"]
            base = record.get("base", record)
            albedo = base.get("albedo", 1.0)
            texture = None
            if isinstance(albedo, str):
                texture = Image.open(io.BytesIO(z.read(prefix + albedo))).convert("RGB")
                albedo = 1.0
            alpha = record.get("alpha", 1.0)
            if "dielectric" in base["type"] or base["type"] == "thinsheet":
                alpha = 0.16
            rgb = np.broadcast_to(np.asarray(albedo), (3,))
            rough = base.get("roughness", 0.65 if base["type"] == "lambert" else 0.15)
            materials[name] = trimesh.visual.material.PBRMaterial(
                name=name,
                baseColorTexture=texture,
                baseColorFactor=np.rint(np.clip([*rgb, alpha], 0, 1) * 255).astype(
                    "uint8"
                ),
                doubleSided=True,
                metallicFactor=float(base["type"] in ("rough_conductor", "mirror")),
                roughnessFactor=float(rough)
                if isinstance(rough, (int, float))
                else 0.55,
                alphaMode="BLEND" if alpha < 1 else "OPAQUE",
            )
        for n, p in enumerate(doc["primitives"]):
            mat = p["bsdf"]
            pose = p.get("transform", {})
            if p.get("power"):
                lights.append((pose["position"], float(p["power"])))
                continue
            if p["type"] == "mesh":
                raw = z.read(prefix + p["file"])
                nv = struct.unpack_from("<Q", raw)[0]
                t = 8 + nv * 32
                points = np.frombuffer(
                    raw, dtype="<f4", count=nv * 8, offset=8
                ).reshape(-1, 8)
                nf = struct.unpack_from("<Q", raw, t)[0]
                idx = np.frombuffer(raw, dtype="<u4", offset=t + 8).reshape(nf, 4)
            elif p["type"] == "quad":
                points = np.array(
                    [
                        [-0.5, 0, -0.5, 0, 1, 0, 0, 0],
                        [-0.5, 0, 0.5, 0, 1, 0, 0, 1],
                        [0.5, 0, 0.5, 0, 1, 0, 1, 1],
                        [0.5, 0, -0.5, 0, 1, 0, 1, 0],
                    ]
                )
                idx = np.array([[0, 1, 2, 0], [0, 2, 3, 0]])
            else:
                raise ValueError("Unsupported primitive")
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler(
                "xyz", pose.get("rotation", [0, 0, 0]), degrees=True
            ).as_matrix() @ np.diag(pose.get("scale", [1, 1, 1]))
            transform[:3, 3] = pose.get("position", [0, 0, 0])
            for slot, name in enumerate(mat if isinstance(mat, list) else [mat]):
                geo = trimesh.Trimesh(
                    points[:, :3],
                    idx[idx[:, 3] == slot, :3] if isinstance(mat, list) else idx[:, :3],
                    vertex_normals=points[:, 3:6],
                    process=False,
                )
                geo.visual = trimesh.visual.TextureVisuals(
                    uv=points[:, 6:8], material=materials[name]
                )
                scene.add_geometry(geo, node_name=f"{name} {n}", transform=transform)

    def lighting(tree):
        tree["asset"]["copyright"] = (
            "The White Room by Jay-Artist · CC BY 3.0 · Tungsten conversion by Benedikt Bitterli · Flint glTF adaptation"
        )
        tree.setdefault("extensionsUsed", []).append("KHR_lights_punctual")
        ext = tree.setdefault("extensions", {})
        defs = []
        ext["KHR_lights_punctual"] = {"lights": defs}
        for i, (pos, power) in enumerate(lights):
            defs.append(
                {
                    "type": "point",
                    "color": [1, 0.97, 0.92],
                    "intensity": power / (4 * np.pi),
                    "name": f"Luminaire {i + 1}",
                }
            )
            tree["scenes"][0]["nodes"].append(len(tree["nodes"]))
            tree["nodes"].append(
                {
                    "translation": pos,
                    "extensions": {"KHR_lights_punctual": {"light": i}},
                }
            )

    output.write_bytes(
        trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=lighting)
    )
    return doc["camera"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(json.dumps(convert(a.archive, a.output)))
