"""Exercise Flint Model through its CLI and independently read the delivered GLB."""
import json
import math
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / "flint-model"
ORRERY = (ROOT / "examples/model/orrery.flmodel").read_text()


def glb(path):
    data = path.read_bytes()
    magic, version, size, json_size, kind = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON")
    document = json.loads(data[20:20 + json_size])
    bin_size, kind = struct.unpack_from("<I4s", data, 20 + json_size)
    binary = data[28 + json_size:]
    assert kind == b"BIN\0" and len(binary) == bin_size
    return document, binary


def attribute(document, binary, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    width = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[accessor["type"]]
    fmt = {5126: "f", 5125: "I", 5123: "H"}[accessor["componentType"]]
    size = struct.calcsize("<" + fmt * width)
    stride = view.get("byteStride", size)
    return [struct.unpack_from("<" + fmt * width, binary, offset + i * stride)
            for i in range(accessor["count"])]


class ModelWorkshop(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.model = self.folder / "model.glb"

    def run_recipe(self, recipe, *args, success=True):
        result = subprocess.run([CLI, "-", *args], input=recipe, text=True,
                                cwd=self.folder, capture_output=True, timeout=60)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        return result.stderr

    def test_orrery_handoff(self):
        sheet, finish = self.folder / "sheet.png", self.folder / "finish.png"
        report = self.run_recipe(ORRERY, "--out", self.model, "--sheet", sheet, "--finish", finish)
        for path in (sheet, finish):
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertGreater(report["triangles"], report["unique_triangles"])
        parts = {part["name"]: part for part in report["parts"]}
        self.assertEqual(parts["slotted_screw"]["effective_resolution"], 24)
        self.assertTrue(all(p > 0 for p in parts["slotted_screw"]["cell_pitch"]))
        self.assertIsNone(parts["bezel"]["cell_pitch"])
        document, binary = glb(self.model)
        nodes = {node.get("extras", {}).get("flintPlacementId", node["name"]): node
                 for node in document["nodes"]}
        self.assertEqual(nodes["earth"]["name"], "Enamel Earth")
        screw_ids = [nodes[f"screw_{i}"]["mesh"] for i in range(24)]
        self.assertEqual(len(set(screw_ids)), 1)
        self.assertEqual(document["meshes"][screw_ids[0]]["name"], "slotted_screw")
        self.assertEqual(len(document["scenes"][0]["nodes"]), 1)
        self.assertIn(document["nodes"].index(nodes["outer_planet"]), nodes["ecliptic"]["children"])
        material = {mat["name"]: mat for mat in document["materials"]}
        brass = material["brass"]["pbrMetallicRoughness"]
        self.assertAlmostEqual(brass["metallicFactor"], 0.91, places=4)
        self.assertAlmostEqual(brass["roughnessFactor"], 0.25, places=4)
        self.assertAlmostEqual(brass["baseColorFactor"][0], 0.72, delta=0.006)
        plate = document["meshes"][nodes["scale"]["mesh"]]["primitives"][0]
        painted = document["materials"][plate["material"]]
        self.assertEqual(painted["name"], "porcelain")
        self.assertIn("baseColorTexture", painted["pbrMetallicRoughness"])
        coords = attribute(document, binary, plate["attributes"]["TEXCOORD_0"])
        normals = attribute(document, binary, plate["attributes"]["NORMAL"])
        points = attribute(document, binary, plate["attributes"]["POSITION"])
        indices = attribute(document, binary, plate["indices"])
        # Every top triangle uses one affine chart. Shared positions agree at
        # seams. Its summed UV area agrees with the polygon it covers.
        top_uvs = {}
        area = 0
        for k in range(0, len(indices), 3):
            ids = [indices[k + j][0] for j in range(3)]
            if not all(normals[v][1] > 0.99999 for v in ids):
                self.assertTrue(all(coords[v][0] < 0.02 and coords[v][1] < 0.02 for v in ids))
                continue
            for v in ids:
                key = points[v][0], points[v][2]
                self.assertEqual(coords[v], top_uvs.setdefault(key, coords[v]))
                self.assertTrue(all(0 < c < 1 for c in coords[v]))
            a, b, c = (coords[v] for v in ids)
            area += abs((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])) / 2
        self.assertAlmostEqual(area, math.pi * (0.98 / 2)**2, delta=0.02)

        edited = ORRERY.replace("rotate 15 0 27", "rotate 15 0 45")
        self.run_recipe(edited, "--out", self.model)
        after, after_binary = glb(self.model)
        self.assertEqual(binary, after_binary)
        self.assertNotEqual(document["nodes"], after["nodes"])

    def test_sampled_bore_fails_before_publish(self):
        template = ("assembly 1\npart plate\nbox 1 0.1 1\n"
                    "cut cylinder R 0.2 at 0.017 0 0.017\nbore 0.017 0.017\nend\nplace housing plate")
        self.run_recipe(template.replace(" R ", " 0.12 "), "--out", self.model)
        previous = self.model.read_bytes()
        error = self.run_recipe(template.replace(" R ", " 0.002 "), "--out", self.model, success=False)
        self.assertIn("plate", error)
        self.assertIn("bore", error)
        self.assertEqual(self.model.read_bytes(), previous)
        small = template.replace(" R ", " 0.002 ")
        self.run_recipe(small, "--resolution", "64")
        self.assertIn("bore", self.run_recipe(small, "--resolution", "96", success=False))

    def test_review_uses_exported_finish(self):
        recipe = ("assembly 1\nmaterial glassy 0.7 0.3 0.1 0.85 0.08\n"
                  "part pin material glassy\nsphere 1\nend\nplace axis pin")
        sheet, finish = self.folder / "sheet.png", self.folder / "finish.png"
        self.run_recipe(recipe, "--sheet", sheet, "--finish", finish)
        original_clay, original_finish = sheet.read_bytes(), finish.read_bytes()
        self.run_recipe(recipe.replace("0.85 0.08", "0.85 0.8"), "--sheet", sheet, "--finish", finish)
        self.assertEqual(sheet.read_bytes(), original_clay)
        self.assertNotEqual(finish.read_bytes(), original_finish)

    def test_closed_sweep_and_invalid_parent(self):
        source = ("assembly 1\npart guard\n"
                  "sweep -0.1 -0.1 0.1 -0.1 0.1 0.1 -0.1 0.1 loop -1 0 -1 1 0 -1 1 0 1 -1 0 1\n"
                  "bore 0 0\nend\nplace rail guard")
        report = self.run_recipe(source, "--out", self.model)
        self.assertTrue(report["parts"][0]["bores"][0]["clear"])
        self.assertIn("parent", self.run_recipe(source + " parent rail", success=False))

    def test_uv_edit_preserves_mesh_and_baked_image(self):
        old = "part scale_plate material porcelain"
        self.run_recipe(ORRERY, "--out", self.model)
        original, before = glb(self.model)
        edited = ORRERY.replace(old, old + " uv_scale 0.5 0.25 uv_offset 0.1 0.2")
        self.run_recipe(edited, "--out", self.model)
        changed, after = glb(self.model)
        index = next(i for i, mesh in enumerate(original["meshes"]) if mesh["name"] == "scale_plate")
        primitive = original["meshes"][index]["primitives"][0]
        uv = primitive["attributes"]["TEXCOORD_0"]
        for (u, v), (x, y) in zip(attribute(original, before, uv), attribute(changed, after, uv), strict=True):
            self.assertAlmostEqual(x, u * 0.5 + 0.1, places=6)
            self.assertAlmostEqual(y, v * 0.25 + 0.2, places=6)
        pos = primitive["attributes"]["POSITION"]
        self.assertEqual(attribute(original, before, pos), attribute(changed, after, pos))
        view = original["bufferViews"][original["images"][0]["bufferView"]]
        offset, size = view.get("byteOffset", 0), view["byteLength"]
        self.assertEqual(before[offset:offset + size], after[offset:offset + size])

    def test_hinge_and_linear_pattern(self):
        recipe = ("assembly 1\npart arm pivot 1 0 0\nbox 2 0.2 0.2\nend\n"
                  "place hinge arm at 3 4 5 rotate 0 0 90\n"
                  "linear marker arm 3 0.5 0 0 parent hinge at -2 0 0")
        self.run_recipe(recipe, "--out", self.model)
        document, binary = glb(self.model)
        hinge, *markers = document["nodes"]
        self.assertEqual(hinge["children"], [1, 2, 3])
        self.assertEqual([m["translation"][0] for m in markers], [-2.0, -1.5, -1.0])
        self.assertEqual({n["mesh"] for n in document["nodes"]}, {0})
        _, _, z, w = hinge["rotation"]
        tip = markers[0]["translation"][0]
        x, y, _ = hinge["translation"]
        self.assertAlmostEqual(x + (1 - 2*z*z)*tip, 3.0, places=4)
        self.assertAlmostEqual(y + 2*z*w*tip, 2.0, places=4)
        primitive = document["meshes"][0]["primitives"][0]
        xs = [v[0] for v in attribute(document, binary, primitive["attributes"]["POSITION"])]
        self.assertAlmostEqual(min(xs), -2, places=2)
        self.assertAlmostEqual(max(xs), 0, places=2)


if __name__ == "__main__":
    unittest.main()
