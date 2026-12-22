"""Exercise the actual projection kernel with two overlapping, independently unwrapped faces."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from acvd.scene import Scene
from asset_authoring.material import embed, image_from_texture
from picture_world_build import main


class MaterialProjectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        scene = Scene.empty()
        corners = [(-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5), (0.5, 0.5)]
        scene.add_mesh(
            "front and rear",
            [(x, y, z) for z in (0, -0.3) for x, y in corners],
            [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7],
        )
        prim = scene.select(None, 0)
        # Top row of the left island faces the top of the observation.
        uv = [
            (u + shift, v)
            for shift in (0, 0.5)
            for u, v in ((0.1, 0.1), (0.1, 0.9), (0.4, 0.9), (0.4, 0.1))
        ]
        prim["attributes"]["TEXCOORD_0"] = scene.append(uv, 5126, "VEC2")
        pbr = {}
        embed(
            scene,
            pbr,
            "baseColorTexture",
            Image.new("RGBA", (64, 64), (9, 19, 29, 255)),
        )
        scene.doc["materials"] = [{"pbrMetallicRoughness": pbr}]
        prim["material"] = 0
        self.source = self.folder / "model.glb"
        self.source.write_bytes(scene.encode())
        image = Image.new("RGBA", (65, 65))
        draw = ImageDraw.Draw(image)
        draw.rectangle((16, 16, 48, 32), fill="red")
        draw.rectangle((16, 33, 48, 48), fill="blue")
        image.save(self.folder / "ref.png")
        Image.new("RGB", image.size, (255, 69, 0)).save(self.folder / "mr.png")
        self.spec = {
            "albedo": "ref.png",
            "metal_rough": "mr.png",
            "center": [0, 0, 0],
            "azimuth_deg": 0,
            "elevation_deg": 0,
            "width_m": 2,
        }
        self.out = self.folder / "result"

    def bake(self, *extras):
        ref = self.folder / "view.json"
        ref.write_text(json.dumps(self.spec))
        args = [
            "material",
            "--source",
            self.source,
            "--reference",
            ref,
            "--metallic",
            0,
            "--out",
            self.out,
            *extras,
        ]
        return main(list(map(str, args)))

    def test_reference_orientation_depth_hidden_surface_and_gutter(self):
        # Left half of the foreground is obstructed by a surface 0.5 m nearer.
        depth = Image.new("I", (65, 65), 1000)
        ImageDraw.Draw(depth).rectangle((0, 0, 32, 64), fill=500)
        depth.save(self.folder / "depth.png")
        self.spec.update(depth_mm="depth.png", camera_distance_m=1)
        self.assertEqual(self.bake(), 0)
        report = json.loads((self.out / "report.json").read_text())
        self.assertGreater(report["projection"]["rejected_by_depth"], 0)
        self.assertGreater(report["projection"]["gutter_texels"], 0)
        result = Scene.read(self.out / "asset.glb")
        pbr = result.doc["materials"][0]["pbrMetallicRoughness"]
        color = image_from_texture(result, pbr["baseColorTexture"])
        self.assertEqual(color.getpixel((22, 15)), (255, 0, 0, 255))
        self.assertEqual(color.getpixel((22, 48)), (0, 0, 255, 255))
        for pixel in [(10, 15), (52, 15)]:
            self.assertEqual(color.getpixel(pixel), (9, 19, 29, 255))
        mr = image_from_texture(result, pbr["metallicRoughnessTexture"])
        self.assertEqual(mr.getpixel((22, 15))[:3], (255, 69, 0))
        self.assertEqual(mr.getpixel((52, 15))[:3], (255, 255, 255))
        self.assertEqual(pbr["metallicFactor"], 0)

    def test_detail_mode_keeps_atlas_color_and_geometry(self):
        original = self.source.read_bytes()
        self.assertEqual(self.bake("--transfer", "detail"), 0)
        scene = Scene.read(self.out / "asset.glb")
        pbr = scene.doc["materials"][0]["pbrMetallicRoughness"]
        atlas = image_from_texture(scene, pbr["baseColorTexture"])
        for pixel in ((10, 15), (18, 31), (23, 33), (22, 48)):
            rgb = atlas.getpixel(pixel)[:3]
            self.assertTrue(
                all(abs(v - base) <= 16 for v, base in zip(rgb, (9, 19, 29)))
            )
        self.assertEqual(self.source.read_bytes(), original)

    def test_shared_texture_remains_bound_to_other_material_channels(self):
        scene = Scene.read(self.source)
        material = scene.doc["materials"][0]
        material["occlusionTexture"] = {"index": 0}
        self.source.write_bytes(scene.encode())
        self.assertEqual(self.bake(), 0)
        output = Scene.read(self.out / "asset.glb")
        material = output.doc["materials"][0]
        before = image_from_texture(scene, {"index": 0})
        ao = image_from_texture(output, material["occlusionTexture"])
        self.assertEqual(ao.tobytes(), before.tobytes())

    def test_misaligned_reference_returns_diagnostic_without_glb(self):
        self.spec["center"] = [3, 0, 0]
        self.assertEqual(self.bake(), 1)
        self.assertTrue((self.out / "alignment.png").is_file())
        self.assertFalse((self.out / "asset.glb").exists())


if __name__ == "__main__":
    unittest.main()
