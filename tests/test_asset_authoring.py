"""Offline tests for the picture-world stage boundaries and isolated asset rebuilds."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from acvd.scene import Scene
from asset_authoring import picture
from asset_authoring.stages import branch
from picture_world_build import main as picture_world


class AuthoringTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.scene = Scene.empty()
        self.scene.add_mesh("panel", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
        self.scene.doc["nodes"].append({"mesh": 0, "name": "duplicate"})
        self.scene.doc["scenes"][0]["nodes"].append(1)
        self.asset = self.folder / "input.glb"
        self.asset.write_bytes(self.scene.encode())
        self.photo = self.folder / "photo.png"
        self.mask = self.folder / "mask.png"
        Image.new("RGB", (4, 4), "red").save(self.photo)
        mask = Image.new("L", (4, 4))
        mask.putpixel((1, 2), 255)
        mask.save(self.mask)

    def stage(self, *args):
        return picture_world(list(map(str, args)))

    def test_two_providers_receive_same_selection(self):
        self.scene.doc["nodes"].pop()
        self.scene.doc["scenes"][0]["nodes"].pop()
        prim = self.scene.select("0", 0)
        prim["attributes"]["TEXCOORD_0"] = self.scene.append(
            [(0, 0), (1, 0), (0, 1)], 5126, "VEC2"
        )
        # Build an actual embedded, textured GLB to serve as the output contract fixture.
        self.asset.write_bytes(self.scene.encode())
        self.stage(
            "texture",
            "--source",
            self.asset,
            "--node",
            0,
            "--image",
            self.photo,
            "--out",
            self.folder / "paint",
        )
        asset = (self.folder / "paint/asset.glb").read_bytes()
        config = self.folder / "pipeline.yaml"
        config.touch()

        def emit(cmd, **kwargs):
            self.assertEqual(Path(cmd[1]).name, "generate.py")
            rgba, output = cmd[-2:]
            with Image.open(rgba) as im:
                self.assertEqual(im.getchannel("A").getbbox(), (1, 2, 2, 3))
            output.write_bytes(asset)

        hashes = []
        with patch("asset_authoring.picture.subprocess.run", side_effect=emit):
            for provider in ("sam3d", "sf3d"):
                out = self.folder / provider
                self.stage(
                    "generate",
                    "--provider",
                    provider,
                    "--repo",
                    self.folder,
                    "--weights",
                    config,
                    "--photo",
                    self.photo,
                    "--mask",
                    self.mask,
                    "--out",
                    out,
                )
                hashes.append(
                    json.loads((out / "report.json").read_text())["masked_sha256"]
                )
        self.assertEqual(hashes[0], hashes[1])
        with Image.open(self.photo) as im:
            im.save(self.folder / "same-pixels.bmp")
        manifest = self.folder / "views.json"
        manifest.write_text(
            json.dumps(
                {
                    "views": [
                        {
                            "image": "same-pixels.bmp",
                            "eye": [0, 0, 2],
                            "target": [0, 0, 0],
                            "fov_y": 50,
                        }
                    ]
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "also used"):
            self.stage(
                "review",
                "--asset",
                self.folder / "sf3d/asset.glb",
                "--views",
                manifest,
                "--out",
                self.folder / "review",
            )
        self.assertFalse((self.folder / "review").exists())

    def test_projection_isolates_selected_instance(self):
        self.stage(
            "texture",
            "--source",
            self.asset,
            "--node",
            1,
            "--image",
            self.photo,
            "--projection",
            "xy",
            "--out",
            self.folder / "output",
        )
        scene = Scene.read(self.folder / "output/asset.glb")
        self.assertEqual(scene.doc["nodes"][0]["mesh"], 0)
        self.assertNotEqual(scene.doc["nodes"][1]["mesh"], 0)
        self.assertNotIn("material", scene.select("0", 0))
        prim = scene.select("1", 0)
        self.assertEqual(
            scene.rows(prim["attributes"]["TEXCOORD_0"]), [(0, 1), (1, 1), (0, 0)]
        )
        self.assertEqual(scene.doc["images"][0]["mimeType"], "image/png")

    def test_stage_prunes_siblings_and_rejects_cycles(self):
        nodes = {
            "1": {"class_type": "load", "inputs": {}},
            "2": {"class_type": "save", "inputs": {"mesh": ["1", 0]}},
            "3": {"class_type": "save", "inputs": {"mesh": ["1", 0]}},
        }
        self.assertEqual(set(branch(nodes, "2")), {"1", "2"})
        nodes["1"]["inputs"]["loop"] = ["2", 0]
        with self.assertRaisesRegex(ValueError, "cyclic"):
            branch(nodes, "2")

    def test_local_comfy_submission_collects_only_selected_mesh(self):
        workflow = self.folder / "workflow.json"
        graph = {
            "load": {"class_type": "[Comfy3D] Load 3D Mesh", "inputs": {}},
            "save": {
                "class_type": "[Comfy3D] Save 3D Mesh",
                "inputs": {"mesh": ["load", 0], "save_path": "approved.glb"},
            },
            "other": {"class_type": "SaveImage", "inputs": {}},
        }
        workflow.write_text(json.dumps(graph))

        def respond(request, timeout):
            if isinstance(request, str):
                self.assertEqual(request, "http://127.0.0.1:8188/history/job")
                return io.BytesIO(b'{"job":{"status":{"status_str":"success"}}}')
            submitted = json.loads(request.data)["prompt"]
            self.assertEqual(set(submitted), {"load", "save"})
            output = self.folder / submitted["save"]["inputs"]["save_path"]
            self.assertNotEqual(output.name, "approved.glb")
            output.write_bytes(self.asset.read_bytes())
            return io.BytesIO(b'{"prompt_id":"job"}')

        with patch("asset_authoring.stages.urlopen", side_effect=respond):
            self.stage(
                "comfy-stage",
                "--workflow",
                workflow,
                "--output-node",
                "save",
                "--port",
                8188,
                "--output-dir",
                self.folder,
                "--out",
                self.folder / "comfy",
            )
        self.assertEqual(
            Scene.read(self.folder / "comfy/asset.glb").doc, self.scene.doc
        )
        self.assertEqual(json.loads(workflow.read_text()), graph)

    def test_imported_job_resumes_and_preserves_other_assets(self):
        template = ROOT / "examples/art_gallery/fern-stall/project.json"
        project = json.loads(template.read_text())
        selected = project["assets"][0]
        selected["sourceMesh"] = self.asset.name
        manifest = self.folder / "project.json"
        manifest.write_text(json.dumps(project))
        args = ("build", "--project", manifest, "--asset", selected["id"])
        self.stage(*args)
        output = self.folder / selected["mesh"]
        self.assertEqual(output.read_bytes(), self.asset.read_bytes())
        timestamp = output.stat().st_mtime_ns
        self.stage(*args)
        self.assertEqual(output.stat().st_mtime_ns, timestamp)
        self.assertFalse((self.folder / project["assets"][1]["mesh"]).exists())

    def test_empty_mask_and_invalid_camera_fail_before_inference(self):
        Image.new("L", (4, 4), 0).save(self.mask)
        with self.assertRaisesRegex(ValueError, "no foreground"):
            picture.masked_input(self.photo, self.mask, self.folder / "masked.png")
        manifest = self.folder / "views.json"
        manifest.write_text(
            json.dumps(
                {
                    "views": [
                        {
                            "image": "photo.png",
                            "eye": [0, 0, 2],
                            "target": [0, 0, 0],
                            "fov_y": 140,
                        }
                    ]
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "camera"):
            picture.views(manifest)


if __name__ == "__main__":
    unittest.main()
