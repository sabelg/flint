"""Verify portable comparisons and failure handling through the Flint CLI dispatcher."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

if any(importlib.util.find_spec(name) is None for name in ("numpy", "scipy", "PIL")):
    raise unittest.SkipTest("install the optional material authoring dependencies")

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from acvd.scene import Scene
from asset_authoring.material import embed
from picture_world_build import main


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = self.root / "source"
        source.mkdir()
        (source / "pose.json").write_text("{}")
        tile = Image.new("RGB", (16, 16), "blue")
        tile.save(self.root / "frame.png")
        scene = Scene.empty()
        scene.add_mesh("triangle", [(0, 0, 0), (0, 1, 0), (1, 0, 0)], [0, 1, 2])
        prim = scene.select(None, 0)
        prim["material"] = 0
        pbr = {}
        scene.doc["materials"] = [{"pbrMetallicRoughness": pbr}]
        embed(scene, pbr, "baseColorTexture", tile)
        asset = scene.encode()
        (self.root / "asset.glb").write_bytes(asset)
        self.spec = dict(
            title="Example",
            metric="Error",
            inputs={"camera": "source"},
            candidates={
                "blue": dict(
                    asset="asset.glb",
                    atlas_size=16,
                    score=2.0,
                    sha256=hashlib.sha256(asset).hexdigest(),
                )
            },
            views=[
                dict(
                    name="Fixed",
                    camera={"lens_mm": 50},
                    reference="frame.png",
                    renders={"blue": "frame.png"},
                )
            ],
        )
        self.output = self.root / "run"

    def pack(self):
        spec = self.root / "spec.json"
        spec.write_text(json.dumps(self.spec))
        return main(["blender-review", "pack", str(spec), str(self.output)])

    def test_files_bound_to_portable_run(self):
        self.assertEqual(self.pack(), 0)
        run = json.loads((self.output / "review.json").read_text())
        self.assertTrue((self.output / run["inputs"]["camera"] / "pose.json").is_file())
        for name, digest in run["sha256"].items():
            self.assertEqual(
                hashlib.sha256((self.output / name).read_bytes()).hexdigest(), digest
            )
        with self.assertRaisesRegex(ValueError, "new comparison"):
            self.pack()

    def test_failed_comparison_is_not_published(self):
        self.spec["candidates"]["blue"]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "scored asset"):
            self.pack()
        self.assertFalse(self.output.exists())
        del self.spec["candidates"]["blue"]["sha256"]
        Image.new("RGB", (20, 16)).save(self.root / "other.png")
        self.spec["views"][0]["renders"]["blue"] = "other.png"
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.pack()
        self.assertFalse(self.output.exists())
