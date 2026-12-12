import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from acvd.scene import Scene
from furnish import GALLERY
from furnish.review import change_finish, sha, preflight
from furnish.evidence import box_iou
from furnish.parts import rail_faces, restore_rail, set_indices


class ReviewTests(unittest.TestCase):
    def test_rail_repair_restores_only_the_missing_indices(self):
        source = GALLERY / "assets/lantern.glb"
        damaged = GALLERY / "review/missing-rail.glb"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "lantern.glb"
            self.assertEqual(restore_rail(source, damaged, out), 32)
            a, b = Scene.read(damaged), Scene.read(out)
            self.assertTrue(b.binary.startswith(a.binary))
            self.assertEqual(a.doc["materials"], b.doc["materials"])
            self.assertEqual(a.doc["nodes"], b.doc["nodes"])
            original, approved, _, _ = rail_faces(Scene.read(source), 1)
            restored, actual, _, _ = rail_faces(b, 1)
            self.assertEqual(actual, approved)
            self.assertEqual(original["attributes"], restored["attributes"])
            primitive, indices, _, _ = rail_faces(a, 1)
            set_indices(a, primitive, indices[3:])
            wrong = Path(tmp) / "other-damage.glb"
            wrong.write_bytes(a.encode())
            with self.assertRaisesRegex(ValueError, "only the selected rail"):
                restore_rail(source, wrong, out)

    def test_second_view_exposes_ambiguous_depth(self):
        base = GALLERY / "review/holdout"
        aligned, shifted = [json.loads((base / name / "report.json").read_text())
                            for name in ("reconstruction", "subtle-error")]
        self.assertTrue(aligned["passed"])
        front = next(o for o in shifted["sourceView"] if o["id"] == "crate-2")
        self.assertGreaterEqual(front["boxIoU"], shifted["sourceMinIoU"])
        self.assertEqual([o["id"] for o in shifted["objects"] if not o["passed"]], ["crate-2"])

    def test_revision_changes_only_brass(self):
        source = GALLERY / "assets/lantern.glb"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "finish.glb"
            change_finish(source, "brass", 0.12, 0.96, path)
            original, revision = Scene.read(source), Scene.read(path)
            self.assertEqual(original.binary, revision.binary)
            expected = copy.deepcopy(original.doc)
            brass = next(m for m in expected["materials"] if m["name"] == "brass")
            brass["pbrMetallicRoughness"].update(roughnessFactor=0.12, metallicFactor=0.96)
            self.assertEqual(expected, revision.doc)
            with self.assertRaises(ValueError):
                change_finish(source, "missing", 0.5, 1, path)
            with self.assertRaises(ValueError):
                change_finish(source, "glass", float("nan"), 0, path)

    def test_quotes_all_models_on_identical_inputs_before_submission(self):
        ref = GALLERY / "review/approved"
        baseline = json.loads((ref / "identity.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                reference=ref, cache=Path(tmp), candidates=Path(tmp) / "spec.json", max_credits=3
            )
            items = [dict(provider=name, adapter=name + "-adapter") for name in ("a", "b")]
            with patch("furnish.review.provider_quote", return_value=2) as quote:
                with self.assertRaisesRegex(ValueError, "Combined quotes"):
                    preflight(items, baseline["brief"], baseline, args)
                first, second = [call.args[1] for call in quote.call_args_list]
                self.assertEqual(first["asset"], second["asset"])
                self.assertEqual(first["references"], second["references"])
                self.assertEqual(len(first["references"]), 3)
                self.assertNotEqual(first["key"], second["key"])

    def test_rooms_use_visible_bounds_and_clean_backdrop(self):
        root = GALLERY / "review/herbarium"
        record = json.loads((root / "evidence.json").read_text())
        original, clean = [
            Image.open(root / record[k]).convert("RGB") for k in ("image", "cleanPlate")
        ]
        diff = ImageChops.difference(original, clean)
        for obj in record["objects"]:
            box = obj["boundsPx"]
            self.assertTrue(diff.crop(box).getbbox())
            self.assertLess(
                (box[2] - box[0]) * (box[3] - box[1]), original.width * original.height * 0.25
            )
            self.assertGreaterEqual(box_iou(box, obj["predictedBoundsPx"]), 0.85)
            # ImageDraw rectangles include their last pixel, while crop boxes exclude it.
            ImageDraw.Draw(diff).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=0)
        self.assertIsNone(diff.getbbox())

    def test_baseline_and_candidates(self):
        root = GALLERY / "review"
        record = json.loads((root / "approved/identity.json").read_text())
        self.assertEqual(sha(GALLERY / "assets/lantern.glb"), record["meshSha256"])
        self.assertEqual(sha(GALLERY / "plate.html"), record["plateSha256"])
        for file, digest in record["files"].items():
            self.assertEqual(sha(root / "approved" / file), digest)
        report = json.loads((root / "comparison/report.json").read_text())
        rows = {r["name"]: r for r in report["candidates"]}
        self.assertLess(rows["lean"]["bytes"], rows["fine"]["bytes"])
        for r in rows.values():
            self.assertTrue(r["passed"])
            self.assertEqual(r["quotedCredits"], 0)
            self.assertGreater(r["mobileFrameMedianMs"], 0)
            self.assertLess(abs(r["dimensionsMetres"][1] - 0.60), 0.015)


if __name__ == "__main__":
    unittest.main()
