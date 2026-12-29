"""Checks against the real farm scene and its capture. Skipped when the project folder is absent.

Run: python -m unittest tools/spatial/test_scene.py
Set FLINT_SPATIAL_ROOT to the capture root (default: the farm-sector-01 capture of 2026-12-28).
"""

import hashlib
import json
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from merge_models import qvec2rot, rot2qvec, umeyama  # noqa: E402
from model import MATURITY, Scene, apply_ops  # noqa: E402

ROOT = Path(os.environ.get("FLINT_SPATIAL_ROOT", "/home/user/FlintProjects/farm-sector-01/capture-2026-12-28"))


class Geometry(unittest.TestCase):
    def test_quaternion_round_trip(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            q = q if q[0] >= 0 else -q
            self.assertLess(np.abs(rot2qvec(qvec2rot(q)) - q).max(), 1e-9)

    def test_similarity_fit_recovers_transform(self):
        rng = np.random.default_rng(2)
        src = rng.normal(size=(40, 3))
        R = qvec2rot(np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2]))
        dst = 3.7 * src @ R.T + np.array([10, -4, 2.5])
        s, r, t = umeyama(src, dst)
        self.assertAlmostEqual(s, 3.7, places=9)
        self.assertLess(np.abs(r - R).max(), 1e-9)
        self.assertLess(np.abs(t - [10, -4, 2.5]).max(), 1e-9)


@unittest.skipUnless((ROOT / "scene/scene.db").exists(), "farm scene not built on this machine")
class RealScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene(ROOT / "scene/scene.db")
        cls.entities = cls.scene.entities()
        cls.manifest = json.loads((ROOT / "inventory/manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.scene.close()

    def test_originals_match_manifest(self):
        source = Path(self.manifest["source"])
        rows = self.manifest["photographs"]
        self.assertEqual(len(rows), 90)
        self.assertEqual(self.manifest["decoded"], 90)
        for row in rows:
            data = (source / row["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"], row["file"])
            self.assertEqual(len(data), row["bytes"])

    def test_identifiers(self):
        codes = [e["code"] for e in self.entities]
        self.assertEqual(len(codes), len(set(codes)))
        self.assertEqual(len({e["uuid"] for e in self.entities}), len(self.entities))
        for e in self.entities:
            self.assertIn(e["maturity"], MATURITY)
            if e["category"] == "lemon_tree":
                self.assertRegex(e["code"], r"^LEMON-R\d\d-T\d\d\d$")
                self.assertEqual(int(e["code"][7:9]), e["reconstructed"] and self.scene.entity(e["uuid"], corrected=False)["attrs"]["row"])

    def test_hierarchy(self):
        ids = {e["uuid"] for e in self.entities}
        roots = [e for e in self.entities if not e["parent"]]
        self.assertEqual([r["code"] for r in roots], ["FARM-SECTOR-01"])
        for e in self.entities:
            if e["parent"]:
                self.assertIn(e["parent"], ids)
        self.assertTrue(any(e["category"] == "terrain" for e in self.entities))

    def test_observations_trace_to_manifest(self):
        known = {r["file"]: r for r in self.manifest["photographs"]}
        photos = {p["id"]: p for p in self.scene.photos()}
        self.assertEqual(len(photos), 90)
        checked = 0
        for e in self.entities:
            for o in self.scene.observations(e["uuid"]):
                p = photos[o["photo"]]
                self.assertEqual(p["sha256"], known[p["file"]]["sha256"])
                self.assertTrue(0 <= o["x"] < p["width"] and 0 <= o["y"] < p["height"])
                checked += 1
        self.assertGreater(checked, 500)

    def test_no_entity_is_claimed_beyond_its_evidence(self):
        for e in self.entities:
            if e["category"] in ("group", "terrain"):
                continue
            self.assertNotIn(e["maturity"], ("independently_reconstructed", "visually_refined", "measurement_validated"))
            self.assertIn("relative only", e["measurement_validity"])

    def test_coordinate_transform_round_trip(self):
        frame = self.scene.get("frame")
        lat0, lon0 = frame["origin_lat"], frame["origin_lon"]
        for e in self.entities:
            if not e["geo"]:
                continue
            north = (e["geo"][0] - lat0) * 110574
            east = (e["geo"][1] - lon0) * 111320 * math.cos(math.radians(lat0))
            self.assertAlmostEqual(east, e["position"][0], places=3)
            self.assertAlmostEqual(north, e["position"][1], places=3)

    def test_point_ownership_matches_entities(self):
        meta = json.loads((ROOT / "scene/assets/points.json").read_text())
        rec = np.fromfile(ROOT / "scene/assets/points.bin", dtype=[("p", "<f4", 3), ("c", "u1", 3), ("pad", "u1"), ("o", "<u2"), ("pad2", "<u2")])
        self.assertEqual(len(rec), meta["count"])
        self.assertTrue((np.diff(rec["o"].astype(int)) >= 0).all())
        by_index = {e["attrs"]["index"]: e for e in self.entities if e["attrs"] and e["attrs"].get("index")}
        owners, counts = np.unique(rec["o"], return_counts=True)
        self.assertNotIn(0, owners)
        for owner, count in zip(owners, counts):
            e = by_index[int(owner)]
            self.assertEqual(e["attrs"]["points"], int(count))
            pts = rec["p"][rec["o"] == owner]
            reach = max(4.0, 0.6 * (e["attrs"].get("length_m") or 0), 3 * (e["attrs"].get("canopy_diameter_m") or 0))
            self.assertLess(np.hypot(pts[:, 0] - e["position"][0], pts[:, 1] - e["position"][1]).max(), reach + 12, e["code"])

    def test_edits_leave_reconstruction_untouched(self):
        before = json.dumps(self.scene.entities(corrected=False), sort_keys=True)
        lemon = next(e for e in self.entities if e["category"] == "lemon_tree")
        ops = [{"op": "remove", "entity": lemon["uuid"]}, {"op": "move", "entity": lemon["uuid"], "position": [0, 0, 0]}]
        self.scene.save_proposal("unit-test", ops)
        state = apply_ops(self.entities, self.scene.proposal("unit-test")["ops"])
        self.assertFalse(state[lemon["uuid"]]["visible"])
        self.scene.delete_proposal("unit-test")
        self.assertEqual(before, json.dumps(self.scene.entities(corrected=False), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
