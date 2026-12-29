"""Unit tests for the spatial entity model. Run: python -m unittest tools/spatial/test_model.py"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model import Scene, apply_ops  # noqa: E402


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "scene.db"
        self.scene = Scene(self.path)
        self.scene.add_session("s1", "MARK II", "2026-12-27", "/captures/s1", "manifest.json")
        self.photo = self.scene.add_photo("s1", "A.JPG", "ab" * 32, 100, 80, pose={"t": [0, 0, 10]})
        self.a = self.scene.add_entity("lemon_tree", [1, 2, 3], row=1, detection_confidence=0.9)
        self.b = self.scene.add_entity("lemon_tree", [6, 2, 3], row=1)
        self.rock = self.scene.add_entity("rock", [0, 0, 0])

    def tearDown(self):
        self.scene.close()
        self.dir.cleanup()

    def test_codes_are_stable_and_never_reused(self):
        codes = [self.scene.entity(i)["code"] for i in (self.a, self.b, self.rock)]
        self.assertEqual(codes, ["LEMON-R01-T001", "LEMON-R01-T002", "ROCK-001"])
        later = self.scene.add_entity("lemon_tree", [11, 2, 3], row=1)
        self.assertEqual(self.scene.entity(later)["code"], "LEMON-R01-T003")
        self.assertEqual(self.scene.entity(self.a)["code"], "LEMON-R01-T001")
        with self.assertRaises(ValueError):
            self.scene.update_entity(self.a, code="X")

    def test_persistence_round_trip(self):
        self.scene.observe(self.a, self.photo, 10, 20, radius=4, distance=30, score=0.8)
        self.scene.add_representation(self.a, "points", "entities/a.bin", {"count": 12})
        self.scene.close()
        self.scene = Scene(self.path)
        item = self.scene.entity(self.a)
        self.assertEqual(item["position"], [1, 2, 3])
        self.assertEqual(item["attrs"]["row"], 1)
        self.assertEqual(self.scene.observations(self.a)[0]["file"], "A.JPG")
        self.assertEqual(self.scene.representations(self.a)[0]["meta"]["count"], 12)

    def test_observation_requires_known_photo(self):
        with self.assertRaises(KeyError):
            self.scene.observe(self.a, "s1/missing.jpg", 1, 1)

    def test_corrections_do_not_touch_identity_or_reconstruction(self):
        before = self.scene.entity(self.a)
        self.scene.correct(self.a, "name", "Lemon by the tank")
        self.scene.correct(self.a, "category", "tree")
        self.scene.correct(self.a, "row", 4)
        after = self.scene.entity(self.a)
        self.assertEqual((after["uuid"], after["code"]), (before["uuid"], before["code"]))
        self.assertEqual(after["name"], "Lemon by the tank")
        self.assertEqual(after["category"], "tree")
        self.assertEqual(after["attrs"]["row"], 4)
        raw = self.scene.entity(self.a, corrected=False)
        self.assertEqual((raw["category"], raw["attrs"]["row"]), ("lemon_tree", 1))
        self.scene.correct(self.a, "category", None)
        self.assertEqual(self.scene.entity(self.a)["category"], "lemon_tree")
        with self.assertRaises(ValueError):
            self.scene.correct(self.a, "position", [0, 0, 0])

    def test_review_sets_maturity_without_overwriting(self):
        self.scene.correct(self.a, "review", "confirmed")
        self.assertEqual(self.scene.entity(self.a)["maturity"], "manually_reviewed")
        self.assertEqual(self.scene.entity(self.a, corrected=False)["maturity"], "detected_candidate")

    def test_proposals_are_non_destructive(self):
        ops = [
            {"op": "hide", "entity": self.a},
            {"op": "move", "entity": self.b, "position": [7, 7, 3]},
            {"op": "remove", "entity": self.rock},
            {"op": "add", "id": "new-1", "category": "lemon_tree", "position": [20, 2, 3]},
        ]
        self.scene.save_proposal("replant", ops)
        entities = self.scene.entities()
        state = apply_ops(entities, self.scene.proposal("replant")["ops"])
        self.assertFalse(state[self.a]["visible"])
        self.assertEqual(state[self.b]["position"], [7, 7, 3])
        self.assertTrue(state[self.rock]["removed"])
        self.assertEqual(state["new-1"]["origin"], "proposed")
        self.assertEqual(self.scene.entity(self.b)["position"], [6, 2, 3])
        restored = apply_ops(entities, ops + [{"op": "restore", "entity": self.rock}, {"op": "show", "entity": self.a}])
        self.assertTrue(restored[self.rock]["visible"] and restored[self.a]["visible"])
        self.assertEqual(apply_ops(entities, [])[self.b]["position"], [6, 2, 3])
        with self.assertRaises(KeyError):
            self.scene.save_proposal("bad", [{"op": "hide", "entity": "nope"}])
        with self.assertRaises(ValueError):
            self.scene.save_proposal("bad", [{"op": "explode", "entity": self.a}])

    def test_later_capture_versions_one_entity_only(self):
        self.scene.add_session("s2", "iPhone", "2027-01-05", "/captures/s2", "manifest.json")
        version = self.scene.attach_photos(self.a, "s2", [("IMG_1.HEIC", "cd" * 32, 4032, 3024)])
        self.assertEqual(version, 2)
        self.assertEqual(self.scene.entity(self.a)["version"], 2)
        self.assertEqual(self.scene.entity(self.b)["version"], 1)
        manual = [o for o in self.scene.observations(self.a) if o["source"] == "manual"]
        self.assertEqual((manual[0]["session"], manual[0]["version"]), ("s2", 2))


if __name__ == "__main__":
    unittest.main()
