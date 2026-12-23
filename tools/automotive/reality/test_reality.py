"""Small regression fixtures without customer data."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from reality import fusion, pipeline, refine, score


class RealityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "metadata").mkdir()
        self.frames = []
        for i in range(10):
            name = f"{i}.jpg"
            data = bytes([i])
            (self.root / name).write_bytes(data)
            f = {"path": name, "sha256": hashlib.sha256(data).hexdigest()}
            self.frames.append(
                {
                    "source": name,
                    "group": "exterior-closed",
                    "size": [640, 480],
                    "image": f,
                    "depth": f,
                    "pose": f,
                    "confidence": f,
                    "role": "validation" if i == 4 else "training",
                }
            )

    def verify(self):
        (self.root / "metadata/manifest-v2.json").write_text(
            json.dumps({"id": "one", "license": "fixture", "frames": self.frames})
        )
        return pipeline.read_capture(self.root)

    def test_separate_states_and_ids(self):
        self.assertEqual(len(self.verify()), 10)
        self.frames[3]["group"] = "hood-open"
        self.assertRaises(ValueError, self.verify)
        self.frames[3]["group"] = "exterior-closed"
        self.frames[3]["id"] = "two"
        self.assertRaises(ValueError, self.verify)

    def test_split_integrity(self):
        self.frames[4]["role"] = "training"
        self.assertRaises(ValueError, self.verify)
        self.frames[4]["role"] = "validation"
        (self.root / "2.jpg").write_bytes(b"other")
        self.assertRaises(ValueError, self.verify)

    def test_duplicate(self):
        self.frames[4]["image"] = self.frames[0]["image"]
        self.assertRaises(ValueError, self.verify)

    def test_foreground(self):
        region = {
            "yaw": 0,
            "offset": 0,
            "clearance": 0.14,
            "contacts": [[1, 0.3, 0.6, 1]],
        }
        points = np.array([[0, 0, 0], [0.8, 0.05, 1], [0.8, 0.05, 1.5], [0, 0.2, 0]])
        np.testing.assert_array_equal(
            fusion.foreground(points, region), [False, True, False, True]
        )

    def test_camera_translation(self):
        a = np.random.default_rng(1).integers(0, 255, (240, 320), dtype=np.uint8)
        b = np.roll(a, 2, axis=1)
        k = [[320, 0, 160], [0, 320, 120], [0, 0, 1]]
        _, stats = refine.align(a, b, np.full_like(a, 255), k, np.full((60, 80), 2000))
        self.assertLess(stats["after"], 0.2)
        self.assertIsNone(refine.align(a * 0, b, a, k, np.zeros((60, 80))))

    def test_score(self):
        target = np.zeros((64, 64, 4), dtype=np.uint8)
        target[8:56, 8:56] = 255
        ref = self.root / "ref.png"
        out = self.root / "pred.png"
        cv2.imwrite(str(ref), target)
        cv2.imwrite(str(out), target[:, :, :3])
        metrics = score.compare(out, ref)
        self.assertEqual(metrics["mask_IoU"], 1)
        self.assertEqual(metrics["foreground_SSIM"], 1)


if __name__ == "__main__":
    unittest.main()
