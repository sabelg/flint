"""Offline tests for paired camera import, depth scale and occlusion rejection."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from asset_authoring.da3_registration import pinhole, registered_view, render, scaled_k


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.paths = [root / "anchor", root / "target"]
        for path in self.paths:
            path.write_bytes(path.name.encode())
        self.size = 32
        self.k = pinhole(np.pi / 2, self.size)
        self.points = np.array(
            [[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [1.0, 1.0, 2.0], [-1.0, 1.0, 2.0]]
        )
        self.faces = np.array([[0, 1, 2], [0, 2, 3]])
        owner, _, _ = render(self.points, self.faces, np.eye(4), self.k, self.size)
        mask = (owner >= 0).reshape((32, 32))
        self.masks = [mask, mask.copy()]
        k = self.k.copy()
        k[:2, 2] += 0.5
        depth = np.ones((2, 32, 32), dtype="float32")
        depth[1, 12:16, 12:16] = 0.6
        # The model is free to choose a non-identity first world-to-camera pose.
        pose = np.eye(4)
        pose[:3, 3] = [1, 2, 3]
        self.pred = root / "prediction.npz"
        np.savez(
            self.pred,
            depth=depth,
            depth_conf=np.ones_like(depth),
            intrinsics=[k, k],
            extrinsics=[pose[:3], pose[:3]],
            image_sha256=[
                hashlib.sha256(p.read_bytes()).hexdigest() for p in self.paths
            ],
        )

    def run_pair(self):
        return registered_view(
            self.pred, self.paths, self.points, self.faces, self.k, self.masks
        )

    def test_relative_frame_depth_scale_and_occluder(self):
        _, _, accepted, info = self.run_pair()
        self.assertAlmostEqual(info["depth_scale"], 2)
        np.testing.assert_allclose(info["transform"], np.eye(4))
        self.assertEqual(info["depth_rejected"], 16)
        self.assertTrue(accepted.reshape(32, 32)[11, 11])
        self.assertFalse(accepted.reshape(32, 32)[13, 13])
        self.assertFalse(accepted[0])

    def test_image_order_and_anchor_support(self):
        self.paths.reverse()
        with self.assertRaisesRegex(ValueError, "ordered source"):
            self.run_pair()
        self.paths.reverse()
        self.masks[0][:] = False
        with self.assertRaisesRegex(ValueError, "first-view depth"):
            self.run_pair()

    def test_pixel_centres_survive_round_trip(self):
        np.testing.assert_allclose(scaled_k(scaled_k(self.k, 3.25), 1 / 3.25), self.k)
