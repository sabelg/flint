"""Regression tests for source-only material validation and channel routing."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    from PIL import Image
    from scipy.spatial import cKDTree
except ImportError:
    raise unittest.SkipTest("requires material authoring environment")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from asset_authoring import material_challenge as challenge


class MaterialChallengeTests(unittest.TestCase):
    def test_channel_validation_accepts_different_color_and_finish(self):
        errors = [[[20, 15], [9, 23], [18, 3]], [[18, 17], [8, 26], [19, 2]]]
        self.assertEqual(
            challenge.choose_channels(errors, ["native", "raw", "palette"]),
            ["raw", "palette"],
        )
        errors[1][1][0] = 24
        self.assertEqual(
            challenge.choose_channels(errors, ["native", "raw", "palette"])[0], "native"
        )

    def test_unstable_winner_does_not_hide_a_reliable_runner_up(self):
        errors = [[[20, 20], [1, 1], [10, 16]], [[20, 20], [22, 1], [11, 16]]]
        floors = [[0, 0], [0, 80], [0, 0]]
        self.assertEqual(
            challenge.choose_channels(errors, ["native", "raw", "palette"], floors),
            ["palette", "palette"],
        )

    def test_preserve_a_blocked_winner_only_for_corroborated_channels(self):
        names = ["native", "raw", "palette"]
        blocks = np.array(
            [[[65, 80], [10, 12], [24, 18]], [[40, 73], [12, 11], [20, 19]]],
            dtype=float,
        )
        floors = np.array([[0, 0], [11, 70], [4, 4]])
        self.assertEqual(
            challenge.retain_supported_choice(
                ["palette", "palette"], names, blocks, floors
            ),
            ["raw", "palette"],
        )
        blocks[0, 0, 0] = 8
        self.assertEqual(
            challenge.retain_supported_choice(
                ["palette", "palette"], names, blocks, floors
            ),
            ["palette", "palette"],
        )

    def test_region_folds_leave_contiguous_observations_on_each_part(self):
        regions = np.repeat([1, 2], 64)
        known = np.ones(len(regions), bool)
        xyz = np.column_stack(
            (np.tile(np.arange(64), 2), regions, np.zeros(len(regions)))
        )
        atlas = SimpleNamespace(xyz=xyz)
        original = [regions == 1, regions == 2]
        extra = challenge.extra_folds(atlas, known, regions, original)
        self.assertEqual([name for name, _ in extra], ["region0", "region1"])
        a, b = [f for _, f in extra]
        np.testing.assert_array_equal(a, ~b)
        for region in [1, 2]:
            for fold in (a, b):
                x = xyz[fold & (regions == region), 0]
                self.assertEqual(len(x), 32)
                self.assertEqual(np.ptp(x), 31)
        self.assertEqual(challenge.extra_folds(atlas, known, regions, [a, b]), [])

    def test_routing_checks_the_unanchored_finish_without_reading_the_hidden_answer(
        self,
    ):
        count = 256
        known = np.arange(count) < 128
        atlas = SimpleNamespace(surface=np.ones(count, dtype=bool))
        regions = np.ones(count, dtype=np.uint8)
        rgb = np.zeros((count, 4), dtype=np.uint8)
        mr = rgb.copy()
        fields = {}
        for name, error in [("native", 30), ("raw", 0), ("conditioned", 6)]:
            maps = np.full_like(rgb, error)
            fields[name] = (maps, maps, regions)
        folds = [
            ("fold0", known & (np.arange(count) < 64), fields),
            ("fold1", known & (np.arange(count) >= 64), fields),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "full").mkdir()
            for name in ["raw", "conditioned"]:
                field = np.zeros((count, 5), np.uint8)
                if name == "raw":
                    field[known, 3:] = 230
                np.save(root / "full" / (name + ".npy"), field)
            for withheld_value in [0, 255]:
                rgb[~known] = mr[~known] = withheld_value
                choices, _, _ = challenge.routing_evidence(
                    atlas, regions, known, rgb, mr, fields, root, folds
                )
                self.assertEqual(choices[1], ["raw", "conditioned"])

    def test_withheld_pixels_cannot_change_either_generator_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            uv_size = 16
            surface = np.ones(uv_size**2, dtype=bool)
            fold = np.arange(len(surface)) % 2 == 0
            lookup = np.resize(np.arange(len(surface)), 1024**2)
            atlas = SimpleNamespace(
                surface=surface,
                xyz=np.zeros((len(surface), 3)),
                faces=np.array([[0, 1, 2]]),
                points=np.eye(3),
                camera=lambda angle: (lookup, {}),
            )
            rgb = np.full((len(surface), 4), 199, np.uint8)
            mr = rgb.copy()
            with patch.object(challenge.Scene, "read"), patch.object(
                challenge, "Atlas", return_value=atlas
            ), patch.object(
                challenge, "mask", return_value=np.full((uv_size, uv_size), 5)
            ), patch.object(
                challenge, "truth", return_value=(rgb, mr)
            ), patch.object(
                challenge, "blocked_folds", return_value=[fold, ~fold]
            ):
                for name in ["one", "two"]:
                    if name == "two":
                        rgb[fold] = 37
                        mr[fold] = 85
                    challenge.prepare(root, root / name)

            def inputs(run, tag):
                d = root / run / tag
                with np.load(d / "observations.npz") as data, Image.open(
                    d / "front.png"
                ) as img:
                    return np.array(img), data["rows"], data["pbr"]

            for left, right in zip(inputs("one", "fold0"), inputs("two", "fold0")):
                np.testing.assert_array_equal(left, right)
            self.assertFalse(
                np.array_equal(inputs("one", "full")[2], inputs("two", "full")[2])
            )


if __name__ == "__main__":
    unittest.main()
