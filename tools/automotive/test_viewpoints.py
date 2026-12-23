import unittest

from viewpoints import matched_view, region_views


class ViewTests(unittest.TestCase):
    def test_match(self):
        pts = [
            [x, y, z, 320 + 480 * x / (5 - z), 240 - 480 * (y - 1) / (5 - z)]
            for x in (-1, 1)
            for y in (0, 2)
            for z in (-1, 1)
        ]
        camera = matched_view(pts, [640, 480], [0.3, 1, 6, 0, 1, 450])
        self.assertLess(camera["rmsPixels"], 1e-5)
        self.assertAlmostEqual(camera["eye"][2], 5)
        with self.assertRaises(ValueError):
            matched_view(pts[:4], [640, 480], [0.3, 1, 6, 0, 1, 450])

    def test_coverage(self):
        views = region_views(
            [[0, 0, 1], [1, 0, 0], [0, 0, 0]],
            {
                "panel": {"center": [0, 0, 0], "visible": [0, 1, 0, 2]},
                "seat": {"center": [0, 0, 0], "visible": []},
            },
        )
        self.assertEqual(views["panel"]["views"], 2)
        self.assertEqual(len(views["panel"]["missing_sectors"]), 10)
        self.assertEqual(views["seat"]["views"], 0)
        with self.assertRaises(ValueError):
            region_views([[0, 0, 1]], {"hood": {"center": [0, 0, 0], "visible": [-1]}})


if __name__ == "__main__":
    unittest.main()
