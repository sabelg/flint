import tempfile
import unittest
from pathlib import Path

from PIL import Image

from component_tracks import review_tracks


class TrackTests(unittest.TestCase):
    def test_association(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "cameras.txt").write_text("1 PINHOLE 8 8 4 4 4 4\n")
            (p / "images.txt").write_text(
                "".join(
                    f"{i} 1 0 0 0 {i - 2} 0 0 1 view{i}.jpg\n{i + 2} 4 42\n"
                    for i in range(1, 4)
                )
            )
            (p / "points3D.txt").write_text("42 0 0 4 1 2 3 .1 1 0 2 0 3 0\n")
            self.assertEqual(review_tracks(p)["components"], {})
            for i in range(1, 4):
                Image.new("L", (8, 8), 3).save(p / f"{i}.png")
            self.assertEqual(review_tracks(p, p)["components"][3][0]["point"], 42)
            self.assertEqual(
                review_tracks(p, p, min_angle=40)["decisions"], {"narrow_baseline": 1}
            )
            for value in (0, 4, 255):
                Image.new("L", (8, 8), value).save(p / "2.png")
                self.assertEqual(review_tracks(p, p)["components"], {})
            Image.new("L", (9, 8), 3).save(p / "2.png")
            with self.assertRaises(ValueError):
                review_tracks(p, p)


if __name__ == "__main__":
    unittest.main()
