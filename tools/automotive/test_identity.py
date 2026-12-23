import io
import json
import tempfile
import unittest
from pathlib import Path

from identity import batches, identity
from intake import register


class IntakeTests(unittest.TestCase):
    def test_identity(self):
        spec = {
            "vin": "123456789ABCDEFGH",
            "make": "Example",
            "model": "Sample",
            "year": 2024,
            "trim": "Demo",
            "sources": {"specification": "https://example.org/spec"},
        }
        row = {
            "ErrorCode": "0",
            "Make": "EXAMPLE",
            "Model": "Sample",
            "ModelYear": "2024",
            "VIN": spec["vin"],
        }

        def fetch(*args, **kwargs):
            return io.BytesIO(json.dumps({"Results": [row]}).encode())

        self.assertIsNone(identity(row["VIN"], fetch=fetch)["trim"])
        self.assertEqual(identity(row["VIN"], spec, fetch)["trim"], "Demo")
        with self.assertRaises(ValueError):
            identity(row["VIN"], dict(spec, vin="OTHER"), fetch)
        with self.assertRaises(ValueError):
            identity("invalid", fetch=fetch)
        row["ErrorCode"] = "1"
        with self.assertRaises(ValueError):
            identity(row["VIN"], fetch=fetch)

    def test_isolation(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for region in ("exterior-open", "exterior-closed"):
                (root / region).mkdir()
                for name in ("car.jpg", "detail.mov", "second.mp4", "note.txt"):
                    (root / region / name).touch()
            self.assertEqual(len(list(batches(root))), 6)

    def test_registration(self):
        p = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
        q = [[3 - 2 * y, 2 * x + 1, 2 * z] for x, y, z in p]
        self.assertLess(max(register(p, q, 0.001)["residualsMetres"]), 1e-6)
        with self.assertRaises(ValueError):
            register(p, q[::-1], 0.001)
        with self.assertRaises(ValueError):
            register(p, [[x, y, -z] for x, y, z in q], 0.01)


if __name__ == "__main__":
    unittest.main()
