"""Numerical regression checks. Run in the reconstruction environment."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from cartography import isolines
from survey_export import generate, read
from survey_grid import d8, gradients, prepare, smooth, store


class SurveyTests(unittest.TestCase):
    def test_rectangular_cell_gradient(self):
        r, c = np.indices((12, 20))
        z = (0.6 * c + 1.2 * r).astype("f4")
        np.testing.assert_allclose(gradients(z, 2, 3), 50, atol=0.0001)
        self.assertAlmostEqual(
            np.degrees(np.arctan(gradients(z, 2, 3)[6, 10] / 100)), 26.56505, places=4
        )

    def test_drainage_and_nodata(self):
        z = np.array([[5, 4, 3, np.nan, 1, 1]] * 3, "f4")
        direction, area = d8(z, 2, 3)
        np.testing.assert_array_equal(direction[1], [1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(area[1], [6, 12, 18, 0, 6, 6])
        self.assertTrue(np.isnan(smooth(z, 1.5)[:, 3]).all())

    def test_conservation(self):
        z = np.random.default_rng(8).uniform(size=(45, 81)).astype("f4")
        code, area = d8(z, 0.3, 0.8)
        self.assertAlmostEqual(float(area[code == 0].sum()), z.size * 0.24, places=3)

    def test_center_alignment_and_custom_contours(self):
        z = np.array([[0, 1, 2]] * 4, "f4")
        lines = list(isolines(z, from_origin(100, 200, 2, 3), 0.125))
        _level, x, y = next(line for line in lines if line[0] == 0.875)
        np.testing.assert_allclose(x, 102.75)
        self.assertEqual((min(y), max(y)), (189.5, 198.5))

    def test_estimates_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "odm_dem").mkdir()
            (base / "odm_orthophoto").mkdir()
            z = np.tile(np.linspace(10, 12, 31, dtype="f4"), (30, 1))
            z[15, 15] = 30
            z[8, 6] = np.nan
            dsm = z.copy()
            dsm[5:10, 16:20] += 3
            paths = {
                "odm_dem/dtm.tif": z,
                "odm_dem/dsm.tif": dsm,
                "odm_orthophoto/odm_orthophoto.tif": z,
            }
            for name, values in paths.items():
                with rasterio.open(
                    base / name,
                    "w",
                    driver="GTiff",
                    crs="EPSG:32616",
                    transform=from_origin(400000, 1500000, 1, 1),
                    width=31,
                    height=30,
                    dtype="float32",
                    count=1,
                    nodata=np.nan,
                ) as ds:
                    ds.write(values, 1)
            meta = {
                "origin": [400000, 1500000, 11],
                "metric": True,
                "crs": "EPSG:32616",
                "vertical": "Unknown",
            }
            raw = base / "odm_dem/dtm.tif"
            original = raw.read_bytes()
            for mode in ("dtm", "smooth", "dsm"):
                info, bands = prepare(base, base / "missing", meta, mode)
                grid = base / (mode + ".bin")
                store(grid, info, bands)
                data, (h, _, a, _, flags, _) = read(grid)
                self.assertEqual(data["mode"], mode)
                self.assertTrue(flags[15, 15] & 2 and flags[7, 17] & 8)
                self.assertTrue(
                    np.isnan(h[8, 6]) and np.isnan(a[15, 15]) and np.isnan(a[7, 17])
                )
                if mode == "smooth":
                    self.assertLess(h[15, 15], 12)
                if mode == "dsm":
                    self.assertEqual(h[7, 17], dsm[7, 17])
                    self.assertTrue(np.isnan(a).all())
                out = base / (mode + ".tif")
                generate(grid, meta, base / "lines", 0.5, "height", out)
                with rasterio.open(out) as ds:
                    self.assertEqual(ds.crs.to_epsg(), 32616)
                    np.testing.assert_equal(ds.read(1), h)
                geo = base / (mode + ".geojson")
                generate(grid, meta, base / "lines", 0.5, "geojson", geo)
                self.assertEqual(
                    json.loads(geo.read_text())["features"][0]["properties"]["source"],
                    mode,
                )
            self.assertEqual(raw.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
