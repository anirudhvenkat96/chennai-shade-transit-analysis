"""Tests for edge-band NDVI sampling, on a made-up raster and road table."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.edgesample import EdgeSampler, RoadWidths, sampling_settings  # noqa: E402

DEG = 1e-4                         # about 11 m
LAT = 23.0
LON = 72.5


def roads(rows) -> RoadWidths:
    """rows: (way_id, highway, width, lanes, oneway)."""
    cols = list(zip(*rows))
    return RoadWidths({"way_id": np.array(cols[0], dtype=np.int64), "highway": np.array(cols[1]),
                       "width": np.array(cols[2]), "lanes": np.array(cols[3]),
                       "oneway": np.array(cols[4])}, {"graph_fingerprint": "g", "extract_md5": "m"})


class HalfWidth(unittest.TestCase):
    def test_width_lanes_then_default(self):
        s = sampling_settings({})
        r = roads([(1, "primary", "20 m", "", ""), (2, "primary", "", "4", ""),
                   (3, "primary", "", "", ""), (4, "primary", "", "", "yes"),
                   (5, "weird", "", "", "")])
        self.assertEqual(r.half_width([1], s), 10.0)
        self.assertEqual(r.half_width([2], s), 4 * 3.25 / 2)
        self.assertEqual(r.half_width([3], s), 7.0)
        self.assertAlmostEqual(r.half_width([4], s), 14 * 0.65 / 2)
        self.assertEqual(r.half_width([5], s), 3.0)          # fallback
        self.assertEqual(r.half_width([999], s), 3.0)        # not in the table
        self.assertEqual(r.half_width([3, 5], s), 7.0)       # widest way wins

    def test_default_method_is_centre(self):
        self.assertEqual(sampling_settings({})["method"], "centre")
        self.assertEqual(sampling_settings({"sampling": {"method": "edge", "band_m": 5}})["band_m"], 5)


class Bands(unittest.TestCase):
    def sampler(self, **overrides):
        # A north-south road along lon LON: a low-NDVI strip in the middle, trees outside it.
        size = 200
        data = np.full((size, size), 0.55, dtype="float32")
        centre = size // 2
        data[:, centre - 1:centre + 2] = 0.05                # 3 pixels, about 33 m of carriageway
        self.dir = tempfile.TemporaryDirectory()
        path = Path(self.dir.name) / "ndvi.tif"
        transform = from_origin(LON - size / 2 * DEG, LAT + size / 2 * DEG, DEG, DEG)
        with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=1,
                           dtype="float32", crs="EPSG:4326", transform=transform) as out:
            out.write(data, 1)
        self.addCleanup(self.dir.cleanup)
        table = roads([(1, "primary", "30", "", ""), (2, "residential", "", "", "")])
        settings = sampling_settings({"sampling": {"method": "edge", **overrides}})
        return EdgeSampler(path, 32643, table, settings)

    def line(self):
        return gpd.GeoSeries([LineString([(LON, LAT - 0.002), (LON, LAT + 0.002)])], crs="EPSG:4326")

    def test_wide_road_reads_the_trees_beside_it(self):
        value = self.sampler().sample(self.line(), [[1]])[0]
        # The bands start 15 m out, at the strip's edge. Bilinear reading blurs the 10 m
        # pixels, so the value is below the trees' 0.55, but far above the strip's 0.05.
        self.assertGreater(value, 0.3)

    def test_a_narrow_street_never_samples_its_centre(self):
        # Residential: half-width 3 m, which the minimum offset keeps as is. The band
        # (3 to 11 m out) is read by interpolation, so it sees the strip's low NDVI.
        value = self.sampler().sample(self.line(), [[2]])[0]
        self.assertLess(value, 0.4)

    def test_off_raster_is_none(self):
        far = gpd.GeoSeries([LineString([(LON + 1, LAT), (LON + 1, LAT + 0.001)])], crs="EPSG:4326")
        self.assertEqual(self.sampler().sample(far, [[1]]), [None])

    def test_max_of_sides_is_at_least_the_mean(self):
        lines = self.line()
        mean = self.sampler().sample(lines, [[1]])[0]
        best = self.sampler(combine="max").sample(lines, [[1]])[0]
        self.assertGreaterEqual(best, mean - 1e-9)


if __name__ == "__main__":
    unittest.main()
