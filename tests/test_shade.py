"""Tests for scoring (pipeline/shade.py): the step 5b settings and April's.

Run from the repository root:

    python -m unittest tests.test_shade -v

The streets and the NDVI raster are made up. No project data is read or changed.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import CityConfig  # noqa: E402
from pipeline.shade import (NO_DATA_COLOUR, StopAnalyser, UnsupportedMethod,  # noqa: E402
                            check_supported, score_by_length, score_segments,
                            street_segments)


def walk(**changes) -> dict:
    return {"method": "bbox", "undirected": True, "missing_segment": "exclude",
            "score_weighting": "segment", "distance_m": 600, "segment_buffer_m": 8, **changes}


class SupportedMethodTest(unittest.TestCase):
    def test_5a_and_5b_settings_are_accepted(self):
        for undirected in (False, True):
            for missing in ("zero", "exclude"):
                check_supported(walk(undirected=undirected, missing_segment=missing))

    def test_length_weighting_needs_the_network_method(self):
        with self.assertRaisesRegex(UnsupportedMethod, "needs the network method"):
            check_supported(walk(score_weighting="length"))
        check_supported(walk(score_weighting="length", method="network", trim_at_limit=True,
                             snap={}, limited_walk={}))

    def test_unknown_weighting_is_refused(self):
        with self.assertRaises(UnsupportedMethod):
            check_supported(walk(score_weighting="area"))


class ScoreTest(unittest.TestCase):
    VALUES = [0.5, 0.4, 0.1, None, None]

    def test_zero_counts_a_missing_segment_as_unshaded(self):
        self.assertEqual(score_segments(self.VALUES, 0.3, "zero"),
                         {"shade_score": 40.0, "mean_ndvi": 0.2, "segments_total": 5,
                          "segments_shaded": 2, "segments_missing": 2})

    def test_exclude_leaves_missing_segments_out_of_score_and_mean(self):
        self.assertEqual(score_segments(self.VALUES, 0.3, "exclude"),
                         {"shade_score": 66.7, "mean_ndvi": 0.3333, "segments_total": 5,
                          "segments_shaded": 2, "segments_missing": 2})

    def test_the_two_agree_when_nothing_is_missing(self):
        values = [0.5, 0.4, 0.1, 0.0]
        self.assertEqual(score_segments(values, 0.3, "zero"),
                         score_segments(values, 0.3, "exclude"))

    def test_no_values_at_all_gives_no_score_not_zero(self):
        result = score_segments([None, None], 0.3, "exclude")
        self.assertIsNone(result["shade_score"])
        self.assertIsNone(result["mean_ndvi"])
        self.assertEqual((result["segments_total"], result["segments_missing"]), (2, 2))

    def test_a_threshold_value_is_not_shaded(self):
        self.assertEqual(score_segments([0.3], 0.3, "exclude")["shade_score"], 0.0)


class ScoreByLengthTest(unittest.TestCase):
    LENGTHS = [300.0, 100.0, 100.0, 500.0]
    VALUES = [0.1, 0.5, 0.4, None]

    def score(self, missing):
        return score_by_length(self.LENGTHS, self.VALUES, 0.3, missing)

    def test_exclude_leaves_a_missing_street_and_its_length_out(self):
        self.assertEqual(self.score("exclude"), (40.0, 500.0))      # 200 of 500 m

    def test_zero_counts_a_missing_street_as_unshaded(self):
        self.assertEqual(self.score("zero"), (20.0, 1000.0))

    def test_one_long_street_outweighs_two_short_ones(self):
        by_count = score_segments(self.VALUES[:3], 0.3, "exclude")["shade_score"]
        by_length, _ = score_by_length(self.LENGTHS[:3], self.VALUES[:3], 0.3, "exclude")
        self.assertEqual((by_count, by_length), (66.7, 40.0))

    def test_a_threshold_value_is_not_shaded(self):
        self.assertEqual(score_by_length([10.0], [0.3], 0.3, "exclude"), (0.0, 10.0))

    def test_nothing_to_score_gives_no_score_not_zero(self):
        self.assertEqual(score_by_length([10.0], [None], 0.3, "exclude"), (None, 0.0))
        self.assertEqual(score_by_length([], [], 0.3, "exclude"), (None, 0.0))

    def test_lengths_and_values_must_pair_up(self):
        with self.assertRaises(ValueError):
            score_by_length([10.0], [0.5, 0.5], 0.3, "exclude")


# ── Undirected streets ──────────────────────────────────────────────────────

NODES = {1: (80.2000, 13.0000), 2: (80.2010, 13.0000),
         3: (80.2020, 13.0000), 4: (80.2030, 13.0000)}


def street_graph(edges: list) -> nx.MultiDiGraph:
    """`edges` are (u, v, key, osmid, middle points or None). Each is one direction."""
    graph = nx.MultiDiGraph(crs="epsg:4326")
    graph.add_nodes_from((n, {"x": x, "y": y}) for n, (x, y) in NODES.items())
    for u, v, key, osmid, middle in edges:
        data = {"osmid": osmid, "length": 100.0}
        if middle is not None:
            data["geometry"] = LineString([NODES[u], *middle, NODES[v]])
        graph.add_edge(u, v, key=key, **data)
    return graph


def both_ways(u, v, osmid, middle=None, key=0, back_key=None) -> list:
    return [(u, v, key, osmid, middle),
            (v, u, key if back_key is None else back_key, osmid,
             None if middle is None else middle[::-1])]


def shapes(segments) -> Counter:
    """How often each geometry appears, ignoring direction."""
    return Counter(min(tuple(g.coords), tuple(g.coords)[::-1]) for g in segments.geometry)


class UndirectedTest(unittest.TestCase):
    def assert_each_street_once(self, graph, streets: int):
        directed = street_segments(graph, undirected=False)
        once = street_segments(graph, undirected=True)
        self.assertEqual(len(directed), 2 * streets)
        self.assertEqual(len(once), streets)
        self.assertEqual(set(shapes(once)), set(shapes(directed)))     # none lost or invented
        self.assertEqual(set(shapes(once).values()), {1})

    def test_a_two_way_street_counts_once(self):
        self.assert_each_street_once(
            street_graph(both_ways(1, 2, 10) + both_ways(2, 3, [11, 12], [(80.2015, 13.0003)])), 2)

    def test_way_id_order_may_differ_between_directions(self):
        graph = street_graph([(1, 2, 0, [10, 11], [(80.2005, 13.0003)]),
                              (2, 1, 0, [11, 10], [(80.2005, 13.0003)])])
        self.assert_each_street_once(graph, 1)

    def test_parallel_streets_with_different_geometry_stay_separate(self):
        north, south = [(80.2005, 13.0004)], [(80.2005, 12.9996)]
        self.assert_each_street_once(
            street_graph(both_ways(1, 2, 20, north) + both_ways(1, 2, 21, south, key=1)), 2)

    def test_parallel_streets_whose_keys_differ_by_direction_stay_separate(self):
        # Key 0 is the north street one way and the south street the other way.
        north, south = [(80.2005, 13.0004)], [(80.2005, 12.9996)]
        graph = street_graph(both_ways(1, 2, 20, north, key=0, back_key=1)
                             + both_ways(1, 2, 20, south, key=1, back_key=0))
        self.assert_each_street_once(graph, 2)

    def test_a_loop_counts_once(self):
        loop = [(80.2035, 13.0004), (80.2040, 13.0000), (80.2035, 12.9996)]
        graph = street_graph([(4, 4, 0, 30, loop), (4, 4, 1, 30, loop[::-1])])
        self.assert_each_street_once(graph, 1)

    def test_the_input_graph_is_not_changed(self):
        graph = street_graph(both_ways(1, 2, 10))
        street_segments(graph, undirected=True)
        self.assertEqual(graph.number_of_edges(), 2)
        self.assertNotIn("from", graph.edges[1, 2, 0])


# ── One stop, end to end ────────────────────────────────────────────────────

class FakeNetwork:
    def __init__(self, graph):
        self.graph = graph

    def local_graph(self, lat, lon, distance_m):
        return self.graph.copy()


class StopAnalyserTest(unittest.TestCase):
    """Three streets: one in green pixels, one in bare pixels, one with no data."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        size = 0.0001
        west, north = 80.1995, 13.0020
        columns, rows = 400, 40
        values = np.full((rows, columns), 0.1, dtype="float32")
        centres = west + (np.arange(columns) + 0.5) * size
        values[:, centres < 80.2010] = 0.8
        values[:, centres > 80.2020] = np.nan
        with rasterio.open(self.tmp / "ndvi.tif", "w", driver="GTiff", height=rows,
                           width=columns, count=1, dtype="float32", crs="EPSG:4326",
                           transform=from_origin(west, north, size, size)) as raster:
            raster.write(values, 1)
        # Short of the colour boundaries, so that each 8 m buffer sees one colour.
        graph = nx.MultiDiGraph(crs="epsg:4326")
        points = [(80.2001, 80.2008), (80.2012, 80.2018), (80.2023, 80.2029)]
        for i, (left, right) in enumerate(points):
            a, b = 2 * i, 2 * i + 1
            graph.add_node(a, x=left, y=13.0)
            graph.add_node(b, x=right, y=13.0)
            for u, v in ((a, b), (b, a)):
                graph.add_edge(u, v, key=0, osmid=i, length=70.0)
        self.graph = graph

    def analyse(self, **changes):
        data = {"walk": walk(**changes), "geo": {"utm_epsg": 32644},
                "ndvi": {"path": "ndvi.tif", "threshold": 0.3, "nodata": None}}
        config = CityConfig(self.tmp, self.tmp / "city.yaml", data, ())
        return StopAnalyser(config, FakeNetwork(self.graph))({"lat": 13.0, "lon": 80.2})

    def test_5a_settings(self):
        result = self.analyse(undirected=False, missing_segment="zero")
        self.assertEqual((result.segments_total, result.segments_shaded,
                          result.segments_missing, result.shade_score), (6, 2, 2, 33.3))

    def test_5b_settings(self):
        result = self.analyse()
        self.assertEqual((result.segments_total, result.segments_shaded,
                          result.segments_missing, result.shade_score), (3, 1, 1, 50.0))
        self.assertAlmostEqual(result.mean_ndvi, 0.45, places=4)
        missing = [f["properties"] for f in result.network["features"]
                   if f["properties"]["ndvi_missing"]]
        self.assertEqual(missing, [{"segment_colour": NO_DATA_COLOUR, "mean_ndvi": None,
                                    "is_shaded": False, "ndvi_missing": True}])


if __name__ == "__main__":
    unittest.main()
