"""Tests for step 6, the 600 m network walk (pipeline/netwalk.py and friends).

Run from the repository root:

    python -m unittest tests.test_netwalk -v

Every street, tag and raster pixel is made up. No project data is read or changed.
Positions are given in metres east and north of one point near Chennai.
"""

from __future__ import annotations

import contextlib
import csv
import importlib
import io
import json
import math
import random
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import netcheck, runlog  # noqa: E402
from pipeline.config import (CityConfig, _check_limited_walk,  # noqa: E402
                             _check_snap, _Validator)
from pipeline.netcheck import check_stop  # noqa: E402
from pipeline.netwalk import (NetworkWalker, farthest_walk, is_whole,  # noqa: E402
                              reached_intervals, street_key, window_streets)
from pipeline.network import (ARRAYS, CityNetwork, NetworkError,  # noqa: E402
                              arrays_fingerprint, save_graph)
from pipeline.pbf import arrays_from_segments, walk_filter_clauses  # noqa: E402
from pipeline.runlog import RunLog, StopResult, build_settings  # noqa: E402
from pipeline.shade import (FLAGS, StopAnalyser, UnsupportedMethod,  # noqa: E402
                            check_supported, is_limited)
from pipeline.waytags import TAGS, WayTags, is_off_ground, table_from_ways  # noqa: E402

LON0, LAT0 = 80.2, 13.0
PER_DEGREE = math.pi * 6_371_009 / 180
SNAP = {"max_m": 500, "flag_distance_m": 100, "ambiguous_extra_m": 20,
        "ambiguous_walk_m": 150, "ambiguous_min_snap_m": 5, "min_piece_m": 1}
BOX = [79.0, 12.0, 81.5, 14.0]


def at(east: float, north: float) -> tuple[float, float]:
    """(lon, lat) of a position in metres."""
    return (LON0 + east / (PER_DEGREE * math.cos(math.radians(LAT0))),
            LAT0 + north / PER_DEGREE)


def town(ways: dict, tags: dict | None = None):
    """A network and its way tags. `ways` is {way_id: [(east, north), ...]};
    ways are joined where they use the same position."""
    ids: dict = {}
    rows = []
    for way, points in ways.items():
        for p, q in zip(points, points[1:]):
            u, v = (ids.setdefault(point, len(ids) + 1) for point in (p, q))
            rows.append({"id": way, "u": u, "v": v, "highway": "residential",
                         "geometry": LineString([at(*p), at(*q)])})
    arrays = arrays_from_segments(pd.DataFrame(rows), tuple(BOX), walk_filter_clauses())
    network = CityNetwork(arrays, {"query_bbox": BOX, "fingerprint": arrays_fingerprint(arrays)})
    way_ids = np.array(sorted(ways), dtype=np.int64)
    table = {"way_id": way_ids}
    for tag in TAGS:
        table[tag] = np.array([(tags or {}).get(int(w), {}).get(tag, "") for w in way_ids],
                              dtype=str)
    return network, WayTags.create(table, network.fingerprint)


def walker(ways: dict, tags: dict | None = None, **rules) -> NetworkWalker:
    network, way_tags = town(ways, tags)
    return NetworkWalker(network, way_tags, 32644, 600, {**SNAP, **rules})


def walk_from(w: NetworkWalker, east: float, north: float, **options):
    lon, lat = at(east, north)
    return w.walk(lat, lon, **options)


def reached_ways(walk) -> set:
    return {way for street in walk.streets for way in street.osmids}


LIMITED = {"min_length_m": 2000, "min_scored_segments": 10}


def comb() -> dict:
    """A long street with a side street every 100 m: well over both limits."""
    ways = {1: [(x, 0) for x in range(-800, 801, 100)]}
    ways.update({10 + i: [(x, 0), (x, 150)] for i, x in enumerate(range(-500, 501, 100))})
    return ways


class LimitedWalkTest(unittest.TestCase):
    def test_either_limit_flags_and_the_limits_themselves_do_not(self):
        for length, segments, limited in [(2000, 10, False), (1999.9, 10, True),
                                          (2000, 9, True), (9000, 1, True), (100, 50, True)]:
            with self.subTest(length=length, segments=segments):
                self.assertEqual(is_limited(length, segments, LIMITED), limited)

    def test_config_requires_the_limits_for_the_network_method(self):
        for walk, fails in [({"method": "network"}, True), ({"method": "bbox"}, False),
                            ({"method": "network", "limited_walk": dict(LIMITED)}, False),
                            ({"method": "network",
                              "limited_walk": {**LIMITED, "min_length_m": 0}}, True)]:
            checker = _Validator(Path("."))
            _check_limited_walk(checker, walk)
            with self.subTest(walk=walk):
                self.assertEqual(bool(checker.errors), fails, checker.errors)


class HeldOutSummaryTest(unittest.TestCase):
    """A flagged stop keeps its score but is left out of averages and rankings."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def make_run(self, name, scores, held):
        stops = [{"stop_id": i, "mode": "bus", "lon": 80.2, "lat": 13.0} for i in scores]

        def process(row):
            i = row["stop_id"]
            street = {"type": "Feature",
                      "geometry": {"type": "LineString",
                                   "coordinates": [[80.2, 13.0], [80.201, 13.0]]},
                      "properties": {"mean_ndvi": 0.5, "is_shaded": scores[i] > 0}}
            return StopResult(scores[i], 0.5, 1, int(scores[i] > 0), 0,
                              {"type": "FeatureCollection", "features": [street]},
                              diagnostics=dict.fromkeys(FLAGS, False) | dict.fromkeys(
                                  ("snap_m", "nearest_scored_m", "length_reached_m",
                                   "max_reached_m", "streets_trimmed", "streets_under_10m"), 1)
                              | {"limited_walk_network": i in held,
                                 "segment_score": scores[i] / 2})

        with RunLog.open(self.tmp / name, {"method": "bbox", "run": name}) as run:
            run.sync(stops)
            run.process_pending(process)
            return run

    def test_run_summary_leaves_held_out_stops_out_of_every_average(self):
        analyse = importlib.import_module("pipeline.05_analyze")
        self.make_run("new", {"bus-a": 100.0, "bus-b": 0.0, "bus-c": 0.0}, held={"bus-a"})
        with RunLog.open(self.tmp / "new", {"method": "bbox", "run": "new"}) as run:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                analyse.print_summary(run, {})
            self.assertEqual(run.row("bus-a")["shade_score"], 100.0)      # still saved
        text = output.getvalue()
        self.assertIn("city-wide mean: 0.0% over 2 stops", text)
        # The reference mean holds out the same stop: bus-a's 50.0 is not in it.
        self.assertIn("city-wide mean by segment count (reference): 0.0% over 2 stops", text)
        self.assertRegex(text, r"bus\s+3\s+1\s+0\.0%")
        self.assertIn("held out of averages and rankings (limited_walk_network): 1 stop(s)", text)

    def test_comparison_holds_out_a_stop_flagged_in_either_run(self):
        compare = importlib.import_module("pipeline.06_compare")
        # bus-a has the largest change but is flagged in the new run; bus-c in the old.
        old = self.make_run("old", {"bus-a": 100.0, "bus-b": 100.0, "bus-c": 100.0},
                            held={"bus-c"}).run_dir
        new = self.make_run("new", {"bus-a": 0.0, "bus-b": 100.0, "bus-c": 0.0},
                            held={"bus-a"}).run_dir
        result = compare.compare_runs(new, old)
        self.assertEqual(result["held_out"], {"bus-a", "bus-c"})
        text = compare.build_run_report({"title": "T", "run": "n", "against": "o"},
                                        result, {}, {})
        section = lambda title: text.split(f"## {title}")[1].split("\n## ")[0]
        summary = section("Summary (stops scored in both runs)")
        self.assertIn("**2 stop(s) held out**", summary)
        self.assertIn("| All | 1 | 1 | 0.00 |", summary)
        self.assertNotIn("bus-a", section("5 largest differences"))
        listed = section("Held out of averages and rankings: 2 stop(s)")
        self.assertIn("`bus-a`", listed)
        self.assertIn("`bus-c`", listed)


class IntervalTest(unittest.TestCase):
    def assert_parts(self, parts, expected):
        self.assertEqual(len(parts), len(expected), parts)
        for got, want in zip(parts, expected):
            self.assertAlmostEqual(got[0], want[0])
            self.assertAlmostEqual(got[1], want[1])

    def test_start_street_with_both_ends_beyond_the_limit(self):
        # The old rule gave a = b = 0 here and dropped the stop's own street.
        self.assert_parts(reached_intervals(2000, None, None, 600, start=1000), [(400, 1600)])

    def test_start_street_near_one_end(self):
        self.assert_parts(reached_intervals(2000, 500, None, 600, start=100), [(0, 700)])

    def test_start_street_keeps_a_far_end_reached_another_way(self):
        # 1500 m street, start at 50; its far end is 100 m away by another route.
        self.assert_parts(reached_intervals(1500, 50, 100, 600, start=50),
                          [(0, 650), (1000, 1500)])

    def test_reached_from_both_ends_with_a_gap(self):
        self.assert_parts(reached_intervals(1000, 300, 400, 600), [(0, 300), (800, 1000)])

    def test_pieces_that_meet_make_the_whole_street(self):
        parts = reached_intervals(500, 300, 400, 600)
        self.assertTrue(is_whole(parts, 500))

    def test_ending_exactly_at_the_limit_is_whole(self):
        self.assertTrue(is_whole(reached_intervals(200, 400, None, 600), 200))

    def test_an_end_at_the_limit_adds_nothing(self):
        self.assertEqual(reached_intervals(200, 600, None, 600), [])
        self.assertEqual(reached_intervals(200, None, None, 600), [])

    def test_farthest_walk(self):
        self.assertAlmostEqual(farthest_walk([(0, 400)], 400, 100, 100), 300)    # the middle
        self.assertAlmostEqual(farthest_walk([(400, 1600)], 2000, None, None, 1000), 600)

    def test_street_key_ignores_direction(self):
        line = [at(0, 0), at(10, 5), at(30, 5)]
        self.assertEqual(street_key(line), street_key(line[::-1]))
        self.assertNotEqual(street_key(line), street_key(line[:2]))


class TrimmingTest(unittest.TestCase):
    def test_a_stop_part_way_along_a_long_street_keeps_600_m_each_way(self):
        # One 3 km segment: both ends are far outside the window.
        result = walk_from(walker({1: [(-1500, 0), (1500, 0)]}), 0, 10)
        self.assertEqual(len(result.streets), 1)
        street = result.streets[0]
        self.assertAlmostEqual(street.length_reached, 1200, delta=0.5)
        self.assertAlmostEqual(street.length_full, 3000, delta=1)
        self.assertTrue(street.trimmed)
        self.assertEqual(len(street.pieces), 1)
        west, east = street.geometry.bounds[0], street.geometry.bounds[2]
        self.assertAlmostEqual(west, at(-600, 0)[0], delta=1e-5)
        self.assertAlmostEqual(east, at(600, 0)[0], delta=1e-5)
        d = result.diagnostics
        self.assertAlmostEqual(d["snap_m"], 10, delta=0.1)
        self.assertAlmostEqual(d["max_reached_m"], 600, delta=0.1)
        self.assertGreater(d["nearest_node_m"], 1400)       # why nodes are not snapped to
        self.assertFalse(d["walk_ends_early"])
        self.assertFalse(d["far_snap"])

    def test_the_limit_is_measured_from_the_snapped_point(self):
        result = walk_from(walker({1: [(0, 0), (2000, 0)]}), 100, 90)
        self.assertAlmostEqual(result.streets[0].length_reached, 700, delta=0.5)

    def test_streets_beyond_a_junction_are_trimmed_by_the_walk_already_used(self):
        w = walker({1: [(0, 0), (200, 0)], 2: [(200, 0), (200, 1000)],
                    3: [(200, 0), (1200, 0)]})
        result = walk_from(w, 0, 5)
        by_way = {s.osmids[0]: s.length_reached for s in result.streets}
        self.assertAlmostEqual(by_way[2], 400, delta=0.5)
        self.assertAlmostEqual(by_way[3], 400, delta=0.5)
        self.assertAlmostEqual(result.diagnostics["length_reached_m"], 1000, delta=1)

    def test_one_street_with_two_reached_pieces_counts_once(self):
        # A short street, and a long way round between its two ends.
        w = walker({1: [(0, 0), (100, 0)],
                    2: [(0, 0), (0, 700), (100, 700), (100, 0)],
                    3: [(0, 0), (-30, 0)], 4: [(100, 0), (130, 0)]})
        result = walk_from(w, 50, -5)
        detour = next(s for s in result.streets if s.osmids == [2])
        self.assertEqual(len(detour.pieces), 2)
        self.assertEqual(detour.geometry.geom_type, "MultiLineString")
        self.assertAlmostEqual(detour.length_reached, 1100, delta=1)
        self.assertEqual(sum(s.osmids == [2] for s in result.streets), 1)
        # Its middle is outside the window, so the whole street had to be fetched.
        self.assertAlmostEqual(detour.length_full, 1500, delta=1)

    def test_a_junction_outside_the_window_is_not_merged_through(self):
        # Two streets meet at a junction 900 m north, which also has a third arm.
        w = walker({1: [(0, 0), (100, 0)], 2: [(0, 0), (0, 900)],
                    3: [(100, 0), (100, 900), (0, 900)], 4: [(0, 900), (0, 1000)],
                    5: [(0, 0), (-30, 0)], 6: [(100, 0), (130, 0)]})
        result = walk_from(w, 50, -5)
        by_way = {tuple(s.osmids): s.length_full for s in result.streets}
        self.assertAlmostEqual(by_way[(2,)], 900, delta=1)
        self.assertAlmostEqual(by_way[(3,)], 1000, delta=1)

    def test_a_loop_and_parallel_streets_count_once_each(self):
        w = walker({1: [(0, 0), (100, 0)], 2: [(0, 0), (50, 40), (100, 0)],
                    3: [(100, 0), (160, 30), (160, -30), (100, 0)],
                    4: [(0, 0), (-30, 0)]})      # makes (0, 0) a junction
        result = walk_from(w, 20, -5)
        self.assertEqual(sorted(s.osmids[0] for s in result.streets), [1, 2, 3, 4])
        self.assertTrue(result.diagnostics["walk_ends_early"])

    def test_no_street_within_the_search_limit_fails(self):
        with self.assertRaises(NetworkError):
            walk_from(walker({1: [(0, 700), (100, 700)]}), 0, 0)

    def test_a_far_start_point_is_flagged_not_refused(self):
        result = walk_from(walker({1: [(-900, 150), (900, 150)]}), 0, 0)
        self.assertTrue(result.diagnostics["far_snap"])
        self.assertAlmostEqual(result.diagnostics["length_reached_m"], 1200, delta=1)


# A flyover (way 2) runs 25 m north of a ground road (way 1). They join through
# way 3 at the far west.
FLYOVER = {1: [(-900, 0), (-500, 0), (900, 0)], 2: [(-500, 25), (900, 25)],
           3: [(-500, 0), (-500, 25)]}


class BridgeTest(unittest.TestCase):
    def test_a_stop_on_a_bridge_snaps_to_the_ground_road(self):
        w = walker(FLYOVER, {2: {"bridge": "yes", "layer": "1"}})
        result = walk_from(w, 0, 23)                    # 2 m from the flyover
        d = result.diagnostics
        self.assertEqual(d["start_way_id"], 1)
        self.assertAlmostEqual(d["snap_m"], 23, delta=0.2)
        self.assertTrue(d["level_rule_applied"])
        self.assertEqual(d["rejected_way_id"], 2)
        self.assertAlmostEqual(d["rejected_m"], 2, delta=0.1)
        kinds = [f["properties"]["kind"] for f in result.review]
        self.assertIn("rejected_by_level_rule", kinds)

    def test_without_the_tags_it_would_snap_to_the_bridge(self):
        self.assertEqual(walk_from(walker(FLYOVER), 0, 23).diagnostics["start_way_id"], 2)

    def test_a_bridge_can_still_be_walked_along(self):
        w = walker(FLYOVER, {2: {"bridge": "yes", "layer": "1"}})
        result = walk_from(w, -480, -5)                 # near the connecting way
        self.assertIn(2, reached_ways(result))

    def test_a_bridge_inside_a_longer_street_blocks_only_its_own_part(self):
        # Three ways in a row with no junction: simplification makes one street.
        # Way 5 joins the two streets at the west end; 6 and 7 make junctions there.
        w = walker({1: [(-400, 0), (-100, 0)], 2: [(-100, 0), (100, 0)],
                    3: [(100, 0), (400, 0)], 4: [(-400, 30), (400, 30)],
                    5: [(-400, 0), (-400, 30)], 6: [(-400, 0), (-430, 0)],
                    7: [(-400, 30), (-430, 30)]},
                   {2: {"bridge": "yes"}})
        on_bridge = walk_from(w, 0, 5).diagnostics
        self.assertEqual(on_bridge["start_way_id"], 4)
        beside_approach = walk_from(w, 250, 5)
        self.assertEqual(beside_approach.diagnostics["start_way_id"], 3)
        self.assertEqual(reached_ways(beside_approach), {1, 2, 3})

    def test_which_tags_block_snapping(self):
        for tags, blocked in [
            (("", "", ""), False), (("no", "no", "0"), False), (("yes", "", ""), True),
            (("viaduct", "", "1"), True), (("", "yes", "-1"), True), (("", "yes", ""), True),
            (("", "building_passage", ""), False), (("", "building_passage", "1"), True),
            (("", "", "1"), True), (("", "", "-1"), True), (("", "", "0;1"), True),
        ]:
            with self.subTest(bridge_tunnel_layer=tags):
                self.assertEqual(is_off_ground(*tags), blocked)

    def test_only_blocked_streets_nearby_fails_with_the_reason(self):
        w = walker({1: [(-100, 0), (100, 0)]}, {1: {"bridge": "yes"}})
        with self.assertRaisesRegex(NetworkError, "may be snapped to"):
            walk_from(w, 0, 5)

    def test_an_override_chooses_the_way_by_hand(self):
        w = walker(FLYOVER, {2: {"bridge": "yes"}})
        d = walk_from(w, 0, 23, override_way=2).diagnostics
        self.assertEqual((d["start_way_id"], d["override_way_id"]), (2, 2))
        with self.assertRaisesRegex(NetworkError, "override"):
            walk_from(w, 0, 23, override_way=999)


class FragmentTest(unittest.TestCase):
    # A 40 m isolated path, and a larger grid 60 m away that it does not join.
    PIECES = {1: [(-20, 0), (20, 0)],
              2: [(-300, 60), (0, 60), (300, 60)], 3: [(0, 60), (0, 400)],
              4: [(300, 60), (300, 400), (0, 400)], 5: [(-300, 60), (-300, 400), (0, 400)]}

    def test_an_isolated_nearest_piece_is_passed_over_for_the_main_network(self):
        result = walk_from(walker(self.PIECES), 0, 3)
        d = result.diagnostics
        self.assertEqual(reached_ways(result), {2, 3, 4, 5})
        self.assertAlmostEqual(d["snap_m"], 57, delta=0.5)
        self.assertEqual(d["isolated_way_skipped"], 1)
        self.assertAlmostEqual(d["isolated_m"], 3, delta=0.1)
        self.assertFalse(d["walk_ends_early"])
        self.assertFalse(d["level_rule_applied"])
        self.assertFalse(d["ambiguous_side"])

    def test_the_main_network_is_the_longest_not_the_one_with_most_points(self):
        twisty = [(i, 10 + (i % 2)) for i in range(0, 60, 2)]       # 30 points, short
        result = walk_from(walker({1: twisty, 2: [(-900, 60), (900, 60)]}), 20, 5)
        self.assertEqual(reached_ways(result), {2})

    def test_an_override_can_still_choose_an_isolated_piece(self):
        result = walk_from(walker(self.PIECES), 0, 3, override_way=1)
        self.assertEqual(reached_ways(result), {1})
        self.assertTrue(result.diagnostics["walk_ends_early"])
        self.assertIsNone(result.diagnostics["isolated_way_skipped"])

    def test_no_main_network_street_within_the_search_limit_fails(self):
        ways = {1: [(-20, 0), (20, 0)], 2: [(-900, 700), (900, 700)]}
        with self.assertRaisesRegex(NetworkError, "main connected network"):
            walk_from(walker(ways), 0, 3)

    def test_only_streets_connected_to_the_start_are_scored(self):
        # April's flaw: streets the stop was not connected to were scored.
        result = walk_from(walker(self.PIECES), 100, 63)
        self.assertEqual(reached_ways(result), {2, 3, 4, 5})
        self.assertAlmostEqual(result.diagnostics["snap_m"], 3, delta=0.1)

    def test_a_ring_with_no_junction_is_one_street_and_is_not_removed(self):
        ring = [(0, 0), (40, 0), (40, 40), (0, 40), (0, 0)]
        result = walk_from(walker({1: ring}), 20, -3)
        self.assertEqual(reached_ways(result), {1})
        self.assertEqual(len(result.streets), 1)    # not one per side
        self.assertAlmostEqual(result.streets[0].length_full, 160, delta=1)
        self.assertTrue(result.diagnostics["walk_ends_early"])


def divided_road(crossing_east: float) -> dict:
    """Two carriageways 20 m apart that join only at one crossing."""
    return {1: [(-900, 0), (crossing_east, 0), (900, 0)],
            2: [(-900, 20), (crossing_east, 20), (900, 20)],
            3: [(crossing_east, 0), (crossing_east, 20)]}


class AmbiguousSideTest(unittest.TestCase):
    def test_a_distant_crossing_flags_the_stop_with_the_walk(self):
        d = walk_from(walker(divided_road(100)), 0, 8).diagnostics
        self.assertEqual((d["start_way_id"], d["ambiguous_way_id"]), (1, 2))
        self.assertTrue(d["ambiguous_side"])
        self.assertAlmostEqual(d["ambiguous_walk_m"], 220, delta=1)

    def test_a_crossing_out_of_reach_gives_no_walk_figure(self):
        d = walk_from(walker(divided_road(400)), 0, 8).diagnostics
        self.assertTrue(d["ambiguous_side"])
        self.assertIsNone(d["ambiguous_walk_m"])

    def test_a_stop_clearly_on_one_street_is_not_flagged(self):
        w = walker(divided_road(400))
        self.assertFalse(walk_from(w, 0, 2).diagnostics["ambiguous_side"])
        self.assertTrue(walk_from(w, 0, 5.5).diagnostics["ambiguous_side"])

    def test_a_stop_in_the_middle_of_a_10_m_median_is_flagged(self):
        ways = {1: [(-900, 0), (400, 0), (900, 0)], 2: [(-900, 11), (400, 11), (900, 11)],
                3: [(400, 0), (400, 11)]}
        self.assertTrue(walk_from(walker(ways), 0, 5.4).diagnostics["ambiguous_side"])

    def test_a_nearby_crossing_is_not_flagged(self):
        self.assertFalse(walk_from(walker(divided_road(30)), 0, 8).diagnostics["ambiguous_side"])

    def test_only_one_side_is_the_start(self):
        result = walk_from(walker(divided_road(400)), 0, 8)
        # Starting from both sides would also cover the other carriageway near the stop.
        north = [s for s in result.streets if s.osmids == [2]]
        self.assertTrue(all(s.geometry.bounds[0] > at(100, 0)[0] for s in north))


class WholeStreetTest(unittest.TestCase):
    def test_streets_match_those_of_the_whole_graph(self):
        random.seed(11)
        for trial in range(15):
            points = [(random.uniform(-1500, 1500), random.uniform(-1500, 1500))
                      for _ in range(60)]
            ways = {}
            for number in range(1, 41):         # long winding ways between shared points
                ways[number] = random.sample(points, 2)
                ways[number][1:1] = [(random.uniform(-1500, 1500), random.uniform(-1500, 1500))
                                     for _ in range(random.randint(0, 3))]
            w = walker(ways)
            everything = np.arange(len(w.network.u))
            full = {street_key(s.coords)
                    for s in window_streets(w.network.graph_of(everything))}
            try:
                result = walk_from(w, *ways[1][0])
            except NetworkError:
                continue
            with self.subTest(trial=trial):
                self.assertLessEqual({s.key for s in result.streets}, full)


class CrossCheckTest(unittest.TestCase):
    """The second calculation must agree with the walker, and catch a wrong result."""

    def run_check(self, w, east, north):
        result = walk_from(w, east, north)
        features = [{"geometry": json.loads(json.dumps(s.geometry.__geo_interface__)),
                     "properties": {"street_key": s.key, "osmid": s.osmids,
                                    "length_full_m": s.length_full,
                                    "length_reached_m": s.length_reached,
                                    "ndvi_missing": False}} for s in result.streets]
        diagnostics = {**result.diagnostics,
                       "nearest_scored_m": result.diagnostics["snap_m"]}
        return features, diagnostics

    def test_agrees_on_random_street_grids(self):
        random.seed(6)
        for trial in range(25):
            grid = {(i, j): (i * 150 + random.uniform(-40, 40), j * 150 + random.uniform(-40, 40))
                    for i in range(-6, 7) for j in range(-6, 7)}
            ways, number = {}, 0
            for (i, j), point in grid.items():
                for other in ((i + 1, j), (i, j + 1)):
                    if other in grid and random.random() < 0.7:
                        number += 1
                        middle = ((point[0] + grid[other][0]) / 2 + random.uniform(-25, 25),
                                  (point[1] + grid[other][1]) / 2 + random.uniform(-25, 25))
                        ways[number] = [point, middle, grid[other]]
            w = walker(ways)
            features, d = self.run_check(w, random.uniform(-200, 200), random.uniform(-200, 200))
            with self.subTest(trial=trial):
                self.assertEqual(check_stop(features, d, w.network, 600), [])

    def test_agrees_on_the_made_up_cases(self):
        for ways, point in [({1: [(-1500, 0), (1500, 0)]}, (0, 10)),
                            (FLYOVER, (0, -5)), (FragmentTest.PIECES, (0, 3)),
                            (divided_road(100), (0, 8))]:
            w = walker(ways)
            features, d = self.run_check(w, *point)
            self.assertEqual(check_stop(features, d, w.network, 600), [])

    def test_finds_a_missing_street_a_loose_piece_and_a_repeat(self):
        w = walker({1: [(0, 0), (200, 0)], 2: [(200, 0), (200, 300)]})
        features, d = self.run_check(w, 20, 5)
        short = {**d, "length_reached_m": d["length_reached_m"] - 50}
        self.assertIn("cross-check", " ".join(check_stop(features, short, w.network, 600)))
        loose = {"geometry": {"type": "LineString", "coordinates": [at(0, 100), at(50, 100)]},
                 "properties": {**features[0]["properties"], "street_key": "other"}}
        self.assertIn("not connected", " ".join(check_stop(features + [loose], d, w.network, 600)))
        self.assertIn("saved twice",
                      " ".join(check_stop(features + features[:1], d, w.network, 600)))


# ── With NDVI, the run log and the config ───────────────────────────────────

class NdviTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def raster(self, green_from_east: float):
        """Bare ground west of green_from_east metres, green east of it."""
        size = 0.0001
        west, north = at(-1600, 200)
        columns = int((at(1600, 0)[0] - west) / size)
        rows = int((north - at(0, -200)[1]) / size)
        values = np.full((rows, columns), 0.1, dtype="float32")
        centres = west + (np.arange(columns) + 0.5) * size
        values[:, centres > at(green_from_east, 0)[0]] = 0.8
        with rasterio.open(self.tmp / "ndvi.tif", "w", driver="GTiff", height=rows,
                           width=columns, count=1, dtype="float32", crs="EPSG:4326",
                           transform=from_origin(west, north, size, size)) as out:
            out.write(values, 1)

    def config(self, **walk_changes):
        walk = {"method": "network", "undirected": True, "trim_at_limit": True,
                "missing_segment": "exclude", "score_weighting": "segment",
                "distance_m": 600, "segment_buffer_m": 8, "network_type": "walk",
                "snap": dict(SNAP), "limited_walk": dict(LIMITED), **walk_changes}
        data = {"walk": walk, "geo": {"utm_epsg": 32644},
                "ndvi": {"path": "ndvi.tif", "threshold": 0.3, "nodata": None}}
        return CityConfig(self.tmp, self.tmp / "city.yaml", data, ())

    def analyse(self, ways, point, tags=None, **walk_changes):
        network, way_tags = town(ways, tags)
        analyser = StopAnalyser(self.config(**walk_changes), network, way_tags)
        lon, lat = at(*point)
        return analyser({"stop_id": "bus-n1", "lon": lon, "lat": lat}), network

    def test_ndvi_comes_from_the_reached_part_only(self):
        # Green starts beyond the walk. Over the whole street the mean would be shaded.
        self.raster(green_from_east=650)
        result, _ = self.analyse({1: [(-700, 0), (1500, 0)]}, (0, 10))
        self.assertEqual((result.segments_total, result.segments_shaded), (1, 0))
        self.assertAlmostEqual(result.mean_ndvi, 0.1, places=3)
        feature = result.network["features"][0]["properties"]
        self.assertTrue(feature["trimmed"])
        self.assertEqual(feature["pieces"], 1)
        self.assertAlmostEqual(feature["length_reached_m"], 1200, delta=1)

    def test_segments_count_equally_whatever_their_length(self):
        # April's weighting stays until step 7: a short green street counts as one.
        self.raster(green_from_east=480)
        result, network = self.analyse(
            {1: [(0, 0), (500, 0)], 2: [(500, 0), (900, 0)], 3: [(500, 0), (500, 30)]}, (20, 5))
        self.assertEqual((result.segments_total, result.segments_shaded, result.shade_score),
                         (3, 2, 66.7))
        d = result.diagnostics
        self.assertAlmostEqual(d["nearest_scored_m"], d["snap_m"], delta=0.2)
        self.assertGreater(d["length_shaded_m"], 100)
        self.assertEqual(check_stop(result.network["features"], d, network, 600), [])

    # Way 2 is 1500 m long but only 120 m of it is within reach, and only it is green.
    TRIMMED = {1: [(0, 0), (500, 0)], 2: [(500, 0), (2000, 0)], 3: [(500, 0), (500, 30)]}

    def test_length_weighting_uses_the_reached_length_after_trimming(self):
        self.raster(green_from_east=520)
        result, _ = self.analyse(self.TRIMMED, (20, 5), score_weighting="length")
        d = result.diagnostics
        self.assertAlmostEqual(d["length_scored_m"], 650, delta=1)      # 500 + 120 + 30
        self.assertAlmostEqual(d["length_shaded_m"], 120, delta=1)
        self.assertAlmostEqual(result.shade_score, 100 * 120 / 650, delta=0.2)
        # By full length it would be about 74%.
        self.assertEqual(d["segment_score"], 33.3)
        saved = result.network["features"]
        from_file = (100 * sum(f["properties"]["length_reached_m"] for f in saved
                               if f["properties"]["is_shaded"])
                     / sum(f["properties"]["length_reached_m"] for f in saved))
        self.assertAlmostEqual(result.shade_score, from_file, delta=0.051)

    def test_weighting_changes_the_score_and_nothing_else(self):
        self.raster(green_from_east=520)
        by_count, _ = self.analyse(self.TRIMMED, (20, 5))
        by_length, _ = self.analyse(self.TRIMMED, (20, 5), score_weighting="length")
        self.assertNotEqual(by_count.shade_score, by_length.shade_score)
        self.assertEqual(by_count.network, by_length.network)
        self.assertEqual(by_count.diagnostics, by_length.diagnostics)   # flags included
        self.assertEqual(by_length.diagnostics["segment_score"], by_count.shade_score)
        for field in ("mean_ndvi", "segments_total", "segments_shaded", "segments_missing"):
            self.assertEqual(getattr(by_count, field), getattr(by_length, field), field)

    def test_only_flagged_stops_get_a_review_file(self):
        self.raster(green_from_east=0)
        plain, _ = self.analyse(comb(), (0, 10))
        self.assertFalse(plain.diagnostics["limited_walk_network"])
        self.assertIsNone(plain.review)
        flagged, _ = self.analyse({1: [(-20, 0), (20, 0)]}, (0, 5))
        self.assertTrue(flagged.diagnostics["walk_ends_early"])
        self.assertTrue(flagged.diagnostics["limited_walk_network"])
        self.assertIsNotNone(flagged.shade_score)              # kept, not withheld
        self.assertEqual({f["properties"]["kind"] for f in flagged.review["features"]},
                         {"stop", "walk_start", "snap", "reached"})

    def test_a_street_without_ndvi_makes_the_two_distances_differ(self):
        self.raster(green_from_east=0)
        # The start street lies outside the raster; another street is inside it.
        result, _ = self.analyse({1: [(0, 300), (100, 300)], 2: [(100, 300), (100, 0)]},
                                 (50, 305))
        d = result.diagnostics
        self.assertEqual(result.segments_total, 1)       # one simplified street
        self.assertAlmostEqual(d["snap_m"], 5, delta=0.1)
        self.assertIsNotNone(d["nearest_scored_m"])

    def test_network_method_needs_its_settings_and_tags(self):
        self.raster(0)
        network, _ = town({1: [(0, 0), (10, 0)]})
        with self.assertRaises(UnsupportedMethod):
            StopAnalyser(self.config(), network, None)
        for changes in ({"undirected": False}, {"trim_at_limit": False}):
            with self.subTest(changes=changes), self.assertRaises(UnsupportedMethod):
                check_supported(self.config(**changes).data["walk"])

    def test_tags_from_another_graph_are_refused(self):
        network, _ = town({1: [(0, 0), (10, 0)]})
        _, other = town({1: [(0, 0), (20, 0)]})
        with self.assertRaisesRegex(NetworkError, "another walk network"):
            NetworkWalker(network, other, 32644, 600, SNAP)

    def test_run_log_stores_diagnostics_and_review(self):
        self.raster(green_from_east=0)
        result, _ = self.analyse({1: [(-20, 0), (20, 0)]}, (0, 5))
        base = self.tmp / "run"
        with RunLog.open(base, {"method": "network"}) as run:
            run.sync([{"stop_id": "bus-n1", "mode": "bus", "lon": 80.2, "lat": 13.0}])
            run.process_pending(lambda stop: result)
            saved = json.loads(run.row("bus-n1")["diagnostics"])
            self.assertTrue((run.run_dir / "review" / "bus-n1.geojson").is_file())
            run.export_csv(self.tmp / "log.csv")
        self.assertEqual(saved, result.diagnostics)
        with open(self.tmp / "log.csv", encoding="utf-8") as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["walk_ends_early"], "True")
        self.assertNotIn("diagnostics", row)

    def test_a_run_from_before_step_6_can_still_resume(self):
        base = self.tmp / "old"
        stops = [{"stop_id": "bus-n1", "mode": "bus", "lon": 80.2, "lat": 13.0}]
        with RunLog.open(base, {"method": "bbox"}) as run:
            run.sync(stops)
        with closing(sqlite3.connect(base / "current" / "run.sqlite")) as db:
            db.execute("ALTER TABLE stops DROP COLUMN diagnostics")
            db.commit()
        with RunLog.open(base, {"method": "bbox"}) as run:
            run.process_pending(lambda stop: StopResult(50.0, 0.4, 2, 1, 0, {}))
            self.assertIsNone(run.row("bus-n1")["diagnostics"])
            run.export_csv(self.tmp / "old.csv")
        header = (self.tmp / "old.csv").read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(header, ",".join(c for c in runlog.COLUMNS))

    def test_settings_change_only_for_the_network_method(self):
        self.raster(0)
        network_config, bbox_config = self.config(), self.config(method="bbox")
        old = build_settings(bbox_config, "graph")
        self.assertFalse([k for k in old if k.startswith("snap") or k == "way_tags"])
        new = build_settings(network_config, "graph", "tags")
        self.assertEqual((new["snap_to"], new["way_tags"], new["snap_max_m"]),
                         ("nearest_street_on_main_network", "tags", 500.0))
        self.assertEqual((new["limited_min_length_m"], new["limited_min_scored_segments"]),
                         (2000.0, 10.0))
        network_config.data["snap_overrides"] = [{"stop_id": "bus-n1", "way_id": 5}]
        self.assertNotEqual(build_settings(network_config, "graph", "tags"), new)
        with self.assertRaises(runlog.RunLogError):
            build_settings(network_config, "graph")

    def test_config_requires_snap_for_the_network_method(self):
        for walk, fails in [({"method": "network"}, True), ({"method": "bbox"}, False),
                            ({"method": "network", "snap": dict(SNAP)}, False),
                            ({"method": "network", "snap": {**SNAP, "max_m": 0}}, True)]:
            checker = _Validator(self.tmp)
            _check_snap(checker, walk)
            with self.subTest(walk=walk):
                self.assertEqual(bool(checker.errors), fails, checker.errors)


class CommandTest(unittest.TestCase):
    """The real commands, in a made-up copy of the city in a temporary folder."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        repo = Path(__file__).resolve().parent.parent
        self.yaml = (repo / "cities" / "chennai.yaml").read_text(encoding="utf-8")
        data = yaml.safe_load(self.yaml)
        sources = [m["source"] for m in data["transit_modes"] if "path" in m["source"]]
        sources += list(data.get("sources", {}).values())
        for source in sources:                     # must exist; never read here
            self.write(source["path"], "{}")
        (self.root / "cities").mkdir()
        for name in [data["naming"]["overrides"],
                     *(m["station_info"] for m in data["transit_modes"] if "station_info" in m)]:
            self.write(name, (repo / name).read_text(encoding="utf-8"))
        self.write("cities/chennai.yaml", self.yaml)

        network, tags = town({1: [(-900, 0), (0, 0), (900, 0)], 2: [(0, 0), (0, 300)],
                              3: [(0, 300), (200, 300)], 4: [(2000, 0), (2040, 0)]})
        arrays = {name: getattr(network, name) for name in ARRAYS}
        save_graph(self.root / "data/chennai/interim/walk.npz", arrays,
                   {"query_bbox": BOX, "osm_date": None, "source": "pbf"})
        tags.save(self.root / "data/chennai/interim/way_tags.npz")

        size, (west, north) = 0.0002, at(-1800, 900)
        values = np.full((90, 250), 0.1, dtype="float32")
        values[:, :95] = 0.8
        path = self.root / data["ndvi"]["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=90, width=250, count=1,
                           dtype="float32", crs="EPSG:4326",
                           transform=from_origin(west, north, size, size)) as out:
            out.write(values, 1)

        stops = {"bus-n1": at(20, 10), "bus-n2": at(-400, 5)}
        self.write("outputs/chennai/stations_input.geojson", json.dumps({
            "type": "FeatureCollection", "features": [
                {"type": "Feature", "geometry": {"type": "Point", "coordinates": list(xy)},
                 "properties": {"stop_id": i, "transit_type": "bus", "stop_name": i}}
                for i, xy in stops.items()]}))
        self.write("cities/some.test.csv", "\n".join(["stop_id", "bus-n1", "bus-n2", ""]))
        lon, lat = at(20, 10)
        self.write("cities/gone.csv", "\n".join(
            ["stop_id,mode,lon,lat,name", f"bus-n9,bus,{lon},{lat},Gone", ""]))

    def write(self, name: str, text: str):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def command(self, main, *arguments) -> str:
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = main(["--city", "chennai", "--root", str(self.root), *arguments])
        self.assertEqual(code, 0, output.getvalue())
        return output.getvalue()

    def test_analyse_resume_check_and_compare(self):
        analyse = importlib.import_module("pipeline.05_analyze").main
        compare = importlib.import_module("pipeline.06_compare").main
        stops = str(self.root / "cities/some.test.csv")

        self.assertIn("score_weighting: length ", self.yaml)
        by_segment = self.yaml.replace("score_weighting: length ", "score_weighting: segment")
        self.write("cities/chennai.yaml",
                   by_segment.replace("method: network  ", "method: bbox     "))
        self.command(analyse, "--stops", stops)
        self.write("cities/chennai.yaml", by_segment)

        first = self.command(analyse, "--stops", stops, "--new-run", "--limit", "1")
        self.assertIn("1 to process now", first)
        self.assertIn("Peak memory", first)
        second = self.command(analyse, "--stops", stops)
        self.assertIn("1 already complete, 1 to process now", second)
        self.assertIn("limited_walk_network 2", second)
        self.assertIn("held out of averages and rankings (limited_walk_network): 2", second)
        run = self.root / "outputs/chennai/run/test-some.test"
        earlier = next((run / "archive").iterdir())

        self.assertIn("2 passed, 0 with problems",
                      self.command(netcheck.main, "--stops", stops))

        report = self.root / "report.md"
        self.command(compare, "--stops", stops, "--against", str(earlier), "--out", str(report))
        text = report.read_text(encoding="utf-8")
        self.assertIn("| method | bbox | network |", text)
        self.assertIn("## Walk distance (new run)", text)
        self.assertIn("| limited_walk_network | 2 |", text)
        self.assertIn("**1 stop(s) held out**", text)    # bus-n1 had no 5b score
        removed = text.split("## Removed stops")[1].split("## Added stops")[0]
        self.assertIn("None.", removed)

        # Step 7: a new run weighted by length, compared with the step 6 style run.
        self.write("cities/chennai.yaml", self.yaml)
        weighted = self.command(analyse, "--stops", stops, "--new-run")
        self.assertIn("% by segment count", weighted)
        def settings(folder):
            return importlib.import_module("pipeline.06_compare").run_settings(folder)
        segment_run = next(f for f in (run / "archive").iterdir()
                           if settings(f)["method"] == "network")
        self.command(compare, "--stops", stops, "--against", str(segment_run),
                     "--out", str(report))
        text = report.read_text(encoding="utf-8")
        self.assertIn("| score_weighting | segment | length |", text)
        self.assertIn("equals the earlier run's score for **2 of 2**", text)
        self.assertNotIn("something besides the weighting", text)
        self.assertIn("reached part differs or is not recorded: 0.", text)
        self.assertIn("| Only in the new run | 0 | 0 |", text)

        # Fixtures have their own folder and never touch the full run.
        gone = str(self.root / "cities/gone.csv")
        self.command(analyse, "--fixtures", gone)
        self.assertIn("1 passed", self.command(netcheck.main, "--fixtures", gone))
        self.assertTrue((self.root / "outputs/chennai/run/fixtures-gone/current").is_dir())
        self.assertFalse((self.root / "outputs/chennai/run/current").exists())


class WayTableTest(unittest.TestCase):
    WAYS = pd.DataFrame([
        {"id": 3, "highway": "primary", "bridge": "yes", "tunnel": None, "layer": "1"},
        {"id": 1, "highway": "footway", "bridge": None, "tunnel": None,
         "tags": json.dumps({"covered": "yes"})},
        {"id": 9, "highway": "footway", "bridge": None, "tunnel": None},
    ])

    def test_keeps_the_wanted_ways_in_order_with_blanks_for_missing_tags(self):
        table = table_from_ways(self.WAYS, np.array([3, 1, 3]))
        self.assertEqual(table["way_id"].tolist(), [1, 3])
        self.assertEqual(table["bridge"].tolist(), ["", "yes"])
        self.assertEqual(table["layer"].tolist(), ["", "1"])
        self.assertEqual(table["covered"].tolist(), ["yes", ""])

    def test_a_way_missing_from_the_read_stops_the_build(self):
        with self.assertRaisesRegex(NetworkError, "not in the tag read"):
            table_from_ways(self.WAYS, np.array([1, 3, 4]))

    def test_saved_tags_load_again(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "way_tags.npz"
            tags = WayTags.create(table_from_ways(self.WAYS, np.array([1, 3])), "graph")
            tags.save(path)
            again = WayTags.load(path)
        self.assertEqual(again.fingerprint, tags.fingerprint)
        self.assertEqual(again.blocks_snap(np.array([1, 3])).tolist(), [False, True])
        with self.assertRaises(NetworkError):
            again.blocks_snap(np.array([2]))


if __name__ == "__main__":
    unittest.main()
