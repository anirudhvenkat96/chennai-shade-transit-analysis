"""Tests for pipeline/stopmerge.py (platform and cabin merging).

Run from the repository root:  python -m unittest tests.test_stopmerge -v
Positions are made up, near Ahmedabad (UTM 43N); 0.001 degrees of latitude is
about 110 m, 0.0001 about 11 m.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.stopmerge import (MergeError, load_roads, merge_platforms,  # noqa: E402
                                merge_satellites, normalise_name, split_stations)

EPSG = 32643
LON, LAT = 72.5600, 23.0300
SETTINGS = {"max_distance_m": 75, "identity_fields": ["station_code"]}


def key(stop_id):
    return stop_id


def stop(stop_id, name, dlat=0.0, dlon=0.0, **props):
    return SimpleNamespace(stop_id=stop_id, source_name=name, lon=LON + dlon, lat=LAT + dlat,
                           props=props, merged_ids=[], flags=[])


def road(tmp: Path, *coords):
    """A road as one line; coords are (dlon, dlat) offsets."""
    path = tmp / "roads.geojson"
    line = [[LON + a, LAT + b] for a, b in coords]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": line}}]}))
    return load_roads(path, EPSG)


class PlatformTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        # A road running east-west just north of the origin.
        self.roads = road(self.tmp, (-0.01, 0.0003), (0.01, 0.0003))

    def merge(self, stops, settings=SETTINGS, roads="default"):
        roads = self.roads if roads == "default" else roads
        return merge_platforms(stops, settings, EPSG, roads, key)

    def test_same_stop_on_the_same_side_merges_at_the_platform_nearest_the_centre(self):
        stops = [stop("amts-1", "Paldi", 0.0, 0.0), stop("amts-2", "PALDI", 0.0001, 0.0),
                 stop("amts-3", "Paldi.", 0.0002, 0.0)]
        kept, groups, apart = self.merge(stops)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].lat, LAT + 0.0001)             # the middle platform
        self.assertEqual(kept[0].stop_id, "amts-1")             # the lowest ID of the group
        self.assertEqual(kept[0].merged_ids, ["amts-2", "amts-3"])
        self.assertEqual(groups[0]["identity"], {"name"})
        self.assertEqual(groups[0]["side"], {"no major road between"})

    def test_a_major_road_between_two_platforms_keeps_them_apart(self):
        stops = [stop("amts-1", "Paldi", 0.0), stop("amts-2", "Paldi", 0.0005)]
        kept, groups, apart = self.merge(stops)
        self.assertEqual((len(kept), groups, apart), (2, [], 1))

    def test_identity_is_the_name_or_a_shared_code(self):
        a = stop("amts-1", "Paldi", 0.0, station_code="7")
        b = stop("amts-2", "Paldi Cross Road", 0.0001, station_code="7")
        c = stop("amts-3", "Other", 0.0001, station_code="8")
        kept, groups, _ = self.merge([a, b, c])
        self.assertEqual(sorted(s.stop_id for s in kept), ["amts-1", "amts-3"])
        self.assertEqual(groups[0]["identity"], {"code"})

    def test_platforms_more_than_the_distance_apart_stay_separate(self):
        stops = [stop("amts-1", "Paldi", 0.0), stop("amts-2", "Paldi", 0.0, dlon=0.0009)]   # about 92 m
        self.assertEqual(len(self.merge(stops)[0]), 2)

    def test_a_direction_field_overrides_the_road_test(self):
        settings = dict(SETTINGS, direction_field="dir")
        same = [stop("amts-1", "Paldi", 0.0, dir="N"), stop("amts-2", "Paldi", 0.0005, dir="N")]
        kept, groups, _ = self.merge(same, settings)         # a road lies between, but same direction
        self.assertEqual((len(kept), groups[0]["side"]), (1, {"direction"}))
        opposite = [stop("amts-1", "Paldi", 0.0, dir="N"), stop("amts-2", "Paldi", 0.0001, dir="S")]
        self.assertEqual(len(self.merge(opposite, settings)[0]), 2)

    def test_without_a_direction_or_roads_the_merge_refuses(self):
        with self.assertRaises(MergeError):
            self.merge([stop("a", "X"), stop("b", "X", 0.0001)], roads=None)

    def test_ignoring_the_side_merges_across_a_road_at_the_centroid(self):
        settings = {"max_distance_m": 150, "identity_fields": ["station_code"], "identity_name": False,
                    "ignore_side": True, "position": "centroid"}
        stops = [stop("amts-1", "Paldi", 0.0, station_code="7"),
                 stop("amts-2", "Paldi", 0.0005, station_code="7"),      # across the road, about 55 m
                 stop("amts-3", "Paldi", 0.0, station_code="8")]         # same name, other code: apart
        kept, groups, apart = self.merge(stops, settings, roads=None)
        self.assertEqual(sorted(s.stop_id for s in kept), ["amts-1", "amts-3"])
        merged = next(s for s in kept if s.stop_id == "amts-1")
        self.assertAlmostEqual(merged.lat, LAT + 0.00025, places=6)
        self.assertEqual((groups[0]["identity"], groups[0]["side"], apart), ({"code"}, {"ignored"}, 0))

    def test_the_cap_holds_for_the_whole_group_not_only_neighbours(self):
        settings = {"max_distance_m": 150, "identity_fields": ["station_code"], "identity_name": False,
                    "ignore_side": True}
        # Platforms about 110 m apart in a line: each neighbour is within the cap, the ends are not.
        stops = [stop(f"amts-{i}", "X", i * 0.001, station_code="7") for i in range(4)]
        kept, groups, _ = self.merge(stops, settings, roads=None)
        self.assertGreater(len(kept), 1)
        for group in groups:
            self.assertLessEqual(group["span_m"], 150)

    def test_names_ignore_case_and_punctuation(self):
        self.assertEqual(normalise_name("  S.G. Highway (BRT) "), normalise_name("sg highway brt"))


class SplitTest(unittest.TestCase):
    def test_stations_that_stay_split_are_listed_with_their_distance(self):
        stops = [stop("a", "X", 0.0, station_code="7"), stop("b", "X", 0.002, station_code="7"),
                 stop("c", "Y", 0.0, station_code="8")]
        found = split_stations(stops, "station_code", EPSG)
        self.assertEqual([(v, len(g)) for v, g, _ in found], [("7", 2)])
        self.assertAlmostEqual(found[0][2], 221, delta=5)


class SatelliteTest(unittest.TestCase):
    SETTINGS = {"field": "category", "satellite": "Cabin", "anchor": "Station",
                "within_m": 75, "flag": "cabin"}

    def test_a_cabin_near_a_station_merges_and_a_far_one_is_flagged(self):
        station = stop("brts-s", "Station A", category="Station")
        near = stop("brts-n", "Station A cabin", 0.0003, category="Cabin")      # about 33 m
        far = stop("brts-f", "Lone cabin", 0.005, category="Cabin")             # about 550 m
        kept, merged, standalone = merge_satellites([station, near, far], self.SETTINGS, EPSG, key)
        self.assertEqual([s.stop_id for s in kept], ["brts-s", "brts-f"])
        self.assertEqual(station.merged_ids, ["brts-n"])
        self.assertEqual((station.lat, station.source_name), (LAT, "Station A"))
        self.assertEqual(far.flags, ["cabin"])
        self.assertEqual(station.flags, [])
        self.assertEqual(len(merged), 1)
        self.assertEqual(standalone, [far])


if __name__ == "__main__":
    unittest.main()
