"""Tests for excluding individual stops (`exclude_stops` in a city config).

Run from the repository root:

    python -m unittest tests.test_import -v

Most tests use a made-up city in a temporary folder. ExcludedChennaiStopsTest
reads the real Chennai sources. Nothing in the project is changed.
"""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.config import (CityConfig, _check_excluded_stops, _Validator,  # noqa: E402
                             load_config)
from pipeline.runlog import InputChanged, RunLog, SettingsChanged, StopResult  # noqa: E402

importer = importlib.import_module("pipeline.01_import_stations")

REASON = "campus shuttle"


def feature(number: int, lon: float, lat: float, name: str | None = None) -> dict:
    return {"type": "Feature", "properties": {"@id": f"node/{number}", "name": name},
            "geometry": {"type": "Point", "coordinates": [lon, lat]}}


class TempCity(unittest.TestCase):
    """Two modes, so that exclusion is tested on more than one."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.write("bus.geojson", [feature(1, 80.20, 13.00, "A"), feature(2, 80.21, 13.00),
                                   feature(3, 80.22, 13.00, "C")])
        self.write("metro.geojson", [feature(4, 80.23, 13.00, "D"),
                                     feature(5, 80.24, 13.00, "E")])

    def write(self, name: str, features: list) -> None:
        (self.tmp / name).write_text(
            json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")

    def config(self, excluded: list | None = None) -> CityConfig:
        modes = [{"id": mode, "source": {"type": "file", "path": f"{mode}.geojson",
                                         "name_fields": ["name"], "id_field": "@id"}}
                 for mode in ("bus", "metro")]
        data = {"city": {"id": "town", "name": "Town"},
                "geo": {"bbox": [80.0, 12.0, 81.0, 14.0], "utm_epsg": 32644},
                "transit_modes": modes, "dedupe": {"coordinate_precision": 6}}
        if excluded is not None:
            data["exclude_stops"] = [{"stop_id": i, "reason": REASON} for i in excluded]
        return CityConfig(self.tmp, self.tmp / "town.yaml", data, ())


class ExcludeStopsTest(TempCity):
    def test_listed_stops_of_any_mode_are_removed_and_the_rest_unchanged(self):
        everyone, _ = importer.import_stations(self.config())
        stops, report = importer.import_stations(self.config(["bus-n2", "metro-n5"]))
        self.assertEqual([s.stop_id for s in stops], ["bus-n1", "bus-n3", "metro-n4"])
        self.assertEqual(stops, [s for s in everyone if s.stop_id not in ("bus-n2", "metro-n5")])
        self.assertEqual([(s.stop_id, why) for s, why in report.removed],
                         [("bus-n2", REASON), ("metro-n5", REASON)])

    def test_report_lists_each_excluded_stop_with_its_reason(self):
        config = self.config(["bus-n2", "metro-n5"])
        stops, report = importer.import_stations(config)
        text = importer.build_report(config, stops, report)
        section = text.split("## Excluded stops")[1].split("\n## ")[0]
        self.assertIn("| bus | bus-n2 | (unnamed) | 80.2100000 | 13.0000000 | campus shuttle |",
                      section)
        self.assertIn("| metro | metro-n5 | E |", section)
        self.assertNotIn("bus-n1", section)
        self.assertNotIn("bus-n2", importer.to_geojson(stops))

    def test_no_exclusions_says_none(self):
        config = self.config()
        stops, report = importer.import_stations(config)
        text = importer.build_report(config, stops, report)
        self.assertIn("None.", text.split("## Excluded stops")[1].split("\n## ")[0])

    def test_an_id_that_matches_no_stop_stops_the_import(self):
        with self.assertRaises(importer.ImportFailure) as caught:
            importer.import_stations(self.config(["bus-n2", "bus-n99"]))
        self.assertIn("bus-n99", str(caught.exception))
        self.assertNotIn("bus-n2,", str(caught.exception))

    def test_excluding_a_stop_does_not_revive_its_coordinate_duplicate(self):
        self.write("metro.geojson", [feature(4, 80.20, 13.00, "D")])   # on top of bus-n1
        stops, report = importer.import_stations(self.config(["bus-n1"]))
        self.assertEqual([s.stop_id for s in stops], ["bus-n2", "bus-n3"])
        self.assertEqual([d.stop_id for d, _ in report.coord_dupes], ["metro-n4"])

    def test_config_rejects_bad_rules(self):
        validator = _Validator(self.tmp)
        _check_excluded_stops(validator, {"exclude_stops": [
            {"stop_id": "bus-n1", "reason": "x"}, {"stop_id": "bus-n1", "reason": "y"},
            {"stop_id": "bus-n2"}, {"stop_id": "not an id", "reason": "z"}]})
        problems = "\n".join(validator.errors)
        self.assertEqual(len(validator.errors), 3, problems)
        for expected in ("listed twice", "missing required field 'reason'", "like 'bus-n123'"):
            self.assertIn(expected, problems)


class ExclusionNeedsANewRunTest(TempCity):
    """An earlier run keeps its stops and results when the exclusion arrives."""

    def stops_file(self, excluded: list | None) -> list[dict]:
        stops, _ = importer.import_stations(self.config(excluded))
        return [{"stop_id": s.stop_id, "mode": s.mode, "lon": s.lon, "lat": s.lat}
                for s in stops]

    def test_existing_run_is_refused_unchanged_and_a_new_run_archives_it(self):
        base = self.tmp / "run"
        old_settings, new_settings = {"undirected": False}, {"undirected": True}
        everyone = self.stops_file(None)
        remaining = self.stops_file(["bus-n2"])
        with RunLog.open(base, old_settings) as run:
            run.sync(everyone)
            run.process_pending(lambda row: StopResult(
                50.0, 0.2, 2, 1, 0, {"type": "FeatureCollection", "features": []}))
        database = base / "current" / "run.sqlite"
        before = database.read_bytes()

        with RunLog.open(base, old_settings) as run:
            with self.assertRaises(InputChanged) as caught:
                run.sync(remaining)
        self.assertIn("bus-n2: no longer in the input", str(caught.exception))
        self.assertEqual(database.read_bytes(), before)
        with self.assertRaises(SettingsChanged):
            RunLog.open(base, new_settings)
        self.assertEqual(database.read_bytes(), before)

        with RunLog.open(base, new_settings, new_run=True) as run:
            archived = run.archived_to
            self.assertEqual(run.sync(remaining), 4)
            self.assertNotIn("bus-n2", [r["stop_id"] for r in run.rows()])
        self.assertEqual((archived / "run.sqlite").read_bytes(), before)
        self.assertEqual(len(list((archived / "networks").iterdir())), 5)


class ExcludedChennaiStopsTest(unittest.TestCase):
    """Reads the real Chennai sources. Writes nothing."""

    IITM = {f"bus-n{n}" for n in (4384940991, 4384940992, 4384979890, 4384980791,
                                  4384985391, 4384995091, 4384996591, 4385029489)}
    # Inside the campus, with no operator tag in OSM ("Admin bus stop").
    UNTAGGED = {"bus-n4385062589", "bus-n4385062689"}
    # The rest of the stops inside the campus that are not at the public gate.
    CAMPUS = {f"bus-n{n}" for n in (330654132, 5632367707, 5628388498, 330780590,
                                    4384995092, 4385019891, 4385019892, 5632367706,
                                    330780591, 2245351858, 330780587)}
    GATE = {"bus-n5631301422", "bus-n325191941"}       # on the main road: kept
    COLLEGE = {"bus-n12076683371"}                    # Panimalar Engineering College

    def test_exactly_the_campus_stops_are_excluded(self):
        if not (REPO_ROOT / "data/chennai/raw/chennai_ndvi_2023.tif").is_file():
            self.skipTest("the Chennai NDVI raster is not present, so the config cannot load")
        stops, report = importer.import_stations(load_config("chennai"))
        excluded = self.IITM | self.UNTAGGED | self.CAMPUS | self.COLLEGE
        self.assertEqual({s.stop_id for s, _ in report.removed}, excluded)
        self.assertEqual(len(report.removed), 22)
        self.assertFalse(excluded & {s.stop_id for s in stops})
        self.assertLessEqual(self.GATE, {s.stop_id for s in stops})
        self.assertEqual(len(stops), 1165)
        self.assertEqual(sum(s.mode == "bus" for s in stops), 1040)
        for stop, why in report.removed:
            self.assertEqual(stop.mode, "bus")
            tagged = stop.stop_id in self.IITM
            expected = ("IITM Transport Cell" if tagged else
                        "operator tag missing" if stop.stop_id in self.UNTAGGED else
                        "Panimalar" if stop.stop_id in self.COLLEGE else
                        "not served by MTC buses")
            self.assertIn(expected, why)
            self.assertEqual("iitm transport cell" in
                             " ".join(str(v) for v in stop.props.values()).lower(), tagged)
        # No other stop in the final list carries that label.
        self.assertEqual([s.stop_id for s in stops if "iitm transport cell" in
                          " ".join(str(v) for v in s.props.values()).lower()], [])


if __name__ == "__main__":
    unittest.main()
