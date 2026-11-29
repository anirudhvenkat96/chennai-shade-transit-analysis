"""Tests for the web export and the web build, on made-up stops."""

from __future__ import annotations

import copy
import csv
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from pipeline.config import CityConfig, load_config  # noqa: E402
from pipeline.runlog import RunLog, StopResult, build_settings  # noqa: E402

export = importlib.import_module("pipeline.08_export")

GRAPH = {"fingerprint": "graph-1", "osm_date": "2026-01-01T21:21:30Z"}
TAGS = "tags-1"


def street(length, ndvi, points=((80.2000004, 13.0000004), (80.201, 13.001))):
    missing = ndvi is None
    return {"type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [list(p) for p in points]},
            "properties": {"mean_ndvi": ndvi, "ndvi_missing": missing,
                           "is_shaded": not missing and ndvi > 0.3,
                           "length_reached_m": length, "segment_colour": "#cc3300",
                           "street_key": "k", "osmid": [1], "intervals_m": [[0, length]]}}


def result(score, streets, **diagnostics):
    return StopResult(
        shade_score=score, mean_ndvi=0.5, segments_total=len(streets),
        segments_shaded=sum(s["properties"]["is_shaded"] for s in streets),
        segments_missing=sum(s["properties"]["ndvi_missing"] for s in streets),
        network={"type": "FeatureCollection", "features": streets},
        diagnostics={"length_reached_m": sum(s["properties"]["length_reached_m"]
                                             for s in streets),
                     "segment_score": 11.1, "limited_walk_network": False, **diagnostics})


class SlimTest(unittest.TestCase):
    def test_a_network_keeps_only_rounded_lines_shading_and_reached_length(self):
        out = export.slim_network([street(114.96, 0.5), street(7, None)], 5)["features"]
        self.assertEqual([f["properties"] for f in out],
                         [{"s": 1, "m": 115.0}, {"s": None, "m": 7}])
        self.assertEqual(out[0]["geometry"]["coordinates"], [[80.2, 13.0], [80.201, 13.001]])

    def test_a_line_that_rounds_to_one_point_stays_a_line(self):
        self.assertEqual(export.rounded_line([[80.2, 13.0], [80.200000001, 13.0]], 5),
                         [[80.2, 13.0], [80.2, 13.0]])

    def test_mean_ndvi_is_weighted_by_reached_length_without_missing_streets(self):
        streets = [street(300, 0.5), street(100, 0.1), street(1000, None)]
        self.assertEqual(export.mean_ndvi_by_length(streets), 0.4)
        self.assertIsNone(export.mean_ndvi_by_length([street(5, None)]))


class RankingTest(unittest.TestCase):
    def test_ties_at_the_last_place_are_counted_and_ordered_by_name(self):
        stops = [{"stop_id": f"bus-{i}", "stop_name": name, "transit_type": "bus",
                  "shade_score": score}
                 for i, (name, score) in enumerate([("D", 0.0), ("C", 0.0), ("B", 0.0),
                                                    ("A", 9.0)])]
        low = export.ranking(stops, 2, highest=False)
        self.assertEqual([s["stop_name"] for s in low["stops"]], ["B", "C"])
        self.assertEqual(low["stops_at_last_score"], 3)
        self.assertEqual(export.ranking(stops, 1, highest=True)["stops"][0]["stop_name"], "A")


class ExportTest(unittest.TestCase):
    """A whole export from a made-up run."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        real = load_config("chennai")
        data = copy.deepcopy(real.data)
        data["ndvi"]["path"] = "raster.tif"
        (self.root / "raster.tif").write_bytes(b"not really a raster")
        self.config = CityConfig(self.root, real.config_path, data, ())
        self.outputs = self.root / "outputs" / "chennai"
        self.outputs.mkdir(parents=True)
        self.target = self.root / "web" / "dist" / "data" / "chennai"
        self.stops = [
            {"stop_id": "bus-a", "mode": "bus", "lon": 80.20000001, "lat": 13.0},
            {"stop_id": "bus-held", "mode": "bus", "lon": 80.21, "lat": 13.0},
            {"stop_id": "metro-m", "mode": "metro", "lon": 80.22, "lat": 13.0}]
        self.results = {
            "bus-a": result(75.0, [street(300, 0.5), street(100, 0.1)],
                            ambiguous_side=True),
            "bus-held": result(100.0, [street(50, 0.6)], limited_walk_network=True),
            "metro-m": result(25.0, [street(100, 0.5), street(300, 0.1), street(9, None)])}
        self.names = {"bus-a": 'A <b>"Stop"</b>', "bus-held": "Held", "metro-m": "Métro"}
        self.write_inputs()
        self.settings = build_settings(self.config, GRAPH["fingerprint"], TAGS)

    def write_inputs(self):
        features = [{"type": "Feature",
                     "properties": {"stop_id": s["stop_id"], "transit_type": s["mode"],
                                    "official_name": "Official" if s["mode"] == "metro" else None,
                                    "lines": ["Blue", "Green"] if s["mode"] == "metro" else None},
                     "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]}}
                    for s in self.stops]
        (self.outputs / "stations_input.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
        with open(self.outputs / "stop_names.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["stop_id", "name"])
            writer.writerows(self.names.items())

    def make_run(self, limit=None):
        with RunLog.open(self.outputs / "run", self.settings) as run:
            run.sync(self.stops)
            run.process_pending(lambda row: self.results[row["stop_id"]], limit=limit)
        return self.outputs / "run" / "current"

    def run_export(self, run_dir):
        return export.export(self.config, run_dir, self.target, GRAPH, TAGS)

    def stations(self):
        text = (self.target / "stations.geojson").read_text(encoding="utf-8")
        return {f["properties"]["stop_id"]: f for f in json.loads(text)["features"]}

    def test_stations_carry_the_agreed_fields(self):
        self.run_export(self.make_run())
        stations = self.stations()
        self.assertEqual(stations["metro-m"]["properties"], {
            "stop_id": "metro-m", "stop_name": "Métro", "transit_type": "metro",
            "shade_score": 25.0, "segment_score": 11.1, "mean_ndvi": 0.2, "length_m": 409,
            "scored_segments": 2, "flags": [], "held_out": False,
            "official_name": "Official", "lines": ["Blue", "Green"]})
        bus = stations["bus-a"]["properties"]
        self.assertEqual((bus["mean_ndvi"], bus["flags"], "lines" in bus),
                         (0.4, ["ambiguous_side"], False))
        held = stations["bus-held"]["properties"]
        self.assertEqual((held["held_out"], held["flags"]), (True, []))
        self.assertEqual(sorted(p.name for p in (self.target / "networks").iterdir()),
                         ["bus-a.geojson", "bus-held.geojson", "metro-m.geojson"])

    def test_held_out_stops_are_in_no_mean_or_ranking(self):
        summary = self.run_export(self.make_run())
        self.assertEqual((summary["stops"], summary["held_out"], summary["counted"],
                          summary["mean_score"]), (3, 1, 2, 50.0))
        modes = {m["id"]: m for m in summary["modes"]}
        self.assertEqual((modes["bus"]["stops"], modes["bus"]["held_out"],
                          modes["bus"]["mean_score"]), (2, 1, 75.0))
        self.assertIsNone(modes["mrts"]["mean_score"])
        listed = [s["stop_id"] for key in ("shadiest", "least_shaded")
                  for s in summary[key]["stops"]]
        self.assertNotIn("bus-held", listed)
        self.assertEqual(summary["method"]["summary"],
                         "600 m network walk, length-weighted, NDVI threshold 0.3, "
                         "Sentinel-2 dry season 2023, OpenStreetMap January 2026")

    def test_exporting_twice_gives_the_same_files_and_drops_old_ones(self):
        run_dir = self.make_run()
        self.run_export(run_dir)
        first = {p.relative_to(self.target): p.read_bytes()
                 for p in self.target.rglob("*") if p.is_file()}
        (self.target / "networks" / "bus-gone.geojson").write_text("{}")
        self.run_export(run_dir)
        self.assertEqual({p.relative_to(self.target): p.read_bytes()
                          for p in self.target.rglob("*") if p.is_file()}, first)

    def test_a_folder_that_is_not_an_export_is_left_alone(self):
        self.target.mkdir(parents=True)
        (self.target / "notes.txt").write_text("mine")
        with self.assertRaises(export.ExportError):
            self.run_export(self.make_run())
        self.assertEqual((self.target / "notes.txt").read_text(), "mine")

    def assert_refused(self, run_dir, words):
        with self.assertRaises(export.ExportError) as caught:
            self.run_export(run_dir)
        self.assertIn(words, str(caught.exception))
        self.assertFalse(self.target.exists())

    def test_an_unfinished_run_is_refused(self):
        self.assert_refused(self.make_run(limit=2), "not complete")

    def test_a_run_made_with_other_settings_is_refused(self):
        run_dir = self.make_run()
        self.config.data["ndvi"]["threshold"] = 0.4
        self.assert_refused(run_dir, "other settings")

    def test_names_for_other_stops_are_refused(self):
        run_dir = self.make_run()
        del self.names["bus-a"]
        self.write_inputs()
        self.assert_refused(run_dir, "different stops")

    def test_a_stop_that_moved_since_the_run_is_refused(self):
        run_dir = self.make_run()
        self.stops[0]["lat"] = 13.5
        self.write_inputs()
        self.assert_refused(run_dir, "moved")


class CommittedDataTest(unittest.TestCase):
    """The Chennai web data in the repository agrees with itself and the names."""

    @classmethod
    def setUpClass(cls):
        cls.data = REPO / "web" / "dist" / "data" / "chennai"
        cls.summary = json.loads((cls.data / "summary.json").read_text(encoding="utf-8"))
        cls.stops = [f["properties"] for f in json.loads(
            (cls.data / "stations.geojson").read_text(encoding="utf-8"))["features"]]

    def test_counts_and_the_accepted_city_mean(self):
        self.assertEqual((len(self.stops), self.summary["stops"], self.summary["held_out"],
                          self.summary["mean_score"]), (1165, 1165, 6, 26.12))
        counted = [p["shade_score"] for p in self.stops if not p["held_out"]]
        self.assertAlmostEqual(sum(counted) / len(counted), self.summary["mean_score"], 2)

    def test_names_match_the_names_file(self):
        with open(REPO / "outputs" / "chennai" / "stop_names.csv", encoding="utf-8",
                  newline="") as handle:
            names = {r["stop_id"]: r["name"] for r in csv.DictReader(handle)}
        self.assertEqual({p["stop_id"]: p["stop_name"] for p in self.stops}, names)

    def test_every_stop_has_its_network_and_there_are_no_others(self):
        self.assertEqual(sorted(p.stem for p in (self.data / "networks").iterdir()),
                         sorted(p["stop_id"] for p in self.stops))

    def test_rankings_hold_no_held_out_stop(self):
        held = {p["stop_id"] for p in self.stops if p["held_out"]}
        for key in ("shadiest", "least_shaded"):
            self.assertFalse(held & {s["stop_id"] for s in self.summary[key]["stops"]})


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class BuildTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.web = Path(folder.name) / "web"
        data = self.web / "dist" / "data" / "chennai"
        (data / "networks").mkdir(parents=True)
        (data / "summary.json").write_text(json.dumps({"map": {"title": "A & B"}}))
        (data / "stations.geojson").write_text("{}")
        for name in ("build.js", "index.template.html"):
            shutil.copy(REPO / "web" / name, self.web / name)

    def build(self, token=None, city=None):
        env = {k: v for k, v in os.environ.items() if k not in ("MAPBOX_TOKEN", "CITY")}
        env.update({k: v for k, v in (("MAPBOX_TOKEN", token), ("CITY", city)) if v})
        return subprocess.run(["node", str(self.web / "build.js")], env=env,
                              capture_output=True, text=True, cwd=self.web.parent)

    def test_the_page_is_filled_in(self):
        done = self.build("pk.made-up-for-this-test")
        self.assertEqual(done.returncode, 0, done.stderr)
        page = (self.web / "dist" / "index.html").read_text(encoding="utf-8")
        self.assertIn("<title>A &amp; B</title>", page)
        self.assertIn("const CITY = 'chennai';", page)
        for placeholder in ("YOUR_MAPBOX_TOKEN", "__CITY__", "__PAGE_TITLE__"):
            self.assertNotIn(placeholder, page)
        self.assertTrue(page.rstrip().endswith("</html>"))

    def test_a_missing_or_secret_token_and_missing_data_stop_the_build(self):
        for token, city in ((None, None), ("sk.secret", None), ("pk.x';alert(1)//", None),
                            ("pk.ok", "nowhere"), ("pk.ok", "../chennai")):
            with self.subTest(token=token, city=city):
                self.assertNotEqual(self.build(token, city).returncode, 0)
        self.assertFalse((self.web / "dist" / "index.html").exists())


if __name__ == "__main__":
    unittest.main()
