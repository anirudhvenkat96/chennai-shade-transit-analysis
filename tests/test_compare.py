"""Tests for comparing two runs by stop ID (pipeline/06_compare.py --against).

Run from the repository root:

    python -m unittest tests.test_compare -v

The runs are made up, in temporary folders. No project data is read or changed.
"""

from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.runlog import RunLog, StopResult  # noqa: E402
from pipeline.shade import score_by_length  # noqa: E402

comparison = importlib.import_module("pipeline.06_compare")

SETTINGS = {"graph": "g", "raster_sha256": "r", "method": "bbox",
            "undirected": False, "missing_segment": "zero"}
NEW_SETTINGS = {**SETTINGS, "undirected": True, "missing_segment": "exclude"}


def stop(stop_id: str, lon: float = 80.2, mode: str = "bus") -> dict:
    return {"stop_id": stop_id, "mode": mode, "lon": lon, "lat": 13.0}


def segment(number: int, ndvi: float | None, reverse=False, zero=False) -> dict:
    """Street `number`. ndvi None is missing: saved as 0.0 under `zero`."""
    points = [[80.2, 13.0 + number / 1000], [80.201, 13.0 + number / 1000]]
    missing = ndvi is None
    saved = 0.0 if missing and zero else ndvi
    return {"type": "Feature",
            "geometry": {"type": "LineString",
                         "coordinates": points[::-1] if reverse else points},
            "properties": {"mean_ndvi": saved, "ndvi_missing": missing,
                           "is_shaded": saved is not None and saved > 0.3}}


def result(segments: list, score, missing: int = 0) -> StopResult:
    return StopResult(score, None, len(segments),
                      sum(f["properties"]["is_shaded"] for f in segments), missing,
                      {"type": "FeatureCollection", "features": segments})


def both_directions(*streets) -> list:
    """The 5a form: each (number, ndvi) twice."""
    return [segment(n, v, reverse, zero=True) for n, v in streets for reverse in (False, True)]


def once(*streets) -> list:
    return [segment(n, v) for n, v in streets]


class CompareRunsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def make_run(self, name: str, settings: dict, stops: list, results: dict) -> Path:
        """A stop whose result is None fails."""
        def process(row):
            if results[row["stop_id"]] is None:
                raise ValueError("no streets")
            return results[row["stop_id"]]

        with RunLog.open(self.tmp / name, settings) as run:
            run.sync(stops)
            run.process_pending(process, max_attempts=1)
            return run.run_dir

    def pair(self):
        same = ((1, 0.5), (2, 0.1))
        old = self.make_run(
            "old", SETTINGS,
            [stop("bus-same"), stop("bus-gap"), stop("bus-removed"), stop("bus-failed")],
            {"bus-same": result(both_directions(*same), 50.0),
             "bus-gap": result(both_directions((1, 0.5), (2, None)), 50.0, 2),
             "bus-removed": result(both_directions(*same), 50.0),
             "bus-failed": None})
        new = self.make_run(
            "new", NEW_SETTINGS,
            [stop("bus-same"), stop("bus-gap"), stop("bus-added"), stop("bus-failed")],
            {"bus-same": result(once(*same), 50.0),
             "bus-gap": result(once((1, 0.5), (2, None)), 100.0, 1),
             "bus-added": result(once(*same), 50.0),
             "bus-failed": None})
        return new, old

    def test_matches_by_id_and_separates_removed_added_and_failed(self):
        found = comparison.compare_runs(*self.pair())
        self.assertEqual([r["stop_id"] for r in found["rows"]], ["bus-gap", "bus-same"])
        self.assertEqual([s["stop_id"] for s in found["removed"]], ["bus-removed"])
        self.assertEqual([s["stop_id"] for s in found["added"]], ["bus-added"])
        self.assertEqual([a["stop_id"] for a, _ in found["not_compared"]], ["bus-failed"])

    def test_counting_each_street_once_changes_no_street(self):
        rows = {r["stop_id"]: r for r in comparison.compare_runs(*self.pair())["rows"]}
        same = rows["bus-same"]
        self.assertEqual((same["difference"], same["old_segments"], same["new_segments"]),
                         (0.0, 4, 2))
        self.assertEqual((same["old_streets"], same["new_streets"], same["old_repeated"],
                          same["new_repeated"]), (2, 2, 2, 0))
        for key in ("only_old", "only_new", "ndvi_changed", "shade_changed", "ndvi_gap"):
            self.assertEqual(same[key], 0, key)
        gap = rows["bus-gap"]
        self.assertEqual((gap["difference"], gap["old_missing"], gap["new_missing"],
                          gap["ndvi_changed"], gap["shade_changed"]), (50.0, 2, 1, 0, 0))

    def test_lost_repeated_and_resampled_streets_are_counted(self):
        old = self.make_run("old", SETTINGS, [stop("bus-a")],
                            {"bus-a": result(both_directions((1, 0.5), (2, 0.1)), 50.0)})
        new = self.make_run("new", NEW_SETTINGS, [stop("bus-a")], {"bus-a": result(
            [segment(1, 0.2), segment(1, 0.2, reverse=True), segment(3, 0.6)], 33.3)})
        row = comparison.compare_runs(new, old)["rows"][0]
        self.assertEqual((row["only_old"], row["only_new"], row["new_repeated"],
                          row["ndvi_changed"], row["shade_changed"]), (1, 1, 1, 1, 1))
        self.assertAlmostEqual(row["ndvi_gap"], 0.3)

    def test_report_lists_removed_stops_with_their_reason(self):
        found = comparison.compare_runs(*self.pair())
        text = comparison.build_run_report(
            {"title": "T", "run": "new", "against": "old"}, found,
            {"bus-same": "Same", "bus-gap": "Gap"}, {"bus-removed": "campus shuttle"})
        section = lambda title: text.split(f"## {title}")[1].split("\n## ")[0]
        self.assertIn("| `bus-removed` | bus | 50.0% | 4 | campus shuttle |",
                      section("Removed stops"))
        self.assertIn("`bus-added`", section("Added stops"))
        self.assertIn("failed: ValueError: no streets", section("In both runs but not compared"))
        self.assertIn("| undirected | False | True |", section("Settings that differ"))
        self.assertNotIn("different inputs", text)
        summary = section("Summary (stops scored in both runs)")
        self.assertIn("| All | 2 | 1 | 25.00 |", summary)
        self.assertIn("| Stops with any segment without NDVI | 1 | 1 |", section("Missing NDVI"))
        self.assertNotIn("bus-removed", section("Every compared stop"))

    def test_different_inputs_are_called_out(self):
        new, old = self.pair()
        found = comparison.compare_runs(new, old)
        found["settings"]["new"] = {**NEW_SETTINGS, "graph": "other"}
        text = comparison.build_run_report(
            {"title": "T", "run": "new", "against": "old"}, found, {}, {})
        self.assertIn("different inputs (graph)", text)

    def test_a_moved_stop_with_the_same_id_is_refused(self):
        streets = both_directions((1, 0.5))
        old = self.make_run("old", SETTINGS, [stop("bus-a")], {"bus-a": result(streets, 100.0)})
        new = self.make_run("new", NEW_SETTINGS, [stop("bus-a", lon=80.3)],
                            {"bus-a": result(once((1, 0.5)), 100.0)})
        with self.assertRaises(comparison.CompareError):
            comparison.compare_runs(new, old)

    def test_comparing_a_run_with_itself_is_refused(self):
        _, old = self.pair()
        with self.assertRaises(comparison.CompareError):
            comparison.compare_runs(old, old)

    def test_a_saved_score_is_checked_by_its_own_weighting(self):
        saved = [{"missing": False, "shaded": True, "length": 100.0},
                 {"missing": False, "shaded": False, "length": 300.0}]
        comparison.check_score("bus-a", "new", 25.0, saved, "exclude", "length")
        comparison.check_score("bus-a", "old", 50.0, saved, "exclude", "segment")
        for score, weighting in ((50.0, "length"), (25.0, "segment")):
            with self.subTest(weighting=weighting), self.assertRaises(comparison.CompareError):
                comparison.check_score("bus-a", "new", score, saved, "exclude", weighting)

    def test_length_rounding_near_a_half_does_not_fail_the_check(self):
        # Exact lengths give just over 14.05, saved as 14.1. Rounded to 0.01 m
        # they give just under it, which on its own rounds to 14.0.
        exact = [(True, 14.0504), (False, 40.0051), (False, 45.9451)]
        score, _ = score_by_length([m for _, m in exact],
                                   [0.5 if shaded else 0.1 for shaded, _ in exact],
                                   0.3, "exclude")
        saved = [{"missing": False, "shaded": shaded, "length": round(m, 2)}
                 for shaded, m in exact]
        from_file = 100 * saved[0]["length"] / sum(s["length"] for s in saved)
        self.assertEqual((score, round(from_file, 1)), (14.1, 14.0))
        comparison.check_score("bus-a", "new", score, saved, "exclude", "length")

    def test_the_length_tolerance_is_no_wider_than_the_rounding(self):
        # 1,000 m of street: rounding can move the score by about 0.001 points.
        def street(shaded, length):
            return {"missing": False, "shaded": shaded, "length": length}

        for shaded_m, accepted in ((140.50, True), (140.49, False), (141.50, True),
                                   (141.51, False)):
            saved = [street(True, shaded_m), street(False, round(1000 - shaded_m, 2))]
            with self.subTest(shaded_m=shaded_m):
                if accepted:
                    comparison.check_score("bus-a", "new", 14.1, saved, "exclude", "length")
                else:
                    with self.assertRaises(comparison.CompareError):
                        comparison.check_score("bus-a", "new", 14.1, saved, "exclude",
                                               "length")

    def test_a_trimmed_street_is_checked_only_when_the_same_part_was_reached(self):
        def street(ndvi, intervals):
            return {"points": ((80.2, 13.0), (80.21, 13.0)), "ndvi": ndvi, "missing": False,
                    "shaded": ndvi > 0.3, "trimmed": True, "intervals": intervals}

        for new, apart, changed in [(street(0.5, [[0, 10]]), 0, 0),
                                    (street(0.6, [[0, 10]]), 0, 1),
                                    (street(0.6, [[0, 20]]), 1, 0),
                                    (street(0.6, None), 1, 0)]:
            with self.subTest(new=new):
                row = comparison.compare_streets([street(0.5, [[0, 10]])], [new])
                self.assertEqual((row["shared_trimmed"], row["ndvi_changed"]), (apart, changed))

    def test_a_changed_segment_score_is_called_out(self):
        found = comparison.compare_runs(*self.pair())
        found["settings"]["old"] = {**SETTINGS, "score_weighting": "segment"}
        found["settings"]["new"] = {**NEW_SETTINGS, "score_weighting": "length"}
        walk = {key: 1 for key in ("snap_m", "nearest_scored_m", "length_reached_m",
                                   "max_reached_m", "streets_trimmed", "streets_under_10m")}
        found["walks"] = {"bus-same": {**walk, "segment_score": 50.0},
                          "bus-gap": {**walk, "segment_score": 99.0}}
        text = comparison.build_run_report(
            {"title": "T", "run": "new", "against": "old"}, found, {}, {})
        self.assertIn("equals the earlier run's score for **1 of 2**", text)
        self.assertIn("something besides the weighting", text)
        self.assertIn("| `bus-gap` | 50.0 | 99.0 |", text)

    def test_comparing_changes_neither_run(self):
        new, old = self.pair()
        before = [(folder / "run.sqlite").read_bytes() for folder in (new, old)]
        comparison.compare_runs(new, old)
        self.assertEqual([(folder / "run.sqlite").read_bytes() for folder in (new, old)], before)


if __name__ == "__main__":
    unittest.main()
