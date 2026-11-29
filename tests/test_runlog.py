"""Tests for the resume log (pipeline/runlog.py).

Run from the repository root:

    python -m unittest tests.test_runlog -v

The interruption tests start a real second Python process and kill it with
os._exit: no cleanup code runs and nothing more is committed, as in a crash or a
closed terminal. They do not simulate a power cut.

The worker is a stand-in for the analysis. It appends one line to a journal file
each time it starts a stop, so the journal records every time a stop was
processed, independently of the resume log.

Everything is written to temporary folders. No project data is changed, and no
network or map data is used.
"""

from __future__ import annotations

import importlib.util
import os
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.config import CityConfig, load_config  # noqa: E402
from pipeline.runlog import (InputChanged, MissingOutputs, RunLocked, RunLog,  # noqa: E402
                             RunLogError, SettingsChanged, StopResult, build_settings)

KILLED = 17          # exit code of a worker that was deliberately killed
SETTINGS = {"ndvi_threshold": 0.3, "method": "bbox", "distance_m": 600}


def make_stops(count: int) -> list[dict]:
    return [{"stop_id": f"bus-n{i:03d}", "mode": "bus",
             "lon": 80.2 + i / 1000, "lat": 13.0} for i in range(1, count + 1)]


def result_for(stop_id: str) -> StopResult:
    return StopResult(shade_score=42.0, mean_ndvi=0.25, segments_total=10,
                      segments_shaded=4, segments_missing=1,
                      network={"type": "FeatureCollection", "features": [],
                               "stop_id": stop_id})


def journal_lines(journal: Path) -> list[str]:
    return journal.read_text(encoding="utf-8").split() if journal.exists() else []


def recording_worker(journal: Path, before_return=None):
    """A fake analysis that notes each stop it starts."""
    def process(row: dict) -> StopResult:
        with open(journal, "a", encoding="utf-8") as handle:
            handle.write(row["stop_id"] + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if before_return:
            before_return(row["stop_id"])
        return result_for(row["stop_id"])
    return process


# ── The second process ──────────────────────────────────────────────────────

def child_main(base: str, journal: str, count: str, kill_point: str, victim: str) -> None:
    """Process pending stops. Optionally die at `victim`.

    kill_point: "none"      run to the end
                "during"    die while the stop is being processed
                "after-file" die after its network file is written, before commit
    """
    def die_if_victim(stop_id):
        if stop_id == victim:
            os._exit(KILLED)

    if kill_point == "after-file":
        original = RunLog._mark_success

        def mark_or_die(self, stop_id, *args):
            die_if_victim(stop_id)
            original(self, stop_id, *args)
        RunLog._mark_success = mark_or_die

    with RunLog.open(base, SETTINGS) as run:
        run.sync(make_stops(int(count)))
        run.process_pending(recording_worker(
            Path(journal), die_if_victim if kill_point == "during" else None))


# ── Tests ───────────────────────────────────────────────────────────────────

class TempRunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.base = self.tmp / "run"
        self.journal = self.tmp / "journal.txt"

    def open_run(self, settings=SETTINGS, **options) -> RunLog:
        run = RunLog.open(self.base, settings, **options)
        self.addCleanup(run.close)       # runs before the folder is removed
        return run

    def finished_run(self, count=3) -> RunLog:
        run = self.open_run()
        run.sync(make_stops(count))
        run.process_pending(recording_worker(self.journal))
        return run


class InterruptedRunTest(TempRunTest):
    COUNT = 10
    VICTIM = "bus-n005"

    def start_child(self, kill_point: str) -> int:
        command = [sys.executable, "-m", "tests.test_runlog", "--child",
                   str(self.base), str(self.journal), str(self.COUNT), kill_point, self.VICTIM]
        done = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=60)
        if done.returncode not in (0, KILLED):
            self.fail(f"worker crashed unexpectedly:\n{done.stderr}")
        return done.returncode

    def snapshot(self):
        """Every completed stop's row, and its network file's contents and time."""
        with RunLog.open(self.base, SETTINGS) as run:
            rows = {r["stop_id"]: r for r in run.rows() if r["status"] == "success"}
            files = {}
            for stop_id, row in rows.items():
                path = run.networks_dir / row["network_file"]
                files[stop_id] = (path.read_bytes(), path.stat().st_mtime_ns)
            return rows, files, run.progress()

    def check_kill_and_restart(self, kill_point: str):
        all_ids = [s["stop_id"] for s in make_stops(self.COUNT)]
        done_first = all_ids[:4]

        # 1. Run until the process is killed at the fifth stop.
        self.assertEqual(self.start_child(kill_point), KILLED)
        first_journal = journal_lines(self.journal)
        self.assertEqual(first_journal, all_ids[:5])
        rows_before, files_before, progress = self.snapshot()
        self.assertEqual(sorted(rows_before), done_first)
        self.assertEqual(progress, {"pending": 6, "success": 4, "failed": 0, "total": 10})
        victim_file = self.base / "current" / "networks" / f"{self.VICTIM}.geojson"
        self.assertEqual(victim_file.exists(), kill_point == "after-file")

        # 2. Restart with exactly the same command, without the kill.
        self.assertEqual(self.start_child("none"), 0)
        second_journal = journal_lines(self.journal)[len(first_journal):]
        rows_after, files_after, progress = self.snapshot()

        # No completed stop was started again; only unfinished ones ran.
        self.assertEqual(second_journal, all_ids[4:])
        self.assertFalse(set(second_journal) & set(done_first))
        # Their rows and network files were not touched.
        for stop_id in done_first:
            self.assertEqual(rows_after[stop_id], rows_before[stop_id])
            self.assertEqual(files_after[stop_id], files_before[stop_id])
        # One row and one completion per stop, and no stray files.
        self.assertEqual(progress, {"pending": 0, "success": 10, "failed": 0, "total": 10})
        self.assertEqual(sorted(rows_after), all_ids)
        self.assertEqual({r["attempts"] for r in rows_after.values()}, {1})
        self.assertEqual(sorted(p.name for p in victim_file.parent.iterdir()),
                         [f"{i}.geojson" for i in all_ids])

        # Only the stop that was in progress at the kill was started twice.
        starts = Counter(journal_lines(self.journal))
        self.assertEqual({i: n for i, n in starts.items() if n > 1}, {self.VICTIM: 2})

        # 3. A further restart does no work at all.
        self.assertEqual(self.start_child("none"), 0)
        self.assertEqual(sum(Counter(journal_lines(self.journal)).values()), 11)

        print(f"\n  killed '{kill_point}' at {self.VICTIM}")
        print(f"  {'stop':<10} {'times started':>13} {'times completed':>16}")
        for stop_id in all_ids:
            note = "  <- unfinished at the kill, so redone" if stop_id == self.VICTIM else ""
            print(f"  {stop_id:<10} {starts[stop_id]:>13} "
                  f"{rows_after[stop_id]['attempts']:>16}{note}")

    def test_killed_while_processing_a_stop(self):
        self.check_kill_and_restart("during")

    def test_killed_after_network_file_but_before_commit(self):
        self.check_kill_and_restart("after-file")

    def test_ctrl_c_leaves_the_stop_unfinished(self):
        def interrupt(stop_id):
            if stop_id == "bus-n002":
                raise KeyboardInterrupt

        with RunLog.open(self.base, SETTINGS) as run:
            run.sync(make_stops(3))
            with self.assertRaises(KeyboardInterrupt):
                run.process_pending(recording_worker(self.journal, interrupt))
        run = self.open_run()
        self.assertEqual(run.row("bus-n002")["status"], "pending")
        self.assertEqual(run.row("bus-n002")["attempts"], 0)
        run.process_pending(recording_worker(self.journal))
        self.assertEqual(journal_lines(self.journal),
                         ["bus-n001", "bus-n002", "bus-n002", "bus-n003"])


class CompletedStopTest(TempRunTest):
    def test_resuming_twice_changes_nothing(self):
        report = self.tmp / "analysis_log.csv"
        with RunLog.open(self.base, SETTINGS) as run:
            run.sync(make_stops(3))
            run.process_pending(recording_worker(self.journal))
            run.export_csv(report)
        first = report.read_bytes()
        for _ in range(2):
            with RunLog.open(self.base, SETTINGS) as run:
                self.assertEqual(run.sync(make_stops(3)), 0)
                self.assertEqual(run.work_list(), [])
                run.process_pending(recording_worker(self.journal))
                run.export_csv(report)
            self.assertEqual(report.read_bytes(), first)
        self.assertEqual(len(journal_lines(self.journal)), 3)

    def test_completed_stop_cannot_be_overwritten(self):
        run = self.finished_run()
        before = run.row("bus-n001")
        with self.assertRaises(RunLogError):
            run.complete("bus-n001", result_for("something else"))
        with self.assertRaises(RunLogError):
            run.fail("bus-n001", "late failure")
        self.assertEqual(run.row("bus-n001"), before)
        text = (run.networks_dir / "bus-n001.geojson").read_text(encoding="utf-8")
        self.assertNotIn("something else", text)

    def test_missing_network_file_needs_an_explicit_repair(self):
        run = self.finished_run()
        (run.networks_dir / "bus-n002.geojson").unlink()
        with self.assertRaises(MissingOutputs):
            run.process_pending(recording_worker(self.journal))
        with self.assertRaises(RunLogError):
            run.repair("bus-n001")                  # its file is still there
        run.repair("bus-n002")
        run.process_pending(recording_worker(self.journal))
        self.assertEqual(Counter(journal_lines(self.journal)),
                         {"bus-n001": 1, "bus-n002": 2, "bus-n003": 1})


class FailedStopTest(TempRunTest):
    def test_failed_stop_retries_in_one_row_then_stops(self):
        run = self.open_run()
        run.sync(make_stops(3))

        def broken(stop_id):
            if stop_id == "bus-n002":
                raise RuntimeError("no streets found")

        worker = recording_worker(self.journal, broken)
        for _ in range(5):
            run.process_pending(worker, max_attempts=3)
        row = run.row("bus-n002")
        self.assertEqual((row["status"], row["attempts"]), ("failed", 3))
        self.assertIn("no streets found", row["error"])
        self.assertEqual(len(run.rows()), 3)
        self.assertEqual(Counter(journal_lines(self.journal)),
                         {"bus-n001": 1, "bus-n002": 3, "bus-n003": 1})

    def test_failed_stop_can_succeed_later(self):
        run = self.open_run()
        run.sync(make_stops(1))
        run.fail("bus-n001", "temporary problem")
        run.process_pending(recording_worker(self.journal))
        row = run.row("bus-n001")
        self.assertEqual((row["status"], row["attempts"], row["error"]), ("success", 2, None))

    def test_nan_score_is_a_failure_not_a_blank_result(self):
        run = self.open_run()
        run.sync(make_stops(1))
        run.process_pending(
            lambda row: StopResult(float("nan"), None, 1, 0, 1, {}))
        self.assertEqual(run.row("bus-n001")["status"], "failed")
        self.assertEqual(list(run.networks_dir.iterdir()), [])


class ChangedSettingsTest(TempRunTest):
    CHANGED = {**SETTINGS, "ndvi_threshold": 0.35}

    def test_changed_setting_is_refused_and_nothing_changes(self):
        self.finished_run().close()
        database = self.base / "current" / "run.sqlite"
        before = database.read_bytes()
        with self.assertRaises(SettingsChanged) as caught:
            RunLog.open(self.base, self.CHANGED)
        self.assertIn("ndvi_threshold: 0.3 -> 0.35", str(caught.exception))
        self.assertEqual(database.read_bytes(), before)
        self.open_run()                              # the old settings still resume

    def test_new_run_archives_the_old_results(self):
        self.finished_run().close()
        run = self.open_run(self.CHANGED, new_run=True)
        self.assertEqual(run.progress()["total"], 0)
        self.assertEqual(list(run.networks_dir.iterdir()), [])
        old = run.archived_to
        self.assertEqual(len(list((old / "networks").iterdir())), 3)
        self.assertTrue((old / "run.sqlite").is_file())
        run.sync(make_stops(3))
        self.assertEqual(len(run.work_list()), 3)    # everything is recalculated

    def test_every_setting_changes_the_refusal(self):
        raster = self.tmp / "ndvi.tif"
        raster.write_bytes(b"first raster")
        data = {
            "ndvi": {"path": "ndvi.tif", "threshold": 0.3, "nodata": None},
            "geo": {"utm_epsg": 32644},
            "walk": {"distance_m": 600, "method": "bbox", "network_type": "walk",
                     "segment_buffer_m": 8, "score_weighting": "segment",
                     "missing_segment": "zero", "undirected": False, "trim_at_limit": True,
                     "snap": {"max_m": 500},
                     "limited_walk": {"min_length_m": 2000, "min_scored_segments": 10}},
        }
        config = CityConfig(self.tmp, self.tmp / "city.yaml", data, ())
        original = build_settings(config, "graph-1")
        RunLog.open(self.base, original).close()

        def refused(settings):
            with self.assertRaises(SettingsChanged):
                RunLog.open(self.base, settings)

        refused(build_settings(config, "graph-2"))
        for section, key, value in [
                ("ndvi", "threshold", 0.4), ("ndvi", "nodata", -9999),
                ("geo", "utm_epsg", 32643), ("walk", "distance_m", 500),
                ("walk", "method", "network"), ("walk", "segment_buffer_m", 10),
                ("walk", "score_weighting", "length"), ("walk", "missing_segment", "exclude"),
                ("walk", "undirected", True), ("walk", "trim_at_limit", False)]:
            with self.subTest(setting=key):
                old = data[section][key]
                data[section][key] = value
                refused(build_settings(config, "graph-1", "tags"))
                data[section][key] = old

        # Same path, different contents.
        raster.write_bytes(b"second raster")
        refused(build_settings(config, "graph-1", "tags"))
        raster.write_bytes(b"first raster")
        data["walk"]["distance_m"] = 600.0           # the same value as 600
        RunLog.open(self.base, build_settings(config, "graph-1")).close()


class ChangedInputTest(TempRunTest):
    def test_shuffled_and_added_stops_keep_completed_work(self):
        run = self.finished_run()
        before = {r["stop_id"]: r for r in run.rows()}
        stops = make_stops(5)
        random.Random(1).shuffle(stops)
        self.assertEqual(run.sync(stops), 2)
        self.assertEqual([r["stop_id"] for r in run.work_list()], ["bus-n004", "bus-n005"])
        for stop_id, row in before.items():
            self.assertEqual(run.row(stop_id), row)

    def test_moved_removed_or_reclassified_stop_is_refused(self):
        run = self.finished_run()
        moved, reclassified = make_stops(4), make_stops(4)
        moved[0]["lat"] += 0.001
        reclassified[0]["mode"] = "metro"
        before = run.rows()
        for name, stops in [("moved", moved), ("reclassified", reclassified),
                            ("removed", make_stops(4)[1:]),
                            ("repeated", make_stops(3) + make_stops(1))]:
            with self.subTest(change=name):
                with self.assertRaises(InputChanged):
                    run.sync(stops)
                self.assertEqual(run.rows(), before)  # not even the new stop was added


class SingleWriterTest(TempRunTest):
    def test_second_writer_is_refused_until_the_first_closes(self):
        first = self.open_run()
        with self.assertRaises(RunLocked):
            RunLog.open(self.base, SETTINGS)
        with self.assertRaises(RunLocked):
            RunLog.open(self.base, SETTINGS, new_run=True)
        first.close()
        self.open_run()


class ImportedIdTest(unittest.TestCase):
    """Reads the real Chennai sources. Writes nothing."""

    def test_stop_ids_do_not_depend_on_row_order(self):
        if not (REPO_ROOT / "data/chennai/raw/chennai_ndvi_2023.tif").is_file():
            self.skipTest("the Chennai NDVI raster is not present, so the config cannot load")
        spec = importlib.util.spec_from_file_location(
            "import_stations", REPO_ROOT / "pipeline" / "01_import_stations.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module              # dataclasses needs this
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(module)
        config = load_config("chennai")

        def imported():
            stops, _ = module.import_stations(config)
            return [(s.stop_id, s.mode, s.name, s.lon, s.lat) for s in stops]

        expected = imported()
        read_source = module.read_source
        for seed in (1, 2, 3):
            def shuffled(*args, seed=seed):
                records = read_source(*args)
                random.Random(seed).shuffle(records)
                return records
            module.read_source = shuffled
            self.assertEqual(imported(), expected, f"differs with shuffle {seed}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child_main(*sys.argv[2:])
    else:
        unittest.main()
