"""Score each stop's streets and record progress in the resume log.

Run from the repository root:

    python pipeline/05_analyze.py --city chennai --stops cities/chennai.test_stops.csv

Without --stops, every stop in stations_input.geojson is analysed, in
outputs/{city}/run/. With --stops, only the listed stops are analysed, in a
separate run under outputs/{city}/run/test-{file name}/, so a test never mixes
with the full run.

Run the same command again to resume. Completed stops are skipped.

    --fixtures FILE    analyse removed or made-up stops from a CSV with stop_id,
                       mode, lon and lat, in outputs/{city}/run/fixtures-{name}/
    --new-run          archive the current run and start again. Use it once:
                       repeating it after an interruption starts over again.
    --repair STOP_ID   redo a completed stop whose network file is missing
    --limit N          process at most N stops, then stop
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import REPO_ROOT, ConfigError, load_config  # noqa: E402
from pipeline.network import CityNetwork, NetworkError, graph_path  # noqa: E402
from pipeline.resources import describe_peak  # noqa: E402
from pipeline.runlog import (HELD_OUT_FLAG, MAX_ATTEMPTS, RunLog,  # noqa: E402
                             RunLogError, build_settings, is_held_out, read_stops)
from pipeline.shade import (FLAGS, StopAnalyser, UnsupportedMethod,  # noqa: E402
                            check_supported)
from pipeline.waytags import WayTags, way_tags_path  # noqa: E402


def read_labels(path: Path) -> dict:
    """stop_id -> display name."""
    with open(path, encoding="utf-8") as handle:
        return {f["properties"]["stop_id"]: f["properties"]["stop_name"] or "(unnamed)"
                for f in json.load(handle)["features"]}


def read_selection(path: Path) -> list[str]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "stop_id" not in (reader.fieldnames or []):
            raise RunLogError(f"{path} needs a 'stop_id' column")
        return [row["stop_id"].strip() for row in reader if row["stop_id"].strip()]


def read_fixtures(path: Path) -> tuple[list, dict]:
    """Stops and labels from a CSV with stop_id, mode, lon, lat and name."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"stop_id", "mode", "lon", "lat"} - set(reader.fieldnames or [])
        if missing:
            raise RunLogError(f"{path} lacks the column(s) {', '.join(sorted(missing))}")
        rows = list(reader)
    stops = [{"stop_id": r["stop_id"], "mode": r["mode"], "lon": float(r["lon"]),
              "lat": float(r["lat"])} for r in rows]
    return stops, {r["stop_id"]: r.get("name") or "(unnamed)" for r in rows}


def print_diagnostics(rows: list, labels: dict) -> None:
    """Step 6 distances and flags. Nothing is printed for earlier methods."""
    found = [(r, json.loads(r["diagnostics"])) for r in rows if r.get("diagnostics")]
    if not found:
        return
    print("\nStep 6 flags (a stop can have several):")
    for flag in FLAGS:
        print(f"  {flag:<20} {sum(bool(d.get(flag)) for _, d in found)}")
    for row, d in found:
        raised = [flag for flag in FLAGS if d.get(flag)]
        if raised:
            print(f"  {row['stop_id']} {labels.get(row['stop_id'], '')}: {', '.join(raised)} "
                  f"(snap {d['snap_m']} m, nearest scored {d['nearest_scored_m']} m)")


def with_progress(analyser, labels: dict, total: int):
    """Print one line for each stop as it is processed."""
    done = 0

    def process(stop: dict):
        nonlocal done
        done += 1
        stop_id = stop["stop_id"]
        print(f"[{done}/{total}] {stop_id}  {stop['mode']}  {labels[stop_id]}", flush=True)
        started = time.monotonic()
        try:
            result = analyser(stop)
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
            raise
        score = ("no score" if result.shade_score is None
                 else f"{result.shade_score}% shaded")
        reference = (result.diagnostics or {}).get("segment_score")
        if reference is not None:
            score += f", {reference}% by segment count"
        print(f"    {score} ({result.segments_shaded} of "
              f"{result.segments_total} segments, {result.segments_missing} without NDVI)  "
              f"{time.monotonic() - started:.1f} s", flush=True)
        return result

    return process


def print_summary(run: RunLog, labels: dict) -> None:
    rows = run.rows()
    progress = run.progress()
    print(f"\nRun totals: {progress['success']} complete, {progress['failed']} failed, "
          f"{progress['pending']} pending, of {progress['total']}")
    by_mode = defaultdict(list)
    for row in rows:
        if row["status"] == "success":
            by_mode[row["mode"]].append(row)
    if by_mode:
        print(f"  {'mode':<14} {'stops':>5} {'held out':>8} {'mean score':>11} {'segments':>9} "
              f"{'without NDVI':>13}")
        for mode, group in sorted(by_mode.items()):
            # With missing_segment: exclude, a stop with no NDVI at all has no score.
            scores = [r["shade_score"] for r in group
                      if r["shade_score"] is not None and not is_held_out(r)]
            mean = f"{sum(scores) / len(scores):>10.1f}%" if scores else f"{'none':>11}"
            print(f"  {mode:<14} {len(group):>5} {sum(map(is_held_out, group)):>8} {mean} "
                  f"{sum(r['segments_total'] for r in group):>9} "
                  f"{sum(r['segments_missing'] for r in group):>13}")
        complete = [r for group in by_mode.values() for r in group]
        counted = [r["shade_score"] for r in complete
                   if r["shade_score"] is not None and not is_held_out(r)]
        if counted:
            print(f"  city-wide mean: {sum(counted) / len(counted):.1f}% over {len(counted)} stops")
        by_segment = [json.loads(r.get("diagnostics") or "{}").get("segment_score")
                      for r in complete if not is_held_out(r)]
        by_segment = [s for s in by_segment if s is not None]
        if by_segment:
            print(f"  city-wide mean by segment count (reference): "
                  f"{sum(by_segment) / len(by_segment):.1f}% over {len(by_segment)} stops")
        print(f"  held out of averages and rankings ({HELD_OUT_FLAG}): "
              f"{sum(map(is_held_out, complete))} stop(s); their scores are kept")
        print(f"  stops with any segment without NDVI: "
              f"{sum(r['segments_missing'] > 0 for r in complete)}; stops without a score: "
              f"{sum(r['shade_score'] is None for r in complete)}")
    print_diagnostics(rows, labels)
    for row in rows:
        if row["status"] == "failed":
            print(f"  failed ({row['attempts']} attempt(s)): {row['stop_id']} "
                  f"{labels.get(row['stop_id'], '')}: {row['error']}")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Analyse shade around transit stops.")
    parser.add_argument("--city", required=True)
    parser.add_argument("--stops", type=Path,
                        help="CSV with a stop_id column; analyse only these, in a test run")
    parser.add_argument("--fixtures", type=Path,
                        help="CSV with stop_id, mode, lon, lat; a separate run")
    parser.add_argument("--new-run", action="store_true",
                        help="archive the current run and start again")
    parser.add_argument("--repair", action="append", default=[], metavar="STOP_ID",
                        help="redo a completed stop whose network file is missing")
    parser.add_argument("--limit", type=int, help="process at most this many stops")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--root", default=REPO_ROOT, help="repository root (default: this repo)")
    args = parser.parse_args(argv)
    if args.stops and args.fixtures:
        parser.error("use --stops or --fixtures, not both")
    if args.new_run and args.repair:
        parser.error("--repair works on the current run, so it cannot be used with --new-run")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit cannot be negative")

    try:
        config = load_config(args.city, args.root)
        check_supported(config.data["walk"])
        output = config.root / "outputs" / config.city_id
        stations = output / "stations_input.geojson"
        if not stations.is_file():
            raise RunLogError(f"{stations} is missing; run pipeline/01_import_stations.py")
        stops, labels = read_stops(stations), read_labels(stations)

        base = output / "run"
        if args.stops:
            wanted = read_selection(args.stops)
            unknown = sorted(set(wanted) - set(labels))
            if unknown:
                raise RunLogError(f"{args.stops} lists stops that are not in the input: "
                                  f"{', '.join(unknown[:10])}")
            stops = [s for s in stops if s["stop_id"] in set(wanted)]
            base = base / f"test-{args.stops.stem}"
        elif args.fixtures:                # never the full run's folder
            stops, labels = read_fixtures(args.fixtures)
            base = base / f"fixtures-{args.fixtures.stem}"

        print("Loading the walk network...", flush=True)
        started = time.monotonic()
        network = CityNetwork.load(graph_path(config))
        print(f"  {network.metadata['nodes']:,} nodes, map date "
              f"{network.metadata['osm_date'] or 'current at download time'}, "
              f"{time.monotonic() - started:.0f} s")
        way_tags = None
        if config.data["walk"]["method"] == "network":
            way_tags = WayTags.load(way_tags_path(config))
        road_widths = None
        if (config.data["walk"].get("sampling") or {}).get("method") == "edge":
            from pipeline.edgesample import RoadWidths, road_widths_path
            road_widths = RoadWidths.load(road_widths_path(config))
        analyser = StopAnalyser(config, network, way_tags, road_widths)
        print("  method " + ", ".join(f"{key}={config.data['walk'][key]}" for key in (
            "method", "undirected", "missing_segment", "score_weighting")))
        settings = build_settings(config, network.fingerprint,
                                  way_tags.fingerprint if way_tags else None,
                                  road_widths.fingerprint if road_widths else None)
        print(f"  raster {settings['raster_sha256'][:16]}")

        with RunLog.open(base, settings, new_run=args.new_run) as run:
            if run.archived_to:
                print(f"Previous run archived to {run.archived_to}")
            added = run.sync(stops)
            for stop_id in args.repair:
                run.repair(stop_id)
                print(f"Reopened {stop_id}")
            todo = len(run.work_list(args.max_attempts)[:args.limit])
            print(f"Run folder {run.run_dir}")
            print(f"{len(stops)} stops in this run ({added} new), "
                  f"{run.progress()['success']} already complete, {todo} to process now\n")

            started = time.monotonic()
            interrupted = False
            try:
                run.process_pending(with_progress(analyser, labels, todo),
                                    max_attempts=args.max_attempts, limit=args.limit)
            except KeyboardInterrupt:
                interrupted = True
            elapsed = time.monotonic() - started

            run.export_csv(run.run_dir / "analysis_log.csv")
            print_summary(run, labels)
            if todo and not interrupted:
                print(f"Processed {todo} stop(s) in {elapsed / 60:.1f} minutes "
                      f"({elapsed / todo:.1f} s per stop)")
            print(describe_peak())
            if interrupted:
                print("\nInterrupted. Completed stops are saved. Run the same command again "
                      "to resume, WITHOUT --new-run.")
                return 130
            return 1 if run.progress()["failed"] else 0
    except (ConfigError, NetworkError, RunLogError, UnsupportedMethod) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
