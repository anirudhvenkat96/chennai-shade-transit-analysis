"""Write a city's web data from the analysis run and the stop names.

Run from the repository root:

    python pipeline/08_export.py --city chennai

Reads outputs/{city}/run/current/, outputs/{city}/stations_input.geojson,
outputs/{city}/stop_names.csv and the walk graph's metadata. Writes, under
web/dist/data/{city}/ (tracked, because the web host cannot run the pipeline):

    stations.geojson          one point per stop
    networks/{stop_id}.geojson  the streets each stop reaches, trimmed
    summary.json              city figures, the method, and the map's settings

Nothing is analysed again. The run must be complete, made with the current
settings, and hold the same stops as the stop list and the names. Otherwise
nothing is written. The same inputs give the same files.

mean_ndvi here is weighted by reached street length, like the score. It comes
from the saved network files; the run log keeps the plain mean over streets.
Stops that runlog.is_held_out marks are kept, and left out of every average and
ranking.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shutil
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import REPO_ROOT, ConfigError, load_config  # noqa: E402
from pipeline.network import NetworkError, graph_path  # noqa: E402
from pipeline.runlog import build_settings, is_held_out, settings_fingerprint  # noqa: E402
from pipeline.shade import FLAGS, HELD_OUT_FLAG  # noqa: E402
from pipeline.waytags import WayTags, way_tags_path  # noqa: E402

LENGTH_DECIMALS = 1         # metres
NDVI_DECIMALS = 3
MEAN_DECIMALS = 2           # city and mode means, in percentage points


class ExportError(Exception):
    """The web data cannot be written."""


# ── Inputs ──────────────────────────────────────────────────────────────────

def read_run(run_dir: Path) -> tuple[dict, list[dict]]:
    import sqlite3
    database = run_dir / "run.sqlite"
    if not database.is_file():
        raise ExportError(f"no run at {run_dir}")
    uri = f"{database.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        meta = dict(connection.execute("SELECT * FROM run_meta").fetchone())
        rows = [dict(r) for r in connection.execute("SELECT * FROM stops ORDER BY stop_id")]
    return meta, rows


def read_stations(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    return {f["properties"]["stop_id"]: {**f["properties"],
                                         "coordinates": f["geometry"]["coordinates"][:2]}
            for f in features}


def read_names(path: Path) -> dict:
    if not path.is_file():
        raise ExportError(f"{path} does not exist; run 07_names.py first")
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["stop_id"]: row["name"] for row in csv.DictReader(handle)}


def graph_metadata(config) -> dict:
    """The walk graph's metadata, without loading the graph."""
    path = graph_path(config)
    if not path.is_file():
        raise ExportError(f"{path} does not exist")
    with np.load(path, allow_pickle=False) as stored:
        return json.loads(stored["metadata"].item())


def check_inputs(meta: dict, rows: list, stations: dict, names: dict, settings: dict) -> None:
    unfinished = [r["stop_id"] for r in rows if r["status"] != "success"]
    if unfinished:
        raise ExportError(f"{len(unfinished)} stop(s) in the run are not complete, "
                          f"such as {unfinished[0]}")
    if meta["fingerprint"] != settings_fingerprint(settings):
        raise ExportError("the run was made with other settings or inputs than the current "
                          "config, raster and walk graph")
    run_ids = {r["stop_id"] for r in rows}
    for label, ids in (("stop list", set(stations)), ("names file", set(names))):
        if ids != run_ids:
            missing, extra = sorted(run_ids - ids), sorted(ids - run_ids)
            raise ExportError(f"the run and the {label} hold different stops: "
                              f"{len(missing)} only in the run {missing[:3]}, "
                              f"{len(extra)} only in the {label} {extra[:3]}")
    for row in rows:
        station = stations[row["stop_id"]]
        if (station["coordinates"] != [row["lon"], row["lat"]]
                or station["transit_type"] != row["mode"]):
            raise ExportError(f"{row['stop_id']} has moved or changed mode since the run")
        if not names[row["stop_id"]].strip():
            raise ExportError(f"{row['stop_id']} has no name")


# ── One stop ────────────────────────────────────────────────────────────────

def rounded_line(line: list, decimals: int) -> list:
    """Rounded points without repeats. A line keeps at least two."""
    points = [[round(x, decimals), round(y, decimals)] for x, y, *_ in line]
    kept = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
    return kept if len(kept) > 1 else [kept[0], kept[0]]


def slim_network(features: list, decimals: int) -> dict:
    """Each reached street: its trimmed line, s (1 shaded, 0 not, null no NDVI)
    and m (reached metres)."""
    out = []
    for feature in features:
        geometry, p = feature["geometry"], feature["properties"]
        if geometry["type"] == "LineString":
            coordinates = rounded_line(geometry["coordinates"], decimals)
        elif geometry["type"] == "MultiLineString":
            coordinates = [rounded_line(line, decimals) for line in geometry["coordinates"]]
        else:
            raise ExportError(f"unexpected geometry {geometry['type']}")
        out.append({"type": "Feature",
                    "geometry": {"type": geometry["type"], "coordinates": coordinates},
                    "properties": {
                        "s": None if p["ndvi_missing"] else int(p["is_shaded"]),
                        "m": round(p["length_reached_m"], LENGTH_DECIMALS)}})
    return {"type": "FeatureCollection", "features": out}


def mean_ndvi_by_length(features: list) -> float | None:
    """NDVI weighted by reached length. A street without NDVI is left out with
    its length."""
    pairs = [(f["properties"]["mean_ndvi"], f["properties"]["length_reached_m"])
             for f in features if not f["properties"]["ndvi_missing"]]
    total = sum(length for _, length in pairs)
    return (round(sum(v * length for v, length in pairs) / total, NDVI_DECIMALS)
            if total else None)


def station_feature(row: dict, station: dict, name: str, features: list,
                    decimals: int) -> dict:
    found = json.loads(row["diagnostics"] or "{}")
    counts = (len(features), sum(f["properties"]["ndvi_missing"] for f in features),
              sum(bool(f["properties"]["is_shaded"]) for f in features))
    if counts != (row["segments_total"], row["segments_missing"], row["segments_shaded"]):
        raise ExportError(f"{row['stop_id']}: the network file does not match the run log")
    properties = {
        "stop_id": row["stop_id"],
        "stop_name": name,
        "transit_type": row["mode"],
        "shade_score": row["shade_score"],
        "segment_score": found.get("segment_score"),
        "mean_ndvi": mean_ndvi_by_length(features),
        "length_m": round(found["length_reached_m"]),
        "scored_segments": row["segments_total"] - row["segments_missing"],
        "flags": [flag for flag in FLAGS if found.get(flag) and flag != HELD_OUT_FLAG],
        "held_out": is_held_out(row),
    }
    for key in ("official_name", "lines"):          # only the stops that have them
        if station.get(key):
            properties[key] = station[key]
    return {"type": "Feature", "properties": properties,
            "geometry": {"type": "Point", "coordinates": [
                round(c, decimals + 1) for c in station["coordinates"]]}}


# ── The summary ─────────────────────────────────────────────────────────────

def mean(values: list) -> float | None:
    return round(sum(values) / len(values), MEAN_DECIMALS) if values else None


def ranking(stops: list, count: int, highest: bool) -> dict:
    """The top or bottom stops. Equal scores are listed by name, and the number
    of stops sharing the last listed score is given, so a tie is never hidden."""
    ordered = sorted(stops, key=lambda p: (-p["shade_score"] if highest else p["shade_score"],
                                           p["stop_name"], p["stop_id"]))
    listed = ordered[:count]
    last = listed[-1]["shade_score"] if listed else None
    return {"stops": [{k: p[k] for k in ("stop_id", "stop_name", "transit_type", "shade_score")}
                      for p in listed],
            "stops_at_last_score": sum(p["shade_score"] == last for p in stops)}


def summarise(config, stops: list, method: dict) -> dict:
    scored = [p for p in stops if p["shade_score"] is not None]
    counted = [p for p in scored if not p["held_out"]]
    view = config.data["map"]
    modes = []
    for mode in config.modes:
        members = [p for p in stops if p["transit_type"] == mode["id"]]
        kept = [p for p in counted if p["transit_type"] == mode["id"]]
        modes.append({"id": mode["id"], "label": mode["label"], "color": mode["color"],
                      "stops": len(members), "held_out": sum(p["held_out"] for p in members),
                      "counted": len(kept),
                      "mean_score": mean([p["shade_score"] for p in kept])})
    return {
        "city": {"id": config.city_id, "name": config.data["city"]["name"]},
        "map": {key: view[key] for key in
                ("title", "subtitle", "center", "zoom", "network_min_zoom")},
        "walk_distance_m": config.data["walk"]["distance_m"],
        "stops": len(stops),
        "held_out": sum(p["held_out"] for p in stops),
        "without_score": len(stops) - len(scored),
        "counted": len(counted),
        "mean_score": mean([p["shade_score"] for p in counted]),
        "modes": modes,
        "shadiest": ranking(counted, view["ranked_stops"], highest=True),
        "least_shaded": ranking(counted, view["ranked_stops"], highest=False),
        "method": method,
    }


def month_year(day: datetime.date) -> str:
    return f"{day.strftime('%B')} {day.year}"


def describe_method(config, graph: dict) -> dict:
    """The method in words, built from the config and the walk graph's metadata."""
    walk, ndvi = config.data["walk"], config.data["ndvi"]
    start = datetime.date.fromisoformat(ndvi["dry_season"]["start"])
    end = datetime.date.fromisoformat(ndvi["dry_season"]["end"])
    map_date = datetime.date.fromisoformat(graph["osm_date"][:10])
    season = (f"{start.strftime('%B')} to {month_year(end)}" if start.year == end.year
              else f"{month_year(start)} to {month_year(end)}")
    distance = f"{walk['distance_m']:g} m"
    imagery = config.data["map"]["imagery_name"]
    return {
        "summary": f"{distance} network walk, length-weighted, NDVI threshold "
                   f"{ndvi['threshold']:g}, {imagery} dry season {end.year}, "
                   f"OpenStreetMap {month_year(map_date)}",
        "points": [
            f"We follow the walkable streets from each stop for up to {distance}, "
            "cutting streets where the limit is reached. Each street counts once.",
            f"A street is counted as shaded if the average NDVI within "
            f"{walk['segment_buffer_m']:g} m of it is above {ndvi['threshold']:g}. The score "
            "is the shaded share of that street length.",
            f"NDVI is a satellite measure of vegetation ({imagery}, median of {season}). "
            "It does not measure shadows, or shade from buildings and shelters.",
            "The score describes the streets within reach, not particular journeys.",
            "Stops with very little walkable network nearby are shown, and are left out "
            "of averages and rankings.",
        ],
        "credits": f"Walk network: © OpenStreetMap contributors, {month_year(map_date)}. "
                   f"Contains modified Copernicus Sentinel data {end.year}.",
    }


# ── Writing ─────────────────────────────────────────────────────────────────

def compact(data) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def stations_text(features: list) -> str:
    """One stop per line, so that changes between exports diff cleanly."""
    return ('{"type":"FeatureCollection","features":[\n'
            + ",\n".join(compact(f) for f in features) + "\n]}\n")


def replace_folder(built: Path, target: Path) -> None:
    """Swap a finished folder into place. Only an earlier export is removed."""
    if target.exists():
        if any(target.iterdir()) and not (target / "summary.json").is_file():
            raise ExportError(f"{target} is not an earlier export, so it was left alone")
        shutil.rmtree(target)
    os.replace(built, target)


def export(config, run_dir: Path, target: Path, graph: dict, way_tags_fingerprint) -> dict:
    meta, rows = read_run(run_dir)
    folder = config.root / "outputs" / config.city_id
    stations = read_stations(folder / "stations_input.geojson")
    names = read_names(folder / "stop_names.csv")
    settings = build_settings(config, graph["fingerprint"], way_tags_fingerprint)
    check_inputs(meta, rows, stations, names, settings)

    decimals = config.data["map"]["coordinate_decimals"]
    built = target.with_name(target.name + ".building")
    if built.exists():
        shutil.rmtree(built)                # left by an interrupted export
    (built / "networks").mkdir(parents=True)
    features = []
    for row in rows:
        with open(run_dir / "networks" / row["network_file"], encoding="utf-8") as handle:
            streets = json.load(handle)["features"]
        features.append(station_feature(row, stations[row["stop_id"]], names[row["stop_id"]],
                                        streets, decimals))
        (built / "networks" / f"{row['stop_id']}.geojson").write_text(
            compact(slim_network(streets, decimals)), encoding="utf-8", newline="\n")

    order = {mode["id"]: i for i, mode in enumerate(config.modes)}
    features.sort(key=lambda f: (order[f["properties"]["transit_type"]],
                                 f["properties"]["stop_id"]))
    summary = summarise(config, [f["properties"] for f in features],
                        describe_method(config, graph))
    (built / "stations.geojson").write_text(stations_text(features), encoding="utf-8",
                                            newline="\n")
    (built / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n")
    replace_folder(built, target)
    return summary


def sizes(target: Path) -> dict:
    networks = [p.stat().st_size for p in (target / "networks").iterdir()]
    return {"stations": (target / "stations.geojson").stat().st_size,
            "summary": (target / "summary.json").stat().st_size,
            "network_files": len(networks), "networks": sum(networks),
            "largest_network": max(networks, default=0),
            "median_network": int(np.median(networks)) if networks else 0}


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Write a city's web data.")
    parser.add_argument("--city", required=True, help="city id, for example: chennai")
    parser.add_argument("--root", default=REPO_ROOT, help="repository root (default: this repo)")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.city, args.root)
        graph = graph_metadata(config)
        tags = (WayTags.load(way_tags_path(config)).fingerprint
                if config.data["walk"]["method"] == "network" else None)
        target = config.root / "web" / "dist" / "data" / config.city_id
        summary = export(config, config.root / "outputs" / config.city_id / "run" / "current",
                         target, graph, tags)
    except (ConfigError, ExportError, NetworkError, OSError) as exc:
        print(f"EXPORT ERROR: {exc}\nThe earlier export, if any, is unchanged.",
              file=sys.stderr)
        return 1

    found = sizes(target)
    print(f"Exported {summary['stops']} stops for {summary['city']['name']} to "
          f"{target.relative_to(config.root)}")
    print(f"  city mean {summary['mean_score']}% over {summary['counted']} stops; "
          f"{summary['held_out']} held out")
    for mode in summary["modes"]:
        print(f"  {mode['id']:<14} {mode['stops']:>5} stops, mean {mode['mean_score']}%")
    print(f"  stations.geojson  {found['stations'] / 1e6:.2f} MB")
    print(f"  summary.json      {found['summary'] / 1e3:.1f} kB")
    print(f"  networks          {found['networks'] / 1e6:.2f} MB in "
          f"{found['network_files']} files (median {found['median_network'] / 1e3:.0f} kB, "
          f"largest {found['largest_network'] / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
