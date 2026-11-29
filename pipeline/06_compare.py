"""Compare a run's shade scores with the April 2026 results.

Run from the repository root:

    python pipeline/06_compare.py --city chennai --stops cities/chennai.test_stops.csv \\
        --baseline baseline/chennai-2026-04 --out outputs/chennai/comparison/test_vs_april.md

Leave out --stops to compare the full run. The script only reads existing
outputs and writes the report.

Stop IDs changed, so stops are matched by mode and nearest coordinates, one to
one, within 30 m. April had no suburban_rail mode: its mrts stops include the
suburban stations.

Likely reasons come from the two sets of saved segments. A segment is
"identical" if both runs have exactly the same geometry. Every other segment is
put in one of these groups:

    split differently (either run)    the other run covers the same line with other
                                      segments or vertices
    April only, not in the new map    not covered, and part of it is no edge of the
                                      new city graph
    April only, in the new map        not covered, although the new city graph has
                                      all of it
    new only, not in April's stop     April's segments for the stop do not cover it

April's city-wide map was not saved, so a "new only" street cannot be traced
further than April's segments for that stop.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import statistics
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import REPO_ROOT, ConfigError, load_config  # noqa: E402
from pipeline.network import CityNetwork, NetworkError, graph_path  # noqa: E402

MATCH_M = 30
# New mode -> the April transit_type it is matched against.
APRIL_MODE = {"bus": "bus", "metro": "metro", "mrts": "mrts", "suburban_rail": "mrts"}
COORD_DECIMALS = 7          # OSM's own precision
COVER_M = 2                 # a segment this close to the other run's lines is covered
COVER_SHARE = 0.95
EDGE_BAND_M = 100           # "near the edge" of the stop's box
WITHIN = (1, 2, 5)
LARGEST = 5
CLUSTER_MIN = 20            # segments before a hanging cluster is worth reporting
APRIL_ONLY = ("not in the new map", "in the new map", "split differently")
NEW_ONLY = ("not in April's stop", "split differently")


class CompareError(Exception):
    """The inputs cannot be compared."""


def metres(a, b) -> float:
    """Great-circle distance between two (lon, lat) points."""
    return float(ox.distance.great_circle(a[1], a[0], b[1], b[0]))


# ── Inputs ──────────────────────────────────────────────────────────────────

def read_april(baseline: Path) -> list[dict]:
    with open(baseline / "stations.geojson", encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    return [{"id": f["properties"]["stop_id"], "name": f["properties"]["stop_name"],
             "mode": f["properties"]["transit_type"],
             "score": float(f["properties"]["shade_score"]),
             "xy": tuple(f["geometry"]["coordinates"][:2]),
             "network": baseline / "networks" / f["properties"]["network_file"]}
            for f in features]


def read_run(run_dir: Path) -> list[dict]:
    database = run_dir / "run.sqlite"
    if not database.is_file():
        raise CompareError(f"no run at {run_dir}")
    uri = f"{database.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(r) for r in connection.execute("SELECT * FROM stops ORDER BY stop_id")]


def run_settings(run_dir: Path) -> dict:
    uri = f"{(run_dir / 'run.sqlite').resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        return json.loads(connection.execute("SELECT settings_json FROM run_meta").fetchone()[0])


def read_segments(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    return [{"points": tuple((round(x, COORD_DECIMALS), round(y, COORD_DECIMALS))
                             for x, y, *_ in f["geometry"]["coordinates"]),
             "ndvi": f["properties"]["mean_ndvi"],
             "shaded": bool(f["properties"]["is_shaded"])} for f in features]


def match_stops(new: list[dict], april: list[dict]) -> tuple[dict, dict]:
    """One-to-one matches, closest pairs first. Returns (stop_id -> (April stop,
    metres), stop_id -> why it has no match)."""
    pairs = []
    for stop in new:
        for old in april:
            if old["mode"] != APRIL_MODE.get(stop["mode"]):
                continue
            if abs(old["xy"][1] - stop["lat"]) > 0.001:       # about 110 m
                continue
            distance = metres((stop["lon"], stop["lat"]), old["xy"])
            if distance <= MATCH_M:
                pairs.append((distance, stop["stop_id"], old["id"], old))
    matches, used = {}, set()
    for distance, stop_id, april_id, old in sorted(pairs, key=lambda p: p[:3]):
        if stop_id not in matches and april_id not in used:
            matches[stop_id] = (old, distance)
            used.add(april_id)

    unmatched = {}
    for stop in new:
        if stop["stop_id"] in matches:
            continue
        here = (stop["lon"], stop["lat"])
        same = [o for o in april if o["mode"] == APRIL_MODE.get(stop["mode"])]
        if not same:
            unmatched[stop["stop_id"]] = "April has no stop of this mode"
            continue
        nearest = min(same, key=lambda o: metres(here, o["xy"]))
        gap = metres(here, nearest["xy"])
        why = ("already matched to a closer stop" if gap <= MATCH_M
               else f"beyond the {MATCH_M} m limit")
        unmatched[stop["stop_id"]] = (f"nearest April {nearest['mode']} stop is "
                                      f"{nearest['name']} (ID {nearest['id']}), "
                                      f"{gap:.0f} m away: {why}")
    return matches, unmatched


# ── Why two stops differ ────────────────────────────────────────────────────

def pair_keys(points) -> list[tuple]:
    """The node-to-node steps of a line, ignoring direction."""
    return [tuple(sorted((a, b))) for a, b in zip(points, points[1:])]


class CityEdges:
    """Answers whether the new city graph contains a node-to-node step."""

    def __init__(self, network: CityNetwork):
        x = np.round(network.x, COORD_DECIMALS)
        y = np.round(network.y, COORD_DECIMALS)
        self.ids = {point: i for i, point in enumerate(zip(x.tolist(), y.tolist()))}
        u = np.searchsorted(network.node_id, network.u)
        v = np.searchsorted(network.node_id, network.v)
        self.count = len(network.node_id)
        self.edges = np.unique(u.astype(np.int64) * self.count + v)

    def has(self, a: tuple, b: tuple) -> bool:
        if a not in self.ids or b not in self.ids:
            return False
        code = self.ids[a] * self.count + self.ids[b]
        i = np.searchsorted(self.edges, code)
        return bool(i < len(self.edges) and self.edges[i] == code)


def covered(lines, others) -> list[bool]:
    """For each line, whether it lies along the other lines."""
    if not len(lines):
        return []
    area = others.buffer(COVER_M).union_all()
    return [line.intersection(area).length >= COVER_SHARE * line.length for line in lines]


def uncovered_m(lines, others) -> float:
    """Length of street (each counted once) that the other lines do not cover."""
    return float(lines.union_all().difference(others.buffer(COVER_M).union_all()).length)


def to_metric(segments: list[dict], epsg: int):
    return gpd.GeoSeries([LineString(s["points"]) for s in segments],
                         crs="EPSG:4326").to_crs(f"EPSG:{epsg}")


def only_in(segments: list[dict], other: list[dict]) -> list[int]:
    """Indexes of segments with no identical partner. Direction counts, as both
    directions of a street are separate segments."""
    spare = Counter(s["points"] for s in other)
    extra = []
    for i, segment in enumerate(segments):
        if spare[segment["points"]] > 0:
            spare[segment["points"]] -= 1
        else:
            extra.append(i)
    return extra


def hanging_cluster(new: list[dict], extra: list[int]) -> dict | None:
    """The largest connected group of segments only the new run has, if it holds
    most of them and joins the shared streets at a single point. Such a group
    appears or disappears as a whole with one link, because only the largest
    connected part of a stop's graph is kept."""
    if len(extra) < CLUSTER_MIN:
        return None
    graph = nx.Graph()
    graph.add_edges_from((new[i]["points"][0], new[i]["points"][-1]) for i in extra)
    nodes = max(nx.connected_components(graph), key=len)
    inside = [i for i in extra if new[i]["points"][0] in nodes]
    skip = set(extra)
    shared = {end for i, s in enumerate(new) if i not in skip
              for end in (s["points"][0], s["points"][-1])}
    joins = nodes & shared
    if len(joins) != 1 or len(inside) < CLUSTER_MIN or 2 * len(inside) < len(extra):
        return None
    return {"segments": len(inside), "at": next(iter(joins))}


def explain(old: list[dict], new: list[dict], centre: tuple, distance_m: float,
            epsg: int, city: CityEdges) -> dict:
    """Group the segments that differ between April and the new run."""
    old_only, new_only = only_in(old, new), only_in(new, old)

    ndvi_by_shape = {s["points"]: s["ndvi"] for s in new}
    ndvi_gaps = [abs(s["ndvi"] - ndvi_by_shape[s["points"]])
                 for i, s in enumerate(old) if i not in set(old_only)]

    old_lines, new_lines = to_metric(old, epsg), to_metric(new, epsg)
    groups = {("april", name): [] for name in APRIL_ONLY}
    groups.update({("new", name): [] for name in NEW_ONLY})

    split = covered(old_lines.iloc[old_only], new_lines)
    for i, is_covered in zip(old_only, split):
        if is_covered:
            name = "split differently"
        elif not all(city.has(a, b) for a, b in pair_keys(old[i]["points"])):
            name = "not in the new map"
        else:
            name = "in the new map"
        groups[("april", name)].append(i)
    split = covered(new_lines.iloc[new_only], old_lines)
    for i, is_covered in zip(new_only, split):
        groups[("new", "split differently" if is_covered else "not in April's stop")].append(i)

    # How near the box edge each differing segment reaches.
    box = ox.utils_geo.bbox_from_point((centre[1], centre[0]), distance_m)
    west, south, east, north = box
    per_lat = math.pi * 6_371_009 / 180
    per_lon = per_lat * math.cos(math.radians(centre[1]))

    def near_edge(segment) -> bool:
        return any(min((x - west) * per_lon, (east - x) * per_lon,
                       (y - south) * per_lat, (north - y) * per_lat) <= EDGE_BAND_M
                   for x, y in segment["points"])

    result = {}
    for (side, name), indexes in groups.items():
        source = old if side == "april" else new
        result[(side, name)] = {
            "segments": len(indexes),
            "shaded": sum(source[i]["shaded"] for i in indexes),
            "near_edge": sum(near_edge(source[i]) for i in indexes),
        }
    return {
        "groups": result,
        "cluster": hanging_cluster(new, new_only),
        "identical": len(old) - len(old_only),
        "identical_ndvi_max_gap": max(ndvi_gaps, default=0.0),
        "april_only_m": uncovered_m(old_lines, new_lines),
        "new_only_m": uncovered_m(new_lines, old_lines),
    }


def score_effects(old: list[dict], new: list[dict], why: dict) -> list[tuple]:
    """Split the score difference between the groups.

    With S shaded of N segments, new score - April score = 100 * (S/N - s/n).
    Measured against April's share p = s/n, each segment adds
    +-100 * (shaded - p) / N, and the identical segments cancel out. So the
    effects of the groups add up to the whole difference.
    """
    p = sum(s["shaded"] for s in old) / len(old)
    effects = []
    for (side, name), group in why["groups"].items():
        sign = -1 if side == "april" else 1
        effect = sign * 100 * (group["shaded"] - p * group["segments"]) / len(new)
        effects.append((side, name, effect, group))
    return effects


REASONS = {
    ("april", "not in the new map"):
        "streets April used that are not in the new city map (a map edit, or a difference "
        "in how the two sources were read)",
    ("april", "in the new map"):
        "April segments whose streets are in the new city map but not in this stop's local "
        "graph (box edge or connected-part effect)",
    ("april", "split differently"):
        "streets divided differently: April's version of the segments",
    ("new", "not in April's stop"):
        "streets the new run has that April's segments for the stop lack "
        "(a map difference or a box edge effect)",
    ("new", "split differently"):
        "streets divided differently: the new version of the segments",
}


def likely_reason(row: dict) -> str:
    why = row["why"]
    # A re-split street appears on both sides, so its two effects belong together.
    merged = {}
    for side, name, effect, group in row["effects"]:
        key = "split" if name == "split differently" else (side, name)
        entry = merged.setdefault(key, [0.0, 0, 0, 0])
        entry[0] += effect
        entry[1 if side == "april" else 2] += group["segments"]
        entry[3] += group["near_edge"]
    parts = []
    for key, (effect, april_n, new_n, edge_n) in sorted(
            merged.items(), key=lambda item: -abs(item[1][0])):
        if not april_n + new_n or abs(effect) < 0.05:
            continue
        if key == "split":
            text = (f"streets both runs have but divide or draw differently ({april_n} April "
                    f"segments, {new_n} new ones, as from an added junction or moved vertex)")
        else:
            text = f"{REASONS[key]} ({april_n + new_n} segments)"
        parts.append(f"{effect:+.2f} points from {text}; {edge_n} of {april_n + new_n} reach "
                     f"within {EDGE_BAND_M} m of the box edge")
    if not parts:
        parts = ["no group of differing segments moves the score by 0.05 points or more"]
    coords = (f"Stop coordinates differ by {row['distance']:.2f} m"
              + (", so the 100 m merge did not move the box."
                 if row["distance"] < 0.5 else ", which moves the 600 m box."))
    streets = (f"Street length found in only one run: {why['april_only_m']:.0f} m April, "
               f"{why['new_only_m']:.0f} m new.")
    text = f"{coords} {streets} " + ". ".join(p[0].upper() + p[1:] for p in parts) + "."
    if why["cluster"]:
        lon, lat = why["cluster"]["at"]
        text += (f" **{why['cluster']['segments']} of the segments only the new run has form one "
                 f"cluster that joins the shared streets at a single point ({lat}, {lon}).** "
                 "Only the largest connected part of a stop's graph is kept, so a missing or "
                 "changed link beyond that point in April's data would drop the whole cluster.")
    return text


# ── Report ──────────────────────────────────────────────────────────────────

def table(headers: list, rows: list) -> list[str]:
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |"
    return [line(headers), line(["---"] * len(headers)), *[line(r) for r in rows]]


def summary_row(label: str, rows: list[dict]) -> list:
    gaps = [abs(r["difference"]) for r in rows]
    signed = [r["difference"] for r in rows]
    return [label, len(rows), f"{statistics.mean(gaps):.2f}", f"{statistics.median(gaps):.2f}",
            f"{np.percentile(gaps, 95):.2f}", f"{statistics.mean(signed):+.2f}",
            *[f"{sum(g <= limit + 1e-9 for g in gaps)}" for limit in WITHIN]]


def build_report(context: dict, rows: list[dict], skipped: list[tuple],
                 april_left: list[dict] | None) -> str:
    out = [f"# {context['title']}", "",
           f"- New run: `{context['run']}`",
           f"- April results: `{context['baseline']}`",
           f"- New map: {context['map']}",
           f"- NDVI raster SHA-256: `{context['raster'][:16]}` (April's raster is in the "
           f"baseline folder: `{context['april_raster'][:16]}`)",
           f"- Method: {context['method']}",
           "",
           f"Matched by mode and nearest coordinates within {MATCH_M} m, one to one. "
           "April's `mrts` includes suburban rail, so new `suburban_rail` stops are matched "
           "against April `mrts`. Differences are new minus April, in percentage points.",
           "", "## Summary", ""]
    modes = sorted({r["mode"] for r in rows})
    out += table(["Mode", "Matched", "Mean abs diff", "Median abs diff", "95th pct abs diff",
                  "Mean signed diff", *[f"Within {limit}" for limit in WITHIN]],
                 [summary_row("All", rows),
                  *[summary_row(m, [r for r in rows if r["mode"] == m]) for m in modes]])

    old_total = sum(r["april_segments"] for r in rows)
    same = sum(r["why"]["identical"] for r in rows)
    gap = max(r["why"]["identical_ndvi_max_gap"] for r in rows)
    flips = sum(r["difference"] != 0 for r in rows)
    out += ["",
            f"- Stops with exactly the same score: {len(rows) - flips} of {len(rows)}.",
            f"- Identical segments: {same:,} of April's {old_total:,} "
            f"({100 * same / old_total:.1f}%). Largest NDVI difference on an identical "
            f"segment: {gap:.4f}.",
            f"- Largest stop coordinate difference among matches: "
            f"{max(r['distance'] for r in rows):.2f} m.",
            f"- New segments without NDVI: {sum(r['missing'] for r in rows)}.",
            "", f"## {LARGEST} largest differences", "",
            "The reasons are inferred from the saved segments. They show which segments changed "
            "the score, not who edited the map or when. The point values of one stop add up to "
            "its difference, apart from rounding and groups under 0.05 points.", ""]
    ranked = sorted(rows, key=lambda r: (-abs(r["difference"]), r["stop_id"]))
    for n, r in enumerate(ranked[:LARGEST], start=1):
        out += [f"### {n}. {r['name']} ({r['mode']}, `{r['stop_id']}`): "
                f"{r['difference']:+.1f}", "",
                f"April {r['april_score']}% of {r['april_segments']} segments; new "
                f"{r['new_score']}% of {r['new_segments']}; "
                f"{r['why']['identical']} identical.", "",
                likely_reason(r), ""]

    out += ["## Every matched stop", ""]
    out += table(["Stop", "New ID", "April ID", "Mode", "April score", "New score", "Diff",
                  "April segments", "New segments", "Without NDVI", "Identical", "Distance (m)"],
                 [[r["name"], f"`{r['stop_id']}`", r["april_id"], r["mode"], r["april_score"],
                   r["new_score"], f"{r['difference']:+.1f}", r["april_segments"],
                   r["new_segments"], r["missing"], r["why"]["identical"], f"{r['distance']:.2f}"]
                  for r in sorted(rows, key=lambda r: (r["mode"], r["name"], r["stop_id"]))])

    out += ["", "## New stops without a comparison", ""]
    if skipped:
        out += table(["Stop", "New ID", "Mode", "New score", "New segments", "Why"],
                     [[name, f"`{stop_id}`", mode, score, segments, why]
                      for name, stop_id, mode, score, segments, why in skipped])
    else:
        out += ["None."]

    if april_left is not None:
        out += ["", "## April stops with no new stop", ""]
        out += table(["April stop", "April ID", "Mode", "April score"],
                     [[o["name"], o["id"], o["mode"], o["score"]] for o in april_left]
                     ) if april_left else ["None."]
    return "\n".join(out) + "\n"


# ── Run ─────────────────────────────────────────────────────────────────────

def compare(config, run_dir: Path, baseline: Path, city: CityEdges, labels: dict):
    april = read_april(baseline)
    new = read_run(run_dir)
    done = [s for s in new if s["status"] == "success"]
    matches, unmatched = match_stops(done, april)
    distance_m = config.data["walk"]["distance_m"]
    epsg = config.data["geo"]["utm_epsg"]

    rows = []
    for stop in done:
        if stop["stop_id"] not in matches:
            continue
        old_stop, distance = matches[stop["stop_id"]]
        old = read_segments(old_stop["network"])
        segments = read_segments(run_dir / "networks" / stop["network_file"])
        for label, score, saved in (("April", old_stop["score"], old),
                                    ("new", stop["shade_score"], segments)):
            from_file = round(100 * sum(s["shaded"] for s in saved) / len(saved), 1)
            if abs(from_file - score) > 0.051:
                raise CompareError(f"{stop['stop_id']}: the {label} network file gives "
                                   f"{from_file}%, but the saved score is {score}%")
        why = explain(old, segments, old_stop["xy"], distance_m, epsg, city)
        rows.append({
            "stop_id": stop["stop_id"], "name": labels.get(stop["stop_id"], "(unnamed)"),
            "mode": stop["mode"], "april_id": old_stop["id"],
            "april_score": old_stop["score"], "new_score": stop["shade_score"],
            "difference": round(stop["shade_score"] - old_stop["score"], 1),
            "april_segments": len(old), "new_segments": len(segments),
            "missing": stop["segments_missing"], "distance": distance, "why": why,
            "effects": score_effects(old, segments, why),
        })

    skipped = [(labels.get(s["stop_id"], "(unnamed)"), s["stop_id"], s["mode"],
                s["shade_score"] if s["status"] == "success" else s["status"],
                s["segments_total"] if s["status"] == "success" else "",
                unmatched.get(s["stop_id"], f"not scored: {s['error'] or s['status']}"))
               for s in new if s["stop_id"] not in matches]
    matched_ids = {old["id"] for old, _ in matches.values()}
    return rows, skipped, [o for o in april if o["id"] not in matched_ids]


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Compare a run with the April results.")
    parser.add_argument("--city", required=True)
    parser.add_argument("--stops", type=Path, help="compare the test run made with this file")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", default=REPO_ROOT, help="repository root (default: this repo)")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.city, args.root)
        output = config.root / "outputs" / config.city_id
        base = output / "run"
        if args.stops:
            base = base / f"test-{args.stops.stem}"
        run_dir = base / "current"
        baseline = args.baseline if args.baseline.is_absolute() else config.root / args.baseline
        settings = run_settings(run_dir) if (run_dir / "run.sqlite").is_file() else None
        network = CityNetwork.load(graph_path(config))
        if settings is None:
            raise CompareError(f"no run at {run_dir}")
        if settings["graph"] != network.fingerprint:
            raise CompareError("the saved walk network is not the one this run used")
        with open(output / "stations_input.geojson", encoding="utf-8") as handle:
            labels = {f["properties"]["stop_id"]: f["properties"]["stop_name"] or "(unnamed)"
                      for f in json.load(handle)["features"]}
        rows, skipped, april_left = compare(config, run_dir, baseline, CityEdges(network), labels)
        if not rows:
            raise CompareError("no stop could be matched with April")

        from pipeline.runlog import file_sha256
        april_raster = baseline / Path(config.data["ndvi"]["path"]).name
        meta = network.metadata
        context = {
            "title": ("Test run compared with April 2026" if args.stops
                      else "Run compared with April 2026"),
            "run": run_dir.relative_to(config.root).as_posix(),
            "baseline": args.baseline.as_posix(),
            "map": (f"{meta.get('source', 'overpass')} "
                    f"{meta.get('extract_file', '')}, map date {meta['osm_date'] or 'current'}; "
                    "April queried Overpass on 16-17 April 2026"),
            "raster": settings["raster_sha256"],
            "april_raster": file_sha256(april_raster) if april_raster.is_file() else "not found",
            "method": ", ".join(f"{k} = {config.data['walk'][k]}" for k in (
                "method", "distance_m", "undirected", "missing_segment", "score_weighting")),
        }
        # In a test run, most April stops are absent on purpose.
        report = build_report(context, rows, skipped, None if args.stops else april_left)
        out = args.out if args.out.is_absolute() else config.root / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8", newline="\n")
    except (ConfigError, NetworkError, CompareError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(report.split("## Every matched stop")[0])
    print(f"Not compared: {len(skipped)}")
    for item in skipped:
        print(f"  {item[0]} ({item[1]}): {item[5]}")
    print(f"Report written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
