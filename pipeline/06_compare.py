"""Compare the current run with the April 2026 results, or with an earlier run.

Run from the repository root:

    python pipeline/06_compare.py --city chennai --stops cities/chennai.test_stops.csv \\
        --baseline baseline/chennai-2026-04 --out outputs/chennai/comparison/test_vs_april.md

    python pipeline/06_compare.py --city chennai \\
        --against outputs/chennai/run/archive/{folder} \\
        --out outputs/chennai/comparison/5b_vs_5a.md

Leave out --stops to compare the full run. The script only reads existing
outputs and writes the report. With --stops and --against, only the stops of
the test run are compared.

If the new run used the network method (step 6), a trimmed street is matched by
its whole geometry. Its NDVI comes from the reached part. It is checked only if
both runs reached the same part; otherwise it is counted apart. The report then also lists lengths and flags. The
April comparison cannot read such a run.

A stop flagged limited_walk_network in either run is held out of the summary,
the averages and the largest differences. It is counted and listed apart.

Against an earlier run (--against, a folder holding run.sqlite), stops are
matched by stop_id, and a matched stop must have the same mode and coordinates.
Stops in only one of the runs are listed separately and left out of every
summary. For each matched stop, the saved segments are also compared as streets:
geometry, ignoring direction. This shows whether the two runs used the same
streets and gave each the same NDVI.

April comparison: stop IDs changed, so stops are matched by mode and nearest coordinates, one to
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
from pipeline.netwalk import street_key  # noqa: E402
from pipeline.network import CityNetwork, NetworkError, graph_path  # noqa: E402
from pipeline.runlog import HELD_OUT_FLAG, is_held_out  # noqa: E402

MATCH_M = 30
# New mode -> the April transit_type it is matched against.
APRIL_MODE = {"bus": "bus", "metro": "metro", "mrts": "mrts", "suburban_rail": "mrts"}
COORD_DECIMALS = 7          # OSM's own precision
# A network file gives reached lengths to 0.01 m, and a saved score has one decimal.
LENGTH_ERROR_M = 0.005
SCORE_ERROR = 0.05
COVER_M = 2                 # a segment this close to the other run's lines is covered
COVER_SHARE = 0.95
NDVI_SAME = 0.0001          # saved NDVI has four decimals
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
    segments = []
    for f in features:
        geometry, properties = f["geometry"], f["properties"]
        lines = (geometry["coordinates"] if geometry["type"] == "MultiLineString"
                 else [geometry["coordinates"]])
        segments.append({
            "points": tuple((round(x, COORD_DECIMALS), round(y, COORD_DECIMALS))
                            for line in lines for x, y, *_ in line),
            "ndvi": properties["mean_ndvi"],           # None under `exclude`
            "missing": bool(properties.get("ndvi_missing", False)),
            "shaded": bool(properties["is_shaded"]),
            # Step 6 only: which whole street this is, and whether it was cut.
            "street_key": properties.get("street_key"),
            "trimmed": bool(properties.get("trimmed", False)),
            "length": properties.get("length_reached_m"),
            "intervals": properties.get("intervals_m")})
    return segments


def length_score_range(scored: list[dict]) -> tuple[float, float]:
    """The lowest and highest length-weighted score that the exact lengths behind
    a network file's rounded ones could give."""
    def total(shaded: bool, shift: float) -> float:
        return sum(max(s["length"] + shift, 0.0) for s in scored if s["shaded"] == shaded)

    def share(part: float, rest: float) -> float:
        return 100 * part / (part + rest) if part else 0.0

    # Lowest: shaded streets all shorter and the others all longer. Highest: the reverse.
    return (share(total(True, -LENGTH_ERROR_M), total(False, LENGTH_ERROR_M)),
            share(total(True, LENGTH_ERROR_M), total(False, -LENGTH_ERROR_M)))


def check_score(stop_id: str, label: str, score: float, saved: list[dict],
                missing_segment: str, weighting: str = "segment") -> None:
    """The saved score must be the one its network file gives.

    A segment count is exact. Lengths are rounded in the file, while the saved
    score used the exact ones and was then rounded. So a length-weighted score
    passes only if some exact lengths within the file's rounding give it. Rounding
    the file's own result first would reject a score that sits near x.x5.
    """
    scored = [s for s in saved if not (missing_segment == "exclude" and s["missing"])]
    weight = (lambda s: s["length"]) if weighting == "length" else (lambda s: 1)
    total = sum(map(weight, scored))
    from_file = (100 * sum(weight(s) for s in scored if s["shaded"]) / total
                 if total else 0.0)
    if weighting == "length" and total:
        low, high = length_score_range(scored)
        matches = (low - SCORE_ERROR - 1e-9 <= score <= high + SCORE_ERROR + 1e-9)
        shown = f"{from_file:.4f}"
    else:
        matches = abs(round(from_file, 1) - score) <= 0.051
        shown = f"{round(from_file, 1)}"
    if not matches:
        raise CompareError(f"{stop_id}: the {label} network file gives "
                           f"{shown}%, but the saved score is {score}%")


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
    skip = set(old_only)
    ndvi_gaps = [abs(s["ndvi"] - ndvi_by_shape[s["points"]])
                 for i, s in enumerate(old)
                 if i not in skip and None not in (s["ndvi"], ndvi_by_shape[s["points"]])]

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
           *(["", "**This run counts each street once, but April counted each direction. "
              "The segment counts and the reasons below assume both count the same way; "
              "compare with the earlier run (--against) instead.**"]
             if context.get("undirected") else []),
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


# ── Against an earlier run ──────────────────────────────────────────────────

def by_street(segments: list[dict]) -> dict:
    """Geometry ignoring direction -> the segments that have it."""
    streets = {}
    for segment in segments:
        key = segment.get("street_key") or street_key(segment["points"])
        streets.setdefault(key, []).append(segment)
    return streets


def compare_streets(old: list[dict], new: list[dict]) -> dict:
    a, b = by_street(old), by_street(new)
    shared = a.keys() & b.keys()
    def part(segments):                     # None if the file does not record it
        return sorted(repr(s.get("intervals")) for s in segments)

    cut = {key for key in shared
           if any(s.get("trimmed") for s in (*a[key], *b[key]))
           and (part(a[key]) != part(b[key])
                or any(s.get("intervals") is None for s in (*a[key], *b[key])))}
    gaps, ndvi_changed, shade_changed = [0.0], 0, 0
    for key in shared:
        if key in cut:          # its NDVI comes from part of the street
            shade_changed += {s["shaded"] for s in a[key]} != {s["shaded"] for s in b[key]}
            continue
        values = [s["ndvi"] for s in (*a[key], *b[key]) if not s["missing"]]
        gap = max(values) - min(values) if values else 0.0
        gaps.append(gap)
        availability = {s["missing"] for s in (*a[key], *b[key])}
        ndvi_changed += gap > NDVI_SAME + 1e-9 or len(availability) > 1
        shade_changed += {s["shaded"] for s in a[key]} != {s["shaded"] for s in b[key]}
    return {"old_streets": len(a), "new_streets": len(b),
            "only_old": len(a) - len(shared), "only_new": len(b) - len(shared),
            "old_repeated": sum(len(v) > 1 for v in a.values()),
            "new_repeated": sum(len(v) > 1 for v in b.values()),
            "ndvi_changed": ndvi_changed, "ndvi_gap": max(gaps),
            "shared_trimmed": len(cut),
            "shade_changed": shade_changed}


def scored(stop: dict) -> bool:
    return stop["status"] == "success" and stop["shade_score"] is not None


def state(stop: dict) -> str:
    if scored(stop):
        return f"{stop['shade_score']}%"
    if stop["status"] == "success":
        return "no score (no segment has NDVI)"
    return f"{stop['status']}: {stop['error']}" if stop["error"] else stop["status"]


def compare_runs(new_dir: Path, old_dir: Path, only_new_stops: bool = False) -> dict:
    """Match two runs by stop_id. Reads both and writes nothing.

    only_new_stops leaves out the earlier run's other stops, for a test run."""
    if new_dir.resolve() == old_dir.resolve():
        raise CompareError("--against is the current run itself")
    new = {s["stop_id"]: s for s in read_run(new_dir)}
    old = {s["stop_id"]: s for s in read_run(old_dir)}
    if only_new_stops:
        old = {i: s for i, s in old.items() if i in new}
    settings = {"old": run_settings(old_dir), "new": run_settings(new_dir)}
    shared = sorted(new.keys() & old.keys())
    changed = [i for i in shared if new[i]["mode"] != old[i]["mode"]
               or abs(new[i]["lon"] - old[i]["lon"]) > 1e-9
               or abs(new[i]["lat"] - old[i]["lat"]) > 1e-9]
    if changed:
        raise CompareError(f"{len(changed)} stop(s) have the same ID but another mode or "
                           f"position: {', '.join(changed[:10])}")

    rows, not_compared = [], []
    for stop_id in shared:
        a, b = old[stop_id], new[stop_id]
        if not (scored(a) and scored(b)):
            not_compared.append((a, b))
            continue
        files = {}
        for side, run_dir, stop in (("old", old_dir, a), ("new", new_dir, b)):
            files[side] = read_segments(run_dir / "networks" / stop["network_file"])
            check_score(stop_id, side, stop["shade_score"], files[side],
                        settings[side].get("missing_segment", "zero"),
                        settings[side].get("score_weighting", "segment"))
        rows.append({
            "stop_id": stop_id, "mode": b["mode"],
            "old_score": a["shade_score"], "new_score": b["shade_score"],
            "difference": round(b["shade_score"] - a["shade_score"], 1),
            "old_segments": a["segments_total"], "new_segments": b["segments_total"],
            "old_missing": a["segments_missing"], "new_missing": b["segments_missing"],
            **compare_streets(files["old"], files["new"])})
    walks = {i: json.loads(s["diagnostics"]) for i, s in new.items() if s.get("diagnostics")}
    held_out = {i for stops in (old, new) for i, s in stops.items() if is_held_out(s)}
    return {"rows": rows, "not_compared": not_compared, "settings": settings, "walks": walks,
            "held_out": held_out,
            "removed": [old[i] for i in sorted(old.keys() - new.keys())],
            "added": [new[i] for i in sorted(new.keys() - old.keys())],
            "counts": {side: Counter(s["status"] for s in stops.values())
                       for side, stops in (("old", old), ("new", new))}}


def run_summary_row(label: str, rows: list[dict]) -> list:
    if not rows:
        return [label, 0, *[""] * (7 + len(WITHIN))]
    base = summary_row(label, rows)
    return [*base[:2], sum(r["difference"] == 0 for r in rows), *base[2:],
            f"{max(abs(r['difference']) for r in rows):.1f}",
            f"{statistics.mean(r['old_score'] for r in rows):.2f}",
            f"{statistics.mean(r['new_score'] for r in rows):.2f}"]


WALK_FLAGS = ("far_snap", "far_scored", "walk_ends_early", "ambiguous_side",
              "level_rule_applied", HELD_OUT_FLAG)


def walk_section(walks: dict, rows: list[dict], name) -> list[str]:
    """What a network walk run (step 6) adds to the comparison."""
    found = list(walks.values())
    total = lambda key: sum(d[key] for d in found)
    out = ["", "## Walk distance (new run)", "",
           f"- Streets in both runs, trimmed, whose reached part differs or is not recorded: "
           f"{sum(r['shared_trimmed'] for r in rows):,}. Their NDVI is not part of the NDVI "
           "check above.",
           f"- Over the new run's stops: {total('streets_trimmed'):,} trimmed streets, "
           f"{total('streets_under_10m'):,} streets with under 10 m reached, "
           f"{total('length_reached_m') / 1000:,.1f} km reached.",
           f"- Snap distance: median {statistics.median(d['snap_m'] for d in found):.1f} m, "
           f"largest {max(d['snap_m'] for d in found):.1f} m.",
           "", "A flag marks a stop for review and does not change its score.", ""]
    out += table(["Flag", "Stops"], [[flag, sum(bool(d.get(flag)) for d in found)]
                                    for flag in WALK_FLAGS])
    flagged = [[name(i), f"`{i}`", ", ".join(f for f in WALK_FLAGS if d.get(f)), d["snap_m"],
                d["nearest_scored_m"], d["length_reached_m"], d["max_reached_m"]]
               for i, d in sorted(walks.items()) if any(d.get(f) for f in WALK_FLAGS)]
    out += ["", "### Flagged stops", ""]
    out += table(["Stop", "ID", "Flags", "Snap (m)", "Nearest scored (m)", "Reached (m)",
                  "Farthest walk (m)"], flagged) if flagged else ["None."]
    return out


def weighting_section(result: dict, rows: list[dict], name) -> list[str]:
    """If only the weighting changed, each stop's segment-count score in the new
    run is the earlier run's score."""
    found = [(r, result["walks"].get(r["stop_id"], {}).get("segment_score")) for r in rows]
    differ = [(r, s) for r, s in found if s != r["old_score"]]
    out = ["", "## Score weighting", "",
           f"The new score is weighted by reached street length. Its secondary segment-count "
           f"score equals the earlier run's score for **{len(rows) - len(differ):,} of "
           f"{len(rows):,}** compared stops (held-out stops included)."]
    if differ:
        out += ["", "**These differ, so something besides the weighting changed:**", ""]
        out += table(["Stop", "ID", "Earlier score", "New segment-count score"],
                     [[name(r["stop_id"]), f"`{r['stop_id']}`", r["old_score"], s]
                      for r, s in differ])
    return out


def build_run_report(context: dict, result: dict, labels: dict, reasons: dict) -> str:
    rows = result["rows"]
    kept = [r for r in rows if r["stop_id"] not in result["held_out"]]
    held = [r for r in rows if r["stop_id"] in result["held_out"]]
    old, new = result["settings"]["old"], result["settings"]["new"]
    name = lambda stop_id: labels.get(stop_id, "(not in the current stop list)")
    out = [f"# {context['title']}", "",
           f"- New run: `{context['run']}`",
           f"- Earlier run: `{context['against']}`"]
    for side, label in (("new", "New run"), ("old", "Earlier run")):
        counts = result["counts"][side]
        out.append(f"- {label}: {sum(counts.values()):,} stops, {counts['success']:,} complete, "
                   f"{counts['failed']} failed, {counts['pending']} pending")
    if result["counts"]["new"]["pending"] or result["counts"]["old"]["pending"]:
        out += ["", "**Warning: a run has pending stops, so this comparison is incomplete.**"]
    out += ["", "Matched by `stop_id`; matched stops have the same mode and coordinates. "
            "Differences are new minus earlier, in percentage points.", "",
            "## Settings that differ", ""]
    differing = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    out += table(["Setting", "Earlier", "New"],
                 [[k, old.get(k, "(not set)"), new.get(k, "(not set)")] for k in differing]
                 ) if differing else ["None."]
    inputs = [k for k in ("graph", "raster_sha256") if k in differing]
    if inputs:
        out += ["", f"**Warning: the runs used different inputs ({', '.join(inputs)}), so the "
                "differences do not come from method settings alone.**"]

    out += ["", "## Summary (stops scored in both runs)", "",
            f"**{len(held)} stop(s) held out** of this summary, the averages and the largest "
            f"differences (`{HELD_OUT_FLAG}` in either run); {len(kept)} stops are counted. "
            "Their scores are listed below.", ""]
    headers = ["Group", "Stops", "Same score", "Mean abs diff", "Median abs diff",
               "95th pct abs diff", "Mean signed diff", *[f"Within {n}" for n in WITHIN],
               "Largest abs diff", "Mean score, earlier", "Mean score, new"]
    out += table(headers, [run_summary_row("All", kept),
                           *[run_summary_row(m, [r for r in kept if r["mode"] == m])
                             for m in sorted({r["mode"] for r in kept})]])

    total = lambda key: sum(r[key] for r in rows)
    stops_with = lambda key: sum(r[key] > 0 for r in rows)
    out += ["", "## Segments and streets", "",
            "A street is a segment's geometry, ignoring direction. These totals add up the "
            "compared stops, so a street near two stops counts twice.", ""]
    out += table(["Measure", "Earlier", "New"], [
        ["Segments", f"{total('old_segments'):,}", f"{total('new_segments'):,}"],
        ["Streets", f"{total('old_streets'):,}", f"{total('new_streets'):,}"],
        ["Streets saved as more than one segment",
         f"{total('old_repeated'):,}", f"{total('new_repeated'):,}"]])
    out += [""]
    out += table(["Check", "Streets", "Stops affected"], [
        ["Only in the earlier run", total("only_old"), stops_with("only_old")],
        ["Only in the new run", total("only_new"), stops_with("only_new")],
        [f"In both, NDVI differs by more than {NDVI_SAME} or only one has a value",
         total("ndvi_changed"), stops_with("ndvi_changed")],
        ["In both, shaded status differs", total("shade_changed"),
         stops_with("shade_changed")]])
    out += ["", f"Largest NDVI difference on a street both runs have: "
            f"{max((r['ndvi_gap'] for r in rows), default=0):.4f}."]
    if result["walks"]:
        out += walk_section(result["walks"], rows, name)

    if (old.get("score_weighting"), new.get("score_weighting")) == ("segment", "length"):
        out += weighting_section(result, rows, name)

    out += ["", "## Missing NDVI", ""]
    out += table(["Measure (compared stops)", "Earlier", "New"], [
        ["Stops with any segment without NDVI", stops_with("old_missing"),
         stops_with("new_missing")],
        ["Segments without NDVI", total("old_missing"), total("new_missing")]])
    out += ["", "Stops are split by whether either run found a segment without NDVI. Without "
            "one, the missing-segment rule cannot have changed the score.", ""]
    has_missing = lambda r: r["old_missing"] + r["new_missing"] > 0
    out += table(headers, [
        run_summary_row("With missing NDVI", [r for r in kept if has_missing(r)]),
        run_summary_row("Without", [r for r in kept if not has_missing(r)])])

    ranked = sorted((r for r in kept if r["difference"] != 0),
                    key=lambda r: (-abs(r["difference"]), r["stop_id"]))
    out += ["", f"## {LARGEST} largest differences", ""]
    if ranked:
        out += table(["Stop", "ID", "Mode", "Earlier", "New", "Diff", "Segments",
                      "Without NDVI", "Streets only earlier", "Streets only new",
                      "Streets with changed shading"],
                     [[name(r["stop_id"]), f"`{r['stop_id']}`", r["mode"], r["old_score"],
                       r["new_score"], f"{r['difference']:+.1f}",
                       f"{r['old_segments']} → {r['new_segments']}",
                       f"{r['old_missing']} → {r['new_missing']}", r["only_old"],
                       r["only_new"], r["shade_changed"]] for r in ranked[:LARGEST]])
        out += ["", f"{len(ranked)} stop(s) have a different score."]
    else:
        out += ["Every counted stop has the same score."]

    out += ["", f"## Held out of averages and rankings: {len(held)} stop(s)", ""]
    out += table(["Stop", "ID", "Mode", "Earlier score", "New score", "Diff", "New segments"],
                 [[name(r["stop_id"]), f"`{r['stop_id']}`", r["mode"], r["old_score"],
                   r["new_score"], f"{r['difference']:+.1f}", r["new_segments"]]
                  for r in held]) if held else ["None."]

    out += ["", "## Removed stops (in the earlier run only; not in any summary)", ""]
    out += table(["ID", "Mode", "Earlier result", "Earlier segments", "Why removed"],
                 [[f"`{s['stop_id']}`", s["mode"], state(s),
                   s["segments_total"] if s["status"] == "success" else "",
                   reasons.get(s["stop_id"], "not listed in exclude_stops")]
                  for s in result["removed"]]) if result["removed"] else ["None."]
    out += ["", "## Added stops (in the new run only; not in any summary)", ""]
    out += table(["Stop", "ID", "Mode", "New result"],
                 [[name(s["stop_id"]), f"`{s['stop_id']}`", s["mode"], state(s)]
                  for s in result["added"]]) if result["added"] else ["None."]
    out += ["", "## In both runs but not compared", ""]
    out += table(["Stop", "ID", "Mode", "Earlier result", "New result"],
                 [[name(a["stop_id"]), f"`{a['stop_id']}`", a["mode"], state(a), state(b)]
                  for a, b in result["not_compared"]]
                 ) if result["not_compared"] else ["None."]

    out += ["", "## Every compared stop", ""]
    out += table(["Stop", "ID", "Mode", "Earlier score", "New score", "Diff",
                  "Earlier segments", "New segments", "Earlier without NDVI",
                  "New without NDVI"],
                 [[name(r["stop_id"]), f"`{r['stop_id']}`", r["mode"], r["old_score"],
                   r["new_score"], f"{r['difference']:+.1f}", r["old_segments"],
                   r["new_segments"], r["old_missing"], r["new_missing"]]
                  for r in sorted(rows, key=lambda r: (r["mode"], name(r["stop_id"]),
                                                       r["stop_id"]))])
    return "\n".join(out) + "\n"


# ── Run ─────────────────────────────────────────────────────────────────────

def compare(config, run_dir: Path, baseline: Path, city: CityEdges, labels: dict):
    april = read_april(baseline)
    new = read_run(run_dir)
    done = [s for s in new if scored(s)]
    missing_segment = run_settings(run_dir).get("missing_segment", "zero")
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
        check_score(stop["stop_id"], "April", old_stop["score"], old, "zero")
        check_score(stop["stop_id"], "new", stop["shade_score"], segments, missing_segment)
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
                state(s) if s["status"] == "success" else s["status"],
                s["segments_total"] if s["status"] == "success" else "",
                unmatched.get(s["stop_id"], f"not scored: {s['error'] or s['status']}"))
               for s in new if s["stop_id"] not in matches]
    matched_ids = {old["id"] for old, _ in matches.values()}
    return rows, skipped, [o for o in april if o["id"] not in matched_ids]


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Compare a run with the April results or with an earlier run.")
    parser.add_argument("--city", required=True)
    parser.add_argument("--stops", type=Path, help="compare the test run made with this file")
    other = parser.add_mutually_exclusive_group(required=True)
    other.add_argument("--baseline", type=Path, help="folder with the April results")
    other.add_argument("--against", type=Path,
                       help="folder of an earlier run (it holds run.sqlite); match by stop_id")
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
        with open(output / "stations_input.geojson", encoding="utf-8") as handle:
            labels = {f["properties"]["stop_id"]: f["properties"]["stop_name"] or "(unnamed)"
                      for f in json.load(handle)["features"]}
        out = args.out if args.out.is_absolute() else config.root / args.out

        if args.against:
            against = (args.against if args.against.is_absolute()
                       else config.root / args.against)
            for folder in (run_dir, against):
                if not (folder / "run.sqlite").is_file():
                    raise CompareError(f"no run at {folder}")
            result = compare_runs(run_dir, against, only_new_stops=bool(args.stops))
            if not result["rows"]:
                raise CompareError("no stop is scored in both runs")
            reasons = {r["stop_id"]: r["reason"]
                       for r in config.data.get("exclude_stops", [])}
            context = {"title": "Run compared with an earlier run",
                       "run": run_dir.relative_to(config.root).as_posix(),
                       "against": args.against.as_posix()}
            report = build_run_report(context, result, labels, reasons)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(report, encoding="utf-8", newline="\n")
            print(report.split("## Every compared stop")[0])
            print(f"Report written to {out}")
            return 0

        baseline = args.baseline if args.baseline.is_absolute() else config.root / args.baseline
        settings = run_settings(run_dir) if (run_dir / "run.sqlite").is_file() else None
        network = CityNetwork.load(graph_path(config))
        if settings is None:
            raise CompareError(f"no run at {run_dir}")
        if settings["method"] == "network":
            raise CompareError("the April comparison cannot read a network walk run; "
                               "compare it with an earlier run (--against)")
        if settings["graph"] != network.fingerprint:
            raise CompareError("the saved walk network is not the one this run used")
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
            "undirected": settings["undirected"],
            "raster": settings["raster_sha256"],
            "april_raster": file_sha256(april_raster) if april_raster.is_file() else "not found",
            "method": ", ".join(f"{k} = {settings[k]:g}" if isinstance(settings[k], float)
                                else f"{k} = {settings[k]}" for k in (
                "method", "distance_m", "undirected", "missing_segment", "score_weighting")),
        }
        # In a test run, most April stops are absent on purpose.
        report = build_report(context, rows, skipped, None if args.stops else april_left)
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
