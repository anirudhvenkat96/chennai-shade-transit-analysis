"""Import a city's transit stops from the sources named in its config.

Run from the repository root:

    python pipeline/01_import_stations.py --city chennai

Writes, under outputs/{city}/:

    stations_input.geojson   one point per stop, with a stable stop_id
    import_report.md         counts, merges, exclusions, renames, unnamed stops

Every cleaning rule comes from cities/{city}.yaml. For each source, in order:
bounding-box clip, unnamed stops, name filters (entrances, exits, depots),
satellite merge (cabins into stations), platform merge (several platforms of
one stop; pipeline/stopmerge.py), nearby-stop merge, de-duplication by name. `clean.keep` exempts listed source
IDs from the name filters. Shared sources (rail) then apply exclude, assign and
each mode's `where` rule. Both kinds of source then apply `add`. Name overrides
come next. Next, stops at the same coordinates are de-duplicated across modes.
Then a mode's `station_info` file supplies official names and lines. Last, the
stops listed in `exclude_stops` are removed, by stop ID.

Stop IDs depend only on the source's own ID or, without one, on the rounded
coordinates. They never depend on row order or on a stop's name.

The same inputs always give the same two files, so they hold no run time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import (REPO_ROOT, STATION_INFO_COLUMNS, CityConfig,  # noqa: E402
                             ConfigError, load_config)
from pipeline.stopmerge import (MergeError, load_roads, merge_platforms,  # noqa: E402
                                merge_satellites, split_stations)

KML_NS = "{http://www.opengis.net/kml/2.2}"


class ImportFailure(Exception):
    """The stops cannot be imported."""


@dataclass
class Record:
    """One row of a source file."""
    lon: float | None
    lat: float | None
    props: dict
    name: str                 # "" if the source gives no name


@dataclass
class Stop:
    lon: float
    lat: float
    source_name: str          # name as written in the source; "" if unnamed
    props: dict
    source: str               # source file, or "config:add"
    stop_id: str = ""
    mode: str = ""
    name: str = ""
    renamed: bool = False
    osm_id: str | None = None
    merged_ids: list = field(default_factory=list)
    official_name: str | None = None
    lines: list | None = None
    flags: list = field(default_factory=list)   # for example ["cabin"]


@dataclass
class Report:
    funnels: dict = field(default_factory=dict)       # source -> [(step, removed, remaining)]
    excluded: list = field(default_factory=list)      # (source, name, id or position, reason)
    merges: list = field(default_factory=list)        # (source, kept Stop, members, span_m)
    name_dupes: list = field(default_factory=list)    # (source, name, rows, span_m)
    rules: list = field(default_factory=list)         # (source, kind, station, result, reason)
    coord_dupes: list = field(default_factory=list)   # (dropped Stop, kept Stop)
    flags: list = field(default_factory=list)         # (Stop, OSM object, flag)
    removed: list = field(default_factory=list)       # (Stop, reason), from exclude_stops
    warnings: list = field(default_factory=list)
    satellites: list = field(default_factory=list)    # (source, anchor Stop, satellite Stop, distance_m)
    standalone: list = field(default_factory=list)    # (source, satellite Stop)
    platforms: list = field(default_factory=list)     # (source, group dict), see stopmerge
    platform_stats: dict = field(default_factory=dict)  # source -> {platforms, separated_by_road}
    inactive: list = field(default_factory=list)      # (source, Stop, reason), from exclude_when
    split: list = field(default_factory=list)         # (source, field, [(value, stops, min_distance_m)])


# ── Reading ─────────────────────────────────────────────────────────────────

def first_value(props: dict, fields: list) -> str:
    for key in fields:
        value = props.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def read_geojson(path: Path, name_fields: list) -> list[Record]:
    with open(path, encoding="utf-8-sig") as handle:
        data = json.load(handle)
    records = []
    for feature in data.get("features", []):
        props = dict(feature.get("properties") or {})
        geometry = feature.get("geometry") or {}
        is_point = geometry.get("type") == "Point"
        lon, lat = geometry["coordinates"][:2] if is_point else (None, None)
        records.append(Record(lon, lat, props, first_value(props, name_fields)))
    return records


def read_kml(path: Path, name_fields: list) -> list[Record]:
    """Read KML point placemarks. <name> is exposed as the field 'Name'.

    Parsed directly because not every GDAL KML driver reads SchemaData fields.
    """
    records = []
    for placemark in ET.parse(path).getroot().iter(f"{KML_NS}Placemark"):
        props = {"Name": placemark.findtext(f"{KML_NS}name")}
        for item in placemark.iter(f"{KML_NS}SimpleData"):
            props[item.get("name")] = item.text
        for item in placemark.iter(f"{KML_NS}Data"):
            props[item.get("name")] = item.findtext(f"{KML_NS}value")
        text = placemark.findtext(f"{KML_NS}Point/{KML_NS}coordinates")
        lon, lat = (float(x) for x in text.strip().split(",")[:2]) if text else (None, None)
        records.append(Record(lon, lat, props, first_value(props, name_fields)))
    return records


def read_source(config: CityConfig, source: dict, label: str) -> list[Record]:
    if source["type"] != "file":
        raise ImportFailure(f"{label}: source type '{source['type']}' is not supported yet")
    path = config.path(source["path"])
    readers = {".geojson": read_geojson, ".json": read_geojson, ".kml": read_kml}
    if path.suffix.lower() not in readers:
        raise ImportFailure(f"{label}: cannot read '{path.suffix}' files")
    try:
        return readers[path.suffix.lower()](path, source["name_fields"])
    except (ValueError, KeyError, ET.ParseError) as exc:
        raise ImportFailure(f"{label}: cannot read {path}: {exc}") from exc


# ── Stable IDs ──────────────────────────────────────────────────────────────

def coordinate_id(prefix: str, lon: float, lat: float) -> str:
    key = f"{lon:.6f},{lat:.6f}"
    return f"{prefix}-g{hashlib.sha1(key.encode('ascii')).hexdigest()[:10]}"


def make_id(prefix: str, native: str, lon: float, lat: float) -> tuple[str, str | None]:
    """Return (stop_id, osm_id). `native` is the source's own ID, or ""."""
    if not native:
        return coordinate_id(prefix, lon, lat), None
    osm = re.fullmatch(r"(node|way|relation)/(\d+)", native)
    if osm:
        return f"{prefix}-{osm[1][0]}{osm[2]}", native
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", native).strip("_")
    if not safe:
        return coordinate_id(prefix, lon, lat), None
    return f"{prefix}-{safe}", None


def id_order(stop_id: str):
    """Sort key that compares the digits in IDs as numbers."""
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", stop_id)]


def to_stop(record: Record, source: dict, prefix: str) -> Stop:
    id_field = source["id_field"]
    native = first_value(record.props, [id_field]) if id_field else ""
    stop_id, osm_id = make_id(prefix, native, record.lon, record.lat)
    return Stop(record.lon, record.lat, record.name, record.props, source["path"],
                stop_id=stop_id, osm_id=osm_id)


# ── Cleaning ────────────────────────────────────────────────────────────────

def in_bbox(lon: float, lat: float, bbox: list) -> bool:
    return bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]


def record_ref(record: Record, source: dict, position: int) -> str:
    native = first_value(record.props, [source["id_field"]]) if source["id_field"] else ""
    return native or f"row {position}"


def filter_records(records, source, clean, bbox, label, report) -> list[Record]:
    """Apply the point, bbox, unnamed and name-pattern filters."""
    funnel = report.funnels.setdefault(label, [])
    funnel.append(("raw rows", 0, len(records)))
    current = list(enumerate(records))

    def apply(step: str, reason_for, list_each: bool):
        nonlocal current
        kept = []
        for position, record in current:
            reason = reason_for(record)
            if reason is None:
                kept.append((position, record))
            elif list_each:
                report.excluded.append(
                    (label, record.name, record_ref(record, source, position), reason))
        funnel.append((step, len(current) - len(kept), len(kept)))
        current = kept

    if any(r.lon is None for _, r in current):
        apply("not a point", lambda r: "not a point" if r.lon is None else None, True)
    if clean.get("clip_to_bbox"):
        apply("outside the bbox",
              lambda r: None if in_bbox(r.lon, r.lat, bbox) else "outside the bbox", False)
    if clean.get("drop_unnamed"):
        apply("unnamed", lambda r: None if r.name else "unnamed", False)

    contains = [p.lower() for p in clean.get("exclude_contains", [])]
    suffixes = [p.lower() for p in clean.get("exclude_suffixes", [])]
    keep = {rule["source_id"]: rule for rule in clean.get("keep", [])}
    unused = set(keep)
    if contains or suffixes:
        def matched_pattern(record):
            lowered = record.name.lower()
            for pattern in contains:
                if pattern in lowered:
                    return f"name contains '{pattern}'"
            for pattern in suffixes:
                if lowered.endswith(pattern):
                    return f"name ends with '{pattern}'"
            return None

        def pattern_reason(record):
            reason = matched_pattern(record)
            native = first_value(record.props, [source["id_field"]]) if source["id_field"] else ""
            if reason is None or native not in keep:
                return reason
            unused.discard(native)
            report.rules.append(
                (label, "keep", record.name, f"kept although its {reason}",
                 keep[native]["reason"]))
            return None
        apply("name filters (entrance, exit, depot, suffix)", pattern_reason, True)
    if unused:
        raise ImportFailure(f"{label}: these `keep` rules match no station that a name "
                            f"filter would remove: {', '.join(sorted(unused))}")

    outside = sum(not in_bbox(r.lon, r.lat, bbox) for _, r in current)
    if outside:
        report.warnings.append(
            f"{label}: {outside} stop(s) are outside the bbox and were kept "
            "(this source does not set clip_to_bbox)")
    return [record for _, record in current]


def is_latin(name: str) -> bool:
    return all(unicodedata.name(c, "").startswith("LATIN") for c in name if c.isalpha())


def merge_nearby(stops, radius_m, prefer_latin, utm_epsg, label, report) -> list[Stop]:
    """Merge stops within radius_m of each other. Chains of neighbours merge too.

    Each group keeps the member closest to the group's centre, choosing among
    Latin-script names first if prefer_latin is set.
    """
    if len(stops) < 2:
        return stops
    stops = sorted(stops, key=lambda s: id_order(s.stop_id))
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    x, y = transformer.transform([s.lon for s in stops], [s.lat for s in stops])
    xy = np.column_stack([x, y])

    parent = list(range(len(stops)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(xy).query_pairs(r=radius_m):
        parent[find(i)] = find(j)

    groups = defaultdict(list)
    for i in range(len(stops)):
        groups[find(i)].append(i)

    kept = []
    for members in groups.values():
        centre = xy[members].mean(axis=0)
        latin = [i for i in members if stops[i].source_name and is_latin(stops[i].source_name)]
        candidates = latin if prefer_latin and latin else members
        best = min(candidates,
                   key=lambda i: (float(((xy[i] - centre) ** 2).sum()), id_order(stops[i].stop_id)))
        winner = stops[best]
        if len(members) > 1:
            others = [stops[i] for i in members if i != best]
            winner.merged_ids = [s.stop_id for s in others]
            span = max(float(np.linalg.norm(xy[a] - xy[b])) for a in members for b in members)
            report.merges.append((label, winner, others, span))
        kept.append(winner)
    report.funnels[label].append(
        (f"merge within {radius_m} m", len(stops) - len(kept), len(kept)))
    return kept


def name_key(name: str) -> str:
    return name.strip().casefold()


def dedupe_by_name(records, utm_epsg, label, report) -> list[Record]:
    """Keep one record per name: the one with the lowest (lon, lat)."""
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    groups = defaultdict(list)
    unnamed = []
    for record in records:
        if record.name:
            groups[name_key(record.name)].append(record)
        else:
            unnamed.append(record)
    kept = []
    for rows in groups.values():
        kept.append(min(rows, key=lambda r: (r.lon, r.lat)))
        if len(rows) > 1:
            x, y = transformer.transform([r.lon for r in rows], [r.lat for r in rows])
            xy = np.column_stack([x, y])
            span = max(float(np.linalg.norm(a - b)) for a in xy for b in xy)
            report.name_dupes.append((label, rows[0].name, len(rows), span))
            if span > 100:
                report.warnings.append(
                    f"{label}: rows named '{rows[0].name}' are up to {span:.0f} m apart "
                    "but were kept as one stop")
    result = kept + unnamed
    report.funnels[label].append(("duplicate names", len(records) - len(result), len(result)))
    return result


# ── Modes ───────────────────────────────────────────────────────────────────

def add_stations(entries, stops, prefix, label, mode_id, report) -> list[Stop]:
    """The stops listed under `add`. mode_id is None on a shared source, where
    each entry names its own mode."""
    added = []
    for entry in entries:
        if any(name_key(s.source_name) == name_key(entry["name"]) for s in [*stops, *added]):
            raise ImportFailure(
                f"{label}: '{entry['name']}' is in `add` but the source already has it")
        stop_id, osm_id = make_id(prefix, entry["osm_id"], entry["lon"], entry["lat"])
        stop = Stop(entry["lon"], entry["lat"], entry["name"], {}, "config:add",
                    stop_id=stop_id, mode=mode_id or entry["mode"], osm_id=osm_id)
        added.append(stop)
        report.rules.append((label, "add", entry["name"], stop.mode, entry["reason"]))
        if "flag" in entry:
            report.flags.append((stop, entry["osm_id"], entry["flag"]))
    return added


def check_added_apart(added, stops, radius_m, utm_epsg, label) -> None:
    """Added stations skip the nearby-stop merge, so refuse one it would have merged."""
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    everyone = [*stops, *added]
    xy = np.column_stack(transformer.transform([s.lon for s in everyone],
                                               [s.lat for s in everyone]))
    for i in range(len(stops), len(everyone)):
        gaps = np.linalg.norm(xy - xy[i], axis=1)
        gaps[i] = np.inf
        j = int(np.argmin(gaps))
        if gaps[j] <= radius_m:
            raise ImportFailure(
                f"{label}: added station '{everyone[i].source_name}' is {gaps[j]:.0f} m from "
                f"'{everyone[j].source_name}' ({everyone[j].stop_id}), within the "
                f"{radius_m} m merge distance")


def import_own_source(config, mode, report) -> list[Stop]:
    """A mode with its own source."""
    label = mode["id"]
    source = mode["source"]
    clean = mode.get("clean", {})
    geo = config.data["geo"]

    records = read_source(config, source, label)
    records = filter_records(records, source, clean, geo["bbox"], label, report)
    stops = [to_stop(r, source, label) for r in records]
    if "exclude_when" in clean:
        rule = clean["exclude_when"]
        before = len(stops)
        inactive = [s for s in stops
                    if isinstance(s.props.get(rule["field"]), (int, float))
                    and s.props[rule["field"]] <= rule["at_most"]]
        gone = {id(s) for s in inactive}
        stops = [s for s in stops if id(s) not in gone]
        report.inactive += [(label, s, rule["reason"]) for s in inactive]
        report.funnels[label].append((f"{rule['field']} <= {rule['at_most']} (excluded)",
                                      before - len(stops), len(stops)))
    if "merge_satellites" in clean:
        before = len(stops)
        stops, merged, standalone = merge_satellites(stops, clean["merge_satellites"],
                                                     geo["utm_epsg"], id_order)
        report.satellites += [(label, a, s, d) for a, s, d in merged]
        report.standalone += [(label, s) for s in standalone]
        report.funnels[label].append(
            (f"{clean['merge_satellites']['satellite']} merged into a {clean['merge_satellites']['anchor']}"
             f" within {clean['merge_satellites']['within_m']} m", before - len(stops), len(stops)))
    if "merge_platforms" in clean:
        settings = clean["merge_platforms"]
        roads = None
        if settings.get("barrier_roads") and not settings.get("ignore_side"):
            try:
                roads = load_roads(config.path(settings["barrier_roads"]["path"]), geo["utm_epsg"])
            except MergeError as exc:
                raise ImportFailure(f"{label}: {exc}") from exc
        before = len(stops)
        try:
            stops, groups, separated = merge_platforms(stops, settings, geo["utm_epsg"], roads, id_order)
        except MergeError as exc:
            raise ImportFailure(f"{label}: {exc}") from exc
        report.platforms += [(label, g) for g in groups]
        for key in settings.get("identity_fields", []):
            report.split.append((label, key, split_stations(stops, key, geo["utm_epsg"])))
        report.platform_stats[label] = {"platforms": before, "separated_by_road": separated}
        report.funnels[label].append(
            (f"platforms merged (<= {settings['max_distance_m']} m)", before - len(stops), len(stops)))
        for g in groups:
            if g["span_m"] > 2 * settings["max_distance_m"]:
                report.warnings.append(
                    f"{label}: merged group at {g['kept'].source_name!r} ({g['kept'].stop_id}) "
                    f"spans {g['span_m']:.0f} m")
    if "merge_within_m" in clean:
        stops = merge_nearby(stops, clean["merge_within_m"], clean.get("prefer_latin_name", False),
                             geo["utm_epsg"], label, report)
    if clean.get("dedupe_by") == "name":
        kept = dedupe_by_name(
            [Record(s.lon, s.lat, {"stop": s}, s.source_name) for s in stops],
            geo["utm_epsg"], label, report)
        stops = [r.props["stop"] for r in kept]
    for stop in stops:
        stop.mode = label

    if source.get("add"):
        added = add_stations(source["add"], stops, label, label, label, report)
        if "merge_within_m" in clean:
            check_added_apart(added, stops, clean["merge_within_m"], geo["utm_epsg"], label)
        stops += added
        report.funnels[label].append((f"added by config (+{len(added)})", 0, len(stops)))
    return stops


def import_shared_source(config, source_name, modes, report) -> list[Stop]:
    """A source whose stations are divided between several modes."""
    source = config.data["sources"][source_name]
    clean = source.get("clean", {})
    geo = config.data["geo"]

    raw = read_source(config, source, source_name)
    # `where` rules look at every raw row with a name, so that the result does
    # not depend on which duplicate is kept.
    rows_by_name = defaultdict(list)
    for record in raw:
        if record.name:
            rows_by_name[name_key(record.name)].append(record)

    records = filter_records(raw, source, clean, geo["bbox"], source_name, report)
    if "merge_within_m" in clean:
        raise ImportFailure(f"{source_name}: merge_within_m is not supported on a shared source")
    if clean.get("dedupe_by") == "name":
        records = dedupe_by_name(records, geo["utm_epsg"], source_name, report)

    exclude = {name_key(r["source_name"]): r for r in source.get("exclude", [])}
    assign = {name_key(r["source_name"]): r for r in source.get("assign", [])}
    present = {name_key(r.name) for r in records}
    stale = [r["source_name"] for key, r in {**exclude, **assign}.items() if key not in present]
    if stale:
        raise ImportFailure(
            f"{source_name}: these station rules match no station: {', '.join(stale)}")

    stops, unmatched = [], []
    excluded_count = 0
    for record in records:
        key = name_key(record.name)
        stop = to_stop(record, source, source["id_prefix"])
        if key in exclude:
            reason = exclude[key]["reason"]
            report.rules.append((source_name, "exclude", record.name, stop.stop_id, reason))
            excluded_count += 1
            continue
        if key in assign:
            stop.mode = assign[key]["mode"]
            report.rules.append(
                (source_name, "assign", record.name, stop.mode, assign[key]["reason"]))
        else:
            for mode in modes:  # config order: the first match wins
                rule = mode["source"]["where"]
                if any(row.props.get(rule["field"]) in rule["equals_any"]
                       for row in rows_by_name.get(key, [record])):
                    stop.mode = mode["id"]
                    break
        if stop.mode:
            stops.append(stop)
        else:
            unmatched.append(record.name or f"(unnamed at {record.lon}, {record.lat})")
    if unmatched:
        raise ImportFailure(
            f"{source_name}: no mode rule matches: {', '.join(sorted(unmatched))}")
    funnel = report.funnels[source_name]
    funnel.append(("excluded by rule", excluded_count, len(stops)))

    added = add_stations(source.get("add", []), stops, source["id_prefix"], source_name,
                         None, report)
    stops += added
    funnel.append((f"added by rule (+{len(added)})", 0, len(stops)))
    return stops


def apply_names(config, stops, report) -> None:
    """Match overrides on mode and source name. An override is final. Rows for a
    single stop_id are left to 07_names.py."""
    overrides = {(o.mode, o.source_name): o.name
                 for o in config.name_overrides if o.source_name}
    used = set()
    for stop in stops:
        key = (stop.mode, stop.source_name)
        stop.name = overrides.get(key, stop.source_name)
        if key in overrides:
            used.add(key)
            stop.renamed = stop.name != stop.source_name
    for mode, source_name in sorted(set(overrides) - used):
        report.warnings.append(
            f"name override not applied: {mode} '{source_name}' matches no imported stop")


def dedupe_coordinates(config, stops, report) -> list[Stop]:
    """Keep one stop per rounded coordinate pair.

    The mode listed first in the config wins. Within a mode, a named stop beats
    an unnamed one, then the lowest ID wins.
    """
    precision = config.data["dedupe"]["coordinate_precision"]
    rank = {mode["id"]: i for i, mode in enumerate(config.modes)}
    ordered = sorted(stops, key=lambda s: (rank[s.mode], not s.source_name, id_order(s.stop_id)))
    seen: dict[tuple, Stop] = {}
    for stop in ordered:
        key = (round(stop.lon, precision), round(stop.lat, precision))
        if key in seen:
            report.coord_dupes.append((stop, seen[key]))
        else:
            seen[key] = stop
    return sorted(seen.values(), key=lambda s: (rank[s.mode], id_order(s.stop_id)))


def apply_station_info(config, stops) -> None:
    """Set official_name and lines from a mode's station_info CSV, matched on
    stop_id. Every stop of the mode needs a row, and every row a stop."""
    for mode in config.modes:
        if "station_info" not in mode:
            continue
        with open(config.path(mode["station_info"]), encoding="utf-8-sig", newline="") as handle:
            rows = {r["stop_id"].strip(): r for r in csv.DictReader(handle) if r["stop_id"]}
        members = {s.stop_id: s for s in stops if s.mode == mode["id"]}
        problems = [f"no row for {i} ({members[i].name or '(unnamed)'})"
                    for i in sorted(set(members) - set(rows))]
        problems += [f"row for {i}, which is not an imported {mode['id']} stop"
                     for i in sorted(set(rows) - set(members))]
        if problems:
            raise ImportFailure(f"{mode['station_info']}: " + "; ".join(problems))
        for stop_id, stop in members.items():
            official, lines = (rows[stop_id][c].strip() for c in STATION_INFO_COLUMNS[1:])
            stop.official_name = official
            stop.lines = [line.strip() for line in lines.split(";")]


def exclude_stops(config, stops, report) -> list[Stop]:
    """Remove the stops listed in exclude_stops, whatever their mode.

    This comes last, so that excluding a stop never brings back a merged or
    duplicate stop in its place. Every ID must match a stop.
    """
    rules = {r["stop_id"]: r["reason"] for r in config.data.get("exclude_stops", [])}
    unknown = sorted(set(rules) - {s.stop_id for s in stops})
    if unknown:
        raise ImportFailure(
            "these `exclude_stops` IDs match no imported stop (a stop that was merged, "
            f"de-duplicated or filtered out has no ID here): {', '.join(unknown)}")
    report.removed += [(s, rules[s.stop_id]) for s in stops if s.stop_id in rules]
    return [s for s in stops if s.stop_id not in rules]


def check_ids(stops) -> None:
    repeated = sorted(i for i, n in Counter(s.stop_id for s in stops).items() if n > 1)
    if repeated:
        raise ImportFailure(f"different stops share a stop_id: {', '.join(repeated[:10])}")


def import_stations(config: CityConfig) -> tuple[list[Stop], Report]:
    report = Report()
    stops: list[Stop] = []
    shared: dict[str, list] = defaultdict(list)
    for mode in config.modes:
        if "ref" in mode["source"]:
            shared[mode["source"]["ref"]].append(mode)
        else:
            stops.extend(import_own_source(config, mode, report))
    for source_name, modes in shared.items():
        stops.extend(import_shared_source(config, source_name, modes, report))

    check_ids(stops)
    apply_names(config, stops, report)
    stops = dedupe_coordinates(config, stops, report)
    apply_station_info(config, stops)
    stops = exclude_stops(config, stops, report)

    counts = Counter(s.mode for s in stops)
    for mode in config.modes:
        expected = mode.get("clean", {}).get("expected_count")
        if expected and not expected[0] <= counts[mode["id"]] <= expected[1]:
            report.warnings.append(
                f"{mode['id']}: {counts[mode['id']]} stops, expected "
                f"{expected[0]} to {expected[1]}")
        if not counts[mode["id"]]:
            report.warnings.append(f"{mode['id']}: no stops")
    return stops, report


# ── Output ──────────────────────────────────────────────────────────────────

def to_geojson(stops) -> str:
    """One feature per line, so that changes between imports diff cleanly."""
    lines = []
    for s in stops:
        feature = {
            "type": "Feature",
            "properties": {
                "stop_id": s.stop_id,
                "transit_type": s.mode,
                "stop_name": s.name or None,
                "official_name": s.official_name,
                "lines": s.lines,
                "source_name": s.source_name or None,
                "name_en": s.props.get("name:en"),
                "osm_id": s.osm_id,
                "source": s.source,
                "merged_ids": s.merged_ids,
                "flags": s.flags,
            },
            "geometry": {"type": "Point", "coordinates": [s.lon, s.lat]},
        }
        lines.append(json.dumps(feature, ensure_ascii=False))
    return '{"type": "FeatureCollection", "features": [\n' + ",\n".join(lines) + "\n]}\n"


def table(headers: list, rows: list) -> list[str]:
    if not rows:
        return ["None.", ""]

    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(r) for r in rows), ""]


def build_report(config, stops, report) -> str:
    counts = Counter(s.mode for s in stops)
    unnamed = [s for s in stops if not s.name]
    renamed = [s for s in stops if s.renamed]

    out = [f"# Station import report: {config.data['city']['name']}", ""]
    out += ["## Stops per mode", ""]
    rows = [[m["id"], counts[m["id"]], sum(s.mode == m["id"] for s in renamed),
             sum(s.mode == m["id"] for s in unnamed)] for m in config.modes]
    rows.append(["**total**", len(stops), len(renamed), len(unnamed)])
    out += table(["Mode", "Stops", "Renamed", "Unnamed"], rows)

    out += ["## Warnings", ""]
    out += [f"- {w}" for w in report.warnings] or ["None."]
    out += [""]

    out += ["## Steps per source", ""]
    for label, funnel in report.funnels.items():
        out += [f"### {label}", ""]
        out += table(["Step", "Removed", "Remaining"], [list(row) for row in funnel])

    out += ["## Merged stops", "",
            "The span is the largest distance between two members of a group.", ""]
    out += table(
        ["Source", "Kept name", "Kept ID", "Merged in (name, ID)", "Span (m)"],
        [[label, kept.source_name or "(unnamed)", kept.stop_id,
          "; ".join(f"{o.source_name or '(unnamed)'} ({o.stop_id})" for o in others),
          f"{span:.0f}"]
         for label, kept, others, span in report.merges])

    out += ["## Excluded as inactive", "",
            "Removed before merging (`clean.exclude_when`).", ""]
    out += table(["Source", "Name", "ID", "Lon", "Lat", "Reason"],
                 [[label, s.source_name, s.stop_id, f"{s.lon:.6f}", f"{s.lat:.6f}", reason]
                  for label, s, reason in report.inactive])

    out += ["## Satellites merged into stations", "",
            "A satellite (for example a BRTS cabin) within the configured distance of a station "
            "is part of it. The station keeps its name and position.", ""]
    out += table(["Source", "Station", "Station ID", "Merged in (name, ID)", "Distance (m)"],
                 [[label, a.source_name, a.stop_id, f"{s.source_name} ({s.stop_id})", f"{d:.0f}"]
                  for label, a, s, d in report.satellites])
    out += ["## Standalone satellites", "",
            "No station near enough: kept as stops, with the flag shown.", ""]
    out += table(["Source", "Name", "ID", "Lon", "Lat", "Flags"],
                 [[label, s.source_name, s.stop_id, f"{s.lon:.6f}", f"{s.lat:.6f}", ", ".join(s.flags)]
                  for label, s in report.standalone])

    out += ["## Platform merges", ""]
    for label, stats in report.platform_stats.items():
        groups = [g for lab, g in report.platforms if lab == label]
        merged_away = sum(g["size"] - 1 for g in groups)
        out += [f"**{label}:** {stats['platforms']} platforms, {stats['platforms'] - merged_away} stops "
                f"after merging ({len(groups)} merged groups). {stats['separated_by_road']} nearby "
                "same-identity pairs were kept apart because a major road lies between them. "
                "Every group is in `platform_merges.csv`.", ""]
        by_identity = Counter("+".join(sorted(g["identity"])) for g in groups)
        by_side = Counter("+".join(sorted(g["side"])) for g in groups)
        by_size = Counter(g["size"] for g in groups)
        out += table(["Rule", "Value", "Groups"],
                     [["identity", k, v] for k, v in sorted(by_identity.items())]
                     + [["side", k, v] for k, v in sorted(by_side.items())]
                     + [["group size", k, v] for k, v in sorted(by_size.items())])

    for label, key, found in report.split:
        out += [f"## Stops sharing a `{key}` that stay separate ({label})", "",
                f"{len(found)} values of `{key}` still give more than one stop, because their "
                "platforms are farther apart than the merge distance. First 40, most stops first.", ""]
        out += table([key, "Stops", "Smallest distance (m)", "Names"],
                     [[value, len(group), f"{d:.0f}", "; ".join(s.source_name for s in group)]
                      for value, group, d in found[:40]])

    out += ["## Rows with the same name", ""]
    out += table(["Source", "Name", "Rows", "Span (m)"],
                 [[a, b, c, f"{d:.1f}"] for a, b, c, d in report.name_dupes])

    out += ["## Excluded by name filters", "",
            "Unnamed and out-of-bbox rows are counted above but not listed.", ""]
    out += table(["Source", "Name", "Source ID or row", "Reason"],
                 [list(row) for row in report.excluded])

    out += ["## Station rules", "", "For `exclude`, the result is the ID the stop would have had.", ""]
    out += table(["Source", "Rule", "Station", "Result", "Reason"],
                 [list(row) for row in report.rules])

    out += ["## Excluded stops", "",
            "Listed in `exclude_stops` in the config and removed last, so the steps per "
            "source above still include them.", ""]
    out += table(["Mode", "ID", "Name", "Lon", "Lat", "Reason"],
                 [[s.mode, s.stop_id, s.name or "(unnamed)", f"{s.lon:.7f}", f"{s.lat:.7f}",
                   reason] for s, reason in report.removed])

    out += ["## Flagged stations", ""]
    out += table(["ID", "Station", "OSM object", "Lon", "Lat", "Flag"],
                 [[s.stop_id, s.name, osm, f"{s.lon:.7f}", f"{s.lat:.7f}", flag]
                  for s, osm, flag in report.flags])

    out += ["## Duplicate coordinates", ""]
    out += table(
        ["Dropped", "Dropped ID", "Kept", "Kept ID"],
        [[d.name or "(unnamed)", d.stop_id, k.name or "(unnamed)", k.stop_id]
         for d, k in report.coord_dupes])

    out += ["## Name overrides applied", ""]
    out += table(["Mode", "Source name", "New name", "ID"],
                 [[s.mode, s.source_name, s.name, s.stop_id] for s in renamed])

    with_english = sum(bool(s.props.get("name:en")) for s in unnamed)
    out += ["## Unnamed stops", "",
            f"{len(unnamed)} stops have no name. {with_english} of them have a `name:en` tag. "
            "The import leaves `stop_name` empty; naming is a later step.", ""]
    out += table(["Mode", "ID", "Lon", "Lat", "name:en"],
                 [[s.mode, s.stop_id, f"{s.lon:.6f}", f"{s.lat:.6f}",
                   s.props.get("name:en") or ""] for s in unnamed])
    return "\n".join(out)


def platform_merges_csv(report) -> str:
    rows = [["source", "group_size", "kept_id", "kept_name", "lon", "lat", "merged_ids",
             "span_m", "identity", "side"]]
    for label, g in report.platforms:
        k = g["kept"]
        rows.append([label, g["size"], k.stop_id, k.source_name, f"{k.lon:.7f}", f"{k.lat:.7f}",
                     ";".join(k.merged_ids), f"{g['span_m']:.1f}", "+".join(sorted(g["identity"])),
                     "+".join(sorted(g["side"]))])
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Import a city's transit stops.")
    parser.add_argument("--city", required=True, help="city id, for example: chennai")
    parser.add_argument("--root", default=REPO_ROOT, help="repository root (default: this repo)")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.city, args.root, require_raster=False)
        stops, report = import_stations(config)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 1
    except ImportFailure as exc:
        print(f"IMPORT ERROR: {exc}\nNothing was written.", file=sys.stderr)
        return 1

    folder = config.root / "outputs" / config.city_id
    folder.mkdir(parents=True, exist_ok=True)
    stations_path = folder / "stations_input.geojson"
    report_path = folder / "import_report.md"
    write_atomic(stations_path, to_geojson(stops))
    write_atomic(report_path, build_report(config, stops, report))
    if report.platforms:
        write_atomic(folder / "platform_merges.csv", platform_merges_csv(report))

    counts = Counter(s.mode for s in stops)
    print(f"Imported {len(stops)} stops for {config.data['city']['name']}")
    for mode in config.modes:
        print(f"  {mode['id']:<14} {counts[mode['id']]:>5}")
    print(f"  merged groups     {len(report.merges)}")
    print(f"  coordinate dupes  {len(report.coord_dupes)}")
    print(f"  renamed           {sum(s.renamed for s in stops)}")
    print(f"  unnamed           {sum(not s.name for s in stops)}")
    print(f"  flagged           {len(report.flags)}")
    print(f"  excluded by ID    {len(report.removed)}")
    print(f"  warnings          {len(report.warnings)}")
    for warning in report.warnings:
        print(f"    - {warning}")
    print(f"Wrote {stations_path.relative_to(config.root)}")
    print(f"Wrote {report_path.relative_to(config.root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
