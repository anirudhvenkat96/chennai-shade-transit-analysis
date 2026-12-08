"""Load and validate a city's configuration.

Reads cities/{city}.yaml and the names CSV that it points to. Any missing,
unknown or invalid value raises ConfigError. All problems found are reported
together.

Check a city from the repository root:

    python -m pipeline.config chennai
"""

from __future__ import annotations

import argparse
import csv
import datetime
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from pipeline.translit import SCHEMES

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1
# A row names stops by mode and source name, or one stop by its ID.
NAMES_COLUMNS = ["mode", "source_name", "stop_id", "name", "note"]
STATION_INFO_COLUMNS = ["stop_id", "official_name", "lines"]    # lines: "Blue;Green"

_ID = re.compile(r"[a-z][a-z0-9_]*")
_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
_EPSG = re.compile(r"EPSG:\d+")
_OSM_ID = re.compile(r"(node|way|relation)/\d+")
_STOP_ID = re.compile(r"[A-Za-z0-9_-]+")


class ConfigError(Exception):
    """The city configuration cannot be used."""


@dataclass(frozen=True)
class NameOverride:
    mode: str
    source_name: str        # empty if the row is for one stop_id
    name: str
    note: str
    stop_id: str = ""


@dataclass(frozen=True)
class CityConfig:
    root: Path
    config_path: Path
    data: dict
    name_overrides: tuple[NameOverride, ...]

    @property
    def city_id(self) -> str:
        return self.data["city"]["id"]

    @property
    def modes(self) -> list[dict]:
        return self.data["transit_modes"]

    def path(self, relative: str) -> Path:
        """Turn a path from the config into an absolute path."""
        return self.root / relative


# ── Value tests ─────────────────────────────────────────────────────────────

def _is_text(v):
    return isinstance(v, str) and v.strip() != ""


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_positive(v):
    return _is_number(v) and v > 0


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_bool(v):
    return isinstance(v, bool)


def _is_text_list(v):
    return isinstance(v, list) and len(v) > 0 and all(_is_text(x) for x in v)


def _between(low, high):
    return lambda v: _is_number(v) and low <= v <= high


def _matches(pattern):
    return lambda v: isinstance(v, str) and pattern.fullmatch(v) is not None


def _one_of(*options):
    return lambda v: isinstance(v, str) and v in options


def _as_date(v):
    if type(v) is datetime.date:  # PyYAML converts unquoted dates
        return v
    if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        try:
            return datetime.date.fromisoformat(v)
        except ValueError:
            return None
    return None


class _Validator:
    def __init__(self, root: Path, require_raster: bool = True):
        self.root = root
        self.require_raster = require_raster
        self.errors: list[str] = []

    def fail(self, where: str, message: str) -> None:
        self.errors.append(f"{where}: {message}")

    def mapping(self, value, where, required=(), optional=()) -> dict:
        """Check a mapping's keys. Returns {} if the value is not a mapping."""
        if not isinstance(value, dict):
            self.fail(where, f"must be a mapping, got {value!r}")
            return {}
        for key in required:
            if key not in value:
                self.fail(where, f"missing required field '{key}'")
        for key in value:
            if key not in required and key not in optional:
                self.fail(where, f"unknown field '{key}'")
        return value

    def section(self, parent: dict, key, where, required=(), optional=()) -> dict:
        if key not in parent:
            return {}  # already reported as missing by the parent
        return self.mapping(parent[key], where, required, optional)

    def field(self, parent: dict, key, where, test, expected) -> bool:
        if key not in parent:
            return False
        if not test(parent[key]):
            self.fail(f"{where}.{key}", f"must be {expected}, got {parent[key]!r}")
            return False
        return True

    def items(self, parent: dict, key, where) -> list:
        if key not in parent:
            return []
        if not isinstance(parent[key], list):
            self.fail(f"{where}.{key}", f"must be a list, got {parent[key]!r}")
            return []
        return parent[key]

    def file(self, parent: dict, key, where) -> Path | None:
        if not self.field(parent, key, where, _is_text, "a file path"):
            return None
        relative = Path(parent[key])
        full = (self.root / relative).resolve()
        if relative.is_absolute() or not full.is_relative_to(self.root.resolve()):
            self.fail(f"{where}.{key}", f"must be a relative path inside the repository, got '{relative}'")
            return None
        if not full.is_file():
            self.fail(f"{where}.{key}", f"file not found: {full}")
            return None
        return full


# ── Sections ────────────────────────────────────────────────────────────────

def _check_bbox(v: _Validator, geo: dict) -> list | None:
    if "bbox" not in geo:
        return None
    box = geo["bbox"]
    if not (isinstance(box, list) and len(box) == 4 and all(_is_number(x) for x in box)):
        v.fail("geo.bbox", f"must be [west, south, east, north], got {box!r}")
        return None
    west, south, east, north = box
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        v.fail("geo.bbox", f"needs west < east and south < north in degrees, got {box!r}")
        return None
    return box


def _check_geo(v, geo):
    box = _check_bbox(v, geo)
    if not v.field(geo, "utm_epsg", "geo", _is_int, "an integer EPSG code") or box is None:
        return box
    west, south, east, north = box
    base = 32600 if (south + north) / 2 >= 0 else 32700
    first = min(int((west + 180) // 6) + 1, 60)
    last = min(int((east + 180) // 6) + 1, 60)
    valid = [base + zone for zone in range(first, last + 1)]
    if geo["utm_epsg"] not in valid:
        v.fail("geo.utm_epsg", f"{geo['utm_epsg']} does not fit the bbox; expected one of {valid}")
    return box


def _check_ndvi(v, ndvi):
    if v.require_raster:
        v.file(ndvi, "path", "ndvi")
    else:                       # the stop import never reads the raster
        v.field(ndvi, "path", "ndvi", _is_text, "a file path")
    v.field(ndvi, "threshold", "ndvi", _between(-1, 1), "a number from -1 to 1")
    v.field(ndvi, "nodata", "ndvi", lambda x: x is None or _is_number(x), "a number or null")

    season = v.section(ndvi, "dry_season", "ndvi.dry_season", required=("start", "end"))
    dates = {}
    for key in ("start", "end"):
        if key in season:
            dates[key] = _as_date(season[key])
            if dates[key] is None:
                v.fail(f"ndvi.dry_season.{key}", f"must be a YYYY-MM-DD date, got {season[key]!r}")
            else:
                season[key] = dates[key].isoformat()
    if dates.get("start") and dates.get("end") and dates["start"] >= dates["end"]:
        v.fail("ndvi.dry_season", "start must be before end")

    where = "ndvi.gee"
    gee = v.section(ndvi, "gee", where, required=(
        "collection", "max_cloud_pct", "composite", "ndvi_bands", "scale_m", "crs", "file_format"))
    v.field(gee, "collection", where, _is_text, "a collection ID")
    v.field(gee, "max_cloud_pct", where, _between(0, 100), "a number from 0 to 100")
    v.field(gee, "composite", where, _one_of("median"), "'median'")
    v.field(gee, "ndvi_bands", where, lambda x: _is_text_list(x) and len(x) == 2, "two band names")
    v.field(gee, "scale_m", where, _is_positive, "a positive number")
    v.field(gee, "crs", where, _matches(_EPSG), "like 'EPSG:4326'")
    v.field(gee, "file_format", where, _one_of("GeoTIFF"), "'GeoTIFF'")


SNAP_KEYS = ("max_m", "flag_distance_m", "ambiguous_extra_m", "ambiguous_walk_m",
             "ambiguous_min_snap_m", "min_piece_m")


def _check_snap(v, walk) -> None:
    """Check walk.snap, which the network method needs."""
    if walk.get("method") == "network" and "snap" not in walk:
        v.fail("walk", "method 'network' needs a 'snap' section")
    snap = v.section(walk, "snap", "walk.snap", required=SNAP_KEYS)
    for key in SNAP_KEYS:
        v.field(snap, key, "walk.snap", _is_positive, "a positive number")


LIMITED_KEYS = ("min_length_m", "min_scored_segments")


def _check_limited_walk(v, walk) -> None:
    """Check walk.limited_walk, which the network method needs."""
    if walk.get("method") == "network" and "limited_walk" not in walk:
        v.fail("walk", "method 'network' needs a 'limited_walk' section")
    rules = v.section(walk, "limited_walk", "walk.limited_walk", required=LIMITED_KEYS)
    for key in LIMITED_KEYS:
        v.field(rules, key, "walk.limited_walk", _is_positive, "a positive number")


SAMPLING_KEYS = ("band_m", "min_offset_m", "step_m", "lane_width_m", "fallback_width_m")


def _check_sampling(v, walk) -> None:
    """Check walk.sampling: how NDVI is read along a street (optional)."""
    if "sampling" not in walk:
        return
    section = v.section(walk, "sampling", "walk.sampling", required=("method",),
                        optional=SAMPLING_KEYS + ("combine", "oneway_factor", "across_points",
                                                  "default_width_m"))
    v.field(section, "method", "walk.sampling", _one_of("centre", "edge"), "'centre' or 'edge'")
    for key in SAMPLING_KEYS:
        if key in section:
            v.field(section, key, "walk.sampling", _is_positive, "a positive number")
    if "combine" in section:
        v.field(section, "combine", "walk.sampling", _one_of("mean", "max"), "'mean' or 'max'")
    if "oneway_factor" in section:
        v.field(section, "oneway_factor", "walk.sampling", _between(0.1, 1), "a number from 0.1 to 1")
    if "across_points" in section:
        v.field(section, "across_points", "walk.sampling",
                lambda x: isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 20,
                "a whole number from 1 to 20")
    widths = section.get("default_width_m")
    if widths is not None and not (isinstance(widths, dict) and all(
            isinstance(k, str) and _is_positive(x) for k, x in widths.items())):
        v.fail("walk.sampling.default_width_m", "must map highway types to positive widths in metres")
    if section.get("method") == "edge" and walk.get("method") != "network":
        v.fail("walk.sampling", "method 'edge' needs walk.method 'network'")


def _check_snap_overrides(v, data: dict) -> None:
    """Check snap_overrides: stops whose start street is chosen by hand."""
    seen: set[str] = set()
    for index, raw in enumerate(v.items(data, "snap_overrides", "config")):
        where = f"snap_overrides[{index}]"
        rule = v.mapping(raw, where, required=("stop_id", "way_id", "reason"))
        v.field(rule, "reason", where, _is_text, "text")
        v.field(rule, "way_id", where, lambda x: _is_int(x) and x > 0, "an OSM way ID")
        if v.field(rule, "stop_id", where, _matches(_STOP_ID), "a stop_id like 'bus-n123'"):
            if rule["stop_id"] in seen:
                v.fail(where, f"'{rule['stop_id']}' is listed twice")
            seen.add(rule["stop_id"])


def _check_walk_and_network(v, walk, network):
    v.field(walk, "distance_m", "walk", _is_positive, "a positive number")
    v.field(walk, "method", "walk", _one_of("bbox", "network"), "'bbox' or 'network'")
    v.field(walk, "score_weighting", "walk", _one_of("segment", "length"), "'segment' or 'length'")
    v.field(walk, "undirected", "walk", _is_bool, "true or false")
    v.field(walk, "trim_at_limit", "walk", _is_bool, "true or false")
    v.field(walk, "missing_segment", "walk", _one_of("zero", "exclude"), "'zero' or 'exclude'")
    v.field(walk, "network_type", "walk", _one_of("walk"), "'walk'")
    v.field(walk, "segment_buffer_m", "walk", _is_positive, "a positive number")
    _check_snap(v, walk)
    _check_limited_walk(v, walk)
    _check_sampling(v, walk)

    v.field(network, "provider", "network", _one_of("osmnx"), "'osmnx'")
    # The extract is downloaded by hand, so the file need not exist yet.
    pbf = v.section(network, "pbf", "network.pbf", required=("url", "path"))
    v.field(pbf, "url", "network.pbf",
            lambda x: _is_text(x) and x.startswith("https://") and x.endswith(".osm.pbf"),
            "an https link to an .osm.pbf file")
    v.field(pbf, "path", "network.pbf",
            lambda x: _is_text(x) and x.endswith(".osm.pbf") and not Path(x).is_absolute()
            and ".." not in Path(x).parts,
            "a relative .osm.pbf path inside the repository")
    if v.field(network, "download_pad_m", "network", _is_positive, "a positive number"):
        distance = walk.get("distance_m")
        if _is_positive(distance) and network["download_pad_m"] < distance:
            v.fail("network.download_pad_m", f"must be at least walk.distance_m ({distance})")


def _check_merges(v, clean: dict, where: str) -> None:
    """merge_platforms and merge_satellites (pipeline/stopmerge.py)."""
    if "merge_platforms" in clean:
        at = f"{where}.merge_platforms"
        rule = v.section(clean, "merge_platforms", at, required=("max_distance_m",),
                         optional=("identity_fields", "identity_name", "direction_field",
                                   "barrier_roads", "ignore_side", "position"))
        v.field(rule, "identity_name", at, _is_bool, "true or false")
        v.field(rule, "ignore_side", at, _is_bool, "true or false")
        v.field(rule, "position", at, _one_of("nearest_centre", "centroid"),
                "'nearest_centre' or 'centroid'")
        if not rule.get("identity_fields") and rule.get("identity_name") is False:
            v.fail(at, "needs identity_fields when identity_name is false")
        v.field(rule, "max_distance_m", at, _is_positive, "a positive number")
        v.field(rule, "identity_fields", at, _is_text_list, "a list of field names")
        v.field(rule, "direction_field", at, lambda x: x is None or _is_text(x), "a field name or null")
        roads = v.section(rule, "barrier_roads", f"{at}.barrier_roads", required=("path",))
        if roads:
            v.file(roads, "path", f"{at}.barrier_roads")
        if rule and not rule.get("ignore_side") and not rule.get("direction_field") and not roads:
            v.fail(at, "needs ignore_side, a direction_field or barrier_roads")
    if "exclude_when" in clean:
        at = f"{where}.exclude_when"
        rule = v.section(clean, "exclude_when", at, required=("field", "at_most", "reason"))
        v.field(rule, "field", at, _is_text, "a field name")
        v.field(rule, "reason", at, _is_text, "text")
        v.field(rule, "at_most", at, _is_number, "a number")
    if "merge_satellites" in clean:
        at = f"{where}.merge_satellites"
        rule = v.section(clean, "merge_satellites", at,
                         required=("field", "satellite", "anchor", "within_m", "flag"))
        for key in ("field", "satellite", "anchor", "flag"):
            v.field(rule, key, at, _is_text, "text")
        v.field(rule, "within_m", at, _is_positive, "a positive number")


def _check_clean(v, owner: dict, where: str):
    where = f"{where}.clean"
    clean = v.section(owner, "clean", where, optional=(
        "clip_to_bbox", "drop_unnamed", "dedupe_by", "exclude_contains", "exclude_suffixes",
        "merge_within_m", "prefer_latin_name", "expected_count", "keep",
        "merge_platforms", "merge_satellites", "exclude_when"))
    _check_merges(v, clean, where)
    kept: set = set()
    for index, raw in enumerate(v.items(clean, "keep", where)):
        rule_where = f"{where}.keep[{index}]"
        rule = v.mapping(raw, rule_where, required=("source_id", "reason"))
        v.field(rule, "reason", rule_where, _is_text, "text")
        if v.field(rule, "source_id", rule_where, _is_text, "an ID from the source file"):
            if rule["source_id"] in kept:
                v.fail(rule_where, f"'{rule['source_id']}' is listed twice")
            kept.add(rule["source_id"])
    for key in ("clip_to_bbox", "drop_unnamed", "prefer_latin_name"):
        v.field(clean, key, where, _is_bool, "true or false")
    for key in ("exclude_contains", "exclude_suffixes"):
        v.field(clean, key, where, _is_text_list, "a list of text values")
    v.field(clean, "dedupe_by", where, _one_of("name"), "'name'")
    v.field(clean, "merge_within_m", where, _is_positive, "a positive number")
    v.field(clean, "expected_count", where,
            lambda x: isinstance(x, list) and len(x) == 2 and all(_is_int(n) for n in x)
            and 0 <= x[0] <= x[1],
            "[minimum, maximum]")


def _check_file_source(v, source: dict, where: str):
    v.field(source, "type", where, _one_of("file"), "'file'")
    v.file(source, "path", where)
    v.field(source, "name_fields", where, _is_text_list, "a list of field names")
    v.field(source, "id_field", where, lambda x: x is None or _is_text(x), "a field name or null")


def _check_added(v, raw, where: str, extra: tuple, added: set, bbox: list | None) -> dict:
    """Check one entry of an `add` list. `extra` holds further required keys."""
    rule = v.mapping(raw, where, required=("name", "lon", "lat", "osm_id", "reason", *extra),
                     optional=("flag",))
    v.field(rule, "reason", where, _is_text, "text")
    v.field(rule, "flag", where, _is_text, "text")
    if v.field(rule, "name", where, _is_text, "a station name"):
        if rule["name"] in added:
            v.fail(where, f"'{rule['name']}' is added twice")
        added.add(rule["name"])
    if v.field(rule, "osm_id", where, _matches(_OSM_ID), "like 'node/123'"):
        if not rule["osm_id"].startswith("node/") and "flag" not in rule:
            v.fail(where, "is not taken from a node, so it needs a 'flag' saying so")
    lon_ok = v.field(rule, "lon", where, _is_number, "a longitude")
    lat_ok = v.field(rule, "lat", where, _is_number, "a latitude")
    if lon_ok and lat_ok and bbox:
        if not (bbox[0] <= rule["lon"] <= bbox[2] and bbox[1] <= rule["lat"] <= bbox[3]):
            v.fail(where, "lon/lat is outside geo.bbox")
    return rule


def _check_modes(v, data: dict, sources: dict, bbox: list | None) -> tuple[set, dict]:
    """Check transit_modes. Returns the mode IDs and which modes use each source."""
    mode_ids: set[str] = set()
    users: dict[str, set] = {name: set() for name in sources}
    claimed: dict[tuple, str] = {}
    modes = v.items(data, "transit_modes", "config")
    if "transit_modes" in data and not modes:
        v.fail("transit_modes", "needs at least one mode")

    for index, raw in enumerate(modes):
        where = f"transit_modes[{index}]"
        mode = v.mapping(raw, where, required=("id", "label", "color", "source"),
                         optional=("clean", "station_info"))
        if "station_info" in mode:
            _check_station_info(v, mode, where)
        mode_id = None
        if v.field(mode, "id", where, _matches(_ID), "lowercase letters, digits and underscores"):
            mode_id = mode["id"]
            where = f"transit_modes.{mode_id}"
            if mode_id in mode_ids:
                v.fail(where, "duplicate mode id")
            mode_ids.add(mode_id)
        v.field(mode, "label", where, _is_text, "text")
        v.field(mode, "color", where, _matches(_COLOR), "like '#1a6fd4'")
        if "source" not in mode:
            continue

        source_where = f"{where}.source"
        source = mode["source"]
        if isinstance(source, dict) and "ref" in source:
            v.mapping(source, source_where, required=("ref", "where"))
            if "clean" in mode:
                v.fail(f"{where}.clean", "set 'clean' on the shared source, not on a mode that uses it")
            ref = source["ref"]
            if not isinstance(ref, str) or ref not in sources:
                v.fail(f"{source_where}.ref", f"no source named {ref!r} under 'sources'")
                ref = None
            elif mode_id:
                users[ref].add(mode_id)
            rule_where = f"{source_where}.where"
            rule = v.section(source, "where", rule_where, required=("field", "equals_any"))
            field_ok = v.field(rule, "field", rule_where, _is_text, "a field name")
            values_ok = v.field(rule, "equals_any", rule_where, _is_text_list, "a list of values")
            if ref and field_ok and values_ok:
                for value in rule["equals_any"]:
                    key = (ref, rule["field"], value)
                    if key in claimed:
                        v.fail(rule_where, f"'{value}' is already matched by {claimed[key]}")
                    claimed[key] = where
        elif isinstance(source, dict) and source.get("type") == "osm":
            v.mapping(source, source_where, required=("type", "tags"))
            v.field(source, "tags", source_where,
                    lambda x: isinstance(x, dict) and len(x) > 0, "a non-empty mapping of OSM tags")
            _check_clean(v, mode, where)
        else:
            checked = v.mapping(source, source_where,
                                required=("type", "path", "name_fields", "id_field"),
                                optional=("add",))
            _check_file_source(v, checked, source_where)
            added: set[str] = set()
            for number, entry in enumerate(v.items(checked, "add", source_where)):
                _check_added(v, entry, f"{source_where}.add[{number}]", (), added, bbox)
            _check_clean(v, mode, where)
    return mode_ids, users


def _check_station_rules(v, name: str, source: dict, allowed: set, bbox: list | None):
    """Check the exclude, assign and add lists of a shared source."""
    required = {
        "exclude": ("source_name", "reason"),
        "assign": ("source_name", "mode", "reason"),
        "add": ("mode",),                 # beyond the keys every added station has
    }
    decided: dict[str, str] = {}
    added: set[str] = set()
    for kind, keys in required.items():
        for index, raw in enumerate(v.items(source, kind, f"sources.{name}")):
            where = f"sources.{name}.{kind}[{index}]"
            if kind == "add":
                rule = _check_added(v, raw, where, keys, added, bbox)
            else:
                rule = v.mapping(raw, where, required=keys)
                v.field(rule, "reason", where, _is_text, "text")
            if "mode" in keys and v.field(rule, "mode", where, _is_text, "a mode id"):
                if rule["mode"] not in allowed:
                    v.fail(f"{where}.mode",
                           f"'{rule['mode']}' is not a mode that uses this source ({sorted(allowed)})")
            if kind != "add" and v.field(rule, "source_name", where, _is_text, "a station name"):
                station = rule["source_name"]
                if station in decided:
                    v.fail(where, f"'{station}' already has a rule in '{decided[station]}'")
                decided[station] = kind


def _check_excluded_stops(v, data: dict) -> None:
    """Check exclude_stops. The import checks that every ID matches a stop."""
    seen: set[str] = set()
    for index, raw in enumerate(v.items(data, "exclude_stops", "config")):
        where = f"exclude_stops[{index}]"
        rule = v.mapping(raw, where, required=("stop_id", "reason"))
        v.field(rule, "reason", where, _is_text, "text")
        if v.field(rule, "stop_id", where, _matches(_STOP_ID), "a stop_id like 'bus-n123'"):
            if rule["stop_id"] in seen:
                v.fail(where, f"'{rule['stop_id']}' is listed twice")
            seen.add(rule["stop_id"])


def _is_code_range(value) -> bool:
    return (isinstance(value, list) and len(value) == 2 and all(_is_int(x) for x in value)
            and 0 <= value[0] < value[1] <= 0x10FFFF)


def _is_csv_path(value) -> bool:
    return (_is_text(value) and value.endswith(".csv") and not Path(value).is_absolute()
            and ".." not in Path(value).parts)


def _check_local_script(v, naming: dict) -> None:
    """null, or the script of names that need an English form."""
    if naming.get("local_script") is None:
        return
    where = "naming.local_script"
    script = v.section(naming, "local_script", where, required=("id", "unicode_range"))
    v.field(script, "id", where, lambda x: x in SCHEMES,
            f"a script with a transliterator ({', '.join(sorted(SCHEMES))})")
    v.field(script, "unicode_range", where, _is_code_range, "[first, last] code points")


def _check_naming(v, naming: dict) -> Path | None:
    _check_local_script(v, naming)
    v.field(naming, "generic_names", "naming", _is_text_list, "a list of text values")
    v.field(naming, "generic_format", "naming",
            lambda x: _is_text(x) and x.count("{name}") == 1 and x.count("{locality}") == 1
            and x.count("{") == 2 and x.count("}") == 2,
            "text with one {name} and one {locality}")
    title = v.section(naming, "title_case", "naming.title_case",
                      required=("acronyms", "lowercase_words"))
    for key in ("acronyms", "lowercase_words"):
        v.field(title, key, "naming.title_case", _is_text_list, "a list of text values")
    v.field(naming, "max_name_length", "naming", lambda x: _is_int(x) and x > 0,
            "a positive whole number")
    # The review notes and the lookup cache may not exist yet.
    v.field(naming, "review_notes", "naming", _is_csv_path,
            "a relative .csv path inside the repository")
    names_path = v.file(naming, "overrides", "naming")

    where = "naming.reverse_geocode"
    geocode = v.section(naming, "reverse_geocode", where,
                        required=("enabled", "zooms", "cache", "name_format",
                                  "admin_area_patterns", "reject_patterns"))
    v.field(geocode, "cache", where, _is_csv_path, "a relative .csv path inside the repository")
    v.field(geocode, "name_format", where,
            lambda x: _is_text(x) and x.count("{name}") == 1
            and x.count("{") == 1 and x.count("}") == 1, "text with one {name}")
    v.field(geocode, "enabled", where, _is_bool, "true or false")
    v.field(geocode, "zooms", where,
            lambda x: isinstance(x, list) and len(x) > 0
            and all(_is_int(z) and 0 <= z <= 18 for z in x),
            "a list of zoom levels from 0 to 18")
    for key, groups in (("admin_area_patterns", 1), ("reject_patterns", 0)):
        for pattern in v.items(geocode, key, where):
            try:
                compiled = re.compile(pattern)
            except (re.error, TypeError) as exc:
                v.fail(f"{where}.{key}", f"invalid regular expression {pattern!r}: {exc}")
                continue
            if compiled.groups < groups:
                v.fail(f"{where}.{key}", f"{pattern!r} needs a group around the place name")
    return names_path


def _check_map(v, view: dict, bbox: list | None):
    v.field(view, "title", "map", _is_text, "text")
    v.field(view, "imagery_name", "map", _is_text, "text")
    v.field(view, "ranked_stops", "map", lambda x: _is_int(x) and x > 0,
            "a positive whole number")
    v.field(view, "coordinate_decimals", "map", lambda x: _is_int(x) and 4 <= x <= 7,
            "a whole number from 4 to 7")
    v.field(view, "subtitle", "map", _is_text, "text")
    v.field(view, "zoom", "map", _between(0, 22), "a number from 0 to 22")
    v.field(view, "network_min_zoom", "map", _between(0, 22), "a number from 0 to 22")
    if v.field(view, "center", "map",
               lambda x: isinstance(x, list) and len(x) == 2 and all(_is_number(n) for n in x),
               "[lon, lat]") and bbox:
        lon, lat = view["center"]
        if not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
            v.fail("map.center", "is outside geo.bbox (is it [lon, lat]?)")


def _validate(v: _Validator, data: dict, city: str) -> tuple[Path | None, set]:
    top = v.mapping(data, "config", required=(
        "schema_version", "city", "geo", "ndvi", "walk", "network",
        "transit_modes", "naming", "dedupe", "map"),
        optional=("sources", "exclude_stops", "snap_overrides"))
    _check_excluded_stops(v, top)
    _check_snap_overrides(v, top)
    v.field(top, "schema_version", "config",
            lambda x: _is_int(x) and x == SCHEMA_VERSION, str(SCHEMA_VERSION))

    info = v.section(top, "city", "city", required=("id", "name", "country"))
    if v.field(info, "id", "city", _matches(_ID), "lowercase letters, digits and underscores"):
        if info["id"] != city:
            v.fail("city.id", f"is '{info['id']}' but the file is for '{city}'")
    v.field(info, "name", "city", _is_text, "text")
    v.field(info, "country", "city", _matches(re.compile(r"[A-Z]{2}")), "a two-letter country code")

    geo = v.section(top, "geo", "geo", required=("bbox", "utm_epsg"))
    bbox = _check_geo(v, geo)

    ndvi = v.section(top, "ndvi", "ndvi",
                     required=("path", "threshold", "nodata", "dry_season", "gee"))
    _check_ndvi(v, ndvi)

    walk = v.section(top, "walk", "walk", required=(
        "distance_m", "method", "score_weighting", "undirected", "trim_at_limit",
        "missing_segment", "network_type", "segment_buffer_m"), optional=("snap", "limited_walk", "sampling"))
    network = v.section(top, "network", "network", required=("provider", "download_pad_m"),
                        optional=("pbf",))
    _check_walk_and_network(v, walk, network)

    sources = top.get("sources", {})
    if not isinstance(sources, dict):
        v.fail("sources", "must be a mapping")
        sources = {}
    for name, raw in sources.items():
        where = f"sources.{name}"
        source = v.mapping(raw, where,
                           required=("type", "path", "name_fields", "id_field", "id_prefix"),
                           optional=("clean", "exclude", "assign", "add"))
        _check_file_source(v, source, where)
        v.field(source, "id_prefix", where, _matches(_ID), "lowercase letters, digits and underscores")
        _check_clean(v, source, where)

    mode_ids, users = _check_modes(v, top, sources, bbox)
    for name, source in sources.items():
        if not users[name]:
            v.fail(f"sources.{name}", "is not used by any transit mode")
        elif isinstance(source, dict):
            _check_station_rules(v, name, source, users[name], bbox)

    naming = v.section(top, "naming", "naming", required=(
        "local_script", "generic_names", "generic_format", "title_case", "max_name_length", "overrides",
        "review_notes", "reverse_geocode"))
    names_path = _check_naming(v, naming)

    dedupe = v.section(top, "dedupe", "dedupe", required=("coordinate_precision",))
    v.field(dedupe, "coordinate_precision", "dedupe",
            lambda x: _is_int(x) and 0 <= x <= 10, "an integer from 0 to 10")

    view = v.section(top, "map", "map",
                     required=("title", "subtitle", "center", "zoom", "network_min_zoom",
                               "imagery_name", "ranked_stops", "coordinate_decimals"))
    _check_map(v, view, bbox)
    return names_path, mode_ids


def _check_station_info(v: _Validator, mode: dict, where: str) -> None:
    """Check a station_info CSV. The import checks that its IDs match the stops."""
    path = v.file(mode, "station_info", where)
    if path is None:
        return
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle, strict=True))
    except (csv.Error, UnicodeDecodeError) as exc:
        v.fail(path.name, f"cannot be read as UTF-8 CSV: {exc}")
        return
    if not rows or rows[0] != STATION_INFO_COLUMNS:
        v.fail(path.name, f"first line must be '{','.join(STATION_INFO_COLUMNS)}'")
        return
    seen: set[str] = set()
    for number, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        at = f"{path.name} row {number}"
        if len(row) != len(STATION_INFO_COLUMNS):
            v.fail(at, f"has {len(row)} columns, expected {len(STATION_INFO_COLUMNS)}")
            continue
        stop_id, official, lines = (cell.strip() for cell in row)
        if not stop_id or not official or not all(x.strip() for x in lines.split(";")):
            v.fail(at, "stop_id, official_name and lines are required")
        if stop_id in seen:
            v.fail(at, f"second row for {stop_id}")
        seen.add(stop_id)


# ── Loading ─────────────────────────────────────────────────────────────────

def _read_yaml(path: Path):
    try:
        import yaml
    except ImportError as exc:
        raise ConfigError(
            "PyYAML is not installed in this Python environment. Install it with:\n"
            "  conda install -n chennai-shade -c conda-forge --freeze-installed pyyaml=6.0.3"
        ) from exc

    class UniqueKeyLoader(yaml.SafeLoader):
        """SafeLoader that rejects repeated keys instead of keeping the last one."""

    def construct_mapping(loader, node):
        seen = []
        for key_node, _ in node.value:
            key = loader.construct_object(key_node, deep=True)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark)
            seen.append(key)
        return loader.construct_mapping(node, deep=True)

    UniqueKeyLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)

    try:
        with open(path, encoding="utf-8-sig") as handle:
            return yaml.load(handle, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML:\n{exc}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path} is not UTF-8: {exc}") from exc


def _read_names(v: _Validator, path: Path, mode_ids: set) -> tuple[NameOverride, ...]:
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle, strict=True))
    except (csv.Error, UnicodeDecodeError) as exc:
        v.fail(path.name, f"cannot be read as UTF-8 CSV: {exc}")
        return ()
    if not rows or rows[0] != NAMES_COLUMNS:
        v.fail(path.name, f"first line must be '{','.join(NAMES_COLUMNS)}'")
        return ()

    overrides: list[NameOverride] = []
    seen: set[tuple] = set()
    for number, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        where = f"{path.name} row {number}"
        if len(row) != len(NAMES_COLUMNS):
            v.fail(where, f"has {len(row)} columns, expected {len(NAMES_COLUMNS)} "
                          "(quote values that contain commas)")
            continue
        mode, source_name, stop_id, name, note = (cell.strip() for cell in row)
        if mode not in mode_ids:
            v.fail(where, f"unknown mode '{mode}'")
        if bool(source_name) == bool(stop_id) or not name:
            v.fail(where, "needs a name, and either source_name or stop_id")
        if stop_id and not _STOP_ID.fullmatch(stop_id):
            v.fail(where, f"'{stop_id}' is not a stop_id")
        key = (mode, source_name, stop_id)
        if key in seen:
            v.fail(where, f"second entry for {mode} '{source_name or stop_id}'")
        seen.add(key)
        overrides.append(NameOverride(mode, source_name, name, note, stop_id))
    return tuple(overrides)


def load_config(city: str, root: Path | str = REPO_ROOT, require_raster: bool = True) -> CityConfig:
    """Load and validate cities/{city}.yaml and its names CSV.

    require_raster=False skips the check that the NDVI file exists, for stages
    that run before it is exported (the stop import)."""
    if not _ID.fullmatch(city):
        raise ConfigError(f"'{city}' is not a valid city id")
    root = Path(root).resolve()
    config_path = root / "cities" / f"{city}.yaml"
    if not config_path.is_file():
        raise ConfigError(f"No config for '{city}': {config_path} does not exist")

    data = _read_yaml(config_path)
    if not isinstance(data, dict):
        raise ConfigError(f"{config_path} is empty or is not a mapping")

    validator = _Validator(root, require_raster)
    names_path, mode_ids = _validate(validator, data, city)
    overrides = _read_names(validator, names_path, mode_ids) if names_path else ()

    if validator.errors:
        problems = "\n".join(f"  - {error}" for error in validator.errors)
        raise ConfigError(f"{len(validator.errors)} problem(s) in the config for '{city}':\n{problems}")
    return CityConfig(root, config_path, data, overrides)


def _summary(config: CityConfig) -> str:
    data = config.data
    walk = data["walk"]
    lines = [
        f"OK: {config.config_path.relative_to(config.root)}",
        f"  city      {data['city']['name']} ({config.city_id})",
        f"  bbox      {data['geo']['bbox']}  EPSG:{data['geo']['utm_epsg']}",
        f"  ndvi      {data['ndvi']['path']}  threshold {data['ndvi']['threshold']}",
        f"  dry season {data['ndvi']['dry_season']['start']} to {data['ndvi']['dry_season']['end']}",
        f"  walk      {walk['distance_m']} m, method={walk['method']}, "
        f"weighting={walk['score_weighting']}, undirected={walk['undirected']}, "
        f"missing={walk['missing_segment']}",
        f"  modes     {', '.join(mode['id'] for mode in config.modes)}",
    ]
    for name, source in data.get("sources", {}).items():
        counts = ", ".join(f"{len(source.get(k, []))} {k}" for k in ("exclude", "assign", "add"))
        lines.append(f"  rules     {name}: {counts}")
    lines.append(f"  names     {len(config.name_overrides)} overrides")
    lines.append(f"  excluded  {len(data.get('exclude_stops', []))} stops by ID")
    return "\n".join(lines)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m pipeline.config",
                                     description="Validate a city config.")
    parser.add_argument("city", help="city id, for example: chennai")
    parser.add_argument("--root", default=REPO_ROOT, help="repository root (default: this repo)")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.city, args.root)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 1
    print(_summary(config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
