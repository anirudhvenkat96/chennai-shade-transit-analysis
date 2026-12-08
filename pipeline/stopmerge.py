"""Merging of stops inside one source, driven by `clean` settings in a city config.

merge_satellites  a small boarding point (a BRTS cabin) within a distance of a
                  full station is part of that station: it is merged into the
                  station, which keeps its name and position. A satellite with
                  no station that near stays as a stop, with a flag.

merge_platforms   platforms of one stop that is listed several times. Two
                  platforms merge only if all three hold:
                    a. same identity: the same normalised name, or the same value
                       in one of `identity_fields` (for example a station code);
                    b. at most `max_distance_m` apart;
                    c. the same side of the road: the same value of
                       `direction_field` if the source has one, else no major road
                       between them (the straight line between the two points
                       crosses no way in the `barrier_roads` file).
                  Chains merge too. The merged stop sits at the platform nearest
                  the group's centre and takes the lowest stop ID of the group, so
                  its ID does not depend on which platform is nearest the centre.

Both work on any objects with lon, lat, source_name, props, stop_id, merged_ids
and flags. Distances are in the city's UTM zone.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString, shape
from shapely.ops import transform as shapely_transform


class MergeError(Exception):
    """The merge cannot be done with the given settings or files."""


def normalise_name(name: str) -> str:
    """Case, accents, punctuation and spacing do not matter."""
    text = unicodedata.normalize("NFKC", name or "").casefold()
    text = re.sub(r"[.'’`]", "", text)       # "S.G." and "SG" are one name
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def _utm(stops, utm_epsg):
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    x, y = to_utm.transform([s.lon for s in stops], [s.lat for s in stops])
    return np.column_stack([x, y])


def merge_satellites(stops, settings: dict, utm_epsg: int, id_key):
    """Return (kept stops, merged: [(anchor, satellite, distance)], standalone satellites)."""
    field_name = settings["field"]
    anchors = [s for s in stops if s.props.get(field_name) == settings["anchor"]]
    satellites = [s for s in stops if s.props.get(field_name) == settings["satellite"]]
    if not anchors or not satellites:
        return list(stops), [], list(satellites)
    tree = cKDTree(_utm(anchors, utm_epsg))
    distance, nearest = tree.query(_utm(satellites, utm_epsg))
    merged, standalone, gone = [], [], set()
    for satellite, d, i in zip(satellites, distance, nearest):
        if d <= settings["within_m"]:
            anchors[i].merged_ids.append(satellite.stop_id)
            merged.append((anchors[i], satellite, float(d)))
            gone.add(id(satellite))
        else:
            satellite.flags.append(settings["flag"])
            standalone.append(satellite)
    for anchor in anchors:
        anchor.merged_ids.sort(key=id_key)
    return [s for s in stops if id(s) not in gone], merged, standalone


def load_roads(path: Path, utm_epsg: int):
    """Read road LineStrings into the UTM zone. Returns a shapely STRtree."""
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        lines = [shapely_transform(to_utm.transform, shape(f["geometry"])) for f in data["features"]]
    except (OSError, ValueError, KeyError) as exc:
        raise MergeError(f"cannot read the roads file {path}: {exc}") from exc
    if not lines:
        raise MergeError(f"the roads file {path} has no roads")
    return shapely.STRtree(lines)


def merge_platforms(stops, settings: dict, utm_epsg: int, roads, id_key):
    """Return (kept stops, groups). Each group is a dict with the kept stop, the
    stops merged into it, the span in metres, the identity rules that joined it
    ("name", "code") and the side rule ("direction", "no major road between")."""
    if len(stops) < 2:
        return list(stops), [], 0
    direction_field = settings.get("direction_field")
    if not direction_field and roads is None:
        raise MergeError("merge_platforms needs a direction_field or a barrier_roads file")
    fields = settings.get("identity_fields", [])
    stops = sorted(stops, key=lambda s: id_key(s.stop_id))
    xy = _utm(stops, utm_epsg)
    names = [normalise_name(s.source_name) for s in stops]

    parent = list(range(len(stops)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    joined = []                                   # (i, j, identity set, side rule)
    separated_by_road = 0
    for i, j in sorted(cKDTree(xy).query_pairs(r=settings["max_distance_m"])):
        identity = set()
        if names[i] and names[i] == names[j]:
            identity.add("name")
        for key in fields:
            a, b = stops[i].props.get(key), stops[j].props.get(key)
            if a not in (None, "") and a == b:
                identity.add("code")
        if not identity:
            continue
        side = None
        a, b = (stops[i].props.get(direction_field), stops[j].props.get(direction_field)) \
            if direction_field else (None, None)
        if a not in (None, "") and b not in (None, ""):
            side = "direction" if a == b else None
        elif roads is not None:
            crossing = roads.query(LineString([xy[i], xy[j]]), predicate="intersects")
            side = "no major road between" if len(crossing) == 0 else None
        if side is None:
            separated_by_road += 1
            continue
        joined.append((i, j, identity, side))
        parent[find(i)] = find(j)

    groups = defaultdict(list)
    for i in range(len(stops)):
        groups[find(i)].append(i)
    edges = defaultdict(list)
    for i, j, identity, side in joined:
        edges[find(i)].append((identity, side))

    kept, merged_groups = [], []
    for root, members in groups.items():
        if len(members) == 1:
            kept.append(stops[members[0]])
            continue
        centre = xy[members].mean(axis=0)
        best = min(members, key=lambda i: (float(((xy[i] - centre) ** 2).sum()), id_key(stops[i].stop_id)))
        winner = stops[best]
        new_id = min((stops[i].stop_id for i in members), key=id_key)
        others = [stops[i] for i in members if i != best]
        winner.merged_ids = sorted({s.stop_id for s in [*others, winner]} - {new_id}, key=id_key)
        winner.stop_id = new_id
        span = max(float(np.linalg.norm(xy[a] - xy[b])) for a, b in combinations(members, 2))
        merged_groups.append({
            "kept": winner, "others": others, "span_m": span,
            "identity": set().union(*(e[0] for e in edges[root])),
            "side": {e[1] for e in edges[root]},
            "size": len(members)})
        kept.append(winner)
    return kept, merged_groups, separated_by_road
