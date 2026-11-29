"""The 600 m network walk of step 6. See docs/step6_design.md.

For one stop:

    1. Snap to the nearest point on a street that may be snapped to AND is part
       of the main connected network. This is done on the raw node-to-node
       segments, each of which belongs to one OSM way, because a simplified
       street can join a bridge to its ground approaches. A small isolated piece,
       such as unjoined station steps, is passed over.
    2. Cut a window from the saved city graph, large enough for the walk.
       Simplify it and make it undirected, as in 5b. No largest-piece step.
    3. Walk from the snapped point. No node is added, so no street is split.
    4. Keep the part of each street within the walk distance.

Streets that may not be snapped to (bridges, tunnels, other layers) can still be
walked along.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
import osmnx as ox
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, Point, mapping

from pipeline.network import NetworkError

WINDOW_MARGIN_M = 50
SAME_M = 0.01               # lengths and distances closer than this are equal
SHORT_STREET_M = 10         # streets with less than this reached are counted
REVIEW_RADIUS_M = 150       # unreached streets this near go into the review file
KEY_DECIMALS = 7            # OSM's own precision
_START = "start"


# ── Pure geometry ───────────────────────────────────────────────────────────

def degree_box(lon: float, lat: float, half_m: float) -> tuple:
    """(west, south, east, north) of a square with half-width half_m."""
    dlat = math.degrees(half_m / 6_371_009)
    dlon = dlat / math.cos(math.radians(abs(lat) + dlat))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def street_key(coords) -> str:
    """Identifies a whole street by its geometry, ignoring direction."""
    points = [(round(float(x), KEY_DECIMALS), round(float(y), KEY_DECIMALS)) for x, y in coords]
    text = repr(min(points, points[::-1]))
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def reached_intervals(length: float, du: float | None, dv: float | None, limit: float,
                      start: float | None = None) -> list[tuple]:
    """The parts of a street within `limit`, as (from, to) metres from its u end.

    du and dv are the walk distances to the two ends, or None if not reached.
    `start` is the walk's start, in metres from u, if it is on this street; the
    walk then also covers up to `limit` each way from it.
    """
    parts = []
    if du is not None and limit - du > 0:
        parts.append((0.0, min(length, limit - du)))
    if dv is not None and limit - dv > 0:
        parts.append((max(0.0, length - (limit - dv)), length))
    if start is not None:
        parts.append((max(0.0, start - limit), min(length, start + limit)))

    merged: list[list] = []
    for low, high in sorted(parts):
        if merged and low <= merged[-1][1] + SAME_M:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return [(low, high) for low, high in merged]


def is_whole(intervals: list, length: float) -> bool:
    return (len(intervals) == 1 and intervals[0][0] <= SAME_M
            and intervals[0][1] >= length - SAME_M)


def farthest_walk(intervals: list, length: float, du, dv, start=None) -> float:
    """The largest walk distance of any point in the intervals."""
    du_ = math.inf if du is None else du
    dv_ = math.inf if dv is None else dv

    def walk(x):
        ways = [du_ + x, dv_ + length - x]
        if start is not None:
            ways.append(abs(x - start))
        return min(ways)

    # The distance is a minimum of straight lines, so its peaks are where two cross.
    peaks = []
    if du is not None and dv is not None:
        peaks.append((dv + length - du) / 2)
    if start is not None:
        peaks.append(start)
        if du is not None:
            peaks.append((start - du) / 2)
        if dv is not None:
            peaks.append((start + dv + length) / 2)
    best = 0.0
    for low, high in intervals:
        for x in (low, high, *(p for p in peaks if low < p < high)):
            best = max(best, walk(x))
    return best


def cut_line(coords: np.ndarray, along: np.ndarray, low: float, high: float) -> np.ndarray:
    """The part of a line from `low` to `high` metres. `along` holds each
    vertex's distance from the first vertex."""
    def point(x):
        i = int(np.clip(np.searchsorted(along, x, side="right") - 1, 0, len(along) - 2))
        span = along[i + 1] - along[i]
        share = 0.0 if span == 0 else (x - along[i]) / span
        return coords[i] + share * (coords[i + 1] - coords[i])

    inside = coords[(along > low + 1e-6) & (along < high - 1e-6)]
    return np.vstack([point(low), inside, point(high)])


def segment_distances(px, py, ax, ay, bx, by) -> tuple[np.ndarray, np.ndarray]:
    """Distance from (px, py) to each segment a-b, and the share along it."""
    dx, dy = bx - ax, by - ay
    squared = dx * dx + dy * dy
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(squared > 0, ((px - ax) * dx + (py - ay) * dy) / squared, 0.0)
    share = np.clip(share, 0.0, 1.0)
    return np.hypot(ax + share * dx - px, ay + share * dy - py), share


# ── One stop ────────────────────────────────────────────────────────────────

@dataclass
class Street:
    u: int
    v: int
    coords: np.ndarray          # from u to v
    along: np.ndarray           # metres from u at each vertex
    osmids: list

    @property
    def length(self) -> float:
        return float(self.along[-1])


@dataclass
class ReachedStreet:
    key: str
    osmids: list
    length_full: float
    intervals: list             # metres from u
    pieces: list                # coordinate arrays

    @property
    def length_reached(self) -> float:
        return sum(high - low for low, high in self.intervals)

    @property
    def trimmed(self) -> bool:
        return not is_whole(self.intervals, self.length_full)

    @property
    def geometry(self):
        lines = [LineString(piece) for piece in self.pieces]
        return lines[0] if len(lines) == 1 else MultiLineString(lines)


@dataclass
class Walk:
    streets: list               # ReachedStreet
    diagnostics: dict
    review: dict                # GeoJSON features, besides the reached streets


def window_streets(graph: nx.MultiDiGraph) -> list[Street]:
    """Simplify a window of the raw graph and count each street once."""
    # An isolated loop has no junction, so it would stay as one street per raw
    # segment. Give it one end, so that it counts once.
    for part in nx.weakly_connected_components(graph):
        if not any(graph.nodes[n].get("city_end") for n in part):
            graph.nodes[min(part)]["city_end"] = True
    # remove_rings=False: an isolated loop must stay, or a stop beside it would
    # silently snap somewhere else.
    simple = ox.simplification.simplify_graph(graph, remove_rings=False,
                                              node_attrs_include=["city_end"])
    undirected = ox.convert.to_undirected(simple)

    found = []
    for u, v, data in undirected.edges(data=True):
        coords = np.asarray(data["geometry"].coords, dtype=float)[:, :2]
        here = undirected.nodes[u]
        # The geometry may run either way; make it start at u.
        if u != v and not (coords[0, 0] == here["x"] and coords[0, 1] == here["y"]):
            coords = coords[::-1]
        osmid = data["osmid"]
        found.append((u, v, coords, sorted(osmid) if isinstance(osmid, list) else [osmid]))

    if not found:
        return []
    points = np.vstack([f[2] for f in found])
    ends = np.cumsum([len(f[2]) for f in found])
    steps = np.zeros(len(points))
    steps[1:] = ox.distance.great_circle(points[:-1, 1], points[:-1, 0],
                                         points[1:, 1], points[1:, 0])
    streets = []
    for (u, v, coords, osmids), end in zip(found, ends):
        first = end - len(coords)
        along = np.concatenate([[0.0], np.cumsum(steps[first + 1:end])])
        streets.append(Street(u, v, coords, along, osmids))
    return streets


class NetworkWalker:
    def __init__(self, network, way_tags, utm_epsg: int, distance_m: float, snap: dict):
        if way_tags.graph_fingerprint != network.fingerprint:
            raise NetworkError("the way tags were built for another walk network; build them "
                               "again with pipeline/04_network.py --way-tags")
        self.network = network
        self.way_tags = way_tags
        self.distance_m = distance_m
        self.snap = snap
        self.to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)

    def _check_inside(self, bounds):
        west, south, east, north = self.network.metadata["query_bbox"]
        if bounds[0] < west or bounds[1] < south or bounds[2] > east or bounds[3] > north:
            raise NetworkError("this stop's window reaches outside the downloaded network")

    def _distances(self, here, lon_a, lat_a, lon_b, lat_b):
        ax, ay = self.to_utm.transform(lon_a, lat_a)
        bx, by = self.to_utm.transform(lon_b, lat_b)
        return segment_distances(*here, np.asarray(ax), np.asarray(ay),
                                 np.asarray(bx), np.asarray(by))

    def _line_distance(self, here, coords) -> float:
        x, y = self.to_utm.transform(coords[:, 0], coords[:, 1])
        return float(segment_distances(*here, x[:-1], y[:-1], x[1:], y[1:])[0].min())

    def walk(self, lat: float, lon: float, override_way: int | None = None) -> Walk:
        network, limit, rules = self.network, self.distance_m, self.snap
        here = self.to_utm.transform(lon, lat)

        # 1. The raw segment to snap to.
        search = degree_box(lon, lat, rules["max_m"] + 5)
        self._check_inside(search)
        edges = network.edges_in(search)
        if not len(edges):
            raise NetworkError(f"no streets within {rules['max_m']} m of this stop")
        a, b = network.ends(edges)
        distance, share = self._distances(here, network.x[a], network.y[a],
                                          network.x[b], network.y[b])
        ways = network.osmid[edges]
        level_ok = ~self.way_tags.blocks_snap(ways)
        on_main = network.on_main_network(edges)
        usable = level_ok & on_main
        # Nearest first; ties are broken by way and node IDs, so reruns agree.
        order = np.lexsort((network.u[edges] > network.v[edges],
                            np.maximum(network.u[edges], network.v[edges]),
                            np.minimum(network.u[edges], network.v[edges]),
                            ways, np.round(distance, 4)))
        order = order[distance[order] <= rules["max_m"]]
        if override_way is None:
            allowed = order[usable[order]]
            if not len(allowed):
                reason = ("may be snapped to" if not level_ok[order].any()
                          else "that may be snapped to is on the main connected network")
                raise NetworkError(f"no street within {rules['max_m']} m {reason}")
        else:
            allowed = order[ways[order] == override_way]
            if not len(allowed):
                raise NetworkError(f"snap override: way {override_way} is not within "
                                   f"{rules['max_m']} m of this stop")
        chosen = allowed[0]
        snap_m = float(distance[chosen])

        # 2. The window.
        window = degree_box(lon, lat, limit + snap_m + WINDOW_MARGIN_M)
        self._check_inside(window)
        graph = network.graph_of(network.whole_streets(network.edges_in(window)))
        streets = window_streets(graph)
        where = {}                  # raw step -> (street number, vertex number)
        for number, street in enumerate(streets):
            points = list(map(tuple, street.coords.tolist()))
            for i, (p, q) in enumerate(zip(points, points[1:])):
                where.setdefault((min(p, q), max(p, q)), (number, i))

        def locate(row: int):
            """A raw segment's closest point: (street number, metres from u, point)."""
            i, j = a[row], b[row]
            p = (float(network.x[i]), float(network.y[i]))
            q = (float(network.x[j]), float(network.y[j]))
            number, vertex = where[(min(p, q), max(p, q))]
            street = streets[number]
            forward = tuple(street.coords[vertex].tolist()) == p
            along_step = share[row] if forward else 1 - share[row]
            step = street.along[vertex + 1] - street.along[vertex]
            point = (p[0] + share[row] * (q[0] - p[0]), p[1] + share[row] * (q[1] - p[1]))
            return number, float(street.along[vertex] + along_step * step), point

        start_street, start_at, start_point = locate(chosen)

        # 3. Walk distances to the street ends.
        links = nx.Graph()

        def link(p, q, length):
            if p != q and (not links.has_edge(p, q) or length < links[p][q]["weight"]):
                links.add_edge(p, q, weight=length)

        links.add_node(_START)
        for street in streets:
            link(street.u, street.v, street.length)
        first = streets[start_street]
        if first.u == first.v:
            link(_START, first.u, min(start_at, first.length - start_at))
        else:
            link(_START, first.u, start_at)
            link(_START, first.v, first.length - start_at)
        reach = nx.single_source_dijkstra_path_length(links, _START, cutoff=limit)

        # 4. Trim each street.
        reached, used = [], set()
        farthest, limit_reached, dropped = 0.0, False, 0.0
        for number, street in enumerate(streets):
            on_start = start_at if number == start_street else None
            du, dv = reach.get(street.u), reach.get(street.v)
            if du is None and dv is None and on_start is None:
                continue
            length = street.length
            parts = reached_intervals(length, du, dv, limit, on_start)
            whole = is_whole(parts, length)
            limit_reached = limit_reached or not whole
            farthest = max(farthest, farthest_walk(parts, length, du, dv, on_start))
            if not whole:
                dropped += sum(high - low for low, high in parts
                               if high - low < rules["min_piece_m"])
                parts = [(low, high) for low, high in parts
                         if high - low >= rules["min_piece_m"]]
            if not parts:
                continue
            used.add(number)
            pieces = ([street.coords] if whole else
                      [cut_line(street.coords, street.along, low, high) for low, high in parts])
            reached.append(ReachedStreet(street_key(street.coords), street.osmids,
                                         length, parts, pieces))
        reached.sort(key=lambda s: (s.key, s.osmids))

        # Was a nearer segment passed over, by the level rule or as isolated?
        def nearer(mask):
            found = order[mask[order]]
            passed = len(found) and distance[found[0]] < snap_m - SAME_M
            return found[0] if passed else None

        rejected = isolated = None
        if override_way is None:
            rejected = nearer(~level_ok & on_main)
            isolated = nearer(level_ok & ~on_main)

        # Ambiguous side: a nearby street that is a long walk from the start. A stop
        # very close to its street is clearly on it, so it is not looked at.
        worst_walk, worst_way = 0.0, None
        near = order[usable[order] & (distance[order] <= snap_m + rules["ambiguous_extra_m"])]
        if snap_m < rules["ambiguous_min_snap_m"]:
            near = near[:0]
        for row in near:
            number, at, _ = locate(row)
            street = streets[number]
            options = [reach.get(street.u, math.inf) + at,
                       reach.get(street.v, math.inf) + street.length - at]
            if number == start_street:
                options.append(abs(at - start_at))
            walked = min(options)
            if walked > rules["ambiguous_walk_m"] and walked > worst_walk:
                worst_walk, worst_way = walked, int(ways[row])

        nodes = np.unique(np.concatenate([a, b]))
        nx_, ny_ = self.to_utm.transform(network.x[nodes], network.y[nodes])
        nearest_node = float(np.hypot(np.asarray(nx_) - here[0], np.asarray(ny_) - here[1]).min())

        diagnostics = {
            "snap_m": round(snap_m, 1),
            "nearest_node_m": round(nearest_node, 1),
            "start_way_id": int(ways[chosen]),
            "start_lon": round(float(start_point[0]), 7),
            "start_lat": round(float(start_point[1]), 7),
            "max_reached_m": round(farthest, 1),
            "length_reached_m": round(sum(s.length_reached for s in reached), 1),
            "dropped_m": round(dropped, 2),
            "streets_trimmed": sum(s.trimmed for s in reached),
            "streets_under_10m": sum(s.length_reached < SHORT_STREET_M for s in reached),
            # No street was cut: the connected streets ran out before the limit.
            "walk_ends_early": not limit_reached,
            "level_rule_applied": rejected is not None,
            "rejected_way_id": None if rejected is None else int(ways[rejected]),
            "rejected_m": None if rejected is None else round(float(distance[rejected]), 1),
            "isolated_way_skipped": None if isolated is None else int(ways[isolated]),
            "isolated_m": None if isolated is None else round(float(distance[isolated]), 1),
            "ambiguous_side": worst_way is not None,
            "ambiguous_way_id": worst_way,
            # None with ambiguous_side true: it cannot be reached within the walk.
            "ambiguous_walk_m": (round(worst_walk, 1)
                                 if worst_way is not None and worst_walk <= limit else None),
            "far_snap": snap_m > rules["flag_distance_m"],
            "override_way_id": override_way,
        }

        def feature(geometry, kind, **properties):
            return {"type": "Feature", "geometry": mapping(geometry),
                    "properties": {"kind": kind, **properties}}

        review = [feature(Point(lon, lat), "stop"),
                  feature(Point(start_point), "walk_start"),
                  feature(LineString([(lon, lat), start_point]), "snap")]
        if rejected is not None:
            i, j = a[rejected], b[rejected]
            review.append(feature(LineString([(network.x[i], network.y[i]),
                                              (network.x[j], network.y[j])]),
                                  "rejected_by_level_rule", osmid=int(ways[rejected])))
        review += [feature(LineString(s.coords), "nearby_unreached", osmid=s.osmids)
                   for number, s in enumerate(streets)
                   if number not in used
                   and self._line_distance(here, s.coords) <= REVIEW_RADIUS_M]
        return Walk(reached, diagnostics, review)

    def distance_to(self, lat: float, lon: float, geometries: list) -> float | None:
        """Straight-line metres from a stop to the nearest of the line geometries."""
        here = self.to_utm.transform(lon, lat)
        best = None
        for geometry in geometries:
            for line in getattr(geometry, "geoms", [geometry]):
                gap = self._line_distance(here, np.asarray(line.coords, dtype=float))
                best = gap if best is None else min(best, gap)
        return best
