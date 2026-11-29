"""Check a step 6 run's saved results. It reads them and changes nothing.

    python -m pipeline.netcheck --city chennai --stops cities/chennai.test_stops.csv
    python -m pipeline.netcheck --city chennai --fixtures cities/chennai.fragment_stops.csv

For every completed stop:

    connected     every reached piece is joined to the piece the walk starts on
    in range      no vertex is farther than the walk distance from the start,
                  even in a straight line
    lengths       no street has more reached than its full length
    once          no street is saved twice
    distances     the nearest scored street is not farther than the start point,
                  unless the start street has no NDVI
    cross-check   a second calculation of the total reached length agrees within
                  1 m. It puts the start point into the UNSIMPLIFIED graph, so it
                  shares neither the simplification nor the start-street rule.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox

from pipeline.config import REPO_ROOT, ConfigError, load_config
from pipeline.netwalk import degree_box, segment_distances
from pipeline.network import CityNetwork, NetworkError, graph_path
from pipeline.runlog import RunLogError

LENGTH_TOLERANCE_M = 1.0
RANGE_TOLERANCE_M = 0.5
POINT_DECIMALS = 6          # about 0.1 m


def metres(lat_a, lon_a, lat_b, lon_b) -> float:
    return float(ox.distance.great_circle(lat_a, lon_a, lat_b, lon_b))


def reachable_length(network, start_lon: float, start_lat: float, start_way: int,
                     distance_m: float) -> float:
    """Total reachable street length, from the raw segments alone."""
    edges = network.edges_in(degree_box(start_lon, start_lat, distance_m + 100))
    a, b = network.ends(edges)
    lengths: dict = {}                    # each pair of nodes once
    for i, j, length in zip(a.tolist(), b.tolist(), network.length[edges].tolist()):
        lengths[(min(i, j), max(i, j))] = length
    graph = nx.Graph()
    graph.add_weighted_edges_from((i, j, w) for (i, j), w in lengths.items())

    # The raw segment of the start way that the start point lies on.
    on_way = network.osmid[edges] == start_way
    if not on_way.any():
        raise NetworkError(f"way {start_way} has no segment near the start point")
    a, b = a[on_way], b[on_way]
    scale = math.cos(math.radians(start_lat))
    gap, share = segment_distances(start_lon * scale, start_lat,
                                   network.x[a] * scale, network.y[a],
                                   network.x[b] * scale, network.y[b])
    k = int(np.argmin(gap))
    i, j = int(a[k]), int(b[k])
    pair = (min(i, j), max(i, j))
    whole = lengths.pop(pair)
    if graph.has_edge(i, j):
        graph.remove_edge(i, j)
    first = whole * float(share[k])
    for node, length in ((i, first), (j, whole - first)):
        graph.add_edge("start", node, weight=length)
        lengths[("start", node)] = length

    reach = nx.single_source_dijkstra_path_length(graph, "start", cutoff=distance_m)
    total = 0.0
    for (p, q), length in lengths.items():
        covered = sum(max(0.0, distance_m - reach[n]) for n in (p, q) if n in reach)
        total += min(length, covered)
    return total


def pieces_of(feature) -> list:
    geometry = feature["geometry"]
    return (geometry["coordinates"] if geometry["type"] == "MultiLineString"
            else [geometry["coordinates"]])


def check_stop(features: list, diagnostics: dict, network, distance_m: float) -> list[str]:
    """The problems found with one stop's saved result."""
    problems = []
    start = (diagnostics["start_lon"], diagnostics["start_lat"])
    rounded = lambda p: (round(p[0], POINT_DECIMALS), round(p[1], POINT_DECIMALS))

    joined, piece_ends, farthest = nx.Graph(), [], 0.0
    for feature in features:
        for piece in pieces_of(feature):
            ends = (rounded(piece[0]), rounded(piece[-1]))
            joined.add_edge(*ends)
            piece_ends.append((piece, ends[0]))
            points = np.asarray(piece, dtype=float)
            away = ox.distance.great_circle(
                np.full(len(points), start[1]), np.full(len(points), start[0]),
                points[:, 1], points[:, 0])
            farthest = max(farthest, float(np.max(away)))
    if farthest > distance_m + RANGE_TOLERANCE_M:
        problems.append(f"a piece is {farthest:.1f} m from the start in a straight line")

    # The piece the start point lies on.
    def gap_to(piece) -> float:
        scale = math.cos(math.radians(start[1]))
        points = np.asarray(piece, dtype=float)
        x, y = points[:, 0] * scale, points[:, 1]
        return float(segment_distances(start[0] * scale, start[1],
                                       x[:-1], y[:-1], x[1:], y[1:])[0].min())

    home = min(piece_ends, key=lambda item: gap_to(item[0]))[1]
    loose = joined.number_of_nodes() - len(nx.node_connected_component(joined, home))
    if loose:
        problems.append(f"{loose} piece end(s) are not connected to the start")

    seen = set()
    for feature in features:
        p = feature["properties"]
        if p["length_reached_m"] > p["length_full_m"] + 0.02:
            problems.append(f"street {p['street_key']} has more reached than its length")
        key = (p["street_key"], tuple(p["osmid"]))
        if key in seen:
            problems.append(f"street {p['street_key']} is saved twice")
        seen.add(key)

    scored, snap = diagnostics["nearest_scored_m"], diagnostics["snap_m"]
    start_has_ndvi = any(
        diagnostics["start_way_id"] in f["properties"]["osmid"]
        and not f["properties"]["ndvi_missing"] for f in features)
    if start_has_ndvi and (scored is None or scored > snap + 0.2):
        problems.append(f"nearest scored street {scored} m, but the start point is {snap} m")

    walked = diagnostics["length_reached_m"] + diagnostics["dropped_m"]
    again = reachable_length(network, *start, diagnostics["start_way_id"], distance_m)
    if abs(again - walked) > LENGTH_TOLERANCE_M:
        problems.append(f"reached length {walked:.1f} m, cross-check {again:.1f} m")
    return problems


def main(argv=None) -> int:
    import sqlite3
    from contextlib import closing

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m pipeline.netcheck",
                                     description="Check a step 6 run.")
    parser.add_argument("--city", required=True)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--stops", type=Path)
    which.add_argument("--fixtures", type=Path)
    parser.add_argument("--root", default=REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.city, args.root)
        base = config.root / "outputs" / config.city_id / "run"
        if args.stops:
            base = base / f"test-{args.stops.stem}"
        if args.fixtures:
            base = base / f"fixtures-{args.fixtures.stem}"
        run_dir = base / "current"
        database = run_dir / "run.sqlite"
        if not database.is_file():
            raise RunLogError(f"no run at {run_dir}")
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro",
                                     uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            settings = json.loads(connection.execute(
                "SELECT settings_json FROM run_meta").fetchone()[0])
            rows = [dict(r) for r in connection.execute("SELECT * FROM stops ORDER BY stop_id")]
        if settings["method"] != "network":
            raise RunLogError("this run did not use the network method")
        network = CityNetwork.load(graph_path(config))
        if settings["graph"] != network.fingerprint:
            raise RunLogError("the saved walk network is not the one this run used")

        checked, bad = 0, 0
        for row in rows:
            if row["status"] != "success":
                print(f"{row['stop_id']}: not checked ({row['status']}) {row['error'] or ''}")
                continue
            with open(run_dir / "networks" / row["network_file"], encoding="utf-8") as handle:
                features = json.load(handle)["features"]
            problems = check_stop(features, json.loads(row["diagnostics"]), network,
                                  settings["distance_m"])
            checked += 1
            bad += bool(problems)
            for problem in problems:
                print(f"{row['stop_id']}: {problem}")
        print(f"Checked {checked} stop(s): {checked - bad} passed, {bad} with problems")
        return 1 if bad else 0
    except (ConfigError, NetworkError, RunLogError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
