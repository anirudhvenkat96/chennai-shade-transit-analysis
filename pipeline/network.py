"""The city-wide walk network: built once, then a local piece for each stop.

It comes from Overpass (this module) or from a PBF extract (pbf.py).

April 2026 made one query per stop with
ox.graph_from_point(dist=600, network_type="walk"). For each query, OSMnx:

    1. takes a 1200 x 1200 m box around the stop;
    2. downloads the box widened by 500 m, keeps the nodes inside it and keeps
       the largest connected part;
    3. simplifies that piece (joins the points between intersections);
    4. keeps the nodes inside the box, then the largest connected part.

To reproduce this, the city graph is downloaded UNSIMPLIFIED, and
CityNetwork.local_graph() repeats steps 1 to 4 on it with OSMnx's own
functions. Simplifying the whole city first would give different segments at
the edges of each box.

The graph is saved as arrays (data/{city}/interim/walk.npz), which load much
faster and use less memory than a GraphML file of this size.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pipeline.overpass import NetworkError

# The margin that ox.graph_from_polygon adds around every query.
QUERY_MARGIN_M = 500
EARTH_RADIUS_M = 6_371_009
ARRAYS = {"node_id": np.int64, "x": np.float64, "y": np.float64,
          "u": np.int64, "v": np.int64, "key": np.int64,
          "osmid": np.int64, "length": np.float64}


def graph_path(config) -> Path:
    return config.root / "data" / config.city_id / "interim" / "walk.npz"


def padded_bbox(bbox: list, pad_m: float) -> tuple[float, float, float, float]:
    """Widen [west, south, east, north] by pad_m on every side."""
    west, south, east, north = bbox
    pad_lat = np.rad2deg(pad_m / EARTH_RADIUS_M)
    pad_lon = pad_lat / np.cos(np.deg2rad(max(abs(south), abs(north))))
    return (float(west - pad_lon), float(south - pad_lat),
            float(east + pad_lon), float(north + pad_lat))


# ── Download ────────────────────────────────────────────────────────────────

def required_pad_m(config) -> float:
    return config.data["walk"]["distance_m"] + QUERY_MARGIN_M


def download_arrays(config, osm_date: str | None, fetcher) -> tuple[dict, dict]:
    """Download the city's walk network from Overpass. Returns (arrays, metadata).

    osm_date, such as "2026-04-16T20:00:00Z", asks Overpass for the map as it
    was then. `fetcher` is an overpass.OverpassFetcher, which caches and
    retries each request.
    """
    walk, network = config.data["walk"], config.data["network"]
    needed = required_pad_m(config)
    if network["download_pad_m"] < needed:
        raise NetworkError(
            f"network.download_pad_m must be at least {needed} "
            f"(walk.distance_m plus OSMnx's {QUERY_MARGIN_M} m query margin)")
    bbox = padded_bbox(config.data["geo"]["bbox"], network["download_pad_m"])

    ox.settings.use_cache = False               # the fetcher keeps its own cache
    ox.settings.log_console = True              # shows progress during a long download
    # These three are part of each query's text, so changing one of them means
    # that cached requests are no longer recognised.
    ox.settings.requests_timeout = 600
    ox.settings.overpass_memory = 1024 ** 3
    ox.settings.max_query_area_size = 25_000 ** 2    # several smaller requests
    if osm_date:
        ox.settings.overpass_settings = (
            '[out:json][timeout:{timeout}][date:"' + osm_date + '"]{maxsize}')

    # This replaces a private OSMnx function; OSMnx is pinned in environment.yml.
    original = ox._overpass._overpass_request
    ox._overpass._overpass_request = fetcher
    try:
        graph = ox.graph_from_bbox(bbox=bbox, network_type=walk["network_type"],
                                   simplify=False, retain_all=True)
    finally:
        ox._overpass._overpass_request = original

    arrays = graph_to_arrays(graph)
    metadata = {
        "city": config.city_id,
        "source": "overpass",
        "query_bbox": list(bbox),
        "network_type": walk["network_type"],
        "simplified": False,
        "osm_date": osm_date,
        "server_data_timestamps": sorted(fetcher.server_timestamps),
        "requests": fetcher.requests_made,
        "downloaded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"),
        "osmnx_version": version("osmnx"),
        "attribution": "(c) OpenStreetMap contributors, ODbL",
    }
    return arrays, metadata


def graph_to_arrays(graph: nx.MultiDiGraph) -> dict:
    """Keep what the analysis needs, in a fixed order."""
    nodes = sorted(graph.nodes)
    node_id = np.array(nodes, dtype=np.int64)
    x = np.array([graph.nodes[n]["x"] for n in nodes], dtype=np.float64)
    y = np.array([graph.nodes[n]["y"] for n in nodes], dtype=np.float64)

    count = graph.number_of_edges()
    edge = {name: np.empty(count, dtype=ARRAYS[name])
            for name in ("u", "v", "key", "osmid", "length")}
    for i, (u, v, key, data) in enumerate(graph.edges(keys=True, data=True)):
        edge["u"][i], edge["v"][i], edge["key"][i] = u, v, key
        edge["osmid"][i], edge["length"][i] = data["osmid"], data["length"]
    order = np.lexsort((edge["key"], edge["v"], edge["u"]))
    return {"node_id": node_id, "x": x, "y": y,
            **{name: values[order] for name, values in edge.items()}}


def arrays_fingerprint(arrays: dict) -> str:
    digest = hashlib.sha256()
    for name, dtype in ARRAYS.items():
        digest.update(name.encode("ascii"))
        digest.update(np.ascontiguousarray(arrays[name], dtype=dtype).tobytes())
    return digest.hexdigest()


def save_graph(path: Path, arrays: dict, metadata: dict) -> dict:
    """Write the graph atomically. Returns the metadata with its fingerprint."""
    metadata = {**metadata, "fingerprint": arrays_fingerprint(arrays),
                "nodes": int(len(arrays["node_id"])), "edges": int(len(arrays["u"]))}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:     # a handle stops NumPy adding ".npz"
        np.savez_compressed(handle, metadata=np.array(json.dumps(metadata)), **arrays)
    os.replace(temporary, path)
    return metadata


# ── Use ─────────────────────────────────────────────────────────────────────

class CityNetwork:
    def __init__(self, arrays: dict, metadata: dict):
        self.metadata = metadata
        self.fingerprint = metadata["fingerprint"]
        self.node_id, self.x, self.y = arrays["node_id"], arrays["x"], arrays["y"]
        self.v, self.key = arrays["v"], arrays["key"]
        self.u, self.osmid, self.length = arrays["u"], arrays["osmid"], arrays["length"]

        # Nodes are sorted by ID and edges by u, so each node's edges are a block.
        u_index = np.searchsorted(self.node_id, self.u)
        self._v_index = np.searchsorted(self.node_id, self.v)
        self._first_edge = np.searchsorted(u_index, np.arange(len(self.node_id) + 1))
        self._by_lon = np.argsort(self.x, kind="stable")
        self._sorted_x = self.x[self._by_lon]
        self._u_index = u_index
        self._edge_boxes = None
        self._neighbours = None
        self._main = None

    @classmethod
    def load(cls, path: Path) -> "CityNetwork":
        if not path.is_file():
            raise NetworkError(f"no walk network at {path}\nDownload it with "
                               "pipeline/04_network.py")
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(stored["metadata"].item())
            arrays = {name: stored[name] for name in ARRAYS}
        if arrays_fingerprint(arrays) != metadata["fingerprint"]:
            raise NetworkError(f"{path} is damaged: its contents do not match its fingerprint")
        return cls(arrays, metadata)

    def raw_graph(self, bounds: tuple) -> nx.MultiDiGraph:
        """Unsimplified graph of the nodes within (west, south, east, north)
        and the edges between them."""
        west, south, east, north = bounds
        low = np.searchsorted(self._sorted_x, west, side="left")
        high = np.searchsorted(self._sorted_x, east, side="right")
        nodes = self._by_lon[low:high]
        nodes = np.sort(nodes[(self.y[nodes] >= south) & (self.y[nodes] <= north)])

        inside = np.zeros(len(self.node_id), dtype=bool)
        inside[nodes] = True
        blocks = [np.arange(self._first_edge[i], self._first_edge[i + 1]) for i in nodes]
        edges = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.int64)
        edges = edges[inside[self._v_index[edges]]]

        graph = nx.MultiDiGraph(crs="epsg:4326")
        graph.add_nodes_from(
            (n, {"x": x, "y": y}) for n, x, y in zip(
                self.node_id[nodes].tolist(), self.x[nodes].tolist(), self.y[nodes].tolist()))
        graph.add_edges_from(
            (u, v, k, {"osmid": osmid, "length": length}) for u, v, k, osmid, length in zip(
                self.u[edges].tolist(), self.v[edges].tolist(), self.key[edges].tolist(),
                self.osmid[edges].tolist(), self.length[edges].tolist()))
        return graph

    # Step 6 -----------------------------------------------------------------

    def ends(self, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The node positions (in node_id, x, y) of each edge's two ends."""
        return self._u_index[edges], self._v_index[edges]

    def edges_in(self, bounds: tuple) -> np.ndarray:
        """Edges whose bounding box meets (west, south, east, north), whether or
        not an end is inside. raw_graph() would drop a long street that passes
        through the area with both ends outside it."""
        if self._edge_boxes is None:
            xa, xb = self.x[self._u_index], self.x[self._v_index]
            ya, yb = self.y[self._u_index], self.y[self._v_index]
            self._edge_boxes = (np.minimum(xa, xb), np.minimum(ya, yb),
                                np.maximum(xa, xb), np.maximum(ya, yb))
        low_x, low_y, high_x, high_y = self._edge_boxes
        west, south, east, north = bounds
        return np.flatnonzero((low_x <= east) & (high_x >= west)
                              & (low_y <= north) & (high_y >= south))

    def neighbour_counts(self) -> np.ndarray:
        """For each node, how many different nodes it is joined to in the city."""
        if self._neighbours is None:
            # Every street is saved both ways, so a node's outgoing edges show
            # all its neighbours. Edges are sorted by u, then v.
            new = np.ones(len(self.u), dtype=bool)
            new[1:] = (self.u[1:] != self.u[:-1]) | (self.v[1:] != self.v[:-1])
            new &= self.u != self.v
            self._neighbours = np.bincount(self._u_index[new], minlength=len(self.node_id))
        return self._neighbours

    def whole_streets(self, edges: np.ndarray) -> np.ndarray:
        """Add edges until no street is cut between two junctions.

        Without this, a street that leaves the area and comes back would be
        simplified into two streets, and counted twice.
        """
        counts = self.neighbour_counts()
        chosen = np.zeros(len(self.u), dtype=bool)
        chosen[edges] = True
        a, b = self.ends(edges)
        joined: dict = {}                     # node -> the neighbours chosen so far
        for i, j in zip(a.tolist(), b.tolist()):
            if i != j:
                joined.setdefault(i, set()).add(j)
                joined.setdefault(j, set()).add(i)

        # A node with two neighbours lies in the middle of a street.
        waiting = [n for n, found in joined.items() if counts[n] == 2 and len(found) < 2]
        while waiting:
            node = waiting.pop()
            for edge in range(self._first_edge[node], self._first_edge[node + 1]):
                other = int(self._v_index[edge])
                back = np.arange(self._first_edge[other], self._first_edge[other + 1])
                chosen[edge] = True
                chosen[back[self._v_index[back] == node]] = True
                if other != node and other not in joined.get(node, ()):
                    joined.setdefault(node, set()).add(other)
                    joined.setdefault(other, set()).add(node)
                    if counts[other] == 2 and len(joined[other]) < 2:
                        waiting.append(other)
        return np.flatnonzero(chosen)

    def on_main_network(self, edges: np.ndarray) -> np.ndarray:
        """True for edges in the main connected network: the connected piece of
        the whole city graph with the most street length."""
        if self._main is None:
            count = len(self.node_id)
            links = coo_matrix((np.ones(len(self.u), dtype=np.int8),
                                (self._u_index, self._v_index)), shape=(count, count))
            pieces, label = connected_components(links, directed=False)
            once = self.u < self.v              # each street is saved both ways
            length = np.bincount(label[self._u_index[once]], weights=self.length[once],
                                 minlength=pieces)
            self._main = label == int(np.argmax(length))
        return self._main[self._u_index[edges]]

    def graph_of(self, edges: np.ndarray) -> nx.MultiDiGraph:
        """Unsimplified graph of these edges and their end nodes. A node that is
        a junction or dead end in the CITY graph is marked "city_end", even if
        only two of its streets are among the edges."""
        a, b = self.ends(edges)
        nodes = np.unique(np.concatenate([a, b]))
        graph = nx.MultiDiGraph(crs="epsg:4326")
        ends = self.neighbour_counts()[nodes] != 2
        graph.add_nodes_from(
            (n, {"x": x, "y": y, **({"city_end": True} if end else {})}) for n, x, y, end in zip(
                self.node_id[nodes].tolist(), self.x[nodes].tolist(), self.y[nodes].tolist(),
                ends.tolist()))
        graph.add_edges_from(
            (u, v, k, {"osmid": osmid, "length": length}) for u, v, k, osmid, length in zip(
                self.u[edges].tolist(), self.v[edges].tolist(), self.key[edges].tolist(),
                self.osmid[edges].tolist(), self.length[edges].tolist()))
        return graph

    # April's method (5a and 5b) ---------------------------------------------

    def local_graph(self, lat: float, lon: float, distance_m: float) -> nx.MultiDiGraph:
        """The graph that April's per-stop query would build from this data."""
        box = ox.utils_geo.bbox_to_poly(ox.utils_geo.bbox_from_point((lat, lon), distance_m))
        projected, utm = ox.projection.project_geometry(box)
        widened, _ = ox.projection.project_geometry(
            projected.buffer(QUERY_MARGIN_M), crs=utm, to_latlong=True)

        west, south, east, north = self.metadata["query_bbox"]
        w, s, e, n = widened.bounds
        if w < west or s < south or e > east or n > north:
            raise NetworkError("this stop's query area reaches outside the downloaded network")

        graph = self.raw_graph(widened.bounds)
        if len(graph) == 0:
            raise NetworkError("no streets near this stop")
        graph = ox.truncate.truncate_graph_polygon(graph, widened)
        graph = ox.truncate.largest_component(graph, strongly=False)
        graph = ox.simplification.simplify_graph(graph)
        graph = ox.truncate.truncate_graph_polygon(graph, box)
        return ox.truncate.largest_component(graph, strongly=False)
