"""Build the walk network from an OSM PBF extract (such as Geofabrik's).

pyrosm reads the extract. It only returns candidate segments: which streets are
walkable is decided by OSMnx's own "walk" filter, applied here, and the edges
are built the way OSMnx builds them for a walk network (both directions,
great-circle lengths). The result has the same format as the Overpass download,
so the rest of the pipeline does not care which one was used.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import struct
import zlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import osmnx as ox
import pandas as pd
import shapely

from pipeline.network import (ARRAYS, QUERY_MARGIN_M, NetworkError, padded_bbox,
                              required_pad_m)

# pyrosm already returns highway, access, area, foot, service and sidewalk as
# columns. These three have to be asked for.
EXTRA_TAGS = ["sidewalk:both", "sidewalk:left", "sidewalk:right"]


# ── The extract's own date ──────────────────────────────────────────────────

def _varint(buffer: bytes, position: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buffer[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, position
        shift += 7


def _fields(message: bytes) -> dict:
    """Top-level fields of a protobuf message: number -> last value."""
    found, position = {}, 0
    while position < len(message):
        key, position = _varint(message, position)
        number, kind = key >> 3, key & 7
        if kind == 0:
            value, position = _varint(message, position)
        elif kind == 2:
            length, position = _varint(message, position)
            value, position = message[position:position + length], position + length
        elif kind in (1, 5):
            size = 8 if kind == 1 else 4
            value, position = message[position:position + size], position + size
        else:
            raise ValueError(f"unsupported protobuf wire type {kind}")
        found[number] = value
    return found


def read_pbf_header(path: Path) -> dict:
    """The extract's replication date and source URL, from its header block.

    Either value is None if the file does not record it.
    """
    try:
        with open(path, "rb") as handle:
            (size,) = struct.unpack(">I", handle.read(4))
            if size > 64 * 1024:
                raise ValueError("header too large")
            blob_header = _fields(handle.read(size))
            if blob_header[1] != b"OSMHeader" or blob_header[3] > 32 * 1024 * 1024:
                raise ValueError("no OSM header block")
            blob = _fields(handle.read(blob_header[3]))
        if 3 in blob:
            block = zlib.decompress(blob[3])
        else:
            block = blob[1]
        header = _fields(block)
        stamp = header.get(32)
        url = header.get(34)
        return {
            "timestamp": datetime.datetime.fromtimestamp(
                stamp, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if stamp else None,
            "replication_url": url.decode("utf-8") if url else None,
        }
    except (ValueError, KeyError, IndexError, TypeError, struct.error, zlib.error) as exc:
        raise NetworkError(f"{path} is not a readable OSM PBF file: {exc}") from exc


def check_md5(path: Path) -> str:
    """Return the file's MD5, and compare it with {file}.md5 if that exists."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    actual = digest.hexdigest()
    sidecar = path.with_name(path.name + ".md5")
    if sidecar.is_file():
        words = sidecar.read_text(encoding="ascii", errors="replace").split()
        if not words or words[0].lower() != actual:
            raise NetworkError(f"{path.name} does not match {sidecar.name}; "
                               "the download is incomplete or damaged")
    else:
        print(f"Note: {sidecar.name} not found, so the download was not verified.")
    return actual


# ── The walk filter ─────────────────────────────────────────────────────────

def walk_filter_clauses(network_type: str = "walk") -> list[tuple]:
    """OSMnx's Overpass filter as (tag, excluded pattern or None) pairs.

    Reading OSMnx's own filter keeps both sources on the same rules.
    """
    text = ox._overpass._get_network_filter(network_type)
    clause = re.compile(r'\["([^"]+)"(?:(!~)"([^"]*)")?\]')
    if clause.sub("", text):
        raise NetworkError(f"cannot translate OSMnx's {network_type} filter: {text}")
    return [(m[1], m[3] if m[2] else None) for m in clause.finditer(text)]


def tag_values(segments: pd.DataFrame, tag: str) -> pd.Series:
    """A tag's value on every row, or None. Looks in the column named after the
    tag, then in pyrosm's catch-all "tags" column."""
    if tag in segments:
        values = segments[tag].astype(object)
        values = values.where(values.notna(), None)
    else:
        values = pd.Series(None, index=segments.index, dtype=object)

    if "tags" in segments:
        mentioned = segments["tags"].map(
            lambda t: (isinstance(t, str) and f'"{tag}"' in t)
            or (isinstance(t, dict) and tag in t)) & values.isna()
        if mentioned.any():
            values = values.copy()
            values[mentioned] = segments.loc[mentioned, "tags"].map(
                lambda t: (json.loads(t) if isinstance(t, str) else t).get(tag))
    return values


def walkable(segments: pd.DataFrame, clauses: list[tuple]) -> np.ndarray:
    """True for each row that OSMnx's Overpass filter would return.

    As in Overpass, ["tag"] requires the tag, and ["tag"!~"pattern"] passes if
    the tag is absent or its value does not contain a match.
    """
    keep = np.ones(len(segments), dtype=bool)
    for tag, excluded in clauses:
        values = tag_values(segments, tag)
        if excluded is None:
            keep &= values.notna().to_numpy()
        else:
            pattern = re.compile(excluded)
            bad = {v for v in values.dropna().unique() if pattern.search(str(v))}
            keep &= ~values.isin(bad).to_numpy()
    return keep


# ── Segments to graph arrays ────────────────────────────────────────────────

def arrays_from_segments(segments: pd.DataFrame, bbox: tuple, clauses: list[tuple]) -> dict:
    """Turn node-to-node street segments into the saved graph format.

    `segments` has the columns id (the way), u and v (node IDs), geometry (the
    two-point line from u to v) and the way's tags.
    """
    missing = [c for c in ("id", "u", "v", "highway", "geometry") if c not in segments]
    if missing:
        raise NetworkError(f"pyrosm's output lacks the column(s) {missing}; "
                           f"it has {list(segments.columns)}")
    segments = segments[walkable(segments, clauses)]
    points = shapely.get_coordinates(np.asarray(segments["geometry"], dtype=object))
    if len(points) != 2 * len(segments):
        raise NetworkError("expected two points per segment from pyrosm")

    u = segments["u"].to_numpy(dtype=np.int64)
    v = segments["v"].to_numpy(dtype=np.int64)
    way = segments["id"].to_numpy(dtype=np.int64)
    ends = np.concatenate([u, v])
    end_xy = np.concatenate([points[0::2], points[1::2]])

    node_id, first = np.unique(ends, return_index=True)
    xy = end_xy[first]
    west, south, east, north = bbox
    inside = ((xy[:, 0] >= west) & (xy[:, 0] <= east)
              & (xy[:, 1] >= south) & (xy[:, 1] <= north))
    node_id, xy = node_id[inside], xy[inside]

    # OSMnx drops repeated consecutive nodes, and keeps only edges whose two
    # ends are inside the area.
    keep = (u != v) & np.isin(u, node_id) & np.isin(v, node_id)
    u, v, way = u[keep], v[keep], way[keep]

    # A walk network goes both ways along every street.
    start = np.concatenate([u, v])
    end = np.concatenate([v, u])
    way = np.concatenate([way, way])
    order = np.lexsort((way, end, start))
    start, end, way = start[order], end[order], way[order]

    # Parallel edges between the same two nodes get keys 0, 1, 2, ...
    position = np.arange(len(start))
    new_pair = np.ones(len(start), dtype=bool)
    new_pair[1:] = (start[1:] != start[:-1]) | (end[1:] != end[:-1])
    key = position - np.maximum.accumulate(np.where(new_pair, position, 0))

    a, b = np.searchsorted(node_id, start), np.searchsorted(node_id, end)
    length = ox.distance.great_circle(xy[a, 1], xy[a, 0], xy[b, 1], xy[b, 0])

    arrays = {"node_id": node_id, "x": xy[:, 0], "y": xy[:, 1], "u": start, "v": end,
              "key": key, "osmid": way, "length": np.asarray(length, dtype=float)}
    return {name: np.ascontiguousarray(arrays[name], dtype=dtype)
            for name, dtype in ARRAYS.items()}


# ── Build ───────────────────────────────────────────────────────────────────

def pbf_arrays(config) -> tuple[dict, dict]:
    """Read the configured extract, clipped to the city. Returns (arrays, metadata)."""
    network = config.data["network"]
    if "pbf" not in network:
        raise NetworkError("the city config has no network.pbf section")
    needed = required_pad_m(config)
    if network["download_pad_m"] < needed:
        raise NetworkError(f"network.download_pad_m must be at least {needed}")
    path = config.path(network["pbf"]["path"])
    if not path.is_file():
        raise NetworkError(f"no extract at {path}\nDownload it from {network['pbf']['url']}")
    try:
        from pyrosm import OSM
    except ImportError as exc:
        raise NetworkError(
            "pyrosm is not installed. Install it with:\n  conda install -n chennai-shade "
            "-c conda-forge --freeze-installed pyrosm=0.29.1") from exc

    header = read_pbf_header(path)
    if not header["timestamp"]:
        raise NetworkError(f"{path.name} does not record its data date in its header")
    print(f"Extract {path.name}: map data up to {header['timestamp']}")
    print("Checking the file...", flush=True)
    md5 = check_md5(path)

    bbox = padded_bbox(config.data["geo"]["bbox"], network["download_pad_m"])
    # Read a wider area than is kept, so that no street at the edge is cut off.
    read_bbox = padded_bbox(list(bbox), QUERY_MARGIN_M)
    print("Reading streets with pyrosm...", flush=True)
    extract = OSM(str(path), bounding_box=list(read_bbox), keep_metadata=False)
    result = extract.get_network(network_type="all", nodes=True, extra_attributes=EXTRA_TAGS)
    if result is None or result[1] is None or len(result[1]) == 0:
        raise NetworkError("pyrosm found no streets in the city's bbox; "
                           "is this the right extract?")
    segments = result[1]                    # (nodes, edges)
    print(f"  {len(segments):,} segments before the walk filter", flush=True)
    arrays = arrays_from_segments(segments, bbox,
                                  walk_filter_clauses(config.data["walk"]["network_type"]))
    if len(arrays["u"]) == 0:
        raise NetworkError("no walkable streets in the city's bbox")

    metadata = {
        "city": config.city_id,
        "source": "pbf",
        "query_bbox": list(bbox),
        "network_type": config.data["walk"]["network_type"],
        "simplified": False,
        "osm_date": header["timestamp"],        # the date of the map data
        "extract_date": header["timestamp"],
        "extract_file": path.name,
        "extract_url": network["pbf"]["url"],
        "extract_md5": md5,
        "extract_replication_url": header["replication_url"],
        "downloaded_at": datetime.datetime.fromtimestamp(
            path.stat().st_mtime, datetime.timezone.utc).isoformat(timespec="seconds"),
        "osmnx_version": version("osmnx"),
        "pyrosm_version": version("pyrosm"),
        "attribution": "(c) OpenStreetMap contributors, ODbL",
    }
    return arrays, metadata
