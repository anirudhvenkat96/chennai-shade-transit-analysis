"""Level tags of the ways in the saved walk network (step 6).

walk.npz holds no road tags, so this side file records highway, bridge, tunnel,
layer and covered for every way in it, read from the same PBF extract with
pyrosm. walk.npz is not changed.

Build it from the repository root:

    python pipeline/04_network.py --city chennai --way-tags
"""

from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np

from pipeline.network import QUERY_MARGIN_M, NetworkError, padded_bbox

TAGS = ("highway", "bridge", "tunnel", "layer", "covered")
# A building passage is a way through a building at street level.
GROUND_TUNNELS = ("", "no", "building_passage")


def way_tags_path(config) -> Path:
    return config.root / "data" / config.city_id / "interim" / "way_tags.npz"


def is_off_ground(bridge: str, tunnel: str, layer: str) -> bool:
    """True if a stop may not snap to a way with these tags. "" means no tag."""
    if bridge not in ("", "no") or tunnel not in GROUND_TUNNELS:
        return True
    if layer == "":
        return False
    try:
        return float(layer) != 0
    except ValueError:
        return True                 # such as "1;2": not plainly at ground level


def table_from_ways(ways, wanted: np.ndarray) -> dict:
    """Arrays for the wanted way IDs, from a frame with one row per way and a
    column "id". Every wanted ID must be present."""
    from pipeline.pbf import tag_values

    wanted = np.unique(np.asarray(wanted, dtype=np.int64))
    ways = ways[ways["id"].isin(wanted)].drop_duplicates("id").sort_values("id")
    found = ways["id"].to_numpy(dtype=np.int64)
    if len(found) != len(wanted):
        missing = np.setdiff1d(wanted, found)
        raise NetworkError(
            f"{len(missing):,} of the walk network's {len(wanted):,} ways are not in the tag "
            f"read, such as {', '.join(map(str, missing[:5].tolist()))}")
    table = {"way_id": wanted}
    for tag in TAGS:
        values = tag_values(ways, tag)
        table[tag] = np.array(["" if v is None or v != v else str(v) for v in values], dtype=str)
    return table


def read_ways(path: Path, bounds: list | None = None):
    """One row per way, with the level tags, read by pyrosm."""
    try:
        from pyrosm import OSM
    except ImportError as exc:
        raise NetworkError("pyrosm is not installed in this Python environment") from exc
    extract = (OSM(str(path), bounding_box=bounds, keep_metadata=False) if bounds
               else OSM(str(path), keep_metadata=False))
    # nodes=False gives one row per way, not one per node-to-node segment.
    return extract.get_network(network_type="all", nodes=False,
                               extra_attributes=["layer", "covered"],
                               tags_to_keep=["highway", "bridge", "tunnel"])


def table_fingerprint(table: dict) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(table["way_id"], dtype=np.int64).tobytes())
    for tag in TAGS:
        digest.update(json.dumps(table[tag].tolist(), ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


class WayTags:
    def __init__(self, table: dict, metadata: dict):
        self.table, self.metadata = table, metadata
        self.way_id = table["way_id"]
        self.fingerprint = metadata["fingerprint"]
        self.graph_fingerprint = metadata["graph_fingerprint"]
        self._blocked = np.array(
            [is_off_ground(b, t, l) for b, t, l in zip(
                table["bridge"].tolist(), table["tunnel"].tolist(), table["layer"].tolist())],
            dtype=bool)

    def blocks_snap(self, way_ids: np.ndarray) -> np.ndarray:
        index = np.searchsorted(self.way_id, way_ids)
        index = np.minimum(index, len(self.way_id) - 1)
        if not np.array_equal(self.way_id[index], way_ids):
            raise NetworkError("a way in the walk network has no entry in the way tags")
        return self._blocked[index]

    @property
    def blocked_count(self) -> int:
        return int(self._blocked.sum())

    @classmethod
    def create(cls, table: dict, graph_fingerprint: str, extra: dict | None = None) -> "WayTags":
        metadata = {**(extra or {}), "graph_fingerprint": graph_fingerprint,
                    "ways": int(len(table["way_id"])), "fingerprint": table_fingerprint(table)}
        return cls(table, metadata)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "wb") as handle:
            np.savez_compressed(handle, metadata=np.array(json.dumps(self.metadata)), **self.table)
        os.replace(temporary, path)

    @classmethod
    def load(cls, path: Path) -> "WayTags":
        if not path.is_file():
            raise NetworkError(f"no way tags at {path}\nBuild them with "
                               "pipeline/04_network.py --way-tags")
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(stored["metadata"].item())
            table = {name: stored[name] for name in ("way_id", *TAGS)}
        if table_fingerprint(table) != metadata["fingerprint"]:
            raise NetworkError(f"{path} is damaged: its contents do not match its fingerprint")
        return cls(table, metadata)


def build_way_tags(config, network) -> WayTags:
    """Read the tags from the extract that the walk network was built from."""
    from pipeline.pbf import check_md5

    meta = network.metadata
    if meta.get("source") != "pbf":
        raise NetworkError("the way tags can only be read for a walk network built from a PBF")
    path = config.path(config.data["network"]["pbf"]["path"])
    if not path.is_file():
        raise NetworkError(f"no extract at {path}")
    print("Checking the extract...", flush=True)
    md5 = check_md5(path)
    if md5 != meta["extract_md5"]:
        raise NetworkError(f"{path.name} is not the extract the walk network was built from")

    bounds = list(padded_bbox(meta["query_bbox"], QUERY_MARGIN_M))
    print("Reading way tags with pyrosm...", flush=True)
    ways = read_ways(path, bounds)
    if ways is None or len(ways) == 0:
        raise NetworkError("pyrosm found no ways in the extract")
    print(f"  {len(ways):,} ways read", flush=True)
    return WayTags.create(
        table_from_ways(ways, network.osmid), network.fingerprint,
        {"extract_file": path.name, "extract_md5": md5, "pyrosm_version": version("pyrosm"),
         "attribution": "(c) OpenStreetMap contributors, ODbL"})
