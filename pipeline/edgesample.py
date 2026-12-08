"""Edge-band NDVI sampling (walk.sampling.method: edge).

The centre-line method (walk.segment_buffer_m) averages NDVI within a few metres
of a street's centre line. On a wide road that is mostly carriageway, while people
walk along the edges, under the trees. The edge method samples a band on each side
of the street instead, from the kerb (the road's half-width) outwards:

    centre line | carriageway | kerb |<-- band_m -->|

The half-width comes from the OSM `width` or `lanes` tag where there is one,
otherwise from a default by highway type. Those tags are read from the PBF into
data/{city}/interim/road_widths.npz (python pipeline/04_network.py --road-widths).

NDVI is read by bilinear interpolation at points spread over each band, not by
zonal statistics: a 10 m pixel is wider than most bands, so counting every pixel
a band touches would read the carriageway again.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np

from pipeline.network import NetworkError

TAGS = ("highway", "width", "lanes", "oneway")

# Carriageway width in metres, both directions together, by highway type. Where
# OSM maps a divided road as two one-way ways, each way is one carriageway.
DEFAULT_WIDTH_M = {
    "motorway": 16, "trunk": 16, "primary": 14, "secondary": 11, "tertiary": 8,
    "unclassified": 6, "residential": 6, "living_street": 5, "service": 4,
    "track": 3, "pedestrian": 3, "footway": 2, "path": 2, "cycleway": 2, "steps": 2,
}
DEFAULTS = {"band_m": 8.0, "min_offset_m": 3.0, "step_m": 3.0, "combine": "mean",
            "lane_width_m": 3.25, "oneway_factor": 0.65, "fallback_width_m": 6.0,
            "across_points": 4}


def road_widths_path(config) -> Path:
    return config.root / "data" / config.city_id / "interim" / "road_widths.npz"


def sampling_settings(walk: dict) -> dict:
    """The walk.sampling section with defaults filled in (method 'centre' if absent)."""
    section = dict(walk.get("sampling") or {})
    method = section.pop("method", "centre")
    widths = {**DEFAULT_WIDTH_M, **(section.pop("default_width_m", None) or {})}
    return {"method": method, **DEFAULTS, **section, "default_width_m": widths}


def _number(text) -> float | None:
    """The first number in an OSM width/lanes value such as '12', '12 m', '3;4'."""
    match = re.match(r"\s*(\d+(?:[.,]\d+)?)", str(text or ""))
    return float(match.group(1).replace(",", ".")) if match else None


def read_road_table(config, network) -> tuple[dict, dict]:
    """highway, width, lanes and oneway for every way in the walk network, read from
    the extract it was built from. Returns (table, metadata)."""
    from importlib.metadata import version

    from pipeline.pbf import check_md5, tag_values
    from pipeline.waytags import QUERY_MARGIN_M, padded_bbox
    meta = network.metadata
    if meta.get("source") != "pbf":
        raise NetworkError("road widths can only be read for a walk network built from a PBF")
    path = config.path(config.data["network"]["pbf"]["path"])
    if check_md5(path) != meta["extract_md5"]:
        raise NetworkError(f"{path.name} is not the extract the walk network was built from")
    from pyrosm import OSM
    bounds = list(padded_bbox(meta["query_bbox"], QUERY_MARGIN_M))
    print("Reading road tags with pyrosm...", flush=True)
    ways = OSM(str(path), bounding_box=bounds, keep_metadata=False).get_network(
        network_type="all", nodes=False, extra_attributes=["width", "lanes", "oneway"])
    wanted = np.unique(np.asarray(network.osmid, dtype=np.int64))
    ways = ways[ways["id"].isin(wanted)].drop_duplicates("id").sort_values("id")
    found = ways["id"].to_numpy(dtype=np.int64)
    if len(found) != len(wanted):
        raise NetworkError(f"{len(wanted) - len(found):,} walk-network ways are not in the tag read")
    table = {"way_id": wanted}
    for tag in TAGS:
        values = tag_values(ways, tag)
        table[tag] = np.array(["" if v is None or v != v else str(v) for v in values], dtype=str)
    return table, {"extract_md5": meta["extract_md5"], "graph_fingerprint": network.fingerprint,
                   "pyrosm_version": version("pyrosm"), "ways": int(len(wanted)),
                   "attribution": "(c) OpenStreetMap contributors, ODbL"}


def save_road_table(path: Path, table: dict, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, metadata=np.array(json.dumps(metadata)), **table)
    os.replace(temporary, path)


class RoadWidths:
    def __init__(self, table: dict, metadata: dict):
        self.table, self.metadata = table, metadata
        self.way_id = table["way_id"]

    @classmethod
    def load(cls, path: Path) -> "RoadWidths":
        if not path.is_file():
            raise NetworkError(f"no road widths at {path}\nBuild them with "
                               "pipeline/04_network.py --road-widths")
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(stored["metadata"].item())
            table = {name: stored[name] for name in ("way_id", *TAGS)}
        return cls(table, metadata)

    @property
    def fingerprint(self) -> str:
        return self.metadata["graph_fingerprint"] + ":" + self.metadata["extract_md5"]

    def half_width(self, way_ids, settings: dict) -> float:
        """Half the carriageway width of the widest of these ways, in metres."""
        best = 0.0
        for way in way_ids:
            i = int(np.searchsorted(self.way_id, way))
            if i >= len(self.way_id) or self.way_id[i] != way:
                continue
            best = max(best, self._width(i, settings) / 2)
        return best or settings["fallback_width_m"] / 2

    def _width(self, i: int, settings: dict) -> float:
        oneway = self.table["oneway"][i] in ("yes", "true", "1", "-1")
        width = _number(self.table["width"][i])
        if width:                       # a mapped width is the road surface's width
            return width
        lanes = _number(self.table["lanes"][i])
        if lanes:                       # lanes on a two-way way count both directions
            return lanes * settings["lane_width_m"]
        base = settings["default_width_m"].get(self.table["highway"][i], settings["fallback_width_m"])
        return base * settings["oneway_factor"] if oneway else base


class EdgeSampler:
    """NDVI for streets by sampling a band along each side, outside the kerb."""

    def __init__(self, raster_path, utm_epsg: int, roads: RoadWidths, settings: dict,
                 bounds: tuple | None = None):
        import rasterio
        from pyproj import Transformer
        from rasterio.windows import from_bounds
        self.roads, self.settings, self.utm_epsg = roads, settings, utm_epsg
        with rasterio.open(raster_path) as raster:
            window = None
            if bounds is not None:
                window = from_bounds(*bounds, transform=raster.transform).round_offsets().round_lengths()
            self.data = raster.read(1, window=window).astype("float32")
            self.transform = raster.window_transform(window) if window is not None else raster.transform
            if raster.nodata is not None:
                self.data[self.data == raster.nodata] = np.nan
        self.data[~np.isfinite(self.data)] = np.nan
        self.inverse = ~self.transform
        self.to_utm = Transformer.from_crs(4326, utm_epsg, always_xy=True)
        self.to_ll = Transformer.from_crs(utm_epsg, 4326, always_xy=True)

    def _values(self, x, y) -> np.ndarray:
        """Bilinear NDVI at UTM points (NaN outside the raster or on no data)."""
        from scipy.ndimage import map_coordinates
        lon, lat = self.to_ll.transform(x, y)
        col, row = self.inverse * (np.asarray(lon), np.asarray(lat))
        return map_coordinates(self.data, [row - 0.5, col - 0.5], order=1, mode="constant",
                               cval=np.nan)

    def sample(self, lines, way_ids: list) -> list:
        """Mean NDVI in the side bands of each line, or None where there is none.

        `lines` is a GeoSeries in EPSG:4326, `way_ids` a list of OSM way ID lists."""
        import shapely
        s = self.settings
        utm = lines.to_crs(f"EPSG:{self.utm_epsg}").values
        half = np.array([self.roads.half_width(ids, s) for ids in way_ids])
        inner = np.maximum(half, s["min_offset_m"])
        length = shapely.length(utm)
        along = np.maximum(1, np.ceil(length / s["step_m"]).astype(int))
        index = np.repeat(np.arange(len(utm)), along)
        first = np.cumsum(along) - along
        k = np.arange(len(index)) - np.repeat(first, along)
        distance = (k + 0.5) / along[index] * length[index]
        geoms = utm[index]
        p = shapely.line_interpolate_point(geoms, distance)
        a = shapely.line_interpolate_point(geoms, np.maximum(distance - 0.5, 0))
        b = shapely.line_interpolate_point(geoms, np.minimum(distance + 0.5, length[index]))
        px, py = shapely.get_x(p), shapely.get_y(p)
        tx, ty = shapely.get_x(b) - shapely.get_x(a), shapely.get_y(b) - shapely.get_y(a)
        norm = np.hypot(tx, ty)
        ok = norm > 0
        nx, ny = np.where(ok, -ty / np.where(ok, norm, 1), 0), np.where(ok, tx / np.where(ok, norm, 1), 0)

        n = s["across_points"]
        steps = (np.arange(n) + 0.5) / n * s["band_m"]
        sums = {+1: np.zeros(len(utm)), -1: np.zeros(len(utm))}
        counts = {+1: np.zeros(len(utm)), -1: np.zeros(len(utm))}
        for side in (+1, -1):
            for step in steps:
                off = (inner[index] + step) * side
                v = self._values(px + nx * off, py + ny * off)
                good = ok & np.isfinite(v)
                np.add.at(sums[side], index[good], v[good])
                np.add.at(counts[side], index[good], 1)
        if s["combine"] == "max":
            with np.errstate(invalid="ignore", divide="ignore"):
                means = np.stack([sums[d] / counts[d] for d in (+1, -1)])
            value = np.fmax(means[0], means[1])         # fmax ignores a side with no data
        else:
            total = counts[+1] + counts[-1]
            with np.errstate(invalid="ignore", divide="ignore"):
                value = (sums[+1] + sums[-1]) / total
        return [None if not math.isfinite(v) else float(v) for v in value]
