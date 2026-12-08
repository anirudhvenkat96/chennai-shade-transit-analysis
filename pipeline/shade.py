"""NDVI sampling and shade scoring for one stop.

Built so far:

    walk.method            bbox or network   network walks 600 m (step 6); it needs
                                             undirected and trim_at_limit true
    walk.undirected        false or true     true counts each street once (step 5b)
    walk.missing_segment   zero or exclude   exclude leaves a segment without NDVI
                                             out of the score (step 5b)
    walk.score_weighting   segment or length  length weights each street by its reached
                                             length (step 7); it needs the network
                                             method

April 2026, and run 5a, used bbox, false, zero and segment. Other values are
refused, so a run can never claim a method it did not use.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import osmnx as ox
import rasterio
import rasterstats
from shapely.geometry import mapping

from pipeline.runlog import HELD_OUT_FLAG, StopResult

SHADED_COLOUR = "#2d7a3a"
UNSHADED_COLOUR = "#cc3300"
NO_DATA_COLOUR = "#8c8c8c"      # segments left out of the score (`exclude` only)
# Passed when neither the config nor the raster declares a nodata value, as in
# April. NDVI lies between -1 and 1, so no real pixel has this value. NaN
# pixels are ignored by rasterstats whatever the value.
FALLBACK_NODATA = -9999
# Step 6 diagnostics that mark a stop for review. They never change a score.
FLAGS = ("far_snap", "far_scored", "walk_ends_early", "ambiguous_side", "level_rule_applied",
         HELD_OUT_FLAG)

SUPPORTED = {"method": ("bbox", "network"), "undirected": (False, True),
             "missing_segment": ("zero", "exclude"), "score_weighting": ("segment", "length")}


class UnsupportedMethod(Exception):
    """The config asks for a method that is not built yet."""


def is_limited(length_reached_m: float, scored_segments: int, rules: dict) -> bool:
    """True if a stop has too little walk network for averages and rankings.
    Its score is still kept and published, with a caveat."""
    return (length_reached_m < rules["min_length_m"]
            or scored_segments < rules["min_scored_segments"])


def check_supported(walk: dict) -> None:
    wrong = [f"  walk.{key} = {walk[key]!r} (only "
             f"{' or '.join(repr(v) for v in allowed)})"
             for key, allowed in SUPPORTED.items() if walk[key] not in allowed]
    if walk["score_weighting"] == "length" and walk["method"] != "network":
        wrong.append("  walk.score_weighting 'length' needs the network method")
    if walk["method"] == "network":
        wrong += [f"  walk.{key} must be true with the network method"
                  for key in ("undirected", "trim_at_limit") if walk.get(key) is not True]
        wrong += [f"  walk.{key} is needed with the network method"
                  for key in ("snap", "limited_walk") if key not in walk]
    if wrong:
        raise UnsupportedMethod("these method settings are not built yet:\n" + "\n".join(wrong))


def raster_nodata(path, configured):
    """Check the raster, and return the nodata value to sample it with."""
    with rasterio.open(path) as raster:
        if raster.crs is None or raster.crs.to_epsg() != 4326:
            raise UnsupportedMethod(f"the NDVI raster must be in EPSG:4326, not {raster.crs}")
        declared = raster.nodata
    if configured is not None:
        return configured
    return declared if declared is not None else FALLBACK_NODATA


def sample_mean_ndvi(lines, raster_path, utm_epsg: int, buffer_m: float, nodata) -> list:
    """Mean NDVI within buffer_m of each line, or None where there is no value.

    `lines` is a GeoSeries in EPSG:4326.
    """
    buffered = lines.to_crs(f"EPSG:{utm_epsg}").buffer(buffer_m).to_crs("EPSG:4326")
    stats = rasterstats.zonal_stats(buffered, str(raster_path), stats=["mean"], nodata=nodata)
    return [None if s["mean"] is None or math.isnan(s["mean"]) else s["mean"] for s in stats]


def score_segments(values: list, threshold: float, missing_segment: str) -> dict:
    """The score: the share of segments above the threshold.

    A segment without a value (None) is either counted as 0.0, in the score and
    in the mean ("zero", April's method), or left out of both ("exclude").
    segments_total counts every segment either way, so under "exclude" the score
    is a share of segments_total - segments_missing. If no segment is left, the
    score and the mean are None, not 0.
    """
    missing = sum(1 for v in values if v is None)
    if missing_segment == "zero":
        scored = [0.0 if v is None else v for v in values]
        empty = 0.0                      # April's result for a stop with no segments
    elif missing_segment == "exclude":
        scored = [v for v in values if v is not None]
        empty = None
    else:
        raise UnsupportedMethod(f"unknown missing_segment {missing_segment!r}")
    shaded = sum(1 for v in scored if v > threshold)
    return {
        "shade_score": round(shaded / len(scored) * 100, 1) if scored else empty,
        "mean_ndvi": round(float(np.mean(scored)), 4) if scored else empty,
        "segments_total": len(values),
        "segments_shaded": int(shaded),
        "segments_missing": missing,
    }


def score_by_length(lengths: list, values: list, threshold: float,
                    missing_segment: str) -> tuple[float | None, float]:
    """(score, scored metres): the share of street LENGTH above the threshold.

    `lengths` are the reached lengths, in the same order as `values`. A street
    without a value is left out with its length ("exclude"), or counts as
    unshaded ("zero"). With no length left to score, the score is None.
    """
    if missing_segment not in ("zero", "exclude"):
        raise UnsupportedMethod(f"unknown missing_segment {missing_segment!r}")
    total = shaded = 0.0
    for length, value in zip(lengths, values, strict=True):
        if value is None and missing_segment == "exclude":
            continue
        total += length
        if value is not None and value > threshold:
            shaded += length
    return (round(shaded / total * 100, 1) if total else None), total


def street_segments(graph, undirected: bool):
    """The segments to score, as a GeoDataFrame.

    The walk graph holds both directions of a street. Directed (April and 5a),
    each direction is a segment. Undirected, OSMnx merges two edges between the
    same nodes when they have the same OSM way IDs and the same geometry in
    either direction, so each street counts once and parallel streets with
    different geometry stay separate.
    """
    if undirected:
        graph = ox.convert.to_undirected(graph)
    return ox.convert.graph_to_gdfs(graph, nodes=False)


def segment_feature(geometry, value, threshold: float, missing_segment: str) -> dict:
    """One segment of a stop's network file."""
    if value is None and missing_segment == "exclude":
        properties = {"segment_colour": NO_DATA_COLOUR, "mean_ndvi": None,
                      "is_shaded": False, "ndvi_missing": True}
    else:
        filled = 0.0 if value is None else value
        shaded = bool(filled > threshold)
        properties = {"segment_colour": SHADED_COLOUR if shaded else UNSHADED_COLOUR,
                      "mean_ndvi": round(float(filled), 4), "is_shaded": shaded,
                      "ndvi_missing": value is None}
    return {"type": "Feature", "geometry": mapping(geometry), "properties": properties}


class StopAnalyser:
    """Turns one stop into a StopResult. Pass it to RunLog.process_pending."""

    def __init__(self, config, network, way_tags=None, road_widths=None):
        check_supported(config.data["walk"])
        self.network = network
        self.walk = config.data["walk"]
        self.utm_epsg = config.data["geo"]["utm_epsg"]
        self.threshold = config.data["ndvi"]["threshold"]
        self.undirected = self.walk["undirected"]
        self.missing_segment = self.walk["missing_segment"]
        self.weighting = self.walk["score_weighting"]
        self.raster = config.path(config.data["ndvi"]["path"])
        self.nodata = raster_nodata(self.raster, config.data["ndvi"]["nodata"])
        self.walker = None
        if self.walk["method"] == "network":
            from pipeline.netwalk import NetworkWalker
            if way_tags is None:
                raise UnsupportedMethod("the network method needs the way tags")
            self.walker = NetworkWalker(network, way_tags, self.utm_epsg,
                                        self.walk["distance_m"], self.walk["snap"])
            self.overrides = {o["stop_id"]: o["way_id"]
                              for o in config.data.get("snap_overrides", [])}
        self.edge = None
        from pipeline.edgesample import EdgeSampler, sampling_settings
        sampling = sampling_settings(self.walk)
        if sampling["method"] == "edge":
            if road_widths is None:
                raise UnsupportedMethod("edge sampling needs the road widths "
                                        "(pipeline/04_network.py --road-widths)")
            self.edge = EdgeSampler(self.raster, self.utm_epsg, road_widths, sampling)

    def __call__(self, stop: dict) -> StopResult:
        if self.walker is not None:
            return self._network_walk(stop)
        graph = self.network.local_graph(stop["lat"], stop["lon"], self.walk["distance_m"])
        edges = street_segments(graph, self.undirected)
        values = sample_mean_ndvi(edges.geometry, self.raster, self.utm_epsg,
                                  self.walk["segment_buffer_m"], self.nodata)
        features = [segment_feature(geometry, value, self.threshold, self.missing_segment)
                    for geometry, value in zip(edges.geometry, values)]
        return StopResult(network={"type": "FeatureCollection", "features": features},
                          **score_segments(values, self.threshold, self.missing_segment))

    def _network_walk(self, stop: dict) -> StopResult:
        walk = self.walker.walk(stop["lat"], stop["lon"],
                                self.overrides.get(stop.get("stop_id")))
        if not walk.streets:
            raise UnsupportedMethod("the walk reached no street")
        lines = gpd.GeoSeries([s.geometry for s in walk.streets], crs="EPSG:4326")
        # A trimmed street is sampled on its reached pieces only.
        if self.edge is not None:
            values = self.edge.sample(lines, [s.osmids for s in walk.streets])
        else:
            values = sample_mean_ndvi(lines, self.raster, self.utm_epsg,
                                      self.walk["segment_buffer_m"], self.nodata)

        features = []
        for street, geometry, value in zip(walk.streets, lines, values):
            item = segment_feature(geometry, value, self.threshold, self.missing_segment)
            item["properties"].update({
                "street_key": street.key, "osmid": street.osmids,
                "length_full_m": round(street.length_full, 2),
                "length_reached_m": round(street.length_reached, 2),
                "trimmed": street.trimmed, "pieces": len(street.pieces),
                "intervals_m": [[round(a, 2), round(b, 2)] for a, b in street.intervals]})
            features.append(item)

        scored = self.walker.distance_to(
            stop["lat"], stop["lon"], [g for g, v in zip(lines, values)
                                       if v is not None or self.missing_segment == "zero"])
        flag_m = self.walk["snap"]["flag_distance_m"]
        scores = score_segments(values, self.threshold, self.missing_segment)
        segment_score = scores["shade_score"]
        lengths = [s.length_reached for s in walk.streets]
        length_score, scored_m = score_by_length(lengths, values, self.threshold,
                                                 self.missing_segment)
        if self.weighting == "length":
            scores["shade_score"] = length_score
        counted = len(values) - (scores["segments_missing"]
                                 if self.missing_segment == "exclude" else 0)
        diagnostics = {
            **walk.diagnostics,
            "nearest_scored_m": None if scored is None else round(scored, 1),
            "far_scored": scored is None or scored > flag_m,
            # Reached length that has a score, and its shaded part.
            "length_scored_m": round(scored_m, 1),
            "length_shaded_m": round(sum(
                length for length, f in zip(lengths, features)
                if f["properties"]["is_shaded"]), 1),
            # The share of streets, not of length: step 6's score, kept for reference.
            "segment_score": segment_score,
            HELD_OUT_FLAG: is_limited(walk.diagnostics["length_reached_m"], counted,
                                      self.walk["limited_walk"]),
        }
        review = None
        if any(diagnostics[flag] for flag in FLAGS):
            review = {"type": "FeatureCollection", "features": walk.review + [
                {**f, "properties": {"kind": "reached", **f["properties"]}} for f in features]}
        return StopResult(network={"type": "FeatureCollection", "features": features},
                          diagnostics=diagnostics, review=review, **scores)
