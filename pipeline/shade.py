"""NDVI sampling and shade scoring for one stop.

Only April 2026's method is built so far:

    walk.method            bbox      (network: step 6)
    walk.undirected        false     (true: step 5b)
    walk.missing_segment   zero      (exclude: step 5b)
    walk.score_weighting   segment   (length: step 7)

Other values are refused, so a run can never claim a method it did not use.
"""

from __future__ import annotations

import math

import numpy as np
import osmnx as ox
import rasterio
import rasterstats
from shapely.geometry import mapping

from pipeline.runlog import StopResult

SHADED_COLOUR = "#2d7a3a"
UNSHADED_COLOUR = "#cc3300"
# Passed when neither the config nor the raster declares a nodata value, as in
# April. NDVI lies between -1 and 1, so no real pixel has this value. NaN
# pixels are ignored by rasterstats whatever the value.
FALLBACK_NODATA = -9999

APRIL_METHOD = {"method": "bbox", "undirected": False,
                "missing_segment": "zero", "score_weighting": "segment"}
BUILT_IN_STEP = {"method": "step 6", "undirected": "step 5b",
                 "missing_segment": "step 5b", "score_weighting": "step 7"}


class UnsupportedMethod(Exception):
    """The config asks for a method that is not built yet."""


def check_supported(walk: dict) -> None:
    wrong = [f"  walk.{key} = {walk[key]!r} (only {value!r} until {BUILT_IN_STEP[key]})"
             for key, value in APRIL_METHOD.items() if walk[key] != value]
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


def score_april(values: list, threshold: float) -> dict:
    """April's score: the share of segments above the threshold.

    A segment without a value counts as 0.0, in the score and in the mean.
    """
    filled = [0.0 if v is None else v for v in values]
    shaded = sum(1 for v in filled if v > threshold)
    total = len(filled)
    return {
        "shade_score": round(shaded / total * 100, 1) if total else 0.0,
        "mean_ndvi": round(float(np.mean(filled)), 4) if total else 0.0,
        "segments_total": total,
        "segments_shaded": int(shaded),
        "segments_missing": sum(1 for v in values if v is None),
    }


class StopAnalyser:
    """Turns one stop into a StopResult. Pass it to RunLog.process_pending."""

    def __init__(self, config, network):
        check_supported(config.data["walk"])
        self.network = network
        self.walk = config.data["walk"]
        self.utm_epsg = config.data["geo"]["utm_epsg"]
        self.threshold = config.data["ndvi"]["threshold"]
        self.raster = config.path(config.data["ndvi"]["path"])
        self.nodata = raster_nodata(self.raster, config.data["ndvi"]["nodata"])

    def __call__(self, stop: dict) -> StopResult:
        graph = self.network.local_graph(stop["lat"], stop["lon"], self.walk["distance_m"])
        # Both directions of a street are separate segments, as in April.
        edges = ox.convert.graph_to_gdfs(graph, nodes=False)
        values = sample_mean_ndvi(edges.geometry, self.raster, self.utm_epsg,
                                  self.walk["segment_buffer_m"], self.nodata)

        features = []
        for geometry, value in zip(edges.geometry, values):
            filled = 0.0 if value is None else value
            shaded = bool(filled > self.threshold)
            features.append({
                "type": "Feature",
                "geometry": mapping(geometry),
                "properties": {
                    "segment_colour": SHADED_COLOUR if shaded else UNSHADED_COLOUR,
                    "mean_ndvi": round(float(filled), 4),
                    "is_shaded": shaded,
                    "ndvi_missing": value is None,
                },
            })
        return StopResult(network={"type": "FeatureCollection", "features": features},
                          **score_april(values, self.threshold))
