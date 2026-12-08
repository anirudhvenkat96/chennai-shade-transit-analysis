"""Check the NDVI threshold for a city (docs/ahmedabad_threshold_check.md).

Run one job at a time from the repository root:

    python pipeline/threshold_check.py hist    --city ahmedabad --compare chennai
    python pipeline/threshold_check.py share   --city ahmedabad --compare chennai
    python pipeline/threshold_check.py rescore --city ahmedabad --stops cities/ahmedabad.test_stops.csv
    python pipeline/threshold_check.py maps    --city ahmedabad
    python pipeline/threshold_check.py edge    --city ahmedabad
    python pipeline/threshold_check.py maps    --city ahmedabad --sampling edge

Nothing here changes a config or a run. Results go to outputs/{city}/threshold_check/.

hist     NDVI histogram of the study area and of the pixels within 300 m of a street,
         with the thresholds marked, beside the comparison city's street buffer.
share    share of street LENGTH above each threshold, from the NDVI mean within the
         segment buffer of each street (the same sampling as stage 05), city-wide.
rescore  re-score a finished test run at other thresholds from its saved network
         files (no walk, no raster).
edge     rescore the test stops with edge-band sampling (pipeline/edgesample.py) and
         compare with the centre-line results, then score all streets city-wide.
maps     one page per place, with NDVI along the streets that stop scored at 0.25,
         0.30 and 0.35 beside the raw NDVI raster, over satellite imagery.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import REPO_ROOT, ConfigError, load_config  # noqa: E402

THRESHOLDS = (0.20, 0.25, 0.30, 0.35)
MARKED = (0.25, 0.30, 0.35)
BUFFER_M = 300

# Places for the maps: label -> stop whose saved network is drawn.
PLACES = {
    "Law Garden": "brts-gcb38905ba0",
    "CG Road": "amts-3707",
    "Navrangpura": "amts-1107",
    "Paldi": "amts-4598",
    "Vastrapur Lake": "amts-2130",
    "IIM Ahmedabad": "brts-g7812e102cb",
    "Kalupur": "brts-g93b8061622",
    "St. Xaviers English School": "amts-1442",
}


# --- shared ---------------------------------------------------------------

def out_dir(city: str) -> Path:
    path = REPO_ROOT / "outputs" / city / "threshold_check"
    path.mkdir(parents=True, exist_ok=True)
    return path


def city_config(city: str):
    return load_config(city, REPO_ROOT)


def load_network(config):
    from pipeline.network import CityNetwork, graph_path
    return CityNetwork.load(graph_path(config))


def unique_streets(net, bbox):
    """Each street once (the walk graph holds both directions): arrays
    x0, y0, x1, y1 (degrees) and length (m), for streets whose middle is in bbox."""
    iu, iv = net.ends(np.arange(len(net.u)))
    lo, hi = np.minimum(net.u, net.v), np.maximum(net.u, net.v)
    _, first = np.unique(np.column_stack([lo, hi, net.osmid]), axis=0, return_index=True)
    iu, iv, length = iu[first], iv[first], net.length[first]
    x0, y0, x1, y1 = net.x[iu], net.y[iu], net.x[iv], net.y[iv]
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    west, south, east, north = bbox
    keep = (mx >= west) & (mx <= east) & (my >= south) & (my <= north)
    return x0[keep], y0[keep], x1[keep], y1[keep], length[keep]


def read_ndvi(config, bbox=None):
    """(array with NaN for no data, transform). Clipped to bbox if given."""
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(config.path(config.data["ndvi"]["path"])) as raster:
        window = None
        if bbox is not None:
            window = from_bounds(*bbox, transform=raster.transform).round_offsets().round_lengths()
        data = raster.read(1, window=window).astype("float32")
        transform = raster.window_transform(window) if window is not None else raster.transform
        if raster.nodata is not None:
            data[data == raster.nodata] = np.nan
    data[~np.isfinite(data)] = np.nan
    return data, transform


def street_buffer_mask(config, bbox, net, data, transform, buffer_m=BUFFER_M):
    """True for pixels within buffer_m of a street."""
    from rasterio.features import rasterize
    from scipy.ndimage import distance_transform_edt
    from shapely.geometry import LineString
    x0, y0, x1, y1, _ = unique_streets(net, bbox)
    lines = [(LineString([(a, b), (c, d)]), 1) for a, b, c, d in zip(x0, y0, x1, y1)]
    burned = rasterize(lines, out_shape=data.shape, transform=transform, all_touched=True,
                       dtype="uint8")
    lat = (bbox[1] + bbox[3]) / 2
    dy = abs(transform.e) * 111_320
    dx = abs(transform.a) * 111_320 * np.cos(np.radians(lat))
    distance = distance_transform_edt(burned == 0, sampling=(dy, dx))
    return distance <= buffer_m


def stats(values):
    q = np.percentile(values, [5, 10, 25, 50, 75, 90, 95])
    return {"pixels": int(values.size), "mean": float(values.mean()),
            **{f"p{p}": float(v) for p, v in zip((5, 10, 25, 50, 75, 90, 95), q)},
            **{f"above_{t:.2f}": float((values > t).mean() * 100) for t in THRESHOLDS}}


# --- hist -----------------------------------------------------------------

def run_hist(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = []
    for city in [args.city] + ([args.compare] if args.compare else []):
        config = city_config(city)
        bbox = config.data["geo"]["bbox"]
        data, transform = read_ndvi(config, bbox)
        valid = np.isfinite(data)
        print(f"{city}: {data.shape[1]}x{data.shape[0]} px in the study area, "
              f"{valid.mean() * 100:.1f}% with a value")
        series.append((city, "study area", data[valid]))
        mask = street_buffer_mask(config, bbox, load_network(config), data, transform) & valid
        series.append((city, f"{BUFFER_M} m street buffer", data[mask]))
        print(f"   street buffer: {mask.sum() / valid.sum() * 100:.0f}% of the pixels")

    shown = [s for s in series if not (s[0] != args.city and s[1] == "study area")]
    bins = np.arange(-0.2, 1.0001, 0.02)
    fig, axes = plt.subplots(len(shown), 1, figsize=(9, 2.6 * len(shown)), sharex=True)
    for ax, (city, what, values) in zip(axes, shown):
        counts, _ = np.histogram(np.clip(values, -0.2, 0.999), bins=bins)
        ax.bar(bins[:-1], counts / counts.sum() * 100, width=0.02, align="edge", color="#6a8f5a")
        for t, colour in zip(MARKED, ("#e8a33d", "#c23b22", "#6b2fa0")):
            ax.axvline(t, color=colour, lw=1.6, label=f"{t:.2f}: {(values > t).mean() * 100:.1f}% above")
        ax.set_title(f"{city.title()}: {what} (median {np.median(values):.2f})", fontsize=10, loc="left")
        ax.set_ylabel("% of pixels")
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("NDVI (Sentinel-2, 10 m)")
    fig.tight_layout()
    path = out_dir(args.city) / "ndvi_histogram.png"
    fig.savefig(path, dpi=130)
    print("Wrote", path.relative_to(REPO_ROOT))

    path = out_dir(args.city) / "ndvi_histogram.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        keys = list(stats(np.array([0.1, 0.2])).keys())
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["city", "area"] + keys)
        for city, what, values in series:
            s = stats(values)
            writer.writerow([city, what] + [round(s[k], 3) for k in keys])
    print("Wrote", path.relative_to(REPO_ROOT))
    header = f"{'':<34}" + "".join(f"{k:>9}" for k in ("mean", "p10", "p25", "p50", "p75", "p90"))
    print(header)
    for city, what, values in series:
        s = stats(values)
        print(f"{city + ', ' + what:<34}" + "".join(f"{s[k]:>9.3f}" for k in ("mean", "p10", "p25", "p50", "p75", "p90")))


# --- share ----------------------------------------------------------------

def run_share(args) -> None:
    import geopandas as gpd
    from shapely.geometry import LineString

    from pipeline.shade import raster_nodata, sample_mean_ndvi
    rng = np.random.default_rng(1)
    rows = []
    for city in [args.city] + ([args.compare] if args.compare else []):
        config = city_config(city)
        bbox = config.data["geo"]["bbox"]
        x0, y0, x1, y1, length = unique_streets(load_network(config), bbox)
        n = len(length)
        pick = np.sort(rng.choice(n, size=min(n, args.sample), replace=False))
        lines = gpd.GeoSeries([LineString([(x0[i], y0[i]), (x1[i], y1[i])]) for i in pick],
                              crs="EPSG:4326")
        raster = config.path(config.data["ndvi"]["path"])
        nodata = raster_nodata(raster, config.data["ndvi"]["nodata"])
        values = []
        for start in range(0, len(lines), 5000):
            values += sample_mean_ndvi(lines.iloc[start:start + 5000], raster,
                                       config.data["geo"]["utm_epsg"],
                                       config.data["walk"]["segment_buffer_m"], nodata)
            print(f"   {city}: {len(values)}/{len(lines)} streets sampled", flush=True)
        sub = length[pick]
        ok = np.array([v is not None for v in values])
        v = np.array([np.nan if x is None else x for x in values])
        row = {"city": city, "streets_total": n, "streets_sampled": len(pick),
               "km_total": round(float(length.sum()) / 1000), "km_sampled": round(float(sub.sum()) / 1000),
               "no_value_pct": round(float((~ok).mean() * 100), 2),
               "mean_ndvi_length_weighted": round(float(np.nansum(v * sub) / sub[ok].sum()), 3)}
        for t in THRESHOLDS:
            row[f"above_{t:.2f}"] = round(float(sub[ok & (v > t)].sum() / sub[ok].sum() * 100), 1)
        rows.append(row)
    path = out_dir(args.city) / "street_share.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", path.relative_to(REPO_ROOT))
    print(f"{'city':<10}{'streets':>9}{'sampled':>9}{'km':>7}{'mean':>7}" +
          "".join(f"{'>' + format(t, '.2f'):>8}" for t in THRESHOLDS))
    for r in rows:
        print(f"{r['city']:<10}{r['streets_total']:>9}{r['streets_sampled']:>9}{r['km_total']:>7}"
              f"{r['mean_ndvi_length_weighted']:>7.3f}" +
              "".join(f"{r[f'above_{t:.2f}']:>7.1f}%" for t in THRESHOLDS))


# --- rescore --------------------------------------------------------------

def read_run(city: str, stops_csv: Path) -> Path:
    return REPO_ROOT / "outputs" / city / "run" / f"test-{stops_csv.name[:-4]}" / "current"


def rescore_stop(path: Path, thresholds) -> dict:
    """Length-weighted share of scored street length above each threshold, from a
    stop's saved network file (streets without NDVI are left out, as in the run)."""
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    rows = [(f["properties"]["length_reached_m"], f["properties"]["mean_ndvi"]) for f in features
            if f["properties"]["mean_ndvi"] is not None]
    total = sum(length for length, _ in rows)
    return {t: round(sum(length for length, v in rows if v > t) / total * 100, 1) for t in thresholds}


def run_rescore(args) -> None:
    stops_csv = Path(args.stops)
    run = read_run(args.city, stops_csv)
    names = {r["stop_id"]: r for r in csv.DictReader(stops_csv.open(encoding="utf-8"))}
    logged = {r["stop_id"]: r for r in csv.DictReader((run / "analysis_log.csv").open(encoding="utf-8"))}
    thresholds = (0.20, 0.25, 0.30, 0.35)
    table, worst = [], 0.0
    for stop_id, row in logged.items():
        if row["status"] != "success":
            continue
        scores = rescore_stop(run / "networks" / row["network_file"], thresholds)
        worst = max(worst, abs(scores[0.30] - float(row["shade_score"])))
        table.append({"stop_id": stop_id, "mode": row["mode"], "name": names[stop_id]["name"],
                      "mean_ndvi": float(row["mean_ndvi"]),
                      **{f"s{t:.2f}": scores[t] for t in thresholds}, "logged": float(row["shade_score"])})
    print(f"{len(table)} stops rescored. Largest difference between the 0.30 rescore and the "
          f"logged score: {worst:.1f} points.")
    table.sort(key=lambda r: (r["s0.30"], r["name"]))
    path = out_dir(args.city) / "rescore.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print("Wrote", path.relative_to(REPO_ROOT))

    low = [r for r in table if r["s0.30"] < 1.0]
    extra = [r for r in table if r["name"] in ("Law Garden", "Commerce College", "Akshardham")]
    print(f"\nStops under 1% at 0.30 ({sum(r['s0.30'] == 0 for r in low)} exactly 0) and three known stops:")
    print(f"{'stop':<34}{'mode':<7}{'mean':>6}" + "".join(f"{t:>7.2f}" for t in thresholds))
    for r in low + extra:
        print(f"{r['name'][:33]:<34}{r['mode']:<7}{r['mean_ndvi']:>6.3f}" +
              "".join(f"{r[f's{t:.2f}']:>6.1f}%" for t in thresholds))
    print("\nMean over all stops: " + ", ".join(
        f"{t:.2f}: {np.mean([r[f's{t:.2f}'] for r in table]):.1f}%" for t in thresholds))
    zero_at = {t: sum(r[f's{t:.2f}'] < 1 for r in table) for t in thresholds}
    print("Stops under 1%: " + ", ".join(f"{t:.2f}: {n}" for t, n in zero_at.items()))


# --- edge sampling ----------------------------------------------------------

EDGE_SCENARIOS = {"edge": {}, "edge, max of sides": {"combine": "max"},
                  "edge, band 5 m": {"band_m": 5}, "edge, band 12 m": {"band_m": 12}}
EDGE_PLACES = ("IIM Ahmedabad", "Law Garden", "CG Road", "Navrangpura", "Kalupur")


def make_sampler(config, overrides=None, bounds=None):
    from pipeline.edgesample import EdgeSampler, RoadWidths, road_widths_path, sampling_settings
    walk = {**config.data["walk"], "sampling": {**(config.data["walk"].get("sampling") or {}),
                                                "method": "edge", **(overrides or {})}}
    return EdgeSampler(config.path(config.data["ndvi"]["path"]), config.data["geo"]["utm_epsg"],
                       RoadWidths.load(road_widths_path(config)), sampling_settings(walk), bounds)


def edge_values(sampler, features) -> list:
    """Edge-band NDVI for the features of a saved network file."""
    import geopandas as gpd
    from shapely.geometry import shape
    lines = gpd.GeoSeries([shape(f["geometry"]) for f in features], crs="EPSG:4326")
    return sampler.sample(lines, [f["properties"]["osmid"] for f in features])


def share_above(lengths, values, thresholds) -> dict:
    ok = [(l, v) for l, v in zip(lengths, values) if v is not None]
    total = sum(l for l, _ in ok)
    return {t: round(sum(l for l, v in ok if v > t) / total * 100, 1) for t in thresholds}


def run_edge(args) -> None:
    config = city_config(args.city)
    stops_csv = Path(args.stops)
    run = read_run(args.city, stops_csv)
    names = {r["stop_id"]: r for r in csv.DictReader(stops_csv.open(encoding="utf-8"))}
    logged = {r["stop_id"]: r for r in csv.DictReader((run / "analysis_log.csv").open(encoding="utf-8"))}
    samplers = {name: make_sampler(config, o) for name, o in EDGE_SCENARIOS.items()}
    thresholds = MARKED
    table = []
    for stop_id, row in logged.items():
        if row["status"] != "success":
            continue
        features = json.loads((run / "networks" / row["network_file"]).read_text(encoding="utf-8"))["features"]
        lengths = [f["properties"]["length_reached_m"] for f in features]
        out = {"stop_id": stop_id, "mode": row["mode"], "name": names[stop_id]["name"],
               "centre": share_above(lengths, [f["properties"]["mean_ndvi"] for f in features], thresholds),
               "centre_mean": float(row["mean_ndvi"])}
        for name, sampler in samplers.items():
            values = edge_values(sampler, features)
            out[name] = share_above(lengths, values, thresholds)
            out[name + "_mean"] = float(np.average([v for v in values if v is not None],
                                                   weights=[l for l, v in zip(lengths, values) if v is not None]))
        table.append(out)
    path = out_dir(args.city) / "edge_rescore.csv"
    methods = ["centre"] + list(EDGE_SCENARIOS)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["stop_id", "mode", "name"] + [f"{m} {t:.2f}" for m in methods for t in thresholds])
        for r in table:
            writer.writerow([r["stop_id"], r["mode"], r["name"]] + [r[m][t] for m in methods for t in thresholds])
    print("Wrote", path.relative_to(REPO_ROOT))

    print("\nMean over the 50 test stops (share of street length above the threshold):")
    print(f"{'method':<22}" + "".join(f"{t:>8.2f}" for t in thresholds) + f"{'stops<1% @.30':>16}")
    for m in methods:
        print(f"{m:<22}" + "".join(f"{np.mean([r[m][t] for r in table]):>7.1f}%" for t in thresholds)
              + f"{sum(r[m][0.30] < 1 for r in table):>16}")
    shown = ["centre", "edge", "edge, max of sides"]
    low = sorted([r for r in table if r["centre"][0.30] < 1.0], key=lambda r: (r["centre"][0.30], r["name"]))
    extra = [r for r in table if r["name"] in ("Law Garden", "Commerce College", "Akshardham",
                                               "Himmatlal Park")]
    print(f"\n{'stop':<30}" + "".join(f"{m[:14]:^26}" for m in shown))
    print(f"{'':<30}" + ("".join(f"{t:>8.2f}" for t in thresholds) + "  ") * len(shown))
    for r in low + extra:
        print(f"{r['name'][:29]:<30}" + "  ".join(
            "".join(f"{r[m][t]:>7.1f}%" for t in thresholds) for m in shown))
    print("\nMean NDVI over reached street length: centre {:.3f}, edge {:.3f}".format(
        np.mean([r["centre_mean"] for r in table]), np.mean([r["edge_mean"] for r in table])))

    # City-wide, all streets (straight node-to-node lines, the whole network).
    import geopandas as gpd
    from shapely.geometry import LineString
    net = load_network(config)
    bbox = config.data["geo"]["bbox"]
    iu, iv = net.ends(np.arange(len(net.u)))
    lo, hi = np.minimum(net.u, net.v), np.maximum(net.u, net.v)
    _, first = np.unique(np.column_stack([lo, hi, net.osmid]), axis=0, return_index=True)
    x0, y0, x1, y1 = net.x[iu[first]], net.y[iu[first]], net.x[iv[first]], net.y[iv[first]]
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    keep = (mx >= bbox[0]) & (mx <= bbox[2]) & (my >= bbox[1]) & (my <= bbox[3])
    first = first[keep]
    lines = gpd.GeoSeries([LineString([(a, b), (c, d)]) for a, b, c, d in
                           zip(x0[keep], y0[keep], x1[keep], y1[keep])], crs="EPSG:4326")
    lengths = net.length[first]
    ids = [[int(w)] for w in net.osmid[first]]
    print(f"\nCity-wide, all {len(lines):,} streets in the study area, {lengths.sum() / 1000:,.0f} km:")
    for name in ("edge", "edge, max of sides"):
        shares = share_above(lengths, samplers[name].sample(lines, ids), (0.20,) + thresholds)
        print(f"  {name:<20}" + "".join(f"  >{t:.2f}: {shares[t]:>5.1f}%" for t in shares))
    print("  centre line (earlier run): >0.20: 45.2%  >0.25: 31.7%  >0.30: 22.0%  >0.35: 15.2%")


# --- maps -----------------------------------------------------------------

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="strict-origin-when-cross-origin">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
      integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
        integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<style>
  html, body { height: 100%; margin: 0; font: 13px/1.4 system-ui, sans-serif; }
  header { height: 44px; padding: 4px 12px; box-sizing: border-box; background: #fff; }
  header b { font-size: 15px; }
  #grid { display: grid; grid-template: 1fr 1fr / 1fr 1fr; gap: 3px; height: calc(100% - 44px); }
  .m { position: relative; }
  .m > div.map { position: absolute; inset: 0; }
  .tag { position: absolute; z-index: 1000; top: 8px; left: 50px; background: #fff; padding: 3px 8px;
         border-radius: 4px; box-shadow: 0 1px 4px rgba(0,0,0,.4); font-weight: 600; }
  .ramp { display: inline-block; width: 110px; height: 9px; vertical-align: middle;
          background: linear-gradient(90deg,#a50026,#f46d43,#fee08b,#a6d96a,#1a9850); }
</style></head>
<body>
<header><b>__LABEL__</b> &nbsp; stop: __STOP__ &nbsp; (__NOTE__) &nbsp;
  The streets drawn are the ones this stop scored (a 600 m walk).</header>
<div id="grid">
  <div class="m"><div class="map" id="m0"></div><div class="tag">NDVI raster &nbsp;<span class="ramp"></span> 0 to 0.6</div></div>
  <div class="m"><div class="map" id="m1"></div><div class="tag" id="t1"></div></div>
  <div class="m"><div class="map" id="m2"></div><div class="tag" id="t2"></div></div>
  <div class="m"><div class="map" id="m3"></div><div class="tag" id="t3"></div></div>
</div>
<script>
const D = __DATA__;
const maps = [];
const sat = () => L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
  { maxZoom: 19, attribution: "Imagery &copy; Esri" });
D.panels.forEach((p, i) => {
  const map = L.map("m" + i, { preferCanvas: true, zoomSnap: 0.25 });
  sat().addTo(map);
  if (i === 0) {
    L.imageOverlay(D.image, D.bounds, { opacity: 0.72 }).addTo(map);
  } else {
    D.streets.forEach(([pieces, ndvi, len, old]) => {
      const on = ndvi !== null && ndvi > p.t;
      L.polyline(pieces, { color: on ? "#18e84a" : "#ff2a2a", weight: 4, opacity: 0.95 })
        .bindTooltip("NDVI " + (ndvi === null ? "none" : ndvi.toFixed(3)) +
        (old !== null && old !== ndvi ? " (centre line " + old.toFixed(3) + ")" : "") + ", " + len + " m", { sticky: true })
        .addTo(map);
    });
    document.getElementById("t" + i).textContent =
      "NDVI > " + p.t.toFixed(2) + ": green " + p.share + "% of street length";
  }
  L.circleMarker(D.stop, { radius: 7, color: "#000", weight: 2, fillColor: "#ffd400", fillOpacity: 1 })
    .bindTooltip("Stop").addTo(map);
  map.fitBounds(D.bounds);
  maps.push(map);
});
let busy = false;
maps.forEach((m, i) => m.on("move", () => {
  if (busy) return; busy = true;
  maps.forEach((o, j) => { if (j !== i) o.setView(m.getCenter(), m.getZoom(), { animate: false }); });
  busy = false;
}));
</script></body></html>
"""


def raster_png(config, lon, lat, half_m):
    """(data URL, [[south, west], [north, east]]) of the NDVI around a point."""
    import matplotlib
    from PIL import Image
    degrees_lat = half_m / 111_320
    degrees_lon = half_m / (111_320 * np.cos(np.radians(lat)))
    box = (lon - degrees_lon, lat - degrees_lat, lon + degrees_lon, lat + degrees_lat)
    data, transform = read_ndvi(config, box)
    rgba = matplotlib.colormaps["RdYlGn"](np.clip(data / 0.6, 0, 1))
    rgba[~np.isfinite(data), 3] = 0
    image = Image.fromarray((rgba * 255).astype("uint8"))
    image = image.resize((image.width * 3, image.height * 3), Image.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    west, north = transform * (0, 0)
    east, south = transform * (data.shape[1], data.shape[0])
    return ("data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
            [[south, west], [north, east]])


def run_maps(args) -> None:
    config = city_config(args.city)
    edge = args.sampling == "edge"
    sampler = make_sampler(config) if edge else None
    stops_csv = Path(args.stops)
    run = read_run(args.city, stops_csv)
    names = {r["stop_id"]: r for r in csv.DictReader(stops_csv.open(encoding="utf-8"))}
    logged = {r["stop_id"]: r for r in csv.DictReader((run / "analysis_log.csv").open(encoding="utf-8"))}
    folder = out_dir(args.city) / ("maps_edge" if edge else "maps")
    folder.mkdir(exist_ok=True)
    index = []
    for label, stop_id in PLACES.items():
        if edge and label not in EDGE_PLACES:
            continue
        row = logged[stop_id]
        lon, lat = float(row["lon"]), float(row["lat"])
        features = json.loads((run / "networks" / row["network_file"]).read_text(encoding="utf-8"))["features"]
        centre = [f["properties"]["mean_ndvi"] for f in features]
        values = edge_values(sampler, features) if edge else centre
        streets = [[[[y, x] for x, y in f["geometry"]["coordinates"]] if f["geometry"]["type"] == "LineString"
                    else [[[y, x] for x, y in part] for part in f["geometry"]["coordinates"]],
                    value, round(f["properties"]["length_reached_m"]), old]
                   for f, value, old in zip(features, values, centre)]
        scores = share_above([f["properties"]["length_reached_m"] for f in features], values, MARKED)
        image, bounds = raster_png(config, lon, lat, 900)
        data = {"stop": [lat, lon], "image": image, "bounds": bounds, "streets": streets,
                "panels": [{"t": None}] + [{"t": t, "share": scores[t]} for t in MARKED]}
        text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        note = (f"{names[stop_id]['mode'].upper()}; centre-line score {row['shade_score']}% at "
                f"{config.data['ndvi']['threshold']}; mean NDVI {row['mean_ndvi']}"
                + ("; EDGE-BAND sampling shown" if edge else ""))
        page = (PAGE.replace("__TITLE__", html.escape(f"{label} NDVI check"))
                .replace("__LABEL__", html.escape(label))
                .replace("__STOP__", html.escape(names[stop_id]["name"]))
                .replace("__NOTE__", html.escape(note)).replace("__DATA__", text))
        name = "".join(c if c.isalnum() else "_" for c in label.lower()).strip("_") + ".html"
        (folder / name).write_text(page, encoding="utf-8")
        index.append((label, name, names[stop_id]["name"], scores))
        print(f"  {label:<28}{names[stop_id]['name']:<34}" +
              "  ".join(f"{t:.2f}: {scores[t]:>5.1f}%" for t in MARKED))
    items = "".join(f'<li><a href="{n}">{html.escape(label)}</a> ({html.escape(s)}): '
                    + ", ".join(f"{t:.2f}: {sc[t]}%" for t in MARKED) + "</li>"
                    for label, n, s, sc in index)
    (folder / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Threshold check maps</title>"
        "<body style='font:15px system-ui;margin:24px'><h2>NDVI threshold spot checks</h2>"
        f"<ul>{items}</ul></body>", encoding="utf-8")
    print("Wrote", (folder / "index.html").relative_to(REPO_ROOT), "and", len(index), "pages")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("job", choices=["hist", "share", "rescore", "edge", "maps"])
    parser.add_argument("--sampling", choices=["centre", "edge"], default="centre",
                        help="maps: how NDVI is read along streets (default %(default)s)")
    parser.add_argument("--city", required=True)
    parser.add_argument("--compare", help="a second city to show beside the first")
    parser.add_argument("--stops", default=None, help="the test stops CSV (rescore, maps)")
    parser.add_argument("--sample", type=int, default=40000,
                        help="share: streets to sample per city (default %(default)s)")
    args = parser.parse_args(argv)
    if args.stops is None:
        args.stops = f"cities/{args.city}.test_stops.csv"
    try:
        {"hist": run_hist, "share": run_share, "rescore": run_rescore,
         "edge": run_edge, "maps": run_maps}[args.job](args)
    except ConfigError as error:
        print(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
