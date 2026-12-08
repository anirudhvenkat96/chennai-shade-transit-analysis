"""Completeness check: how many imported stops have a public GTFS stop nearby.

    python pipeline/00_gtfs_crosscheck.py --city ahmedabad [--radius 50]

Reads outputs/{city}/stations_input.geojson and the stops.txt in a GTFS zip
(downloaded to data/{city}/interim/ if missing; croyla/amd-gtfs, MIT licence).
The feed is a cross-check only, never a source. It reports, per mode:
  - stops with a feed stop within the radius
  - stops without one (listed in the report)
and how many feed stops inside the bbox have no imported stop within the radius.
Writes outputs/{city}/gtfs_crosscheck.md.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from pyproj import Transformer
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
FEED_URL = "https://raw.githubusercontent.com/croyla/amd-gtfs/main/gtfs.zip"


def feed_stops(path: Path) -> pd.DataFrame:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        reply = requests.get(FEED_URL, timeout=120, headers={"User-Agent": "transit-shade-pipeline/1.0"})
        reply.raise_for_status()
        path.write_bytes(reply.content)
    with zipfile.ZipFile(path) as archive:
        with archive.open("stops.txt") as handle:
            return pd.read_csv(io.TextIOWrapper(handle, encoding="utf-8-sig"), dtype=str)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--city", required=True)
    parser.add_argument("--radius", type=float, default=50.0, help="metres")
    args = parser.parse_args(argv)

    config = yaml.safe_load((REPO_ROOT / "cities" / f"{args.city}.yaml").read_text(encoding="utf-8"))
    epsg, bbox = config["geo"]["utm_epsg"], config["geo"]["bbox"]
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)

    stops = json.loads((REPO_ROOT / "outputs" / args.city / "stations_input.geojson")
                       .read_text(encoding="utf-8"))["features"]
    feed = feed_stops(REPO_ROOT / "data" / args.city / "interim" / "amd-gtfs.zip")
    feed["lon"], feed["lat"] = feed["stop_lon"].astype(float), feed["stop_lat"].astype(float)
    feed = feed[feed.lon.between(bbox[0], bbox[2]) & feed.lat.between(bbox[1], bbox[3])].reset_index(drop=True)

    sx, sy = to_utm.transform([f["geometry"]["coordinates"][0] for f in stops],
                              [f["geometry"]["coordinates"][1] for f in stops])
    fx, fy = to_utm.transform(feed.lon.to_numpy(), feed.lat.to_numpy())
    stop_xy, feed_xy = np.column_stack([sx, sy]), np.column_stack([fx, fy])
    to_feed, _ = cKDTree(feed_xy).query(stop_xy)
    to_stop, _ = cKDTree(stop_xy).query(feed_xy)

    modes = [f["properties"]["transit_type"] for f in stops]
    lines = [f"# GTFS cross-check: {config['city']['name']}", "",
             f"Imported stops against the public feed (croyla/amd-gtfs, `stops.txt`, "
             f"{len(feed)} feed stops inside the bbox), radius {args.radius:g} m. "
             "The feed is a cross-check, not a source.", "",
             "| Mode | Stops | With a feed stop within radius | Share | Median distance (m) |",
             "| --- | --- | --- | --- | --- |"]
    print(f"feed stops in bbox: {len(feed)}")
    missing = []
    for mode in dict.fromkeys(modes):
        idx = [i for i, m in enumerate(modes) if m == mode]
        d = to_feed[idx]
        hit = int((d <= args.radius).sum())
        row = (mode, len(idx), hit, f"{100 * hit / len(idx):.1f}%", f"{np.median(d):.0f}")
        lines.append("| " + " | ".join(map(str, row)) + " |")
        print(f"{mode:<6} stops {len(idx):>5}  within {args.radius:g} m of a feed stop: {hit:>5} "
              f"({100 * hit / len(idx):.1f}%)  median {np.median(d):.0f} m")
        missing += [(mode, stops[i]["properties"]["stop_id"], stops[i]["properties"]["stop_name"], d[k])
                    for k, i in enumerate(idx) if d[k] > args.radius]
    reverse = int((to_stop <= args.radius).sum())
    lines += ["", f"Feed stops with an imported stop within {args.radius:g} m: {reverse} of {len(feed)} "
              f"({100 * reverse / len(feed):.1f}%). The rest (the feed's own platforms and stops of "
              "other operators, such as Gandhinagar buses) are not necessarily gaps.", "",
              f"## Imported stops with no feed stop within {args.radius:g} m ({len(missing)})", "",
              "| Mode | Stop ID | Name | Nearest feed stop (m) |", "| --- | --- | --- | --- |"]
    lines += [f"| {m} | {i} | {n} | {d:.0f} |" for m, i, n, d in sorted(missing, key=lambda r: (r[0], -r[3]))]
    print(f"feed stops with an imported stop within {args.radius:g} m: {reverse} of {len(feed)}")
    out = REPO_ROOT / "outputs" / args.city / "gtfs_crosscheck.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
