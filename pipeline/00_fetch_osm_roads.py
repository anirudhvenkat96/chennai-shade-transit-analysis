"""Fetch a city's major roads from OpenStreetMap, for the AMTS platform merge.

    python pipeline/00_fetch_osm_roads.py --city ahmedabad

Writes data/{city}/raw/{city}-major-roads.geojson: one LineString per way with
highway = trunk, primary, secondary or tertiary (and their _link ramps), inside
the city bbox. (c) OpenStreetMap contributors, ODbL. Public, so it may be committed.
The platform merge uses it to tell whether the line between two platforms crosses
a major road.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from pipeline.osmquery import run_query  # noqa: E402

CLASSES = ("trunk", "primary", "secondary", "tertiary")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--city", required=True)
    parser.add_argument("--margin", type=float, default=0.01, help="degrees added to the bbox")
    args = parser.parse_args(argv)

    config = yaml.safe_load((REPO_ROOT / "cities" / f"{args.city}.yaml").read_text(encoding="utf-8"))
    west, south, east, north = config["geo"]["bbox"]
    m = args.margin
    pattern = "^(" + "|".join(f"{c}|{c}_link" for c in CLASSES) + ")$"
    ql = (f'[out:json][timeout:240];way["highway"~"{pattern}"]'
          f"({south - m},{west - m},{north + m},{east + m});out geom tags;")
    data = run_query(ql)
    features = []
    for way in data["elements"]:
        if way["type"] != "way" or len(way.get("geometry", [])) < 2:
            continue
        tags = way.get("tags", {})
        features.append({
            "type": "Feature",
            "properties": {"@id": f"way/{way['id']}", "highway": tags.get("highway"),
                           "name": tags.get("name", "")},
            "geometry": {"type": "LineString",
                         "coordinates": [[p["lon"], p["lat"]] for p in way["geometry"]]},
        })
    out = REPO_ROOT / "data" / args.city / "raw" / f"{args.city}-major-roads.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(f, ensure_ascii=False, separators=(",", ":")) for f in features)
    out.write_text('{"type":"FeatureCollection","attribution":"(c) OpenStreetMap contributors, ODbL",'
                   f'"retrieved":"{date.today().isoformat()}","features":[\n{lines}\n]}}\n', encoding="utf-8")
    print(f"{len(features)} ways; wrote {out.relative_to(REPO_ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
