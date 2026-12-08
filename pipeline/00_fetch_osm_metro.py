"""Fetch a city's open metro stations from OpenStreetMap, one point per station.

Source: the stop nodes of the subway route relations inside the search box.
(c) OpenStreetMap contributors, ODbL. The result is public, so it is written
under data/{city}/raw/ and may be committed.

    python pipeline/00_fetch_osm_metro.py --city ahmedabad

Stops that share a name are one station (an interchange or two platforms). The
station point is the mean of its stop nodes, and its id is the smallest node id,
so the id does not change when a platform is added. Route relations tagged
as planned or under construction are skipped.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
STOP_ROLES = {"stop", "stop_entry_only", "stop_exit_only"}
NOT_OPEN = {"proposed", "construction", "planned", "abandoned", "disused"}
USER_AGENT = "transit-shade-pipeline/1.0 (research; open-data fetch)"


def query(box: list[float]) -> dict:
    west, south, east, north = box
    ql = (f"[out:json][timeout:120];relation[route=subway]({south},{west},{north},{east});"
          "out body;>;out body qt;")
    errors = []
    for url in ENDPOINTS:
        for attempt in range(2):
            try:
                reply = requests.post(url, data={"data": ql}, timeout=180,
                                      headers={"User-Agent": USER_AGENT})
                if reply.status_code == 200:
                    data = reply.json()
                    if data.get("remark"):
                        raise ValueError(f"remark: {data['remark']}")
                    return data
                errors.append(f"{url}: HTTP {reply.status_code}")
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"{url}: {exc}")
            time.sleep(10)
    raise SystemExit("Overpass failed:\n  " + "\n  ".join(errors))


def is_open(tags: dict) -> bool:
    for key in ("state", "railway", "disused", "construction", "proposed"):
        value = tags.get(key, "")
        if key in ("construction", "proposed", "disused") and value:
            return False
        if value in NOT_OPEN:
            return False
    return True


def build(data: dict, bbox: list[float]):
    nodes = {e["id"]: e for e in data["elements"] if e["type"] == "node"}
    routes = [e for e in data["elements"] if e["type"] == "relation"]
    used, skipped = [], []
    stops = defaultdict(set)                 # station name -> node ids
    for route in routes:
        tags = route.get("tags", {})
        (used if is_open(tags) else skipped).append(route)
        if not is_open(tags):
            continue
        for member in route.get("members", []):
            if member["type"] == "node" and member.get("role") in STOP_ROLES:
                node = nodes.get(member["ref"])
                label = (node or {}).get("tags", {}).get("name:en") or (node or {}).get("tags", {}).get("name")
                if node and label:
                    stops[label.strip()].add(node["id"])
    features = []
    for name, ids in sorted(stops.items()):
        members = [nodes[i] for i in sorted(ids)]
        lon = statistics.fmean(n["lon"] for n in members)
        lat = statistics.fmean(n["lat"] for n in members)
        tags = members[0].get("tags", {})
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
            "properties": {
                "@id": f"node/{min(ids)}",
                "name": tags.get("name", name),
                "name:en": tags.get("name:en", ""),
                "stop_nodes": ";".join(f"node/{i}" for i in sorted(ids)),
                "lines": ";".join(sorted({r["tags"].get("name") or r["tags"].get("ref", "")
                                          for r in used
                                          for m in r.get("members", []) if m["ref"] in ids}))[:200],
            },
        })
    inside = [f for f in features if bbox[0] <= f["geometry"]["coordinates"][0] <= bbox[2]
              and bbox[1] <= f["geometry"]["coordinates"][1] <= bbox[3]]
    return features, inside, used, skipped


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--city", required=True)
    parser.add_argument("--margin", type=float, default=0.1, help="degrees added to the bbox for the search")
    parser.add_argument("--output", help="default: data/{city}/raw/{city}-metro-stations.geojson")
    args = parser.parse_args(argv)

    config = load_config_lenient(args.city)
    bbox = config["geo"]["bbox"]
    box = [bbox[0] - args.margin, bbox[1] - args.margin, bbox[2] + args.margin, bbox[3] + args.margin]
    data = query(box)
    features, inside, used, skipped = build(data, bbox)

    out = Path(args.output) if args.output else REPO_ROOT / "data" / args.city / "raw" / f"{args.city}-metro-stations.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    collection = {
        "type": "FeatureCollection",
        "name": f"{args.city}-metro-stations",
        "attribution": "(c) OpenStreetMap contributors, ODbL. Stop nodes of subway route relations.",
        "retrieved": date.today().isoformat(),
        "features": features,
    }
    out.write_text(json.dumps(collection, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"route relations used {len(used)}, skipped as not open {len(skipped)}")
    for route in skipped:
        print("  skipped:", route["tags"].get("name") or route["id"])
    print(f"stations {len(features)} ({len(inside)} inside the bbox)")
    print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


def load_config_lenient(city: str) -> dict:
    """Read only the YAML, so this can run before the full config validates."""
    import yaml
    path = REPO_ROOT / "cities" / f"{city}.yaml"
    if not path.is_file():
        path = REPO_ROOT / "cities" / f"{city}.draft.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.exit(main())
