"""Convert a city's raw operator files into GeoJSON under data/{city}/private/.

The raw files are not in this repository. Their folder comes from a local
setting, never from committed config, in this order:

    1. --source-dir
    2. the PRAVI_DATA_DIR environment variable
    3. `pravi_data_dir` in local_paths.yaml (gitignored; see local_paths.example.yaml)

Output goes to data/{city}/private/, which is gitignored. Do not commit it.

    python pipeline/00_convert_private.py --city ahmedabad

Ahmedabad:
  brts-stations.geojson  one point per Janmarg BRTS station or cabin, from the
                         operator's station workbook
  amts-stops.geojson     one point per AMTS stop platform, from the AMTS
                         scheduling export. Opposite-side platforms stay
                         separate here (the import merges them). Each stop also
                         carries `routes` and `scheduled_visits`. Kept: type AMTS, variant NORMAL, served by at
                         least one route in Stoponroute, with a usable position.
                         Dropped, and counted: depots, control centres (MAIN),
                         stops on no route, and positions outside the region.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# Ahmedabad and Gandhinagar fall well inside this; it only catches broken rows.
REGION = {"lon": (72.0, 73.5), "lat": (22.5, 23.6)}

BRTS_WORKBOOK = "From BRTS 26102026/4.1 & 4.2 Stations_23.10.2026.xlsx"
AMTS_FOLDER = "From BRTS 26102026/GTFS Google Data"
AMTS_SUFFIX = "20251224-123840"


def source_dir(arg: str | None) -> Path:
    value = arg or os.environ.get("PRAVI_DATA_DIR")
    if not value:
        local = REPO_ROOT / "local_paths.yaml"
        if local.is_file():
            value = (yaml.safe_load(local.read_text(encoding="utf-8")) or {}).get("pravi_data_dir")
    if not value:
        raise SystemExit("No source folder. Pass --source-dir, set PRAVI_DATA_DIR, or set "
                         "pravi_data_dir in local_paths.yaml.")
    path = Path(value)
    if not path.is_dir():
        raise SystemExit(f"Source folder not found: {path}")
    return path


def feature(lon: float, lat: float, props: dict) -> dict:
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]}}


def write(path: Path, features: list, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(f, ensure_ascii=False) for f in features)
    path.write_text('{"type": "FeatureCollection", "note": ' + json.dumps(note) +
                    ', "features": [\n' + lines + "\n]}\n", encoding="utf-8")


def in_region(lon: float, lat: float) -> bool:
    return REGION["lon"][0] <= lon <= REGION["lon"][1] and REGION["lat"][0] <= lat <= REGION["lat"][1]


def convert_brts(root: Path, out: Path) -> dict:
    import openpyxl
    book = openpyxl.load_workbook(root / BRTS_WORKBOOK, data_only=True, read_only=True)
    rows = list(book.active.iter_rows(values_only=True))
    features, dropped = [], Counter()
    for sr, name, latlong, category, facilities in (r[:5] for r in rows[1:]):
        name = str(name or "").strip()
        parts = str(latlong or "").replace(",", " ").split()
        if len(parts) != 2 or not name:
            dropped["no name or no position"] += 1
            continue
        lat, lon = float(parts[0]), float(parts[1])          # the workbook says "lat lon"
        if not in_region(lon, lat):
            dropped["position outside the region"] += 1
            continue
        features.append(feature(lon, lat, {"sr": int(sr), "name": name, "category": category,
                                           "facilities": facilities}))
    write(out / "brts-stations.geojson", features,
          "Converted from the operator's BRTS station workbook. Private: do not commit.")
    return {"rows": len(rows) - 1, "kept": len(features), "dropped": dict(dropped),
            "by_category": dict(Counter(f["properties"]["category"] for f in features))}


def convert_amts(root: Path, out: Path) -> dict:
    folder = root / AMTS_FOLDER
    stops = pd.read_csv(folder / f"Stop_{AMTS_SUFFIX}.csv", dtype={"station_code": str})
    on_routes = pd.read_csv(folder / f"Stoponroute_{AMTS_SUFFIX}.csv", usecols=["route_code", "stop_code"])
    served = set(on_routes["stop_code"])
    routes_per_stop = on_routes.groupby("stop_code")["route_code"].nunique()
    # One row per scheduled stop visit of a bus run: a stop with none is never served.
    visits = pd.read_csv(folder / f"Scheduleforstoponroute_{AMTS_SUFFIX}.csv",
                         usecols=["stop_code"])["stop_code"].value_counts()

    amts = stops[stops["stop_type"] == "AMTS"].copy()
    xy = amts["position"].str.extract(r"POINT \((\S+) (\S+)\)").astype(float)
    amts["lon"], amts["lat"] = xy[0], xy[1]
    dropped = Counter()
    keep = []
    for row in amts.itertuples():
        if row.stop_variant != "NORMAL":
            dropped[f"variant {row.stop_variant} (depot or control centre)"] += 1
        elif row.stop_code not in served:
            dropped["on no route"] += 1
        elif pd.isna(row.lon) or not in_region(row.lon, row.lat):
            dropped[f"position outside the region ({row.stop_code} {row.stop_name!r}: "
                    f"{row.lon}, {row.lat})"] += 1
        else:
            keep.append(row)
    features = [feature(r.lon, r.lat, {"stop_code": int(r.stop_code), "station_code": r.station_code,
                                       "name": str(r.stop_name).strip(),
                                       "routes": int(routes_per_stop.get(r.stop_code, 0)),
                                       "scheduled_visits": int(visits.get(r.stop_code, 0))})
                for r in keep]
    write(out / "amts-stops.geojson", features,
          "Converted from the AMTS scheduling export. Private: do not commit.")
    gujarati = sum(bool(re.search("[઀-૿]", f["properties"]["name"])) for f in features)
    return {"rows": len(amts), "kept": len(features), "dropped": dict(dropped),
            "gujarati_names": gujarati,
            "station_codes": len({f["properties"]["station_code"] for f in features})}


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--city", required=True, choices=["ahmedabad"])
    parser.add_argument("--source-dir", help="folder holding the raw operator files")
    args = parser.parse_args(argv)

    root = source_dir(args.source_dir)
    out = REPO_ROOT / "data" / args.city / "private"
    print("BRTS:", json.dumps(convert_brts(root, out), ensure_ascii=False))
    print("AMTS:", json.dumps(convert_amts(root, out), ensure_ascii=False))
    print(f"Wrote {out.relative_to(REPO_ROOT)}/ (gitignored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
