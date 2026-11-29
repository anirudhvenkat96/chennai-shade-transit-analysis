"""One HTML map per stop, to check a network walk run by eye.

    python -m pipeline.spotcheck --city chennai \\
        --run outputs/chennai/run/test-chennai.test_stops/current \\
        --old outputs/chennai/run/current --ids bus-n1 rail-g2

Reads saved results only. Writes outputs/{city}/spotcheck/{stop_id}.html. Each
file holds its own data. Leaflet comes from a CDN and the basemap from
OpenStreetMap, so viewing needs a connection. OpenStreetMap's tile servers
expect a referring web page, which a file opened from disk does not send, so
view the maps through a local web server:

    python -m http.server 8000 --bind 127.0.0.1 --directory outputs/chennai/spotcheck
"""

from __future__ import annotations

import argparse
import html
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from pipeline.config import REPO_ROOT, ConfigError, load_config
from pipeline.shade import FLAGS, NO_DATA_COLOUR, SHADED_COLOUR, UNSHADED_COLOUR

DECIMALS = 6


class SpotcheckError(Exception):
    pass


def read_rows(run_dir: Path) -> dict:
    database = run_dir / "run.sqlite"
    if not database.is_file():
        raise SpotcheckError(f"no run at {run_dir}")
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return {r["stop_id"]: dict(r) for r in db.execute("SELECT * FROM stops")}


def read_lines(run_dir: Path, row: dict) -> list:
    """[colour, pieces as lists of [lat, lon], note] for each saved street."""
    data = json.loads((run_dir / "networks" / row["network_file"]).read_text(encoding="utf-8"))
    out = []
    for feature in data["features"]:
        geometry, p = feature["geometry"], feature["properties"]
        pieces = (geometry["coordinates"] if geometry["type"] == "MultiLineString"
                  else [geometry["coordinates"]])
        note = ("no NDVI" if p.get("ndvi_missing") else f"NDVI {p['mean_ndvi']}")
        if "length_reached_m" in p:
            note += f", {p['length_reached_m']:.0f} of {p['length_full_m']:.0f} m reached"
        out.append([p["segment_colour"],
                    [[[round(c[1], DECIMALS), round(c[0], DECIMALS)] for c in piece]
                     for piece in pieces], note])
    return out


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="strict-origin-when-cross-origin">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
      integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
        integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<style>
  html, body, #map { height: 100%; margin: 0; }
  body { font: 13px/1.45 system-ui, sans-serif; }
  .panel { background: #fff; color: #222; padding: 10px 12px; border-radius: 6px;
           box-shadow: 0 1px 6px rgba(0,0,0,.3); max-width: 300px; }
  .panel h1 { font-size: 15px; margin: 0 0 4px; }
  .key { display: inline-block; width: 22px; height: 0; vertical-align: middle;
         margin-right: 6px; border-top: 4px solid; }
  .dot { display: inline-block; width: 11px; height: 11px; border-radius: 50%;
         margin: 0 11px 0 5px; border: 2px solid #000; vertical-align: middle; }
</style>
</head>
<body>
<div id="map"></div>
<script>
const D = __DATA__;
if (!window.L) {
  document.getElementById("map").textContent = "Leaflet could not be loaded from the CDN.";
}
const map = L.map("map", { preferCanvas: true });
const tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: "&copy; OpenStreetMap contributors"
}).addTo(map);

const text = (s) => { const e = document.createElement("div"); e.textContent = s; return e; };

// The 5b network: wide and faint, so it shows beside and beyond the step 6 lines.
const old = L.layerGroup(D.old.map(([, pieces]) =>
  L.polyline(pieces, { color: "#555", weight: 11, opacity: 0.28, interactive: false }))).addTo(map);
const walk = L.featureGroup(D.walk.map(([colour, pieces, note]) =>
  L.polyline(pieces, { color: colour, weight: 3.5, opacity: 0.95 }).bindTooltip(text(note),
    { sticky: true }))).addTo(map);
const snap = L.polyline([D.stop, D.start], { color: "#000", weight: 2, dashArray: "4 4" });
const stop = L.circleMarker(D.stop, { radius: 7, color: "#000", weight: 2,
  fillColor: "#ffd400", fillOpacity: 1 }).bindTooltip("Stop");
const start = L.circleMarker(D.start, { radius: 5, color: "#000", weight: 2,
  fillColor: "#1a6fd4", fillOpacity: 1 }).bindTooltip("Snapped start point");
const points = L.layerGroup([snap, stop, start]).addTo(map);
L.control.layers(null, { "Step 6 walk": walk, "5b square network": old,
  "Stop and start point": points }, { collapsed: false }).addTo(map);
L.control.scale({ imperial: false }).addTo(map);

const panel = L.control({ position: "bottomright" });
panel.onAdd = () => {
  const box = L.DomUtil.create("div", "panel");
  box.innerHTML = D.panel;
  L.DomEvent.disableClickPropagation(box);
  return box;
};
panel.addTo(map);
map.fitBounds(L.featureGroup([...old.getLayers(), ...walk.getLayers()]).getBounds(),
  { padding: [20, 20] });
</script>
</body>
</html>
"""


def panel_html(label: str, row: dict, old: dict, d: dict) -> str:
    escape = html.escape
    flags = ", ".join(f for f in FLAGS if d.get(f)) or "none"
    lines = [
        f"<h1>{escape(label)}</h1>", f"<div>{escape(row['stop_id'])}</div>",
        f"<div><b>Step 6:</b> {row['shade_score']}% of {row['segments_total']} streets</div>",
        f"<div><b>5b:</b> {old['shade_score']}% of {old['segments_total']} streets</div>",
        f"<div>Snap {d['snap_m']} m. Flags: {escape(flags)}</div>"]
    if d.get("limited_walk_network"):
        lines.append("<div><b>Limited walk network:</b> left out of averages and "
                     "rankings</div>")
    if d.get("isolated_way_skipped"):
        lines.append(f"<div>Passed over isolated way {d['isolated_way_skipped']}, "
                     f"{d['isolated_m']} m away</div>")
    if d["level_rule_applied"]:
        lines.append(f"<div>Passed over way {d['rejected_way_id']}, {d['rejected_m']} m away "
                     "(bridge, tunnel or layer)</div>")
    if d["ambiguous_side"]:
        walked = (f"{d['ambiguous_walk_m']} m walk" if d["ambiguous_walk_m"] is not None
                  else "not reached within the walk")
        lines.append(f"<div>Ambiguous: way {d['ambiguous_way_id']} is nearby, {walked}</div>")
    lines.append("<hr>")
    for colour, label_ in [(SHADED_COLOUR, "Shaded (step 6)"),
                           (UNSHADED_COLOUR, "Unshaded (step 6)"),
                           (NO_DATA_COLOUR, "No NDVI (step 6)"),
                           ("rgba(85,85,85,.35)", "5b square network")]:
        lines.append(f'<div><span class="key" style="border-color:{colour}"></span>{label_}</div>')
    for colour, label_ in [("#ffd400", "Stop"), ("#1a6fd4", "Snapped start point")]:
        lines.append(f'<div><span class="dot" style="background:{colour}"></span>{label_}</div>')
    return "".join(lines)


def build_page(label: str, row: dict, old_row: dict, run_dir: Path, old_dir: Path) -> str:
    d = json.loads(row["diagnostics"])
    data = {"stop": [row["lat"], row["lon"]], "start": [d["start_lat"], d["start_lon"]],
            "walk": read_lines(run_dir, row), "old": read_lines(old_dir, old_row),
            "panel": panel_html(label, row, old_row, d)}
    # "<" is written as an escape, so no text can end the script element.
    packed = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (PAGE.replace("__TITLE__", html.escape(f"{label} spot check"))
            .replace("__DATA__", packed))


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m pipeline.spotcheck",
                                     description="Make spot-check maps from saved runs.")
    parser.add_argument("--city", required=True)
    parser.add_argument("--run", type=Path, required=True, help="the network walk run folder")
    parser.add_argument("--old", type=Path, required=True, help="the 5b run folder")
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--root", default=REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.city, args.root)
        output = config.root / "outputs" / config.city_id
        run_dir, old_dir = config.root / args.run, config.root / args.old
        new, old = read_rows(run_dir), read_rows(old_dir)
        stations = json.loads((output / "stations_input.geojson").read_text(encoding="utf-8"))
        names = {f["properties"]["stop_id"]: f["properties"]["stop_name"] or "(unnamed)"
                 for f in stations["features"]}
        wrong = [i for i in args.ids
                 if any(run.get(i, {}).get("status") != "success" for run in (new, old))]
        if wrong:
            raise SpotcheckError(f"not complete in both runs: {', '.join(wrong)}")
        folder = output / "spotcheck"
        folder.mkdir(parents=True, exist_ok=True)
        for stop_id in args.ids:
            path = folder / f"{stop_id}.html"
            path.write_text(build_page(names.get(stop_id, "(unnamed)"), new[stop_id],
                                       old[stop_id], run_dir, old_dir),
                            encoding="utf-8", newline="\n")
            print(f"{path}  ({path.stat().st_size / 1000:.0f} kB)  {names.get(stop_id)}")
    except (ConfigError, SpotcheckError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
