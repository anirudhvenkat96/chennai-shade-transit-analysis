# Refactoring Plan: City-Agnostic Transit Shade Pipeline

Status: **steps 1 to 4 done, runs 5a and 5b accepted, and 5a-plus complete. Step 6 is accepted. Step 7 is accepted. Steps 1 to 9 are done and accepted; the new map is released from `main` (section 7). Non-blocking issues are in section 10.** Decisions are in section 8. Sections 1 and 0.3 describe the code and data as they were before the refactor.

## 0. Read this first

### 0.1 The GEE NDVI script (recreated)
The original was not on disk or tracked, and a git history search for `COPERNICUS` found nothing. The only GEE script I found under `01-CHENNAI-PROJECTS` is `chennai-heat-atlas/gee/export_lst.py`. It belongs to another project: Landsat 8, 30 m, LST/NDVI/NDBI, int16 in EPSG:32644. It does not match this project's raster (float32, EPSG:4326, about 10 m pixels).

**Resolved:** you supplied the original parameters, and the script is recreated as `pipeline/03_ndvi_export.js`:
- `COPERNICUS/S2_SR_HARMONIZED`, 2023-01-01 to 2023-04-30, `CLOUDY_PIXEL_PERCENTAGE < 5`
- Median composite, then `normalizedDifference(['B8','B4'])`, clipped to the bbox
- GeoTIFF at scale 10 in EPSG:4326

Notes on the recreated script:
- **It has not been run or compared with the existing raster.** The comparison runs use the original raster (backed up in `baseline/`), not a new export.
- `filterDate` excludes its end date, so 30 April itself is not included.
- I added `filterBounds`, which limits the scenes searched and should not change pixels inside the bbox, and `maxPixels`, which only raises the export limit.
- No per-pixel cloud mask and no nodata value are set, because neither was among the parameters.
- The Code Editor cannot read local YAML. City values sit in one `CONFIG` block, copied from the YAML by hand until a later step generates it.

### 0.2 Problems found while reading

| # | Problem | Where | Effect |
|---|---|---|---|
| 1 | `new_log_rows` is never cleared after a flush | `full_analysis.py:101-108` | Each checkpoint appends all earlier rows from the session again. This is the likely reason `deduplicate.py` exists. |
| 2 | `stop_id` is a row position after concat and bbox clip | `full_analysis.py:65-68` | Any change to an input file shifts IDs, so resume can skip or mislabel stops. |
| 3 | Resume rebuilds stations from the log, with `mean_ndvi: None` and the log's names, then overwrites `stations.geojson` | `full_analysis.py:85-99, 110-131` | **Running it again today would erase `mean_ndvi` for completed stops, undo the name cleanup (the log still has 188 coordinate-name rows) and restore the removed duplicate. Do not run it.** |
| 4 | `graph_from_point(dist=600)` uses the default `dist_type="bbox"` (confirmed in installed OSMnx 2.1.0) | `full_analysis.py:154` | The study area is a 1200 × 1200 m **square**, not a 600 m walk. Corners are 849 m away in a straight line. The README and map subtitle say "walkable ... within 600m". |
| 5 | `சின்னமலை` is renamed to `Shenoy Nagar` | `rename_metro.py:21` | **Confirmed wrong:** the raw OSM node has `name:en = Little Mount`. `name:en` also matches your other three corrections. All are now in `cities/chennai.names.csv`. The old names remain in the current data and live map until the new pipeline publishes. The only raw nodes I found naming Shenoy Nagar are two entrances, so that station appears to be **missing** from the metro stops. |
| 6 | The raster declares no nodata value and the audit's statistics are all `nan`; the pipeline passes `nodata=-9999` | `outputs/data_audit.txt`, `full_analysis.py:164` | The histogram implies about 12,000 NaN pixels. Their effect on segment means is untested. A segment with a `None` mean becomes 0.0 (unshaded) at line 167. |
| 7 | A stray ```` ``` ```` follows `</html>` | `index.template.html:660` | It may show up as text in the page. |
| 8 | OSM stop names go into `setHTML` unescaped | `index.template.html:503-512, 632` | Script injection risk, which grows when more cities pull names from OSM. |
| 9 | `outputDirectory` is `.` | `vercel.json:3` | Unless excluded elsewhere, every tracked file (scripts, raw data, logs) is publicly served. |

Also worth knowing:
- The walk graph is directed, so most streets are likely returned twice (once per direction). That would inflate the "N of M street segments" count in the UI.
- The score is the share of segments, **not weighted by length**.
- Only 18 of the 76 "MRTS" stops are on the Beach–Velachery line. The rest are suburban rail or marked not in operation (section 9).

### 0.3 Current data state (the parity baseline)
- Input stops: 1063 bus + 36 metro + 76 MRTS = **1175**.
- `analysis_log.csv`: 1175 unique IDs, 1171 success, **4 failed** (539, 542, 544, 547).
- `stations.geojson`: **1170** features (one coordinate duplicate removed).
- `outputs/networks/`: **1173** files. There are 79 MRTS files for 76 MRTS stops. The 3 extras are probably left over from `export_networks.py`, which numbered stops from the raw files.

---

## 1. Chennai-specific and hardcoded values

`index.html` is generated from the template (and gitignored), so it is not listed separately.

### 1.1 `full_analysis.py` (the production run)
| Line | Value |
|---|---|
| 20 | `outputs/networks` |
| 23-26 | `data/chennai-bus-stops.geojson`, `data/chennai-metro-clean.geojson`, `data/chennai-mrts-clean.geojson`, `data/chennai_ndvi_2023.tif` |
| 28-29 | `outputs/stations.geojson`, `outputs/analysis_log.csv` |
| 31-33 | NDVI threshold `0.3`, buffer `8` m, network distance `600` m |
| 34-35 | request delay `2` s, checkpoint every `10` |
| 39 | name columns `name`, `Name` |
| 53-57, 61-63 | fixed modes `bus`, `metro`, `mrts` |
| 67 | bbox `[79.9:80.4, 12.8:13.3]` |
| 154 | `network_type='walk'` |
| 157 | `EPSG:32644` |
| 164 | nodata `-9999` |
| 176 | segment colours `#2d7a3a`, `#cc3300` |
| 151, 283 | `outputs/networks/` path repeated |

### 1.2 `export_networks.py`
| Line | Value |
|---|---|
| 18, 78, 181 | `outputs/networks` |
| 38-40 | **raw** transit files and NDVI-era paths (bus, `metro-staions`, MRTS KML) |
| 42 | fixed modes |
| 52 | bbox |
| 59-63 | sample of 4 metro, 3 MRTS, 3 bus |
| 83 | `600`, `walk` |
| 87 | `32644`, buffer `8` |
| 91, 93 | NDVI path, nodata `-9999` |
| 97, 104, 105 | threshold `0.3`, colours |
| 148 | delay `1` s |
| 171 | `outputs/stations.geojson` |
| 185 | expected count `10` |

### 1.3 `proof_of_concept.py`
| Line | Value |
|---|---|
| 12 | runtime `pip install folium` |
| 29 | `outputs/maps` |
| 31-35 | mode colours |
| 48-50 | transit file paths |
| 52 | fixed modes |
| 62 | bbox |
| 82-86 | sample sizes |
| 94 | `600`, `walk` |
| 97-98 | `32644`, buffer `8` |
| 102-104 | NDVI path, nodata |
| 108, 115 | threshold `0.3`, colours |
| 125 | zoom `15` |
| 189, 234 | output paths |

### 1.4 `shade_analysis.py`
| Line | Value |
|---|---|
| 14-16 | transit file paths |
| 41-48 | fixed modes |
| 56-63 | EPSG:4326 |
| 67 | bbox |
| 80-85 | Anna Nagar test point `(80.2093, 13.0850)` |
| 83-84 | `32644` |
| 100-101 | `600`, `walk` |
| 108-109 | `32644`, buffer `8` |
| 117-118 | NDVI path, nodata |
| 123 | threshold `0.3`. This script also **drops** `None` segments (line 122), unlike the others. |

### 1.5 `clean_transit.py`
| Line | Value |
|---|---|
| 2-4, 258 | Chennai titles; `chennai-shade` conda environment |
| 21-22, 38 | data and output paths, `cleaning_log.txt` |
| 23 | bbox |
| 24 | `DEDUP_M = 50` (defined, never used) |
| 25, 52 | `EPSG:32644`, "UTM 44N" |
| 46-48 | Tamil Unicode range `U+0B80-U+0BFF` |
| 88-93, 102 | entrance, exit, depot and suffix patterns. Suffixes such as `" north"` or `" a"` could drop real stations elsewhere. |
| 114, 191 | raw and clean metro paths |
| 153 | metro merge radius `100` m |
| 163-177 | prefers non-Tamil names |
| 186-188 | expected maximum of `55` metro stations |
| 204, 249 | MRTS input and output paths |
| 221 | MRTS name column `Name` |
| 265 | bus path |

### 1.6 `data_audit.py`
| Line | Value |
|---|---|
| 2, 180, 263-264 | Chennai and NDVI titles |
| 19, 21 | bbox, duplicate distance `50` m |
| 23-25 | directories, `data_audit.txt` |
| 28-32 | transit and NDVI paths |
| 34-37 | expected metro and MRTS counts |
| 55 | `epsg=32644` |
| 151, 201, 288 | "Chennai bbox" messages |

### 1.7 Naming scripts
| File:line | Value |
|---|---|
| `rename_metro.py:2, 11-12` | metro-clean path |
| `rename_metro.py:14-32` | 15 hand-written metro renames |
| `_probe.py:2, 6, 19` | absolute paths under an **old project location** (no `01-CHENNAI-PROJECTS`) |
| `_probe.py:25` | MRTS row index `117` |
| `transliterate_names.py:7` | stations path |
| `transliterate_names.py:9-66, 105-106` | Tamil mapping and detection |
| `suggest_names.py:4-5` | stations and suggestions paths |
| `suggest_names.py:6-8` | Nominatim URL, `chennai-shade-...` user agent, delay `1.1` s |
| `suggest_names.py:10` | `bus_<lat>_<lon>` pattern (bus only) |
| `suggest_names.py:28` | zoom `17` |
| `second_pass_names.py:4-8` | path, URL, user agent, delay, pattern |
| `second_pass_names.py:10-18` | 7 Chennai coordinate-named stops |
| `second_pass_names.py:34-35` | Chennai civic patterns `Zone N ...`, `CMWSSB Division` |
| `second_pass_names.py:85-95` | zoom `14`, fallback `12` |
| `apply_names.py:4-5` | paths |
| `apply_names.py:7-54` | second copy of the Tamil mapping (it lacks the visarga rule) |
| `apply_names.py:56-60` | `Zone N`, `CMWSSB` patterns |
| `apply_names.py:114` | `bus_` pattern |
| `deduplicate.py:10-12` | stations, log and networks paths |
| `deduplicate.py:29` | coordinate precision, 6 decimal places |
| `test_env.py:6, 8` | output paths |

`name_mappings` therefore live in four places: `rename_metro.py`, the two transliterators, the Zone/CMWSSB rules, and the `SKIPPED` list.

### 1.8 Web and deployment
| File:line | Value |
|---|---|
| `index.template.html:6, 303` | title "Chennai Transit Shade Analysis" |
| `index.template.html:304` | subtitle with `600m` |
| `index.template.html:344, 415, 652` | network zoom threshold `12` |
| `index.template.html:368-369` | centre `[80.2707, 13.0827]`, zoom `11` |
| `index.template.html:367` | Mapbox style `light-v11` |
| `index.template.html:391` | `outputs/networks/{id}_{type}.geojson` |
| `index.template.html:521` | `outputs/stations.geojson` |
| `index.template.html:522-524` | clustering settings |
| `index.template.html:71, 351-355, 550-554, 593-597` | shade colour ramp and `15/30/50/70` breaks, repeated |
| `index.template.html:114-116, 320-322, 358-362` | the three modes, their colours and labels |
| `index.template.html:484` | "have tree canopy". This is really an NDVI threshold, which also counts other vegetation. |
| `build.js:10, 18` | input and output filenames (not Chennai-specific, but single-city) |
| `build.js:12, 17` | token placeholder (keep) |
| `vercel.json:3` | `outputDirectory: "."` |
| `README.md:1, 3` | Chennai title and description |
| `.gitignore` | `data/chennai_ndvi_2023.tif` |

**Date ranges:** none found in any file here (see 0.1). The timestamps in the data files are not analysis windows.

---

## 2. YAML schema (`cities/chennai.yaml`)

The file now exists, and **it is authoritative.** It adds a `sources:` block so that `mrts` and `suburban_rail` can share the rail KML, with rules for which stations each mode takes. The listing below is an overview.

```yaml
schema_version: 1

city:
  id: chennai                    # folder name under data/ and outputs/
  name: Chennai
  country: IN

geo:
  bbox: [79.9, 12.8, 80.4, 13.3] # [west, south, east, north], WGS84
  utm_epsg: 32644                # loader checks it suits the bbox centre

ndvi:
  path: data/chennai/raw/ndvi_2023.tif
  threshold: 0.3                 # shaded if segment mean > threshold
  nodata: null                   # current raster declares none; always mask NaN
  dry_season:                    # used by the GEE export
    start: "2023-01-01"
    end: "2023-04-30"            # excluded by filterDate
  gee:
    collection: COPERNICUS/S2_SR_HARMONIZED
    max_cloud_pct: 5
    composite: median
    ndvi_bands: [B8, B4]
    scale_m: 10
    crs: EPSG:4326
    file_format: GeoTIFF

walk:
  distance_m: 600
  method: bbox                   # for the comparison; then network (decided)
  network_type: walk
  segment_buffer_m: 8
  undirected: false              # then true (decided)
  trim_at_limit: true            # network method only
  missing_segment: zero          # then exclude (decided)
  score_weighting: segment       # for the comparison; then length (decided)

network:
  provider: osmnx                # one bbox download
  download_pad_m: 1200           # extra margin so edge stops get a full network

transit_modes:
  - id: bus
    label: Bus
    color: "#e8720c"
    source:
      type: file
      path: data/chennai/raw/bus-stops.geojson
      name_fields: [name]
      id_field: "@id"
    # OSM alternative:
    # source: { type: osm, tags: { highway: bus_stop } }

  - id: metro
    label: Metro
    color: "#1a6fd4"
    source:
      type: file
      path: data/chennai/raw/metro-stations.geojson   # raw, not the hand-cleaned copy
      name_fields: [name]
      id_field: "@id"
    # OSM alternative:
    # source: { type: osm, tags: { station: subway } }
    clean:
      drop_unnamed: true
      exclude_contains: [entrance, exit, depot]
      exclude_suffixes: [" north", " south", " east", " west",
                         " a1", " a2", " a3", " a4", " a", " b", " c", " d"]
      merge_within_m: 100
      prefer_latin_name: true
      expected_count: [30, 55]   # warn only

  - id: mrts                     # Beach to Velachery line only
    label: MRTS
    color: "#7b2d8b"
    source: { ref: rail, where: { field: TYPE, equals_any: [...] } }

  - id: suburban_rail            # all other operating lines
    label: Suburban Rail
    color: "#0f8b8d"
    source: { ref: rail, where: { field: TYPE, equals_any: [...] } }

naming:
  local_script: tamil            # selects a transliterator; null to disable
  prefer_tags: ["name:en", "name"]
  overrides: cities/chennai.names.csv   # mode,source_name,name,note
  reverse_geocode:
    enabled: true
    zooms: [17, 14, 12]
    strip_patterns: [',\s*Zone\s+\d+\s+\w[\w\s]*$']
    reject_patterns: ['^CMWSSB Division \d+']
  number_duplicates: geocoded_only      # never renumber official station names

dedupe:
  coordinate_precision: 6        # applied across modes, first mode listed wins

map:
  title: Chennai Transit Shade Analysis
  subtitle: "Street-level vegetation near transit stops"
  center: [80.2707, 13.0827]     # [lon, lat]
  zoom: 11
  network_min_zoom: 12
```

Design notes:
- **Shared defaults** (colour ramp, clustering, delays, checkpoint size, Mapbox style) go in `pipeline/defaults.yaml`. City files can override them.
- **Validation (built):** `pipeline/config.py` reports all problems together. It rejects missing, unknown and repeated keys, bad values, a UTM zone that does not fit the bbox, missing files, conflicting station rules and bad names-CSV rows. There is no `defaults.yaml` yet, so every setting must be in the city file.
- **Dependencies:** PyYAML is listed in `environment.yml` and must be installed before the loader can run in `chennai-shade`.
- **Names:** all 15 metro renames, including your 4 corrections, are in `chennai.names.csv`. They are matched on mode and raw source name, because stable stop IDs do not exist yet. An override is applied first and is final.
- **OSM tags:** the alternative queries above are untested. Compare their counts with the file sources before switching.

---

## 3. Folder structure

```
.
├── cities/
│   ├── chennai.yaml
│   └── chennai.names.csv
├── pipeline/
│   ├── 01_import_stations.py # exists: → outputs/{city}/stations_input.geojson + import_report.md
│   ├── 03_ndvi_export.js     # exists; runs in the GEE Code Editor
│   ├── 04_network.py         # city download and cache
│   ├── 05_analyze.py
│   ├── 06_names.py
│   ├── 07_export.py
│   │                         # importable modules (names cannot start with a digit):
│   ├── config.py             # exists: load and validate a city
│   ├── paths.py              # output paths derived from city.id
│   ├── audit.py              # input and raster checks
│   ├── network.py            # download, cache, per-stop extraction
│   ├── shade.py              # NDVI sampling and scoring (one implementation)
│   ├── runlog.py             # resume state
│   ├── export.py             # web files and summary, built from the run log
│   └── naming/
│       ├── resolve.py        # override (final) → name:en → name → geocode → transliterate → numbering
│       ├── geocode.py
│       └── scripts/tamil.py
├── baseline/chennai-2026-04/ # frozen April results and raster backup
├── data/chennai/
│   ├── raw/              # source inputs
│   ├── interim/          # stops.geojson, walk network, edge NDVI, geocode cache (gitignored)
│   └── legacy/           # hand-cleaned GeoJSON used by old scripts, and unused CSVs
├── outputs/chennai/
│   ├── web/              # city.json, stations.geojson, networks/  (tracked: Vercel needs it)
│   ├── run/              # gitignored: run.lock, current/ (run.sqlite, networks/), archive/
│   └── reports/          # audit, cleaning, summary
├── web/
│   ├── index.template.html
│   ├── build.js
│   └── dist/             # build result (gitignored)
├── tests/
├── environment.yml
├── REFACTOR_PLAN.md
└── vercel.json           # buildCommand: node web/build.js, outputDirectory: web/dist
```

**Pipeline stages:** `01 → 07`, each run as `python pipeline/NN_name.py --city chennai`. Stage 03 is manual and is needed only when a city needs a new raster. Source files in `data/chennai/raw/` keep their original names; the YAML overview in section 2 shows illustrative ones.

Naming runs on `stops`, and `export` joins names by `stop_id`. Analysis never writes names into published files, so a rerun cannot undo them.

**Web build:**
- `vercel.json` has an empty `installCommand`, so keep `build.js` free of dependencies. `export.py` turns the YAML into `city.json`, and `build.js` reads that JSON. It does not parse YAML.
- `build.js` picks the city from a `CITY` environment variable (default `chennai`). It copies only that city's `web/` folder into `web/dist/`. This also addresses item 9.
- The template gets its title, subtitle, centre, zoom, modes, colours, thresholds and distance from `city.json`. Legend badges are generated from the mode list.
- The page fetches each stop's `network_file` property instead of rebuilding the filename.
- Define the colour ramp once, escape popup text and remove the stray fence.
- Confirm that the Mapbox token is URL-restricted, since it ships to the browser.

**Repo size:** `outputs/networks` is 164 MB on disk and tracked. Each added city grows the repo. That is acceptable for now. Consider object storage before a third city.

---

## 4. One city-wide network, local extraction per stop

### 4.1 Decided: a single OSMnx download for the bbox

This uses the installed OSMnx 2.1.0 and the same `walk` filter as the April run. **Changed 2026-11-27:** a second source, a Geofabrik PBF extract read with pyrosm, was added after the Overpass download failed (4.2a). Both produce the same `walk.npz`.

"Single download" means one `graph_from_bbox` call. OSMnx may split a large area into several Overpass requests internally.

### 4.2 Build once (built, step 4)
1. Pad the bbox by `download_pad_m` (1200 m, which covers the 600 m box plus OSMnx's 500 m query margin).
2. Call `ox.graph_from_bbox(..., network_type="walk", simplify=False, retain_all=True)` once. **The graph is saved unsimplified** (changed in step 4; see 4.3).
3. Save to `data/{city}/interim/walk.npz` as node and edge arrays, with the map date, download time, library version, bbox and a content fingerprint. Reuse it unless `--refresh-network` is given. A replaced graph is kept beside the new one.
4. An Overpass "remark" (incomplete data) is never accepted; OSMnx would otherwise build a graph from it.
5. `--osm-date` asks Overpass for the map as it was at that time. April's run was on 16-17 April 2026.

The padded bbox is about 57 × 59 km. Download time, memory use and load time are untested.

**Overpass retries (2026-11-27).** The first attempt failed: 504s, then a 502 saying the server was at capacity, and no request succeeded. Each of the 9 requests is now saved in `cache/overpass/{city}-{date}/` as soon as it succeeds, so a rerun fetches only what is missing. A 429, 5xx, network error, unreadable reply or remark is retried: 60 s, doubling, at most 15 minutes, 8 attempts (`--max-attempts`). Other 4xx replies fail at once.

### 4.2a PBF source (`--source pbf`)
- Extract: Geofabrik India **Southern Zone**, `southern-zone-260101.osm.pbf` (521 MB as listed on 2026-11-27). URL and path are in `network.pbf`. Its boundary file contains the whole Chennai bbox (checked by hand from `southern-zone.poly`).
- No dated Southern Zone file from February to August 2026 was listed, so there is none from April. This one predates April's run by about 3.5 months.
- pyrosm (`network_type="all"`) supplies node-to-node segments. OSMnx's own `walk` filter is then applied, and edges are built both ways with great-circle lengths, as OSMnx does.
- Metadata records `source`, the extract date (from the file's header), file name, URL and MD5.
- **Differences from Overpass that remain possible:** the map date, and how pyrosm reads the file. The extract has not been compared directly with an Overpass download. It has been compared with April's results on 50 stops (step 4).

### 4.3 Extract per stop (no network calls)
**`method: bbox` (parity, built):** April's `graph_from_point` took a 600 m box, kept the nodes within the box widened by 500 m, took the largest weakly connected component, **simplified that piece**, kept the nodes within the box and took the largest component again. `CityNetwork.local_graph()` repeats these steps with OSMnx's own functions on the unsimplified city graph. Simplifying the whole city first would give different segments at box edges. On the 49 matched test stops, 99.2% of April's segments are identical, with the January 2026 PBF map. Not every remaining difference has been traced to its source. Without `--osm-date`, OSM edits since April also differ.

**`method: network` (decided; approved in detail 2026-11-29):** the full design is in `docs/step6_design.md`.
1. Cut a window from the saved city graph, large enough for the walk, following any cut street to its real end. Simplify it and make it undirected, with no largest-piece step and without removing isolated loops.
2. **Snap the stop to the nearest point on a street** (not the nearest node). It may not snap to a bridge, a tunnel (except a building passage) or a non-zero layer; these stay walkable. No node is added, so the street is not split.
3. Walk up to 600 m from that point along the streets. The snap distance is not subtracted.
4. **Trim at the limit.** For an edge (u, v) of length L, keep the first `a = max(0, 600 − d(u))` metres from u and the last `b = max(0, 600 − d(v))` from v, using 0 for an unreached end. **On the start street, also keep up to 600 m each way from the start point.** Merge pieces that overlap.
5. A street counts once, even when two or three reachable pieces remain. Its NDVI comes from the reachable pieces only. During step 6, which still weights by segment, a short trimmed piece counts as much as a long street; step 7 corrects this.
6. Record each stop's snap distance. Flag, without changing the result, a stop whose walk ends early or whose side of the road is ambiguous.

**Disconnected fragments (decided 2026-11-29; step 6 must fix this).** April's method, which `bbox` repeats, keeps only the largest connected piece of streets (before simplifying, and again after cutting to the box), even if the stop is not on it. A stop can then be scored on streets it is not connected to, or fail with no streets at all.

- **Fix:** start from the nearest point on a street, and walk from there. Build the local graph from a piece large enough for the walk, and do not replace the start point's streets with a larger piece. **Changed after the first full run:** isolated pieces are passed over; the start is the nearest point on the main connected network (decision 35).
- **Report for each stop:** the distance to its start point, and the distance to its nearest scored street. **Flag any stop where either is over 100 m.**
- **Test cases:**

| Stop | 5a result | 5a distance to nearest scored street | IITM (excluded from 5b) |
|---|---|---|---|
| `bus-n4384985391` | 100% of 6 segments | 702 m | yes |
| `bus-n4384980791` | 100% of 6 segments | 698 m | yes |
| `bus-n4385062589` | 69.2% of 26 segments | 570 m | no |
| `bus-n4385062689` | 69.2% of 52 segments | 508 m | no |
| `bus-n4384979890` | failed | none | yes |
| `bus-n4384995091` | failed | none | yes |
| `bus-n4384996591` | failed | none | yes |
| `bus-n4385029489` | failed | none | yes |

- The tests must still cover the IITM stops although they are left out of published results, so they cannot depend on those stops being in `stations_input.geojson`.
- Distances above were measured from the saved 5a segments, from the stop to the nearest point of any of them. In that check, 25 successful stops were more than 100 m from every scored street. For 21 of them, a node of the city walk network was more than 100 m closer than that street. The cause was confirmed only for the first four stops in the table.

**Undirected graph (decided):** convert each stop's local graph with `ox.convert.to_undirected` (present in OSMnx 2.1.0), so each street counts once. Parallel streets with different geometry must remain separate; test this. For step 6, the local graph must be built from a piece large enough for the walk.

### 4.4 Sample NDVI
- Step 4 samples each stop's own segments, as April did: project to the configured UTM zone, buffer 8 m, convert back to EPSG:4326, then run `zonal_stats`. Because each stop's segments are simplified separately, **the city-wide edge cache planned here is not built.** Add one only if sampling proves too slow. April's 2 s sleep per stop is gone.
- The nodata value is the config's, else the raster's, else -9999 as in April. NaN pixels are ignored.
- For parity, keep both edge directions in run 5a. Step 5b switches to the undirected graph.
- **Trimmed pieces** cannot use the whole-edge value. Sample their geometry separately, in one batch per stop.
- **Missing NDVI (decided):** a segment is missing if its mean is `None` or NaN. From step 5b, leave it out of the score, including its length. Store `segments_missing` for every stop in the run log and `stations.geojson`, from the comparison run onwards. If no segment has a value, the score is empty, not 0.
- Start with `all_touched=False` (the current default).

### 4.5 Baseline comparison, then method changes
**Comparison run:** recalculate with `method: bbox` and `score_weighting: segment`, using the raster in `baseline/`, and compare with `baseline/chennai-2026-04/`. Start with about 50 fixed stops, then run all of them. Match stops by coordinates. Report the median and 95th percentile absolute differences, and inspect the worst cases. A suggested starting gate is a median under 2 points. OSM edits since April cannot be separated from code differences by this comparison alone.

The comparison run is **5a** and also keeps April's directed graph and missing = zero. Then make the decided changes, **each as its own run with its own report** (order confirmed, section 7):
1. **5b:** undirected graph and exclusion of missing segments, still `bbox` + `segment`. Compare with 5a.
2. **Step 6:** `bbox` → trimmed 600 m `network` distance, keeping segment weighting. Compare with 5b.
3. **Step 7:** `segment` → `length` weighting. Compare with step 6. The score is `100 × shaded length ÷ total length`.

---

## 5. Resume logic

### 5.1 Stable `stop_id`
| Source | ID |
|---|---|
| Has an OSM ID | `{mode}-n246866326` (`w` or `r` for ways and relations) |
| Other source with a native ID | `{mode}-{source_id}`, sanitised for filenames |
| No ID (the rail KML) | `rail-g{hash of lon,lat rounded to 6 decimals}` (the source's `id_prefix`) |

- IDs never depend on row order or name. For the rail KML they do not depend on mode either, so reclassifying a station keeps its ID.
- Ingest fails if two different stops get the same ID.
- Moving a stop that has no native ID creates a new ID. That is intended.
- Network files are named `{stop_id}.geojson`.

### 5.2 Run log: SQLite (standard library), one row per stop

Built in `pipeline/runlog.py`. Each run is one folder, `outputs/{city}/run/current/`, holding `run.sqlite` and its own `networks/`. A new run moves the whole folder to `run/archive/`, so it cannot overwrite an earlier run's network files. `export` later copies published files to `web/`.

- A stop that was **in progress** at an interruption is processed again from the start. A **completed** stop never is.
- Besides changed settings, a run refuses a stop that moved, changed mode or disappeared from the input. New stops are added as pending.
- The lock is an operating-system lock, so a killed process does not leave it held.
- `ANALYSIS_VERSION` is part of the fingerprint. Raise it when a code change alters results.
- `--new-run` and `--repair` will be options of `05_analyze.py` (step 4). **Pass `--new-run` only once:** repeating it when restarting an interrupted run archives the partial run and starts again.

```
run_meta(fingerprint, settings_json, created_at)
stops(stop_id TEXT PRIMARY KEY, mode, lon, lat, status, attempts,
      shade_score, mean_ndvi, segments_total, segments_shaded, segments_missing,
      network_file, error, updated_at)
```

Rules:
1. **Sync:** insert new stops as `pending`, using `ON CONFLICT DO NOTHING`.
2. **Select work:** `pending`, plus `failed` with `attempts` below the limit. `success` is never selected.
3. **Order of writes:** write the network file to a temporary file, rename it into place with `os.replace`, then commit that stop as `success`. A crash in between only repeats an unfinished stop.
4. **Commit after every stop.** Each update replaces the single row, so no append buffer exists and duplicates are impossible.
5. **Guard writes:** updates include `WHERE status != 'success'`.
6. **Changed settings:** the fingerprint covers the graph, raster, threshold, distance, method, buffer, weighting, missing-segment rule, undirected setting and trimming. If it differs, the pipeline **stops with an explanation**. It does not mix results or reprocess silently. `--new-run` archives the old run and starts another. This is the only way to recompute completed stops, and it must be explicit.
7. **Missing output:** if a `success` row has no network file, report it and require an explicit `--repair <stop_id>`.
8. **Exports are derived:** `stations.geojson` and `analysis_log.csv` are rebuilt from the database, with all fields including `mean_ndvi`, and written atomically. Resume never reads them.
9. **One writer:** use a lock file to block two runs for the same city.
10. **Progress:** count it from database totals. The current counter counts completed stops twice (`full_analysis.py:145, 218`).

Because the `run/` folder is gitignored, back it up with the run if you need to resume on another machine. The exported CSV is a report, not resume state.

### 5.3 Old results (decided)
- The April results are frozen in `baseline/chennai-2026-04/`. The new pipeline **recalculates every stop**. No old scores are imported into the run log.
- Each run (5a, 5b, 6, 7) is archived separately.
- **Mapping for comparison:** link old numeric IDs to new IDs by mode and coordinates, using `stations.geojson`. Names have changed, so do not match on them. The 4 failed stops and the removed duplicate are not in that file. Check any rebuilt mapping against every known ID, coordinate and type before trusting it.
- **Carry names over:** export current published names into a reviewable seed for `chennai.names.csv`. This avoids repeating the geocoding. Then review which entries are true manual overrides.

### 5.4 Tests
- Interrupt during a stop, then resume.
- Resume twice with no new work; the exports stay the same.
- Shuffle the input rows or add a stop; existing IDs stay the same.
- A failed stop retries and keeps one row.
- A changed threshold is refused without `--new-run`.

---

## 6. Obsolete files and what to keep from them

| Script | Action | Absorb into the pipeline |
|---|---|---|
| `full_analysis.py` | Replace after the parity test | Scoring and colouring → `shade.py`; GeoJSON writing and summary report → `export.py`; UTF-8 console setup → the numbered entry scripts |
| `export_networks.py` | Delete | Per-segment properties are already in `full_analysis.py`. A `--sample N --modes ...` flag replaces its sampling. Drop the ASCII-name filter. |
| `proof_of_concept.py` | Delete | Optionally a `--debug-map <stop_id>` Folium view. Remove the runtime `pip install`. |
| `shade_analysis.py` | Delete | "Nearest stop to a point" can become `analyze --near lon,lat --dry-run` |
| `clean_transit.py` | Replace | Entrance filter, union-find merge, Latin-name preference, bbox clip, name deduplication and logging → `01_import_stations.py`, driven by YAML. Note that MRTS "duplicate geometry" removal really deduplicates by name. |
| `data_audit.py` | Replace | Counts, near-duplicates, bbox and raster checks → `audit.py`. Use NaN-safe statistics and `utm_epsg`. |
| `rename_metro.py` | Delete after ingest works | Mappings are **already migrated** to `chennai.names.csv`, with your corrections. The script still holds the old names, so do not run it. |
| `_probe.py` | Delete | Only the "inspect columns and sample names" idea → `audit.py`. Its paths are stale. |
| `suggest_names.py` | Delete | Reverse geocoding and rate limit → `naming/geocode.py`. Add a cache and retries. Use a generic, configurable user agent with no personal data, and follow Nominatim's usage policy for bulk requests. |
| `second_pass_names.py` | Delete | Zoom fallback and reject rules → `geocode.py`. The hardcoded list becomes "whatever is still unresolved". |
| `apply_names.py` | Delete | Suffix stripping, transliteration and duplicate numbering → `resolve.py`. Number only geocoded names, in stable ID order. Official station names that repeat across modes (such as Washermanpet) stay unnumbered. |
| `transliterate_names.py` | Delete | One Tamil mapping, including visarga → `naming/scripts/tamil.py`. Try `name:en` first, since transliteration gives rough spellings. |
| `deduplicate.py` | Delete | Coordinate deduplication → `01_import_stations.py`, **before** analysis. Log deduplication is not needed with a primary key. Nothing should delete network files after the fact; `export.py` publishes only referenced files. |
| `test_env.py` | Delete | An environment and output check can go in `audit.py` or `tests/` |
| `build.js`, `index.template.html` | Move to `web/` and parameterise | See section 3 |

**Other leftovers.** Confirm each with me before it is deleted:
- `outputs/maps/`, `outputs/archive/`, `outputs/poc_results.geojson`
- `outputs/name_suggestions.csv` (keep until names are migrated)
- `outputs/audit_run.log` (empty)
- `*_out.txt` and `*_err.txt`
- `data/chennai-random.csv` and `data/2015-chennai-flood.csv` (GDELT-style event data that no script here reads)
- `cache/` (335 MB, gitignored OSMnx cache)
- `chennai-metro-clean.geojson` and `chennai-mrts-clean.geojson` (once ingest reproduces them)

---

## 7. Order of implementation

### Phase 0: early setup

| Item | State |
|---|---|
| `baseline/chennai-2026-04/`: `stations.geojson`, `analysis_log.csv`, `networks/` (1173 files) | Done; compared with the originals, identical |
| NDVI raster backup in the same folder | Done; SHA-256 matches (`2afae10f…e813a1`) |
| `.gitignore`: all of `baseline/` | Done (decision 14) |
| `cities/chennai.yaml`, `cities/chennai.names.csv` | Done |
| `pipeline/03_ndvi_export.js` | Written; not run in Earth Engine |
| Commit and tag the starting point, `environment.yml` | Step 1 (below) |

### Step 1 status

| Item | State |
|---|---|
| Commit on `refactor-multicity` | `bf51816` |
| Tag `baseline-chennai-2026-04` | On `e07426b`, the last commit on `main`. Its April outputs are unchanged from `54dd1c9`, and it also has the pipeline scripts. Local, not pushed. |
| `environment.yml` | Written; dry-run solve succeeds on this machine |
| `pipeline/config.py` | Written; PyYAML is not yet installed in `chennai-shade` |
| Data moved to `data/chennai/raw/` and `legacy/` | Done; contents unchanged |

`paths.py` is deferred until a stage writes outputs. **The old scripts still use the previous `data/` paths, so they no longer find their inputs.** To run them as they were, check out the tag in a separate worktree and copy in the raster.

The baseline folder is about 293 MB on disk and sits on the same drive as the originals. It guards against overwrites, not drive failure (see "Limits of the tag" in section 8).

### Order of method changes (confirmed 2026-11-27)

Each of 5a, 5b, 6 and 7 is a **separate run with its own comparison report against the previous step** (5a is compared with April). Only the listed setting changes in each, so every change in the averages can be traced to one cause. All four runs use the same raster and cached walk graph. The stop list changes twice between 5a and 5b: step 5a-plus adds 15 stations, and the 5b run leaves out the 8 IITM shuttle stops (below). The 5b report compares only stops in both runs, and lists the removed ones separately.

| Run | `method` | `undirected` | `missing_segment` | `score_weighting` | Compared with |
|---|---|---|---|---|---|
| 5a | bbox | false | zero | segment | April |
| 5b | bbox | **true** | **exclude** | segment | 5a |
| 6 | **network** (600 m, trimmed) | true | exclude | segment | 5b |
| 7 | network | true | exclude | **length** | 6 |

5b changes two settings together, as confirmed. Its report counts the stops that had any missing segment, to help separate the two effects.

### 5a result: accepted 2026-11-29

Report: `outputs/chennai/comparison/5a_vs_april.md`. The run used the January 2026 PBF network: 1,168 stops complete and 4 failed, in 85 minutes. The same 4 stops failed in April.

| Measure | All matched stops |
|---|---|
| Matched | 1,167 |
| Median absolute difference | 0.00 points (pass rule: under 2) |
| Mean absolute difference | 0.14 points |
| 95th percentile absolute difference | 0.60 points |
| Within 1 / 2 / 5 points | 1,147 / 1,163 / 1,165 |
| Largest difference | 8.9 points (the two Ragas stops) |

Not matched: Puzhuthivakkam (new, no April score); BALAJI NAGAR, ADAMBAKKAM and THILAI GANGA NAGAR (excluded by decision).

**Largest differences, checked after the run:** for six of them (one Ragas stop, Birla planetarium / CLRI, Gandhinagar, `bus-n303569588`, `bus-n306551393` and Ration Shop), none of April's street steps that are missing from the new walk network were in the raw January extract, read with pyrosm before the walk filter. So the filter did not remove them. Streets added or redrawn after 1 January are the likely explanation. This does not rule out a pyrosm reading error, or date the edits. At Ration Shop, most of the change comes from streets cut off by the largest-connected-piece rule. Both Wimco Nagar stops gain streets through one junction; the cause could not be checked, because April's city map was not saved.

**The 4 failed stops** are IIT Madras shuttle stops. Streets are 8 to 26 m away, but the largest-connected-piece rule discards them (section 4.3).

### IITM shuttle stops: out of scope (decided 2026-11-29)

All 8 stops that the raw bus file lists under "IITM Transport Cell" (one is spelled "iITM") are campus shuttle stops, not public transit:

`bus-n4384940991`, `bus-n4384940992`, `bus-n4384979890`, `bus-n4384980791`, `bus-n4384985391`, `bus-n4384995091`, `bus-n4384996591`, `bus-n4385029489`

- **When:** from the **5b run onward**, not in 5a or 5a-plus. A run refuses a stop that disappears from its input (section 5.2), so the exclusion starts with a new run.
- **How (built 2026-11-29):** `exclude_stops` in the city config lists a `stop_id` and a reason for each stop, in any mode. The import removes them last, so excluding a stop cannot bring back a merged or duplicate one. `import_report.md` lists them under "Excluded stops", and an ID that matches no stop stops the import. Tests: `tests/test_import.py`.
- **The 5a run is protected by the run log:** it refuses the shorter list (checked on a copy), and `--new-run` archives it whole before 5b starts.
- **Counts:** 1,172 stops in 5a, 1,187 after 5a-plus, and 1,179 from 5b (1,054 bus, 51 metro, 20 MRTS, 54 suburban rail; 180 unnamed). Checked by running the import without writing its outputs.

### Step 5a-plus: station additions (decided 2026-11-27; complete 2026-11-29)

Runs **after the 5a comparison**, so 5a stays on April's 36 metro stations. 5a is accepted. The list of 15 stations was approved on 2026-11-29 (see below).

1. **Add 14 metro stations.** Basis: `outputs/chennai/metro_coverage_report.md`.
   - Green Line (4): Shenoy Nagar, Anna Nagar East, Anna Nagar Tower, Thirumangalam.
   - Yellow Line, opened October 2026 (10): Poonamallee Bypass, Poonamallee Bus stand, Poonamallee Government Hospital, Karayanchavadi, Kumananchavadi, Kattupakkam, Iyappanthangal, Thelliyaragaram, Porur Bypass, Porur Junction.
2. **Coordinates** come from OpenStreetMap **station** nodes. Cite the node ID and retrieval date for each. Flag any station whose node is tagged as under construction, or that has no station node.
3. **Wimco Nagar Depot** is included as a passenger station, through an exception to the `depot` filter in the config. The loader and import need a new setting for this. The raw file already has it (`node/9857416360`).
4. **Vadapalani (confirmed 2026-11-27):** the Yellow Line (Corridor 4) opened on 11 October 2026 with 11 stations from Poonamallee Bypass to Vadapalani. The stations between Porur Junction and Vadapalani are not open. Treat Vadapalani as **one interchange stop** serving the Green and Yellow lines, with a `lines` field listing both. It is the existing stop, so it adds nothing to the count.
5. **Names:** `stop_name` holds the short display name. A new `official_name` field holds CMRL's official long name. Use CMRL spellings where they differ in substance: **Washermenpet, New Washermenpet, Thiruvotriyur, Thiruvottriyur Theradi, Sir Thiyagaraya College**. Keep **High Court** as the display name.
   - This replaces the current overrides that give Thiruvottiyur and Thyagaraya College.
   - It applies to metro only. The suburban rail station Washermanpet is not covered.
   - `stations_input.geojson` currently calls the display field `name`; rename it to `stop_name` in this step.

With 15 stations added, **metro has 51 stops after 5a-plus** (confirmed) and the total goes from 1,172 to 1,187, if every station can be placed and none shares coordinates with another stop.

**Run order (confirmed 2026-11-27):** after you accept the April comparison, add the 15 stations **to the 5a run, with the same settings**, so results for existing stops do not change. 5a-plus, 5b and later runs share the larger stop list. The added stops have no April score.

#### Approved stations and implementation (2026-11-29)

- **Approved:** all 15 stations. The coordinates, OSM IDs and reasons are in `cities/chennai.yaml` (14 under the metro source's `add`; the depot under `clean.keep`). OSM data retrieved 2026-11-29, © OpenStreetMap contributors, ODbL. This replaces the "station nodes" rule in item 2 for the four Green Line stations.
- **Green Line:** no station node was found. The coordinates are the centre of the bounding box of each station outline: ways `393560244` (Shenoy Nagar), `1314817097` (Anna Nagar East), `1314817095` (Anna Nagar Tower) and `1314817096` (Thirumangalam). `import_report.md` lists all four under "Flagged stations".
- **Yellow Line: the 10 stations were added to OSM after the January 2026 extract** (all their node IDs are above the highest node ID in it). **Their scores therefore use January streets and 2023 NDVI** (the raster covers January to April 2023). Later changes around these stations are not reflected.
- **Opening status** rests on the CMRL press releases in the coverage report. None of the 15 station objects was tagged as under construction, but OSM tags alone do not show that a station is open.
- **Vadapalani** stays one stop, `metro-n5319972798`, at its April coordinates, with lines Green and Yellow. OSM's second station node, `14240033431` (157 m away), is not imported.
- **Display name:** "Poonamallee Bus Stand" (CMRL writes "Bus stand", which `official_name` keeps).
- **`official_name` and `lines`:** `cities/chennai.metro_stations.csv` has a row for each of the 51 metro stops, keyed by `stop_id`. Official names are spelled as in `data/chennai/reference/cmrl_stations.csv`, and the lines come from the same file. Other modes leave both empty.
- **Walkability check (January network, 5a method, no scoring):** all 15 produced streets within 29 m of the station.
- **Checked without writing to the real run:** the new list has 1,187 stops (51 metro). The 1,172 existing stops keep their IDs, coordinates and modes; five metro display names change spelling. A copy of the 5a run log accepted the list and added exactly 15 pending stops.
- **5a backup:** `outputs/chennai/run/backup/5a-accepted-2026-11-29/` (run folder, stop list, import report and SHA-256 list). It is gitignored and on the same drive.

#### 5a-plus result: complete 2026-11-29

- **Import:** 1,187 stops (1,062 bus, 51 metro, 20 MRTS, 54 suburban rail), 17 merged groups, 1 coordinate duplicate, 22 renamed, 188 unnamed, 4 flagged, 0 warnings.
- **Analysis:** all 15 new stations scored, with 0 failures. Run totals: **1,183 complete, 4 failed** (the IITM stops). Metro mean: **21.8%** (51 stops).
- **Checked against the 5a backup:** the 1,168 earlier successful rows and their network files are unchanged, and the run settings are the same.
- **Missing NDVI:** no segment in the run lacks a value (0 of 780,734).

#### Findings to report (recorded 2026-11-29)

| Group | Stations | Scores |
|---|---|---|
| Yellow Line, added in 5a-plus | 10 | 2.7% (Porur Junction) to 16.2% (Poonamallee Bypass) |
| Green Line, Anna Nagar area, added in 5a-plus (Shenoy Nagar, Anna Nagar East, Anna Nagar Tower, Thirumangalam) | 4 | 40.5% to 66.3% |

- Porur Junction is the lowest of the Yellow Line stations and the **second lowest** of the 51 metro stations. The lowest is Thiruvottriyur Theradi, at 2.0%.
- Wimco Nagar Depot, the 15th added station, scores 7.7%.
- **Caveat:** Yellow Line scores use January 2026 streets and 2023 NDVI, both from before these stations opened (11 October 2026). Later changes around them are not reflected.
- These are 5a-method scores (April's method). Steps 5b, 6 and 7 change the method.

### Step 5b: accepted 2026-11-29

#### Result

Report: `outputs/chennai/comparison/5b_vs_5a.md`, comparing the 5b run with 5a (with 5a-plus), archived as `run/archive/20261127125525-5c36e31c`. 5b completed all 1,179 stops with 0 failed.

| Measure (stops scored in both runs) | 5a | 5b |
|---|---|---|
| Stops compared | 1,179 | 1,179 |
| Stops with the same score (largest difference 0.00) | | 1,179 |
| Mean score | 27.26% | 27.26% |
| Segments (summed over stops) | 780,470 | 390,235 |
| Distinct streets (summed over stops) | 390,235 | 390,235 |

- No street is in only one of the runs, and no shared street differs in NDVI or shaded status.
- No segment in either run lacks NDVI, so the missing-segment rule changed nothing.
- The 8 IITM stops were removed, as intended.

**April's segment counts were doubled; its percentages were correct in that respect.** April used the directed graph. Checked on 2026-11-29 in April's 1,173 saved network files: all 387,916 streets (counted per file) are saved exactly twice (775,832 segments), and the two copies never differ in NDVI or shaded status. Counting each street once changes no file's percentage. The "N of M street segments" counts, which the live map still shows, are therefore twice the number of streets. This says nothing about April's other flaws, such as the square study area and disconnected fragments.

#### Design

- **Changes from 5a:** `walk.undirected: true` and `walk.missing_segment: exclude`. April's `bbox` method and segment weighting are unchanged. The stop list drops the 8 IITM stops (1,179 stops).
- **Undirected:** `ox.convert.to_undirected` on each stop's local graph (`pipeline/shade.py`). Tests with made-up streets cover two-way streets, loops and parallel streets with different geometry (`tests/test_shade.py`).
- **Exclude:** a segment without NDVI is left out of the score and the mean. `segments_total` still counts every segment, and `segments_missing` those left out. If none has a value, the score and mean are empty. In the network file such a segment has a null `mean_ndvi` and is grey (`#8c8c8c`); the colour is provisional until step 9.
- **`ANALYSIS_VERSION` is unchanged:** the two settings are part of the run's fingerprint, and the 5a settings still give April's method.
- **Comparison:** `06_compare.py --against <run folder>` matches by `stop_id`, lists removed, added and unscored stops separately, and checks whether both runs used the same streets with the same NDVI. It has no pass rule.
- **The 5a run** (with 5a-plus) moved to `outputs/chennai/run/archive/20261127125525-5c36e31c/` when 5b started with `--new-run`.

**Two independent 5b runs gave identical results.** The archive's `20261129073450-5ae9e28b` is your own earlier 5b run (13:04 to 14:12 IST on 2026-11-29); the current run started at 16:18. Their settings, 1,179 result rows (ignoring `updated_at`) and 1,179 network files are identical. The runs were separate, with the same code, inputs and settings, so this shows the results repeat; it is not a check by a different method. **Keep this folder.**

### Step 6 test results (2026-11-29); full run not started

You ran the way-tag read, the one-stop run, the 50 stops, the netcheck and the fragment run. The settings were those of commit `b23d3f2`.

**50 test stops:** 50 complete, 0 failed, about 1 second per stop, peak memory 413 MB (your figures). `netcheck`: 50 passed, 0 with problems. Compared with the same stops in the full 5b run (`outputs/chennai/comparison/6_test50_vs_5b.md`; explanations in `6_test50_changes.md`):

| Mode | Stops | 5b mean | Step 6 mean | Change |
|---|---|---|---|---|
| bus | 36 | 28.58 | 22.18 | -6.39 |
| metro | 4 | 10.62 | 9.45 | -1.18 |
| mrts | 5 | 19.94 | 18.66 | -1.28 |
| suburban_rail | 5 | 15.58 | 10.52 | -5.06 |
| All | 50 | 24.98 | 19.65 | -5.33 |

- 39 stops fell and 11 rose, from -28.7 to +15.6. The rail groups are small, and the 50 are not a city sample.
- Streets counted (summed over stops) fell from 16,821 to 8,098. Untrimmed streets in both runs have identical NDVI. Most of the large changes come from streets in 5b's square that are not within a 600 m walk.
- 707 streets have under 10 m reached and still count as full segments. Leaving them out would change scores by +0.08 on average, and 5 stops by 2 points or more (largest +4.7). Step 7 addresses this.
- Flags: `far_snap` 0, `far_scored` 0, `walk_ends_early` 0, `level_rule_applied` 2 (St Thomas Mount, snap 50.0 m; Thiruvallikeni), `ambiguous_side` 14 under the first rule. Both level-rule cases passed over a footbridge (`bridge=yes`, `layer=1`).
- To check later: at `bus-n9865222174`, 45 shaded streets in 5b come within 300 m of the start in a straight line but are not in the walk. Saved results cannot tell a barrier from a missing link in OSM.

**Spot-check maps** (`python -m pipeline.spotcheck`; 7 stops; the HTML files are not committed): you reviewed them and they look right. **Keep the bridge rule, including St Thomas Mount's start point.**

**8 fragment stops:** 8 complete, 0 failed; every walk reaches 600 m.

| Stop | 5a | Step 6 | Streets | Snap | Flags |
|---|---|---|---|---|---|
| `bus-n4384985391` | 100% of 6, 702 m away | 90.9% | 22 | 8.8 m | none |
| `bus-n4384980791` | 100% of 6, 698 m away | 90.9% | 22 | 4.6 m | none |
| `bus-n4385062589` | 69.2% of 26, 570 m away | 90.9% | 22 | 37.9 m | none |
| `bus-n4385062689` | 69.2% of 52, 508 m away | 90.9% | 22 | 133.5 m | `far_snap`, `far_scored` |
| `bus-n4384979890` | failed | 100.0% | 15 | 5.8 m | none |
| `bus-n4384995091` | failed | 100.0% | 9 | 6.9 m | none |
| `bus-n4384996591` | failed | 90.0% | 20 | 16.4 m | none |
| `bus-n4385029489` | failed | 90.0% | 20 | 3.5 m | none |

The four stops with April's flaw now score streets next to their own start point. For all four, the nearest scored street is the one they snap to.

#### Campus stops (2026-11-29)

**Decided: 21 IIT Madras campus shuttle stops are excluded.** Your reason: IIT Madras is a gated campus not served by MTC buses inside it. I have not checked MTC's routes independently.

- **Excluded in three steps:** the 8 stops tagged `IITM Transport Cell` (from 5b); then the two "Admin bus stop" stops, whose operator tag is missing in OSM; then 11 more, including `bus-n330654132` (tagged operator `IIT-M`). In the config, the 11 carry your reason; the earlier 10 keep their original, more specific reasons.
- **Kept:** IIT Gate Bus Stop (`bus-n5631301422`, 64 m inside) and IIT/CLRI (`bus-n325191941`, 5 m inside), which are at the public gate on the main road. A second IIT/CLRI stop, `bus-n310100943`, is 24 m outside.
- **Counts expected from the next import:** **1,166 stops** (1,041 bus, 51 metro, 20 MRTS, 54 suburban rail), 21 excluded; 170 unnamed, 24 of them with `name:en`. These were worked out from the current stop list, not from an import. `stations_input.geojson` still lists 1,179 until then.
- **Comparison with 5b:** step 6 will list 13 stops as removed (the 2 + 11). The 8 earlier ones are in neither run. None of the 21 is among the 50 test stops. The two "Admin bus stop" stops and 6 of the tagged stops stay in the fragment fixtures.
- **Method:** OSM way `24730814`, "Indian Institute of Technology - Madras" (`amenity=university`), outline of 90 points (2.46 km²), looked up on Nominatim on 2026-11-29. © OpenStreetMap contributors, ODbL. It is today's outline, not the January extract's. All 21 fall inside it, as do the two kept gate stops. No stop of another mode does.

| # | Stop | OSM name or tag | Inside the boundary | Basis | Excluded from |
|---|---|---|---|---|---|
| 1 | `bus-n4384940991` | Vanavani | 173 m | `IITM Transport Cell` operator tag | 5b onward |
| 2 | `bus-n4384940992` | Vanavani | 174 m | `IITM Transport Cell` operator tag | 5b onward |
| 3 | `bus-n4384979890` | E1 bus stop | 104 m | `IITM Transport Cell` operator tag | 5b onward |
| 4 | `bus-n4384980791` | Gajendra Circle | 305 m | `IITM Transport Cell` operator tag | 5b onward |
| 5 | `bus-n4384985391` | Gajendra Circle | 288 m | `IITM Transport Cell` operator tag | 5b onward |
| 6 | `bus-n4384995091` | E1 bus stop | 120 m | `IITM Transport Cell` operator tag | 5b onward |
| 7 | `bus-n4384996591` | Post office bus stop | 160 m | `IITM Transport Cell` operator tag | 5b onward |
| 8 | `bus-n4385029489` | Post office bus stop | 166 m | `IITM Transport Cell` operator tag | 5b onward |
| 9 | `bus-n4385062589` | Admin bus stop | 344 m | inside the campus, no operator tag | step 6 |
| 10 | `bus-n4385062689` | Admin bus stop | 305 m | inside the campus, no operator tag | step 6 |
| 11 | `bus-n330654132` | operator `IIT-M` | 233 m | campus decision, operator tag | step 6 |
| 12 | `bus-n5632367707` | Campus cafe | 270 m | campus decision | step 6 |
| 13 | `bus-n5628388498` | Taramani Guest House | 124 m | campus decision | step 6 |
| 14 | `bus-n330780590` | Taramani Guest House | 107 m | campus decision | step 6 |
| 15 | `bus-n4384995092` | MOH bus stop | 104 m | campus decision | step 6 |
| 16 | `bus-n4385019891` | MOH bus stop | 94 m | campus decision | step 6 |
| 17 | `bus-n4385019892` | D Type bus stop | 159 m | campus decision | step 6 |
| 18 | `bus-n5632367706` | none | 283 m | campus decision | step 6 |
| 19 | `bus-n330780591` | none | 270 m | campus decision | step 6 |
| 20 | `bus-n2245351858` | none | 187 m | campus decision | step 6 |
| 21 | `bus-n330780587` | none | 149 m | campus decision | step 6 |

#### Narrower ambiguous-side rule (2026-11-29)

**Added:** a stop is checked only if its snap distance is at least `walk.snap.ambiguous_min_snap_m` = **5 m**. A stop nearer its street than that is taken to be on it. The other conditions are unchanged. Scores do not change.

- **On the 50 saved results:** 14 flags become **8** (Alandur, Wimco Nagar, Velachery, Thiruvallikeni, Thirumayilai, Puzhuthivakkam, Tambaram, Avadi). All 6 bus flags drop: they were 1.0 to 4.2 m from their street, with the other street about 11 to 21 m away. This was counted by filtering the saved snap distances, not by a new run.
- **Why 5 m:** it assumes two carriageways are at least 10 m apart, so a stop between them is at least 5 m from each. A narrower median could be missed.
- **Full-run estimate, by mode:** the test set has far more rail than the city (28% against 11%), so scaling its overall share overstates the count. By mode, rail and metro give about 71 flags (8 of 14, over 125 stops). Bus stops had 0 of 36 under the new rule; that does not mean none, and up to roughly 8% of them would still be compatible with it. So expect roughly 70 to 160. The same method gives about 250 for the old rule, not the 330 reported earlier.

### Step 6 first full run (2026-11-29): not accepted (superseded by the accepted rerun below)

Your run: 1,166 complete in 16.5 minutes; `netcheck` 1,166 passed. Against 5b (`outputs/chennai/comparison/6_vs_5b.md`): mean score 27.14 → 24.47, median absolute difference 4.30 points, 95th percentile 19.82. Guindy metro (52.3 → 5.6) looks right: 5b's square took in Guindy National Park and Raj Bhavan. This report predates the hold-out rule below, so its averages include every stop. Flags: `ambiguous_side` 226 (above the 70 to 160 estimated earlier), `level_rule_applied` 27, `walk_ends_early` 5, `far_snap` 1.

**Not accepted:** some stops were scored on almost nothing. Nine had under 10 scored segments or under 1,000 m of reachable street (all nine under 10 segments; six under 1,000 m).

| Stop | Segments, reach | Snapped to | Diagnosis |
|---|---|---|---|
| Narayana puram `bus-n1899720980` | 1, 59 m | residential | Isolated stub, 6.2 m from the main network |
| Ambattur `rail-g0be383fc9d` | 1, 60 m | steps | Isolated station steps and footbridge, 52 m away |
| Potheri `rail-g798ec5a0c5` | 1, 75 m | steps | The same, 25 m away |
| Sathya Studio `bus-n249497892` | 1, 492 m | pedestrian | Isolated pedestrian way, 4.7 m away |
| Banyan Tree `bus-n334713155` | 1, 492 m | pedestrian | A piece of the same size, along the old bridge, 4.7 m away |
| V.O.C. Nagar `rail-g084de88028` | 3, 736 m | service | May be a real barrier: the rail yard, with no mapped crossing east |
| `bus-n9859933228` | 9, 1,414 m | primary link | May be a real barrier: Outer Ring Road service road |
| Padi `bus-n10291068733` | 5, 1,589 m | primary | Interchange; a road 16.5 m away gives 6,868 m but is a 1,389 m walk from the start. May need a manual start |
| Bus stop 2 `bus-n12076683371` | 7, 1,792 m | track, 315 m away | Inside Panimalar Engineering College |

The first five were the only stops in the run whose start was outside the main network (99.1% of the city's street length is one connected piece), and the only five with `walk_ends_early`. The diagnosis was a read-only check of the graph, tags, saved results and maps. "May be a real barrier" rests on the OSM map, which may lack a real crossing.

#### Changes decided (2026-11-29)

1. **Snap only to the main connected network** (the piece of the city graph with the most street length). **This replaces "flag, don't switch" for isolated pieces (decision 28).** Reason: the new start is the nearest point on the main network, which for the five affected stops is at most about 40 m farther. It is not a jump to a distant larger piece, as April's method was. The 40 m was measured on these stops and **is not a limit in the code**; the only limit is the 500 m search, and `far_snap` flags starts over 100 m. The bridge rule still applies. An override can still choose any way. Each stop records any nearer isolated way passed over (`isolated_way_skipped`).
2. **`limited_walk_network` flag:** under 2,000 m of reachable street **or** under 10 scored segments (`walk.limited_walk`). **The score is kept and published with a caveat. The stop is left out of city-wide averages, per-mode averages and top and bottom rankings, and summaries report how many were held out.** The run summary and `06_compare.py` do this (a stop flagged in either run is held out of both sides). **The export and the map (steps 8 and 9) must do the same,** using `runlog.is_held_out`.
3. **Exclude Bus stop 2** (`bus-n12076683371`) as a college campus stop: **22 exclusions; 1,165 stops expected** (1,040 bus).
4. **V.O.C. Nagar, `bus-n9859933228` and Padi stay flagged. They may be real barriers, or may need a manual start point (`snap_overrides`) later.**
5. **Keep the 5 m ambiguous-side rule.** It skips Padi (4.4 m), which the new flag covers.

**Tests:** all 119 pass (2026-11-29), including the one that reads the real Chennai sources. Switching off the main-network rule, or either summary's hold-out, makes tests fail.

**Expected from the next run (a prediction from saved lengths, not a result):** six stops held out (V.O.C. Nagar, `bus-n9859933228`, Padi, Thiruvottiyur `rail-ge1410ee009`, Sathya Studio at about 1,853 m, and Varadharajapuram `bus-n9865864093`). The segment counts of the five moved stops are not known.

### Step 6: accepted 2026-11-29

Your rerun, with the changes above: **1,165 complete; `netcheck` 1,165 passed.** Report: `outputs/chennai/comparison/6_rerun_vs_6_first.md`, against the first step 6 run (archived as `run/archive/20261129132352-60231d71`). I checked these figures against the two run logs.

- **Counted stops:** 1,159, after holding out 6. **1,155 are unchanged.**
- **The four that changed** are isolated-piece stops, which now score their neighbourhoods:

| Stop | Segments | Score |
|---|---|---|
| Banyan Tree `bus-n334713155` | 1 → 78 | 0 → 46.2% |
| Potheri `rail-g798ec5a0c5` | 1 → 102 | 0 → 33.3% |
| Ambattur `rail-g0be383fc9d` | 1 → 153 | 0 → 6.5% |
| Narayana puram `bus-n1899720980` | 1 → 110 | 0 → 5.5% |

- **The fifth moved stop,** Sathya Studio `bus-n249497892`, went from 1 to 26 segments (0 → 11.5%, 1,853 m) and is held out.
- **6 held out (`limited_walk_network`),** as predicted: Padi, Sathya Studio, `bus-n9859933228`, Varadharajapuram, V.O.C. Nagar and Thiruvottiyur.
- **City mean: 24.49%** over the 1,159 counted stops (24.41% for the same stops in the first run).
- **Removed:** Bus stop 2.

### Step 7: build and run notes (2026-11-29)

- **Score:** `100 × shaded reached length ÷ scored reached length` (`walk.score_weighting: length`). A trimmed street weighs only its reached length. A street without NDVI is left out with its length. With nothing to score, the score is empty.
- **Secondary field:** `segment_score`, the share of streets (step 6's score), is kept in each stop's diagnostics and in `analysis_log.csv`. `length_scored_m` and `length_shaded_m` record the two lengths. **The export (step 8) should carry `segment_score`.**
- **Unchanged:** the streets reached, their NDVI and shaded status, the flags, and the `limited_walk_network` rule and hold-out. `segments_*` still count streets, and `mean_ndvi` is still the plain mean over streets.
- **Needs the network method:** `length` with `bbox` is refused.
- **Comparison:** `06_compare.py` checks each saved score by its run's own weighting. Against a segment-weighted run it reports how many stops have a `segment_score` equal to the earlier score, which should be all of them. A trimmed street is now included in the NDVI check when both runs reached the same part.
- **No 50-stop test** (your decision): step 7 changes only the scoring, and the comparison above checks that on every stop.
- **Tests:** all 131 passed when built. Weighting every street equally makes the length-weighting tests fail.
- **Full run:** 1,165 stops, 18 minutes (your run).
- **Comparison check fixed:** the first comparison stopped on `bus-n5259141322` (file 14.0%, saved 14.1%). The file gives lengths to 0.01 m, and the check rounded its own result before comparing. A length-weighted score must now be one that lengths within 0.005 m of the file's can round to. The segment-count check is unchanged.
- **Read-only check of all 1,165 saved scores:** the old check rejects 3 (`bus-n5259141322`, `bus-n9554098006`, `bus-n9859554219`), all within 0.00006 points of an x.x5 boundary. Rounded lengths can move a score by at most 0.0060 points. No saved score is unexplained, so no rerun is needed. Every stop's saved streets, and its `segment_score`, equal accepted step 6.

### Step 7: accepted 2026-11-29

Report: `outputs/chennai/comparison/7_vs_6.md`, against accepted step 6 (`run/archive/20261129140453-57f75d20`). The only setting that differs is `score_weighting`.

- **Checks:** the segment-count score matches step 6 for **1,165 of 1,165** stops. No street is in only one run, and no street's NDVI or shaded status differs.
- **City mean: 24.49% → 26.12%** over 1,159 counted stops; 6 are held out.
- **Change per counted stop:** median absolute 2.40 points, 95th percentile 11.51, largest +22.9 (Varadharajapuram `bus-n9865864106`, 2.9% → 25.8%).
- **Interpretation:** length weighting stops short unshaded junction pieces outvoting long shaded streets, so **the score now reflects the share of walking distance in shade.** Here, walking distance means the length of street reachable within 600 m, each street counted once, and shade means NDVI above the threshold beside the street. It is not measured along particular trips. Public wording (step 9) should keep to this.
- **`mean_ndvi` (decided, was P10):** weight it by reached length too, leaving out streets without NDVI, as the score does. **The export computes it from the network files** (`mean_ndvi` to 4 decimals and `length_reached_m` to 0.01 m on every street), so no rerun is needed. The run log keeps the plain mean over streets.

### Step 8, names: done 2026-11-29

`python pipeline/07_names.py --city chennai` writes `outputs/chennai/stop_names.csv` and `names_report.md`. Rules are in `pipeline/naming.py`, transliteration in `pipeline/translit.py`. (06 is the comparison script, so names are 07 and the export will be 08.)

- **Order:** override (final) → existing name in English letters → English name tag, unless generic → the tag from another stop with the same Tamil name → saved lookup as "Near …" → transliteration (always flagged). A disagreement between a name and its English tag is flagged unless an override settles it.
- **No repeat numbers** (decision 46). They were dropped **because they implied an order along the road.** Where looked-up road names repeat, the saved locality is added if it tells them apart. Names that still match stay identical; `stop_id` keeps the stops distinct. A locality is the suburb in the saved label or, failing that, the next place in the saved address line. Where it is a Corporation zone, the stop is flagged.
- **Lookups:** `cities/chennai.geocode_cache.csv` holds April's saved lookups for the 170 unnamed stops. No new request was made. Their accuracy has not been rechecked. `--geocode` is needed for any network use.
- **Review notes:** `cities/chennai.name_review.csv` holds hand-written readings, extra flags (meaning, spelling) and suggestions. They never rename a stop. An approved suggestion becomes a row in `chennai.names.csv`, which can now name one stop by `stop_id`. Readings, meaning checks and spellings are the assistant's, not checked against an official source.
- **Config:** `naming` in the city YAML sets the local script, generic names, casing words, files, "Near" wording and lookup patterns. A new script needs a transliterator in `translit.py`.
- **First run:** 1,165 named: 923 existing names, 149 lookups, 70 English tags, 22 overrides, 1 borrowed. None is empty or in Tamil script. 136 are flagged. 78 looked-up stops share 29 names.
- **Tests:** all 155 passed when built.

#### Review approved (2026-11-29)

- **Approved:** every suggestion except rows 16 (Arsasi Mandi), 28 (Moolakkothanam) and 29 (Sothupakkam Hd Rd), which are unchanged and stay flagged. Row 12 uses "Tambaram Bus Station". Rows 101–102 use the spelling "Mofussil". This added 31 overrides by `stop_id`.
- **Title case, not overrides, for capitals** (`naming.title_case`): lowercase words get a capital, except listed connecting words after the first; listed acronyms are written in capitals when they are whole words (so "P.Orr & Sons" keeps "Orr"). It applies to every name except an override. It also gives rows 11, 31 and 55. Besides rows 57–110, it changed only those four stops.
- **Settled:** the "Keep" rows and row 55 (36 stops) are recorded in `chennai.name_review.csv` as `settled_name` and `settled_reasons`. A stop is flagged again if either changes.
- **Result:** 1,165 named: 905 existing names, 148 lookups, 58 English tags, 53 overrides, 1 borrowed. None is empty or in Tamil script. **3 remain flagged.** All 158 tests pass.

### Step 8: accepted 2026-11-29

With one more correction: "Ashoknagar Moffussil" → "Ashok Nagar Mofussil" (override).

### Step 9, export and web map: build notes (2026-11-29)

- **Export:** `python pipeline/08_export.py --city chennai` writes `web/dist/data/chennai/`: `stations.geojson`, one `networks/{stop_id}.geojson` per stop (`s`: 1 shaded, 0 not, null no NDVI; `m`: reached metres) and `summary.json`. It refuses an unfinished run, other settings or inputs, or stops that differ from the stop list or names. The folder is **tracked**, because Vercel cannot run the pipeline. This replaces `outputs/{city}/web/` in section 3.
- **Figures:** `mean_ndvi` is weighted by reached length (decision 43); NDVI to 3 decimals, street lines to 5. Held-out stops are in no mean, ranking or cluster colour. City mean 26.12% over 1,159 stops, as accepted at step 7. About 30 MB of network files.
- **Web:** the template and `build.js` are in `web/`; `vercel.json` publishes only `web/dist`. `web/dist/index.html` is built with the token and is not tracked. The build refuses a token that does not start with `pk.`. Names are escaped and the stray fence is gone (section 0.2, items 7–9). The shade colours are defined once; the legend keeps its gradient. There was no stats panel before, so "City summary" is new, in the title panel with "Method".
- **Checked:** all 176 tests pass. The page was run in headless Edge with a stand-in for Mapbox GL JS on the real data: panels, popups, network loading and escaping. **The basemap, map styling and cluster behaviour need the real preview.**

### Step 9: accepted 2026-11-29

You checked the preview: basemap, clusters, legend, summary panel, hover networks, popups and caveats all work.

| Final Chennai figures | Stops | Mean score |
|---|---|---|
| City | 1,165 (6 held out) | **26.1%** |
| Bus | 1,040 | 26.4% |
| Metro | 51 | 18.3% |
| MRTS | 20 | 31.6% |
| Suburban rail | 54 | 25.9% |

Means leave out the 6 held-out stops.

**Final fixes before going live:**

- **Generic names:** a stop named like one of `naming.generic_names` gets the locality from its saved lookup (`naming.generic_format`, "Bus Stop, Kotturpuram"). A neighbourhood listed in the address ahead of the ward or zone is preferred to the zone. The 7 such stops had no saved lookup, so 7 new Nominatim lookups were made with `--geocode` and cached. Six got a neighbourhood or suburb; "Bus Stop, Anna Nagar" has only a zone and is flagged. Their earlier "settled" records were removed. **4 stops are now flagged.**
- **Title panel:** it shows the city mean and stop count; averages, rankings and method open on a click.
- **Narrow screens (700 px or less):** the stop panel is a sheet along the bottom, and the title panel stays short while a stop is selected. Checked for overlap in headless Edge at 320×568, 390×780, 640×360, 701×700 and 1280×860, with a stand-in map.
- **Release:** the previous live `main` is tagged `pre-refactor-live`; `refactor-multicity` is merged into `main`.

### Remaining phases

| Step | Work | Done when |
|---|---|---|
| 1 | Commit and tag, `environment.yml`, `pipeline/config.py`; move data under `data/chennai/` and update the YAML paths | Config loads and validates |
| 2 | `01_import_stations.py`: stable IDs, cleaning, rail rules, deduplication | 1063 bus, 36 metro, 20 MRTS, 54 suburban rail; 3 rail stations excluded (1173 before coordinate deduplication; every later difference explained). **Done:** 1,172 stops (1,062 bus, 36 metro, 20 MRTS, 54 suburban rail), 17 merged groups, 1 coordinate duplicate, 20 renames, 188 unnamed bus stops, 0 warnings |
| 2b | **Metro coverage check:** compare metro stops with the official CMRL station list, including any stretches opened in 2026. Save the list under `data/chennai/reference/` with its source URL and retrieval date. Match by name and distance. | A report lists missing stations (such as Shenoy Nagar), extra stops and doubtful matches. **Done:** 15 names missing, none extra; matched by name only. Decisions are in step 5a-plus. |
| 3 | `pipeline/runlog.py` and its tests (`python -m unittest tests.test_runlog -v`). **Done:** 16 tests OK, none skipped (run on 2026-11-27). | The tests in 5.4 pass |
| 4 | `04_network.py` (single download), `network.py`, `shade.py`, `05_analyze.py` with April's method only (other method settings are refused). Test stops: `cities/chennai.test_stops.csv` (50). A test with `--stops` runs in its own folder, `run/test-{file}/`. **Done (2026-11-27):** the first Overpass download failed, so retries and a PBF source were added. On the January 2026 PBF network, 50 stops completed with 0 failed, and resume worked (10 skipped, 40 processed). `pipeline/06_compare.py` compares a run with April: 49 matched, mean absolute difference 0.09 points, all within 2; Puzhuthivakkam has no April score. Its number is the same as the planned `06_names.py` (step 8). | The 50 stops run and resume correctly |
| 5a | **Baseline comparison:** all stops, April's exact method (bbox, segment weighting, directed graph, missing = zero); report missing segments per stop. Goal: show that the refactor reproduces April's results. | **Gate:** you accept the report against April. **Done: accepted 2026-11-29** (median 0.00) |
| 5a-plus | **Station additions:** 14 new metro stations and Wimco Nagar Depot; metro names (see above) | **Gate:** you accept the list of added stations, node IDs and flags. **Done:** accepted 2026-11-29; imported and run (1,183 complete, 4 failed, of 1,187) |
| 5b | **Data handling:** undirected graph, exclude missing NDVI; new run | **Gate:** you accept the report against 5a. **Done: accepted 2026-11-29** (all 1,179 scores identical) |
| 6 | **Walk distance:** `method: network`, 600 m, trimmed; new run | **Gate:** you accept the report against 5b. **Done: accepted 2026-11-29** (1,165 stops; city mean 24.49% with 6 held out) |
| 7 | **Scoring:** `score_weighting: length`; new run | **Gate:** you accept the report against step 6. **Done: accepted 2026-11-29** (city mean 26.12% with 6 held out) |
| 8 | `07_names.py` (**accepted 2026-11-29**); `08_export.py` was built with step 9. Unnamed bus stops: use `name:en` first (37 stops up to 5a-plus; 29 from 5b, as all 8 IITM stops have one), then reverse geocoding for the rest. | No coordinate or Tamil-script names remain, or each is listed for review; the corrections and spelling fixes appear |
| 9 | `web/` and Vercel: four modes, new wording and score explanation | You approve a preview deployment. **Done: accepted 2026-11-29** |
| 10 | Remove obsolete files, with your confirmation; settle the open items | Only the new pipeline remains |
| 11 | Add a second city using only YAML and data | No code changes needed |

Stops added after the April run, such as Puzhuthivakkam, have no baseline score. Reports list them separately. Excluded stations are listed as removed.

Keep the live map on the April results until step 9. This avoids publishing a mix of methods. **Until then, the live map also shows the misleading scores caused by the disconnected-fragment flaw** (section 4.3), such as 100% from 6 segments about 700 m away at two IITM stops.

---

## 8. Decisions (confirmed 2026-11-26)

| # | Topic | Decision | Where |
|---|---|---|---|
| 1 | GEE script | Recreate as `pipeline/03_ndvi_export.js` from the original parameters: S2 SR Harmonized, 2023-01-01 to 2023-04-30, cloud < 5%, median, NDVI from B8 and B4, clipped to the bbox, GeoTIFF at scale 10 in EPSG:4326. City name, bbox and dates come from config values. | 0.1 |
| 2 | Walk distance | Switch to true network distance: 600 m along the walk network from the stop node. A separate step after the baseline comparison. | 4.3, 4.5 |
| 3 | Scoring | Switch to a street-length-weighted shade score. Its own step, also after the comparison, following the walk-distance step. | 4.5 |
| 4 | Old results | Keep as the baseline. Recalculate everything in the new pipeline. | 5.3 |
| 5 | Network source | A single OSMnx download for the bbox. | 4.1 |
| 6 | Rail modes | Split into `mrts` and `suburban_rail` (all other lines). `mrts` is Beach–Velachery plus the extension (row 8). | 9 |
| 7 | Metro names | Stored in `cities/chennai.names.csv`: சின்னமலை → Little Mount; சுங்கச்சாவடி → Tollgate; எல் ஐ சி → LIC; புது வண்ணாரப்பேட்டை → New Washermanpet. | `chennai.names.csv` |
| 8 | MRTS extension | The Velachery–St Thomas Mount extension **is open (since March 2026)**. Add Puzhuthivakkam as `mrts`, using OSM coordinates. Classify St Thomas Mount as `mrts`. Keep Adambakkam excluded for now: **"verify whether trains stop here"**. Exclude Balaji Nagar and Thilai Ganga Nagar. | 9 |
| 9 | Streets crossing the walk limit | Trim to the reachable length. Do not drop the whole segment. | 4.3 |
| 10 | Missing NDVI | Exclude those segments from the score, and report the count per stop. | 4.4 |
| 11 | Two-way streets | Count each street once, using an undirected walk graph. | 4.3 |
| 12 | Metro coverage | Add a step that checks metro stops against the official CMRL station list, including any stretches opened in 2026, and flags missing stations such as Shenoy Nagar. | 7, step 2b |
| 13 | Spelling | In the names file: Parktown → Park Town; Tiruvelikeni → Thiruvallikeni; Mundakanni Amman Koil → Mundakakanni Amman Koil; Kasturiba Nagar → Kasturba Nagar; Charrjage Works → Carriage Works. | `chennai.names.csv` |
| 14 | Baseline | `baseline/` is entirely gitignored and not committed. The git tag `baseline-chennai-2026-04` preserves the April outputs. | 7, phase 0 |
| 15 | Station additions (2026-11-27) | Add the 4 missing Green Line and 10 Yellow Line stations after 5a, with cited OSM station nodes. | 7, step 5a-plus |
| 16 | Wimco Nagar Depot (2026-11-27) | Include it, through an exception to the `depot` filter. | 7, step 5a-plus |
| 17 | Vadapalani (confirmed 2026-11-27) | The Yellow Line opened on 11 October 2026 (11 stations, Poonamallee Bypass to Vadapalani); the stations between Porur Junction and Vadapalani are not open. One interchange stop with a `lines` field listing Green and Yellow. Metro total after 5a-plus: 51. | 7, step 5a-plus |
| 18 | Metro display names (2026-11-27) | Short names in `stop_name`, CMRL long names in `official_name`; CMRL spellings where substantive; keep High Court. | 7, step 5a-plus |
| 19 | Unnamed bus stops (2026-11-27) | `name:en` first, then reverse geocoding. | 7, step 8 |
| 20 | Timing of new stations (confirmed 2026-11-27) | Add the 15 stations to the 5a run, with the same settings, after the April comparison is accepted. 5a-plus, 5b and later share the larger stop list. | 7, step 5a-plus |
| 21 | 5a (2026-11-29) | Accepted. | 7, 5a result |
| 22 | IITM shuttle stops (2026-11-29) | Exclude all 8 IITM Transport Cell stops (campus shuttle, not public transit), through a new config exclusion for individual stops, from the 5b run onward. | 7, IITM shuttle stops |
| 23 | Disconnected fragments (2026-11-29; start changed the same day) | Fix in step 6: start from the **nearest point on a street** (replaces "nearest walk node"); report the distances to the start point and to the nearest scored street; flag either over 100 m. | 4.3 |
| 24 | Live map (2026-11-29) | It shows April's results, including the misleading scores from this flaw, until step 9. | 7 |
| 25 | 5a-plus stations (2026-11-29) | All 15 approved, with outline centres for the four Green Line stations; Vadapalani one stop with lines Green and Yellow; "Bus Stand". The 10 Yellow Line stations are newer in OSM than the January extract, so their scores use January streets and 2023 NDVI. | 7, step 5a-plus |
| 26 | 5b (2026-11-29) | Accepted. April's percentages were unaffected by the doubled directed segments; its segment counts were doubled. | 7, step 5b |
| 27 | Level of the start street (2026-11-29) | Read `bridge`, `tunnel` and `layer` with pyrosm into a side file; no snapping to these (building passages excepted), but they stay walkable. | 4.3 |
| 28 | Small isolated pieces (2026-11-29) | Flag for review; no automatic switch. **Replaced by decision 35.** | 4.3 |
| 29 | Divided roads (2026-11-29) | One start point, plus an ambiguous-side flag. | 4.3 |
| 30 | Trimming (2026-11-29) | Also keep up to 600 m each way along the start street. | 4.3 |
| 31 | Bridge rule after map review (2026-11-29) | Keep it as it is, including St Thomas Mount's start point. | 7, step 6 test results |
| 32 | "Admin bus stop" stops (2026-11-29) | Both are inside the IIT Madras campus; exclude them as campus shuttle stops. | 7, step 6 test results |
| 33 | Ambiguous-side flag (2026-11-29) | Narrowed: only for a snap of 5 m or more (asked for a narrower rule, to be built if small). | 7, step 6 test results |
| 34 | IIT Madras campus stops (2026-11-29) | Exclude 11 more (21 in all): a gated campus not served by MTC buses inside it. Keep IIT Gate Bus Stop and IIT/CLRI at the public gate. Expected total 1,166. | 7, step 6 test results |
| 35 | Main network only (2026-11-29) | Snap only to the main connected network; replaces decision 28. The new start is the nearest point on it (at most about 40 m farther in the five cases), not a jump to a distant larger piece. | 7, step 6 first full run |
| 36 | Short results (2026-11-29) | Flag `limited_walk_network` under 2,000 m or 10 scored segments. Publish the score with a caveat; hold it out of city-wide and per-mode averages and rankings; report the number held out. | 7, step 6 first full run |
| 37 | Bus stop 2 (2026-11-29) | Exclude as a college campus stop (inside Panimalar Engineering College). Expected total 1,165. | 7, step 6 first full run |
| 38 | Barrier stops (2026-11-29) | Leave V.O.C. Nagar, `bus-n9859933228` and Padi flagged; they may be real barriers or need a manual start later. Keep the 5 m ambiguous-side rule. | 7, step 6 first full run |
| 39 | Non-blocking issues (2026-11-29) | Note them under "Parked for later" instead of fixing them at once. | 10 |
| 40 | Step 6 (2026-11-29) | Accepted: rerun of 1,165 stops, city mean 24.49% with 6 held out. | 7, step 6 accepted |
| 41 | Step 7 (2026-11-29) | Weight the score by reached length; keep the segment-count score as a secondary field; keep the `limited_walk_network` rule; skip the 50-stop test. | 7, step 7 |
| 42 | Step 7 (2026-11-29) | Accepted: city mean 24.49% → 26.12% with 6 held out; segment-count scores equal step 6 for all 1,165 stops. | 7, step 7 accepted |
| 43 | `mean_ndvi` (2026-11-29) | Weight it by reached length, as the score is. Apply it in the export from the saved files, without a rerun. | 7, step 7 accepted |
| 44 | Names (2026-11-29) | An existing name in English letters wins over `name:en`; flag disagreements that no override settles. | 7, step 8 |
| 45 | Names (2026-11-29) | Prefix looked-up names with "Near". Reuse April's saved lookups through a cache file. | 7, step 8 |
| 46 | Names (2026-11-29) | **No repeat numbers, because they implied an order along the road.** Add the saved locality where it tells repeats apart; otherwise allow identical names, kept distinct by `stop_id`. Replaces duplicate numbering. | 7, step 8 |
| 47 | Names (2026-11-29) | Flag English tags that mean something else than the Tamil name. Casing and typo fixes are suggested overrides, applied only after approval. | 7, step 8 |
| 48 | Names review (2026-11-29) | Approve all suggestions except rows 16, 28 and 29; "Tambaram Bus Station"; "Mofussil". Capitals come from a title-case rule, not overrides. "Keep" rows are settled. | 7, step 8 |
| 49 | Step 8 (2026-11-29) | Accepted, with "Ashok Nagar Mofussil". | 7, step 8 accepted |
| 50 | Step 9 (2026-11-29) | Export to `web/dist/data/{city}/` and publish only `web/dist`. Show held-out stops with a caveat. | 7, step 9 |
| 51 | Generic names (2026-11-29) | Add the saved lookup's locality to a generic name. | 7, step 9 accepted |
| 52 | Step 9 (2026-11-29) | Accepted. Collapse the summary to its headline; keep the stop panel clear of the title on phones. Tag the old live `main` and release. | 7, step 9 accepted |

Rows 8–14 were confirmed after rows 1–7, also on 2026-11-26. Row 8 records your statement about the opening; I did not confirm it independently.

### Open items
1. **Adambakkam:** verify whether trains stop there. OSM has a station node (`node/5311755244`, 128 m from the rail file's point) that carries both `railway=station` and `construction:railway=station`, so OSM does not settle it.

**Change order (settled 2026-11-27):** rows 10 and 11 are applied in step 5b, after the April comparison and before the walk-distance step (section 7).

### Limits of the tag
The tag preserves files **tracked in git**. It does not include the NDVI raster. Besides the working file, the only copy I made is in `baseline/chennai-2026-04/`, on the same drive. That folder is now ignored, so `git clean -x` would delete it. **Keep a copy of the raster elsewhere.** The tag is local until pushed.

---

## 9. Rail classification (decided)

**Method,** in order of precedence:
1. Per-station `exclude` entries in the YAML.
2. Per-station `assign` entries.
3. The source KML's own `TYPE` field (`RAIL_ID` agrees with it): `MRTS IN OPERATIONAL` → `mrts`, and any `SUBURBAN …` type → `suburban_rail`. `mrts` wins when a name also appears on a suburban line.

Stations missing from the KML are listed under `add`. A station matching no rule stops ingest with an error.

The `TYPE` rule looks at **all raw rows with the same name**, so it does not depend on which duplicate cleaning keeps. `#` is the position in `chennai-mrts-clean.geojson`, for reference only. Apart from your extension decisions, the classification reflects the source file and has not been checked against current railway information.

**Totals:** 20 `mrts` + 54 `suburban_rail` = 74 rail stops, with 3 excluded (73 from the KML and 1 added).

### `mrts`: 20 stations

The 18 Beach–Velachery stations, in file order and source spelling:

| # | Station (source spelling) | # | Station (source spelling) |
|---|---|---|---|
| 0 | Chennai Beach * | 9 | Mandaveli |
| 1 | Chennai Fort * | 10 | Greenways Road |
| 2 | Parktown * | 11 | Kotturpuram |
| 3 | Chintadripet | 12 | Kasturiba Nagar |
| 4 | Chepauk | 13 | Indira Nagar |
| 5 | Tiruvelikeni | 14 | Thiruvanmiyur |
| 6 | Light House | 15 | Taramani |
| 7 | Mundakanni Amman Koil | 16 | Perungudi |
| 8 | Thirumayilai | 17 | Velachery |

\* Also listed on a suburban line at identical coordinates: Beach (Tambaram, Tiruttani and Sullurpet lines), Fort and Parktown (Tambaram line). Each stays **one** `mrts` stop. Chennai Park (#40) is a separate suburban entry.

Plus the extension:

| Station | Lon, lat | Source |
|---|---|---|
| Puzhuthivakkam | 80.2054236, 12.9771578 | OSM `node/5311755243` (`railway=station`, `network=MRTS`; the node is spelled "Puzhudivakkam"; way `1080320420` is named "Puzhuthivakkam MRTS Station"). Retrieved 2026-11-26. © OpenStreetMap contributors, ODbL. |
| St Thomas Mount | 80.19936, 12.99502 | KML #48, reassigned from suburban. It is **one** stop. The KML's unnamed operating-MRTS row is about 1 m away. OSM also has a separate "St. Thomas Mount MRTS" node (`14197430211`) about 54 m away; the KML point is kept so the stop can be compared with the baseline. |

### `suburban_rail`: 54 stations

| Line in source | Count | Stations (`#` range, in file order) |
|---|---|---|
| Beach–Tiruttani | 22 | **18–39:** Royapuram †, Washermanpet, Chennai Central †, Basin Bridge †, Vyasarpadi Jeeva, Perambur, Charrjage Works, Loco Works, Villivakkam, Korattur, Pattaravakkam, Ambattur, Thirumullaivoil, Annanur, Avadi, Hindu College, Pattabiram, Tiruninravur, Veppambattu, Sevvapet Road, Putlur, Thiruvallur |
| Beach–Tambaram | 15 | **40–47, 49–55:** Chennai Park, Chennai Egmore, Chetpet, Nungambakkam, Kodambakkam, Mambalam, Saidapet, Guindy, Pazhavanthangal, Meenambakkam, Tirusulam, Pallavaram, Chromepet, Tambaram Sanatorium, Tambaram † |
| Beach–Sullurpet | 11 | **56–66:** Korukkupet, Tondiarpet, V.O.C. Nagar, Thiruvottiyur, Wimco Nagar, Kathikivakkam, Ennore, Attipattu Pudunagar, Attipattu, Nandiambakkam, Minijur |
| Tambaram–Chengalpet | 6 | **67–72:** Perungalathur, Vandalur, Urappakkam, Guduvancheri, Potheri, Kattangulathur |

† Also listed on a second suburban line (counted once). Lines continue beyond the bbox; stations outside it are not included. No Chengalpet–Tirumalpur station falls inside it.

### Excluded: 3 stations (all were in the April baseline)

| # | Station | Lon, lat | Note |
|---|---|---|---|
| 73 | BALAJI NAGAR | 80.20515, 12.97750 | Only **48 m** from the OSM Puzhuthivakkam station, so it appears to be the same site under another name. Adding Puzhuthivakkam does not create a duplicate. |
| 74 | ADAMBAKKAM | 80.19640, 12.98343 | **Verify whether trains stop here.** |
| 75 | THILAI GANGA NAGAR | 80.19557, 12.98908 | Excluded by decision |

All three are marked `MRTS NOT IN OPERATIONAL` in the KML. The unnamed row near St Thomas Mount is dropped by `drop_unnamed`; St Thomas Mount itself covers that location.

### Spelling fixes (in `chennai.names.csv`)
The five fixes in decision 13 are recorded. The tables above keep the source spellings, which the rules match on.

## 10. Parked for later

Non-blocking issues are noted here from 2026-11-29 on, and not fixed straight away.

| # | Noted | Issue |
|---|---|---|
| P1 | 2026-11-29 | `ambiguous_side` fired on 226 of 1,166 stops. The 5 m rule is kept; reviewing them all is not planned. |
| P2 | 2026-11-29 | The main-network rule has no cap on how much farther the new start may be. All five current cases are about 40 m or less. A second city may need a cap or a flag. |
| P3 | 2026-11-29 | `netcheck` does not independently check that a start is on the main network (tests cover the rule). |
| P4 | 2026-11-29 | `bus-n9865222174`: shaded 5b streets close in a straight line are not within the walk. A barrier or a missing OSM link. |
| P5 | 2026-11-29 | Thiruvottiyur `rail-ge1410ee009` and Varadharajapuram `bus-n9865864093` are under 2,000 m and have not been diagnosed. |
| P6 | 2026-11-29 | The large changes other than Guindy metro (including Carriage Works, whose start is a service road 44.7 m away) have maps but no recorded review. |
| P7 | 2026-11-29 | `way_tags.npz` has no `footway`, `service` or `platform` subtags, so reviews cannot tell these apart. |
| P8 | 2026-11-29 | Possible OSM gaps next to the isolated pieces (4.7 to 52 m) could be checked and fixed in OSM. Not verified on the ground. |
| P9 | 2026-11-29 | The spot-check map panel labels the two runs "Step 6" and "5b" whatever they are, so it would mislabel a step 7 comparison. |
| P10 | 2026-11-29 | **Decided 2026-11-29 (decision 43):** weight it by reached length in the export. The run log's value stays the plain mean over streets. |
| P11 | 2026-11-29 | Network files give reached lengths to 0.01 m, so the comparison needs a rounding tolerance for length-weighted scores. Saving exact lengths would need a new run; consider it with the next change that needs one. |
| P12 | 2026-11-29 | **Closed 2026-11-29:** you reported that clusters work on the preview. Was: clicking a cluster may not zoom: the page awaits `getClusterExpansionZoom`, which I believe takes a callback in Mapbox GL JS 3. Unchanged from the old page and not verified; try it on the preview. |
| P13 | 2026-11-29 | **Fixed 2026-11-29** (bottom sheet). Was: on a narrow phone screen the info panel covered the title panel. |
| P14 | 2026-11-29 | The old April web data (`outputs/networks/`, about 164 MB) and old scripts are still tracked. They are no longer published. |

---

## 11. Ahmedabad (second city, branch `ahmedabad`)

Config: `cities/ahmedabad.yaml` (finalised from the draft). Research: `docs/ahmedabad_research.md`. The pipeline is used unchanged apart from the small changes listed under Phase 1.

### Decisions (2026-12-08)

| # | Topic | Decision |
|---|---|---|
| A1 | Sources and permission | You have permission to use and publish analysis derived from your Pravi data folder. Stops: the BRTS operator station list for BRTS, the AMTS schedule export for AMTS, OpenStreetMap for metro (all open stations, including the Gandhinagar section and Sabarmati Railway Station, opened 28 November 2026). The public amd-gtfs feed is only a cross-check. |
| A2 | Private files | Raw operator files are converted into `data/ahmedabad/private/` (gitignored) and never committed. Derived stop lists, scores and maps can be committed and published. The Pravi folder is a local setting (`local_paths.yaml`, gitignored, or `PRAVI_DATA_DIR`), never a path in committed config. |
| A3 | Opposite-side stops | ~~Kept separate, as in Chennai.~~ **Replaced for AMTS on 2026-12-08 (phase 3).** BRTS and metro are unaffected. |
| A4 | Study area | The bbox from the draft, `[72.43, 22.90, 72.71, 23.26]`, labelled a study area, not the city limit. |
| A5 | Indian Railways | Excluded for now. |
| A6 | NDVI | January to April 2023, threshold 0.3 for now, to be checked at the test stage. |

### Phase 1 (2026-12-08)

**Added or changed (code):**
- `pipeline/00_convert_private.py`: operator files to `data/ahmedabad/private/*.geojson`.
- `pipeline/00_fetch_osm_metro.py`: OSM subway route stop nodes to `data/ahmedabad/raw/ahmedabad-metro-stations.geojson` (public).
- `pipeline/00_gtfs_crosscheck.py`: completeness check against amd-gtfs (`outputs/ahmedabad/gtfs_crosscheck.md`).
- `config.load_config(..., require_raster=False)`, used by the stop import, which never reads the raster. Other stages still require it.
- `translit.py`: a `gujarati` entry that returns the text unchanged. A Gujarati-only name is kept and flagged for review. The data has none today.
- `pipeline/03_ndvi_export.js`: Ahmedabad config, plus a new `padM` (1,000 m) so edge stops have NDVI for their whole walk. Chennai's raster was clipped to the bbox.
- `.gitignore`: only `data/ahmedabad/private/` and `local_paths.yaml` are private; `outputs/ahmedabad/` is no longer ignored, except `run/`.

**Choices to confirm:**
- **BRTS** takes all 196 workbook rows (147 stations and 49 cabins) as one point each. Stop ID is `brts-{Sr}`, the row number in the 23.10.2026 workbook, so a re-issued workbook with different numbering would change IDs.
- **AMTS** takes stop type AMTS, variant NORMAL, on at least one route in the export's Stoponroute table. Dropped: 21 depots, 12 control centres, 319 stops on no route, and 1 stop with a broken position (`8309 Namaste Circle Sector-30`, lon 0).
- **Sabarmati Railway Station** is added by config from OSM node 7944287422. OSM still tags that node `railway=construction` and it is in no route relation, so it is flagged in the import report. The opening date rests on GMRC and on you.
- **Geofabrik file:** `western-zone-261201` (newest first-of-month file, listed 2026-12-08), not the draft's 261101.
- Exact-coordinate duplicates across modes keep BRTS first (9 cases, listed in `import_report.md`).

**Still open:** NDVI raster not yet exported; walk network not yet built; names not yet reviewed; the 0.3 threshold and the January to April window are untested for a semi-arid city.

### Phase 2: AMTS platforms and BRTS cabins (2026-12-08)

Replaces the phase 1 notes on BRTS IDs (`brts-{Sr}`) and on "each AMTS platform is one stop".

- **AMTS platform merge** (`clean.merge_platforms`, `pipeline/stopmerge.py`, config-driven). Two platforms merge only if all three hold: (a) the same normalised name, or the same `station_code`; (b) at most 75 m apart; (c) the same side of the road. The export has no direction field, so (c) is "the straight line between them crosses no trunk, primary, secondary or tertiary way" (OSM, `data/ahmedabad/raw/ahmedabad-major-roads.geojson`, from `pipeline/00_fetch_osm_roads.py`). The "snap to the same street" alternative is not used: the walk network does not exist when stops are imported. A `direction_field` is supported for cities whose export has one. The merged stop sits at the platform nearest the group's centre and takes the lowest stop ID of the group.
- **Known limit:** opposite platforms on either side of a minor road (below tertiary) are not separated, so they merge. Opposite sides of a major road are kept apart.
- **BRTS cabins** (`clean.merge_satellites`): a cabin within 75 m of a station merges into it (the station keeps its name and position); any other cabin stays a stop with `flags: ["cabin"]` in `stations_input.geojson`. In this workbook only 1 of 49 cabins is near a station, so the rest are standalone boarding points.
- **BRTS IDs** come from the rounded coordinates (`brts-g…`, as for Chennai rail), not the workbook row number.
- `pipeline/osmquery.py` is a small shared Overpass helper for the `00_` fetch scripts. `openpyxl` is in `environment.yml`.

### Phase 3: AMTS one point per station code (2026-12-08)

**Decision (replaces A3 and the phase 2 side rule for AMTS):** one stop per AMTS `station_code`, sides merged, placed at the centroid of its platforms. Platforms of a station code more than 150 m apart stay separate stops.

**Why:** the walk network snaps each stop to the nearest point on a street centre line. Two platforms across a road snap to the same street, so a point per side scores the same walk twice and double-weights busy corridors in city and mode averages. The export lists platforms (6,071 platform rows with visits, in 2,683 station codes), so counting platforms gave 5,578 stops against about 2,800 in the amd-gtfs feed and 3,900 to 4,500 in public figures. Chennai's OSM data has one node per physical stop, so the same issue does not arise there.

**Config** (`clean.merge_platforms`): `max_distance_m: 150` applies to the whole group (a longer chain is cut by complete linkage, `tests/test_stopmerge.py`), `identity_fields: [station_code]`, `identity_name: false`, `ignore_side: true`, `position: centroid`. A merged stop takes the lowest stop ID of its group and the name of the platform nearest the centre. The roads file stays in the repository but the config no longer uses it.

**Inactive stops** (`clean.exclude_when`): AMTS platforms with no scheduled visit in the schedule export are excluded before merging. The converter adds `routes` and `scheduled_visits` to each AMTS stop. They are listed in `import_report.md`.
