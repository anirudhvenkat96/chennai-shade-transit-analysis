import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import os
import time
import json
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterstats
import osmnx as ox
from datetime import datetime
from shapely.geometry import mapping

warnings.filterwarnings('ignore')

# ── Output directories ─────────────────────────────────────────────────────
os.makedirs('outputs/networks', exist_ok=True)

# ── Input / output paths ───────────────────────────────────────────────────
BUS_FILE    = 'data/chennai-bus-stops.geojson'
METRO_FILE  = 'data/chennai-metro-clean.geojson'
MRTS_FILE   = 'data/chennai-mrts-clean.geojson'
NDVI_FILE   = 'data/chennai_ndvi_2023.tif'

STATIONS_OUT = 'outputs/stations.geojson'
LOG_FILE     = 'outputs/analysis_log.csv'

NDVI_THRESHOLD = 0.3
BUFFER_M       = 8
NETWORK_DIST   = 600
DELAY_S        = 2
SAVE_EVERY     = 10

# ── Helper: extract stop name ──────────────────────────────────────────────
def extract_name(gdf, prefix):
    for col in ('name', 'Name'):
        if col in gdf.columns:
            return gdf[col].fillna(
                gdf.geometry.apply(lambda g: f"{prefix}_{g.y:.4f}_{g.x:.4f}")
            )
    return gdf.geometry.apply(lambda g: f"{prefix}_{g.y:.4f}_{g.x:.4f}")

# ── Load transit data ──────────────────────────────────────────────────────
print("Loading transit data...")

bus_stops = gpd.read_file(BUS_FILE)
metro     = gpd.read_file(METRO_FILE)
mrts      = gpd.read_file(MRTS_FILE)

for gdf, ttype, prefix in [
    (bus_stops, 'bus',   'bus'),
    (metro,     'metro', 'metro'),
    (mrts,      'mrts',  'mrts'),
]:
    gdf['transit_type'] = ttype
    gdf['stop_name']    = extract_name(gdf, prefix)

bus_stops = bus_stops[['geometry', 'transit_type', 'stop_name']].to_crs('EPSG:4326')
metro     = metro    [['geometry', 'transit_type', 'stop_name']].to_crs('EPSG:4326')
mrts      = mrts     [['geometry', 'transit_type', 'stop_name']].to_crs('EPSG:4326')

all_stops = gpd.GeoDataFrame(
    pd.concat([bus_stops, metro, mrts], ignore_index=True), crs='EPSG:4326'
).cx[79.9:80.4, 12.8:13.3].reset_index(drop=True)
all_stops['stop_id'] = all_stops.index

print(f"Loaded {len(all_stops)} stops  "
      f"(bus: {(all_stops.transit_type=='bus').sum()}, "
      f"metro: {(all_stops.transit_type=='metro').sum()}, "
      f"mrts: {(all_stops.transit_type=='mrts').sum()})")

# ── Resume: load completed stop IDs from log ───────────────────────────────
if os.path.exists(LOG_FILE):
    log_df = pd.read_csv(LOG_FILE)
    completed_ids = set(log_df[log_df['status'] == 'success']['stop_id'].astype(int))
    print(f"Resuming — {len(completed_ids)} stops already completed, skipping.")
else:
    log_df       = pd.DataFrame(columns=['stop_id', 'stop_name', 'transit_type',
                                         'status', 'shade_score', 'timestamp'])
    completed_ids = set()

# Pre-populate station_records from previously successful log entries
station_records = []
for _, row in log_df[log_df['status'] == 'success'].iterrows():
    match = all_stops[all_stops['stop_id'] == int(row['stop_id'])]
    pt    = match.iloc[0].geometry if not match.empty else None
    station_records.append({
        'stop_id':      int(row['stop_id']),
        'stop_name':    row['stop_name'],
        'transit_type': row['transit_type'],
        'shade_score':  row['shade_score'],
        'mean_ndvi':    None,
        'network_file': f"{int(row['stop_id'])}_{row['transit_type']}.geojson",
        'longitude':    round(pt.x, 6) if pt else None,
        'latitude':     round(pt.y, 6) if pt else None,
    })

new_log_rows = []

def flush_log():
    global log_df
    if not new_log_rows:
        return
    log_df = pd.concat([log_df, pd.DataFrame(new_log_rows)], ignore_index=True)
    log_df.to_csv(LOG_FILE, index=False)

def flush_stations():
    features = []
    for r in station_records:
        if r['longitude'] is None:
            continue
        features.append({
            'type': 'Feature',
            'geometry': {'type': 'Point', 'coordinates': [r['longitude'], r['latitude']]},
            'properties': {
                'stop_id':      r['stop_id'],
                'stop_name':    r['stop_name'],
                'transit_type': r['transit_type'],
                'shade_score':  r['shade_score'],
                'mean_ndvi':    r['mean_ndvi'],
                'network_file': r['network_file'],
                'longitude':    r['longitude'],
                'latitude':     r['latitude'],
            }
        })
    with open(STATIONS_OUT, 'w', encoding='utf-8') as f:
        json.dump({'type': 'FeatureCollection', 'features': features}, f,
                  indent=2, ensure_ascii=False)

# ── Main loop ──────────────────────────────────────────────────────────────
remaining  = all_stops[~all_stops['stop_id'].isin(completed_ids)]
total_all  = len(all_stops)
session_n  = 0

print(f"\nProcessing {len(remaining)} remaining stops (of {total_all} total)...\n")

for i, (_, stop) in enumerate(remaining.iterrows(), start=1):
    stop_id   = int(stop.stop_id)
    name      = stop.stop_name
    ttype     = stop.transit_type
    pt        = stop.geometry
    overall_i = len(completed_ids) + i
    pct       = overall_i / total_all * 100

    print(f"[{overall_i}/{total_all}] {name} ({ttype})... {pct:.1f}%")

    net_fname = f"{stop_id}_{ttype}.geojson"
    net_path  = f"outputs/networks/{net_fname}"

    try:
        G     = ox.graph_from_point((pt.y, pt.x), dist=NETWORK_DIST, network_type='walk')
        edges = ox.graph_to_gdfs(G, nodes=False)

        edges_proj     = edges.to_crs('EPSG:32644')
        edges_buffered = edges_proj.buffer(BUFFER_M).to_crs('EPSG:4326')

        stats = rasterstats.zonal_stats(
            edges_buffered,
            NDVI_FILE,
            stats=['mean'],
            nodata=-9999
        )

        ndvi_values = [s['mean'] if s['mean'] is not None else 0.0 for s in stats]
        shaded      = sum(1 for v in ndvi_values if v > NDVI_THRESHOLD)
        seg_total   = len(ndvi_values)
        shade_score = round((shaded / seg_total * 100) if seg_total else 0.0, 1)
        mean_ndvi   = round(float(np.mean(ndvi_values)) if ndvi_values else 0.0, 4)

        edges = edges.copy().reset_index(drop=True)
        edges['mean_ndvi']      = [round(v, 4) for v in ndvi_values]
        edges['is_shaded']      = [v > NDVI_THRESHOLD for v in ndvi_values]
        edges['segment_colour'] = ['#2d7a3a' if v > NDVI_THRESHOLD else '#cc3300' for v in ndvi_values]

        seg_features = []
        for _, seg in edges.iterrows():
            try:
                geom = mapping(seg.geometry)
            except Exception:
                continue
            seg_features.append({
                'type': 'Feature',
                'geometry': geom,
                'properties': {
                    'segment_colour': seg['segment_colour'],
                    'mean_ndvi':      seg['mean_ndvi'],
                    'is_shaded':      bool(seg['is_shaded']),
                }
            })

        with open(net_path, 'w', encoding='utf-8') as f:
            json.dump({'type': 'FeatureCollection', 'features': seg_features}, f,
                      separators=(',', ':'), ensure_ascii=False)

        station_records.append({
            'stop_id':      stop_id,
            'stop_name':    name,
            'transit_type': ttype,
            'shade_score':  shade_score,
            'mean_ndvi':    mean_ndvi,
            'network_file': net_fname,
            'longitude':    round(pt.x, 6),
            'latitude':     round(pt.y, 6),
        })

        new_log_rows.append({
            'stop_id':      stop_id,
            'stop_name':    name,
            'transit_type': ttype,
            'status':       'success',
            'shade_score':  shade_score,
            'timestamp':    datetime.now().isoformat(timespec='seconds'),
        })

        completed_ids.add(stop_id)

    except Exception as e:
        print(f"  WARNING: Failed — {e}")
        new_log_rows.append({
            'stop_id':      stop_id,
            'stop_name':    name,
            'transit_type': ttype,
            'status':       'failed',
            'shade_score':  None,
            'timestamp':    datetime.now().isoformat(timespec='seconds'),
        })

    session_n += 1
    if session_n % SAVE_EVERY == 0:
        flush_log()
        flush_stations()
        print(f"  [checkpoint] Progress saved ({session_n} stops this session).")

    time.sleep(DELAY_S)

# Final save
flush_log()
flush_stations()

# ── Final summary ──────────────────────────────────────────────────────────
all_log    = pd.read_csv(LOG_FILE)
successful = all_log[all_log['status'] == 'success']
failed     = all_log[all_log['status'] != 'success']

print("\n" + "=" * 62)
print("ANALYSIS COMPLETE")
print("=" * 62)
print(f"  Total successful : {len(successful)}")
print(f"  Total failed     : {len(failed)}")

print("\n  Average shade score by transit type:")
for ttype, grp in successful.groupby('transit_type'):
    print(f"    {ttype:<8}  {grp['shade_score'].mean():.1f}%")

scores = successful.sort_values('shade_score', ascending=False)

print("\n  Top 10 shadiest stations:")
for _, r in scores.head(10).iterrows():
    print(f"    {r['stop_name']:<35} {r['transit_type']:<8} {r['shade_score']:.1f}%")

print("\n  Bottom 10 least shaded stations:")
for _, r in scores.tail(10).iterrows():
    print(f"    {r['stop_name']:<35} {r['transit_type']:<8} {r['shade_score']:.1f}%")

brackets = [
    ('0-10%',    0,  10),
    ('11-25%',  11,  25),
    ('26-50%',  26,  50),
    ('51-75%',  51,  75),
    ('76-100%', 76, 100),
]
print("\n  Distribution:")
for label, lo, hi in brackets:
    count = ((successful['shade_score'] >= lo) & (successful['shade_score'] <= hi)).sum()
    print(f"    {label:<10}  {count} stops")

print("=" * 62)
print(f"\nOutputs:")
print(f"  {STATIONS_OUT}")
print(f"  outputs/networks/  ({len(successful)} network files)")
print(f"  {LOG_FILE}")
