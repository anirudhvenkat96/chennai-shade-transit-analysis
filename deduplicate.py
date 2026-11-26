import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import os
import csv
import json
from collections import defaultdict

STATIONS_FILE = 'outputs/stations.geojson'
LOG_FILE      = 'outputs/analysis_log.csv'
NETWORKS_DIR  = 'outputs/networks'

# ── Load stations.geojson ──────────────────────────────────────────────────
print("Loading stations.geojson...")
with open(STATIONS_FILE, encoding='utf-8') as f:
    geojson = json.load(f)

features = geojson['features']
print(f"  Before dedup: {len(features)} features")

# ── Deduplicate by coordinate pair (keep first occurrence) ─────────────────
seen_coords = set()
kept        = []
removed     = []   # list of (stop_id, transit_type)

for feat in features:
    coords = feat['geometry']['coordinates']
    key    = (round(coords[0], 6), round(coords[1], 6))
    if key not in seen_coords:
        seen_coords.add(key)
        kept.append(feat)
    else:
        sid   = feat['properties'].get('stop_id')
        ttype = feat['properties'].get('transit_type', '')
        removed.append((sid, ttype))

print(f"  After dedup:  {len(kept)} features  ({len(removed)} duplicates removed)")

# ── Delete network files for removed coordinate-duplicate stops ────────────
deleted_nets = 0
for sid, ttype in removed:
    if sid is None:
        continue
    net_path = os.path.join(NETWORKS_DIR, f"{sid}_{ttype}.geojson")
    if os.path.exists(net_path):
        os.remove(net_path)
        deleted_nets += 1

remaining_nets = len([f for f in os.listdir(NETWORKS_DIR) if f.endswith('.geojson')])
print(f"  Network files deleted: {deleted_nets}  |  Remaining: {remaining_nets}")

# ── Save deduplicated stations.geojson ─────────────────────────────────────
geojson['features'] = kept
with open(STATIONS_FILE, 'w', encoding='utf-8') as f:
    json.dump(geojson, f, indent=2, ensure_ascii=False)
print(f"  Saved: {STATIONS_FILE}")

# ── Deduplicate log: keep first success row per stop_id ────────────────────
print("\nDeduplicating analysis_log.csv...")

with open(LOG_FILE, encoding='utf-8', newline='') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    all_rows   = list(reader)

print(f"  Before: {len(all_rows)} rows")

seen_success = set()
seen_failed  = set()
clean_rows   = []

for row in all_rows:
    sid = row['stop_id']
    if row['status'] == 'success':
        if sid not in seen_success:
            seen_success.add(sid)
            clean_rows.append(row)
    else:
        # keep failed only if no success exists for this stop
        if sid not in seen_success and sid not in seen_failed:
            seen_failed.add(sid)
            clean_rows.append(row)

# sort by stop_id numerically
clean_rows.sort(key=lambda r: int(r['stop_id']))
print(f"  After:  {len(clean_rows)} rows  ({len(set(r['stop_id'] for r in clean_rows))} unique stop_ids)")

with open(LOG_FILE, 'w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(clean_rows)
print(f"  Saved: {LOG_FILE}")

# ── Final summary ──────────────────────────────────────────────────────────
successful = [r for r in clean_rows if r['status'] == 'success']
failed_log = [r for r in clean_rows if r['status'] != 'success']

# Group shade scores by transit type
by_type = defaultdict(list)
for r in successful:
    try:
        by_type[r['transit_type']].append(float(r['shade_score']))
    except (ValueError, TypeError):
        pass

scores_sorted = sorted(
    [r for r in successful if r['shade_score'] not in ('', 'None', None)],
    key=lambda r: float(r['shade_score']),
    reverse=True
)

print("\n" + "=" * 62)
print("DEDUPLICATED ANALYSIS SUMMARY")
print("=" * 62)
print(f"  Total unique stops : {len(clean_rows)}")
print(f"  Successful         : {len(successful)}")
print(f"  Failed             : {len(failed_log)}")

print("\n  Average shade score by transit type:")
for ttype in sorted(by_type):
    vals = by_type[ttype]
    avg  = sum(vals) / len(vals) if vals else 0
    print(f"    {ttype:<8}  {avg:.1f}%  ({len(vals)} stops)")

print("\n  Top 10 shadiest stations:")
for r in scores_sorted[:10]:
    print(f"    {r['stop_name']:<40} {r['transit_type']:<8} {float(r['shade_score']):.1f}%")

print("\n  Bottom 10 least shaded stations:")
for r in scores_sorted[-10:]:
    print(f"    {r['stop_name']:<40} {r['transit_type']:<8} {float(r['shade_score']):.1f}%")

brackets = [
    ('0-10%',    0,  10),
    ('11-25%',  11,  25),
    ('26-50%',  26,  50),
    ('51-75%',  51,  75),
    ('76-100%', 76, 100),
]
print("\n  Distribution:")
for label, lo, hi in brackets:
    count = sum(1 for r in successful
                if r['shade_score'] not in ('', 'None', None)
                and lo <= float(r['shade_score']) <= hi)
    print(f"    {label:<10}  {count} stops")

print("=" * 62)
print(f"\nOutputs updated:")
print(f"  {STATIONS_FILE}  ({len(kept)} features)")
print(f"  {NETWORKS_DIR}/  ({remaining_nets} files)")
print(f"  {LOG_FILE}  ({len(clean_rows)} rows)")
