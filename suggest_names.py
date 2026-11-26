import sys, json, re, time, csv, urllib.request, urllib.parse
sys.stdout.reconfigure(encoding='utf-8')

STATIONS_FILE  = 'outputs/stations.geojson'
SUGGESTIONS_CSV = 'outputs/name_suggestions.csv'
NOMINATIM_URL  = 'https://nominatim.openstreetmap.org/reverse'
USER_AGENT     = 'chennai-shade-transit-analysis/1.0 (research)'
DELAY          = 1.1   # Nominatim rate limit: 1 req/s

pattern = re.compile(r'^bus_\d+\.\d+_\d+\.\d+$')

with open(STATIONS_FILE, encoding='utf-8') as f:
    geojson = json.load(f)

coord_stops = [
    f['properties']
    for f in geojson['features']
    if pattern.match(f['properties'].get('stop_name', ''))
]

print(f'Coordinate-named stops: {len(coord_stops)}')
print('Querying Nominatim (1 req/s)...\n')

def nominatim_reverse(lat, lon):
    params = urllib.parse.urlencode({
        'lat': lat, 'lon': lon,
        'format': 'json',
        'zoom': 17,            # street/POI level
        'addressdetails': 1,
    })
    url = f'{NOMINATIM_URL}?{params}'
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode('utf-8'))

def build_suggestion(data):
    """Pick the most useful human-readable name from Nominatim response."""
    if not data:
        return None
    name    = data.get('name', '')
    addr    = data.get('address', {})
    road    = addr.get('road', '')
    suburb  = addr.get('suburb', '') or addr.get('neighbourhood', '') or addr.get('quarter', '')
    amenity = addr.get('amenity', '') or addr.get('shop', '') or addr.get('tourism', '')

    if name and name != road:
        base = name
    elif amenity:
        base = amenity
    elif road:
        base = road
    else:
        base = data.get('display_name', '').split(',')[0]

    if suburb and suburb.lower() not in base.lower():
        return f'{base}, {suburb}'
    return base

results = []
total   = len(coord_stops)

for i, props in enumerate(coord_stops, 1):
    lat  = props['latitude']
    lon  = props['longitude']
    name = props['stop_name']

    try:
        data       = nominatim_reverse(lat, lon)
        suggestion = build_suggestion(data)
        display    = data.get('display_name', '')[:80]
        status     = 'ok'
    except Exception as e:
        suggestion = None
        display    = f'ERROR: {e}'
        status     = 'error'

    results.append({
        'stop_id':     props['stop_id'],
        'stop_name':   name,
        'longitude':   lon,
        'latitude':    lat,
        'suggestion':  suggestion or '',
        'nominatim':   display,
        'status':      status,
    })

    pct = i / total * 100
    print(f'[{i:3}/{total}] {name:<30}  ->  {suggestion or "n/a"}  ({pct:.0f}%)')

    time.sleep(DELAY)

# Save CSV
with open(SUGGESTIONS_CSV, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['stop_id','stop_name','longitude','latitude',
                                           'suggestion','nominatim','status'])
    writer.writeheader()
    writer.writerows(results)

ok_count  = sum(1 for r in results if r['status'] == 'ok' and r['suggestion'])
err_count = sum(1 for r in results if r['status'] == 'error')

print(f'\n{"="*60}')
print(f'SUMMARY')
print(f'{"="*60}')
print(f'  Total coordinate-named stops : {total}')
print(f'  Successfully suggested       : {ok_count}')
print(f'  Errors                       : {err_count}')
print(f'  Saved to: {SUGGESTIONS_CSV}')
