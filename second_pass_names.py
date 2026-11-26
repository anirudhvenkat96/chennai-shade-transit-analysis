import sys, json, re, csv, time, urllib.request, urllib.parse
sys.stdout.reconfigure(encoding='utf-8')

STATIONS_FILE   = 'outputs/stations.geojson'
NOMINATIM_URL   = 'https://nominatim.openstreetmap.org/reverse'
USER_AGENT      = 'chennai-shade-transit-analysis/1.0 (research)'
DELAY           = 1.1
COORD_PAT       = re.compile(r'^bus_\d+\.\d+_\d+\.\d+$')

SKIPPED = [
    'bus_13.0595_80.2477',
    'bus_13.0321_80.1636',
    'bus_13.1089_80.2423',
    'bus_13.0721_80.2740',
    'bus_13.1089_80.2868',
    'bus_12.9886_80.1977',
    'bus_13.0772_80.2251',
]

def nominatim_reverse(lat, lon, zoom):
    params = urllib.parse.urlencode({
        'lat': lat, 'lon': lon,
        'format': 'json',
        'zoom': zoom,
        'addressdetails': 1,
    })
    req = urllib.request.Request(
        f'{NOMINATIM_URL}?{params}',
        headers={'User-Agent': USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode('utf-8'))

ZONE_SUFFIX  = re.compile(r',\s*Zone\s+\d+\s+\w[\w\s]*$', re.IGNORECASE)
BAD_PATTERNS = re.compile(r'^CMWSSB Division \d+', re.IGNORECASE)

def extract_name(data):
    if not data:
        return None
    addr    = data.get('address', {})
    name    = data.get('name', '')
    road    = addr.get('road', '')
    suburb  = (addr.get('suburb') or addr.get('neighbourhood')
               or addr.get('quarter') or addr.get('village') or '')
    amenity = (addr.get('amenity') or addr.get('shop')
               or addr.get('tourism') or '')

    base = name if (name and name != road) else (amenity or road)
    if not base:
        base = data.get('display_name', '').split(',')[0]

    if suburb and suburb.lower() not in base.lower():
        candidate = f'{base}, {suburb}'
    else:
        candidate = base

    cleaned = ZONE_SUFFIX.sub('', candidate).strip().rstrip(',').strip()
    return None if BAD_PATTERNS.match(cleaned) else (cleaned or None)

# ── Load geojson ───────────────────────────────────────────────────────────
with open(STATIONS_FILE, encoding='utf-8') as f:
    geojson = json.load(f)

# Index features by stop_name for quick lookup
feat_by_name = {
    f['properties']['stop_name']: f
    for f in geojson['features']
}

print(f'Second-pass Nominatim (zoom 14 → 12 fallback) for {len(SKIPPED)} stops\n')
print(f'{"STOP":<30}  {"ZOOM 14":<35}  {"ZOOM 12":<35}  APPLIED')
print('-' * 110)

applied = 0

for stop_name in SKIPPED:
    feat = feat_by_name.get(stop_name)
    if not feat:
        print(f'{stop_name:<30}  not found in geojson')
        continue

    lat = feat['properties']['latitude']
    lon = feat['properties']['longitude']

    # Try zoom 14 first, then zoom 12
    result14 = result12 = None
    try:
        result14 = extract_name(nominatim_reverse(lat, lon, zoom=14))
    except Exception as e:
        result14 = f'ERR: {e}'
    time.sleep(DELAY)

    if not result14 or result14.startswith('ERR'):
        try:
            result12 = extract_name(nominatim_reverse(lat, lon, zoom=12))
        except Exception as e:
            result12 = f'ERR: {e}'
        time.sleep(DELAY)

    chosen = result14 if result14 and not str(result14).startswith('ERR') else result12
    chosen_str = chosen or '—'

    print(f'{stop_name:<30}  {str(result14 or "—"):<35}  {str(result12 or "—"):<35}  {chosen_str}')

    if chosen and not str(chosen).startswith('ERR'):
        feat['properties']['stop_name'] = chosen
        applied += 1

with open(STATIONS_FILE, 'w', encoding='utf-8') as f:
    json.dump(geojson, f, indent=2, ensure_ascii=False)

print(f'\nApplied {applied}/{len(SKIPPED)} names — saved {STATIONS_FILE}')
